"""LLM Advisory Service for PuffGuard Dashboard.

Strictly reads provider/key/model from `.env` via `config.py` (no hardcoded keys).
Advisory-only by design: LLM outputs explanations, air-quality advice, and
executive summaries — it NEVER triggers hardware actuators directly.

Every call is persisted (input, prompt, output, provider, model, timestamp) to
`dashboard/llm_test_logs.json` for auditability and IoT course reporting.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# Allow running either as `dashboard.llm_service` or from inside `dashboard/`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import LLM_API_KEY, LLM_MODEL, LLM_PROVIDER, LLM_TEST_LOG_FILE

try:
    import requests
except Exception:
    requests = None

logger = logging.getLogger("puffguard.llm")


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PuffGuardLLMService:
    """Three-function LLM advisory service (Gemini / OpenAI) with structured JSON test logging."""

    MAX_LOG_ENTRIES = 200

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        log_file: Path = LLM_TEST_LOG_FILE,
        timeout_sec: float = 35.0,
    ) -> None:
        self.provider = (provider if provider is not None else os.environ.get("LLM_PROVIDER", LLM_PROVIDER)).strip().lower()
        self.api_key = (api_key if api_key is not None else os.environ.get("LLM_API_KEY", LLM_API_KEY)).strip()
        self.model = (model if model is not None else os.environ.get("LLM_MODEL", LLM_MODEL)).strip()
        self.log_file = Path(log_file)
        self.timeout_sec = float(timeout_sec)
        self._log_lock = threading.Lock()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) and self.api_key.lower() not in {"your_api_key_here", "changeme", "none"}

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": self.is_configured,
            "log_file": str(self.log_file),
        }

    def _sanitize_error(self, message: str) -> str:
        """Ensure API keys never appear in logs or llm_test_logs.json."""
        if self.api_key and self.api_key in message:
            return message.replace(self.api_key, "***REDACTED***")
        return message

    def _call_provider(self, system_instruction: str, prompt: str) -> tuple[Optional[str], Optional[str]]:
        """Invoke configured Gemini (AI Studio / Vertex Express Mode) or OpenAI REST endpoint."""
        if not self.is_configured:
            return None, "LLM_API_KEY .env dosyasinda tanimli degil."
        if requests is None:
            return None, "requests kutuphanesi yuklu degil."

        try:
            if self.provider == "openai":
                url = "https://api.openai.com/v1/chat/completions"
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": self.model or "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                }
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                return text, None

            # Google Gemini: support both AI Studio (`AIza*` and newer `AQ.*` Auth keys)
            # and Vertex AI Express Mode (`AQ.*` keys with Vertex AI API enabled).
            primary_model = self.model or "gemini-2.5-flash"
            candidate_models: list[str] = []
            for m in (primary_model, "gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"):
                if m and m not in candidate_models:
                    candidate_models.append(m)

            prefer_vertex = self.provider in {"vertex", "vertex_ai", "vertexai"}
            endpoints: list[tuple[str, str, str]] = []
            if prefer_vertex:
                for m in candidate_models:
                    endpoints.append(("vertex", m, f"https://aiplatform.googleapis.com/v1/publishers/google/models/{m}:generateContent"))
                for m in candidate_models:
                    endpoints.append(("gemini", m, f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"))
            else:
                # Always try native Gemini API with `x-goog-api-key` header first (required for new `AQ.*` AI Studio keys)
                for m in candidate_models:
                    endpoints.append(("gemini", m, f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"))
                if self.api_key.startswith("AQ."):
                    for m in candidate_models[:2]:
                        endpoints.append(("vertex", m, f"https://aiplatform.googleapis.com/v1/publishers/google/models/{m}:generateContent"))

            headers = {
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            }

            errors: list[str] = []
            for target_kind, model_name, url in endpoints:
                gen_cfg: dict[str, Any] = {
                    "temperature": 0.3,
                    "maxOutputTokens": 512,
                }
                # Disable slow internal reasoning on Gemini 2.5 Flash so responses arrive in ~1-2s instead of timing out
                if "2.5" in model_name:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

                payload = {
                    "systemInstruction": {"parts": [{"text": system_instruction}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": gen_cfg,
                }

                try:
                    resp = requests.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=(8.0, self.timeout_sec),
                    )
                except requests.Timeout:
                    errors.append(f"{target_kind}/{model_name}: timeout ({self.timeout_sec:.0f}s)")
                    continue
                except requests.RequestException as req_exc:
                    errors.append(self._sanitize_error(f"{target_kind}/{model_name}: {req_exc}"))
                    continue

                if resp.ok:
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    parts = candidates[0]["content"]["parts"] if candidates else []
                    text = "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()
                    if text:
                        return text, None
                    errors.append(f"{target_kind}/{model_name}: bos yanit")
                    continue

                body_preview = (resp.text or "").strip().replace("\n", " ")[:180]
                errors.append(self._sanitize_error(f"{target_kind}/{model_name} HTTP {resp.status_code}: {body_preview}"))
                if resp.status_code in {401, 429} and not self.api_key.startswith("AQ."):
                    break

            final_err = " | ".join(errors[:3]) or "Gemini API yanit vermedi."
            logger.warning("LLM API cagrisi basarisiz (%s/%s): %s", self.provider, primary_model, final_err)
            return None, final_err
        except Exception as exc:
            clean_err = self._sanitize_error(str(exc))
            logger.warning("LLM API cagrisi basarisiz (%s/%s): %s", self.provider, self.model, clean_err)
            return None, clean_err

    def _append_test_log(
        self,
        function_name: str,
        input_data: Any,
        prompt: str,
        output_text: str,
        used_fallback: bool,
        error: Optional[str] = None,
    ) -> None:
        """Persist every LLM call to `dashboard/llm_test_logs.json` for reporting & debugging."""
        entry = {
            "timestamp": _utc_iso_now(),
            "function": function_name,
            "provider": self.provider,
            "model": self.model,
            "used_fallback": used_fallback,
            "error": error,
            "input": input_data,
            "prompt": prompt,
            "output": output_text,
        }
        with self._log_lock:
            try:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                entries: list[dict[str, Any]] = []
                if self.log_file.is_file():
                    try:
                        loaded = json.loads(self.log_file.read_text(encoding="utf-8"))
                        if isinstance(loaded, list):
                            entries = loaded
                    except Exception:
                        entries = []
                entries.append(entry)
                if len(entries) > self.MAX_LOG_ENTRIES:
                    entries = entries[-self.MAX_LOG_ENTRIES :]

                tmp_path = self.log_file.with_suffix(".json.tmp")
                tmp_path.write_text(
                    json.dumps(entries, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                tmp_path.replace(self.log_file)
            except Exception as exc:
                logger.warning("LLM test logu yazilamadi (%s): %s", self.log_file, exc)

    # ------------------------------------------------------------------
    # 1. Explain violation + draft formal Turkish alert message
    # ------------------------------------------------------------------
    def explain_violation_and_draft_alert(self, event_data: dict[str, Any]) -> dict[str, Any]:
        """Interpret sensor + camera violation data and draft a formal alert message."""
        system_instruction = (
            "Sen PuffGuard IoT kabin izleme sisteminin Türkçe yapay zeka güvenlik danışmanısın. "
            "Sadece yorum ve bildirim metni üretirsin; asla donanım/aktüatör komutu verme. "
            "Kısa, net, profesyonel Türkçe yanıt ver."
        )
        prompt = (
            "Aşağıdaki ihlal olayını analiz et:\n"
            f"{json.dumps(event_data, ensure_ascii=False, indent=2)}\n\n"
            "Yanıtını tam olarak 2 kısa başlık altında ver:\n"
            "1) Olası Neden Analizi: Kamera tespiti, MQ voltaj/eşik farkı, sıcaklık ve nem verilerini birlikte yorumla.\n"
            "2) Resmi Uyarı Mesajı: Operatöre veya yöneticiye gönderilebilecek 2-3 cümlelik resmi Türkçe uyarı metni yaz."
        )

        text, err = self._call_provider(system_instruction, prompt)
        used_fallback = text is None
        if used_fallback:
            sensors = event_data.get("sensors") or {}
            reason = event_data.get("reason", "bilinmeyen_ihlal")
            conf = float(event_data.get("confidence", 0.0) or 0.0) * 100.0
            mq_v = sensors.get("mq_voltage")
            mq_t = sensors.get("mq_threshold")
            temp = sensors.get("temperature_c")
            hum = sensors.get("humidity_pct")
            text = (
                f"1) Olası Neden Analizi: '{reason}' olayı (kamera güveni %{conf:.0f}) kaydedildi. "
                f"Ölçüm anında MQ voltajı {mq_v if mq_v is not None else 'N/A'}V "
                f"(eşik {mq_t if mq_t is not None else 'N/A'}V), sıcaklık {temp if temp is not None else 'N/A'}°C "
                f"ve nem %{hum if hum is not None else 'N/A'} seviyesindedir.\n"
                f"2) Resmi Uyarı Mesajı: PuffGuard kabin izleme sistemi '{event_data.get('event_id', '-')}' "
                f"kodlu bir güvenlik/sigara ihlali tespit etmiş ve kanıt kaydını arşive almıştır. "
                f"Lütfen ilgili alanı kontrol ediniz ve gerekirse havalandırmayı artırınız."
            )

        self._append_test_log(
            function_name="explain_violation_and_draft_alert",
            input_data=event_data,
            prompt=prompt,
            output_text=text,
            used_fallback=used_fallback,
            error=err,
        )
        return {
            "analysis": text,
            "used_fallback": used_fallback,
            "error": err,
            "timestamp": _utc_iso_now(),
        }

    # ------------------------------------------------------------------
    # 2. Advise indoor air quality & ventilation from telemetry history
    # ------------------------------------------------------------------
    def advise_air_quality(self, telemetry_history: list[dict[str, Any]]) -> dict[str, Any]:
        """Evaluate recent temperature, humidity, and gas trend and recommend ventilation actions."""
        recent = telemetry_history[-25:] if telemetry_history else []

        temps = [t["temperature_c"] for t in recent if t.get("temperature_c") is not None]
        hums = [t["humidity_pct"] for t in recent if t.get("humidity_pct") is not None]
        volts = [t["mq_voltage"] for t in recent if t.get("mq_voltage") is not None]
        ppms = [t["gas_ppm"] for t in recent if t.get("gas_ppm") is not None]
        smoke_hits = sum(1 for t in recent if t.get("smoke_detected"))

        stats = {
            "sample_count": len(recent),
            "latest": recent[-1] if recent else None,
            "temperature_c": {
                "min": min(temps) if temps else None,
                "avg": round(sum(temps) / len(temps), 1) if temps else None,
                "max": max(temps) if temps else None,
            },
            "humidity_pct": {
                "min": min(hums) if hums else None,
                "avg": round(sum(hums) / len(hums), 1) if hums else None,
                "max": max(hums) if hums else None,
            },
            "mq_voltage": {
                "min": min(volts) if volts else None,
                "avg": round(sum(volts) / len(volts), 3) if volts else None,
                "max": max(volts) if volts else None,
                "delta": round(volts[-1] - volts[0], 3) if len(volts) >= 2 else 0.0,
            },
            "gas_ppm_avg": round(sum(ppms) / len(ppms), 1) if ppms else None,
            "smoke_trigger_count": smoke_hits,
        }

        system_instruction = (
            "Sen kapalı mekan hava kalitesi ve iş sağlığı danışmanısın. "
            "Verilen telemetri özetine göre Türkçe, kısa, uygulanabilir ortam sağlığı ve havalandırma önerisi sun."
        )
        prompt = (
            "Son telemetri özetine göre ortam hava kalitesini değerlendir:\n"
            f"{json.dumps(stats, ensure_ascii=False, indent=2)}\n\n"
            "Kısa maddeler halinde:\n"
            "- Mevcut Hava Kalitesi Durumu (İyi / Orta / Riskli)\n"
            "- Sıcaklık, Nem ve Gaz Trendi Yorumu\n"
            "- Somut Havalandırma / Ortam Önerisi"
        )

        text, err = self._call_provider(system_instruction, prompt)
        used_fallback = text is None
        if used_fallback:
            if not recent:
                text = (
                    "- Mevcut Hava Kalitesi Durumu: Veri Bekleniyor\n"
                    "- Yorum: Henüz yeterli sensör telemetrisi alınmadı.\n"
                    "- Öneri: Raspberry Pi sensör bağlantısı aktif olduktan sonra yeniden analiz alınız."
                )
            else:
                risk = "Riskli" if smoke_hits > 0 else ("Orta" if (stats["mq_voltage"]["delta"] or 0) > 0.15 else "İyi")
                text = (
                    f"- Mevcut Hava Kalitesi Durumu: {risk}\n"
                    f"- Trend Özeti: Ortalama sıcaklık {stats['temperature_c']['avg']}°C, "
                    f"nem %{stats['humidity_pct']['avg']}, ortalama MQ voltajı {stats['mq_voltage']['avg']}V "
                    f"(değişim {stats['mq_voltage']['delta']:+.3f}V), duman eşiği aşımı: {smoke_hits}.\n"
                    f"- Öneri: {'Ortamı derhal havalandırın ve duman kaynağını kontrol edin.' if smoke_hits > 0 else 'Mevcut değerler dengeli; düzenli hava sirkülasyonunu koruyun.'}"
                )

        self._append_test_log(
            function_name="advise_air_quality",
            input_data=stats,
            prompt=prompt,
            output_text=text,
            used_fallback=used_fallback,
            error=err,
        )
        return {
            "advice": text,
            "stats": stats,
            "used_fallback": used_fallback,
            "error": err,
            "timestamp": _utc_iso_now(),
        }

    # ------------------------------------------------------------------
    # 3. Executive summary of historical violation events
    # ------------------------------------------------------------------
    def summarize_incident_history(self, events_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Analyze historical violation events and produce a concise management summary."""
        compact_events = [
            {
                "event_id": e.get("event_id"),
                "reason": e.get("reason"),
                "confidence": e.get("confidence"),
                "timestamp": e.get("timestamp"),
                "sensors": e.get("sensors"),
                "has_video": bool(e.get("video_url")),
            }
            for e in events_list[:50]
        ]

        reason_counts: dict[str, int] = {}
        for item in compact_events:
            r = str(item.get("reason") or "diger")
            reason_counts[r] = reason_counts.get(r, 0) + 1

        summary_input = {
            "total_events": len(compact_events),
            "counts_by_reason": reason_counts,
            "events": compact_events,
        }

        system_instruction = (
            "Sen kurumsal İSG ve tesis güvenlik yöneticisi için özet rapor hazırlayan Türkçe bir asistansın. "
            "Kısa, veri odaklı ve aksiyon öneren yönetici özeti yaz."
        )
        prompt = (
            "Aşağıdaki geçmiş PuffGuard ihlal kayıtlarını analiz ederek kısa bir yönetici özeti çıkar:\n"
            f"{json.dumps(summary_input, ensure_ascii=False, indent=2)}\n\n"
            "Özette şunlara yer ver:\n"
            "1) Toplam olay sayısı ve ihlal türlerine göre dağılım\n"
            "2) Öne çıkan risk örüntüsü veya zaman/sensör bulgusu\n"
            "3) Yönetici için 2 kısa önleyici aksiyon önerisi"
        )

        text, err = self._call_provider(system_instruction, prompt)
        used_fallback = text is None
        if used_fallback:
            if not compact_events:
                text = (
                    "Henüz kaydedilmiş bir ihlal olayı bulunmamaktadır. "
                    "Sistem aktif izleme modunda normal şekilde çalışmaktadır."
                )
            else:
                dist = ", ".join(f"{k}: {v}" for k, v in reason_counts.items())
                text = (
                    f"1) Özet Dağılım: Toplam {len(compact_events)} olay kaydedildi ({dist}).\n"
                    f"2) Risk Bulgusu: En son kayıt '{compact_events[0].get('reason')}' türünde "
                    f"({compact_events[0].get('timestamp')}) gerçekleşmiştir.\n"
                    f"3) Aksiyon Önerisi: Tekrarlayan ihlal saatlerinde ortam denetimini artırın ve "
                    f"arşivlenen kanıt videolarını inceleyin."
                )

        self._append_test_log(
            function_name="summarize_incident_history",
            input_data=summary_input,
            prompt=prompt,
            output_text=text,
            used_fallback=used_fallback,
            error=err,
        )
        return {
            "summary": text,
            "counts_by_reason": reason_counts,
            "total_events": len(compact_events),
            "used_fallback": used_fallback,
            "error": err,
            "timestamp": _utc_iso_now(),
        }
