"""Raspberry Pi 5 MQTT Edge Client & Hybrid HTTP/MQTT Evidence Uploader for PuffGuard.

Responsibilities:
- Connect to MQTT broker asynchronously in background (`loop_start()`).
- Publish sensor telemetry JSON to `<prefix>/telemetry` every 3 seconds.
- Publish violation events to `<prefix>/alerts`.
- Subscribe to `<prefix>/system/dashboard_url` to discover PC Dashboard LAN/hotspot URL.
- Subscribe to `<prefix>/commands` and execute strictly validated rule-bounded
  commands (`SILENCE`, `RECALIBRATE`).
- Upload 10-second MP4 evidence clips via HTTP `POST <dashboard_url>/api/upload_evidence`
  (5s timeout), falling back automatically to chunked Base64 over MQTT `<prefix>/video_chunks`
  when direct HTTP is unreachable (e.g., AP-isolated campus networks).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from config import (
    ENABLE_MQTT,
    MQTT_BROKER_HOST,
    MQTT_BROKER_PORT,
    MQTT_TELEMETRY_INTERVAL_SEC,
    MQTT_TOPIC_PREFIX,
)

try:
    import paho.mqtt.client as mqtt
except Exception:
    mqtt = None

try:
    import requests
except Exception:
    requests = None

logger = logging.getLogger("puffguard.mqtt_edge")


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_mqtt_client(client_id: str) -> Any:
    """Create a paho-mqtt client compatible with both v1.x and v2.x APIs."""
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            clean_session=True,
        )
    return mqtt.Client(client_id=client_id, clean_session=True)


class MqttEdgeClient:
    """Non-blocking MQTT telemetry, command listener, and hybrid evidence uploader."""

    # ~48 KB raw bytes -> ~64 KB Base64 text per MQTT chunk (safe for public brokers)
    CHUNK_RAW_BYTES = 48 * 1024

    def __init__(
        self,
        enabled: bool = ENABLE_MQTT,
        broker_host: str = MQTT_BROKER_HOST,
        broker_port: int = MQTT_BROKER_PORT,
        topic_prefix: str = MQTT_TOPIC_PREFIX,
        telemetry_interval_sec: float = MQTT_TELEMETRY_INTERVAL_SEC,
        telemetry_provider: Optional[Callable[[], dict[str, Any]]] = None,
        on_silence: Optional[Callable[[], None]] = None,
        on_recalibrate: Optional[Callable[[], None]] = None,
        http_timeout_sec: float = 15.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.broker_host = broker_host
        self.broker_port = int(broker_port)
        self.topic_prefix = topic_prefix.rstrip("/")
        self.telemetry_interval_sec = max(1.0, float(telemetry_interval_sec))
        self.http_timeout_sec = float(http_timeout_sec)

        self._telemetry_provider = telemetry_provider
        self._on_silence = on_silence
        self._on_recalibrate = on_recalibrate

        # Topics
        self.topic_telemetry = f"{self.topic_prefix}/telemetry"
        self.topic_alerts = f"{self.topic_prefix}/alerts"
        self.topic_dashboard_url = f"{self.topic_prefix}/system/dashboard_url"
        self.topic_commands = f"{self.topic_prefix}/commands"
        self.topic_video_chunks = f"{self.topic_prefix}/video_chunks"

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._client: Optional[Any] = None
        self._connected = False
        self._dashboard_url: Optional[str] = None
        self._telemetry_thread: Optional[threading.Thread] = None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def dashboard_url(self) -> Optional[str]:
        with self._lock:
            return self._dashboard_url

    def start(self) -> None:
        """Connect asynchronously to MQTT broker and launch 3-second telemetry loop."""
        if not self.enabled:
            logger.info("MQTT edge istemcisi devre disi (ENABLE_MQTT=False).")
            return
        if mqtt is None:
            logger.warning("paho-mqtt kurulu degil; MQTT telemetri ve uzaktan kontrol pasif.")
            return

        self._stop_event.clear()
        try:
            client_id = f"puffguard-edge-{int(time.time()) % 100000}"
            client = _build_mqtt_client(client_id)
            client.on_connect = self._handle_connect
            client.on_disconnect = self._handle_disconnect
            client.on_message = self._handle_message
            client.reconnect_delay_set(min_delay=2, max_delay=30)

            client.connect_async(self.broker_host, self.broker_port, keepalive=60)
            client.loop_start()
            self._client = client

            logger.info(
                "MQTT edge istemcisi baslatildi -> %s:%d (prefix=%s)",
                self.broker_host,
                self.broker_port,
                self.topic_prefix,
            )

            self._telemetry_thread = threading.Thread(
                target=self._telemetry_loop,
                name="PuffGuardMqttTelemetry",
                daemon=True,
            )
            self._telemetry_thread.start()
        except Exception as exc:
            logger.warning("MQTT edge istemcisi baslatilamadi (sistem yerel devam ediyor): %s", exc)
            self._client = None

    def stop(self) -> None:
        """Stop telemetry thread and disconnect MQTT client cleanly."""
        self._stop_event.set()
        if self._telemetry_thread is not None and self._telemetry_thread.is_alive():
            self._telemetry_thread.join(timeout=2.0)
        self._telemetry_thread = None

        client = self._client
        self._client = None
        if client is not None:
            try:
                client.loop_stop()
            except Exception:
                pass
            try:
                client.disconnect()
            except Exception:
                pass
        with self._lock:
            self._connected = False

    def _handle_connect(self, client: Any, _userdata: Any, _flags: Any, reason_code: Any, *_args: Any) -> None:
        is_ok = (reason_code == 0) or (getattr(reason_code, "is_failure", False) is False)
        if is_ok:
            with self._lock:
                self._connected = True
            logger.info("MQTT broker baglantisi kuruldu (%s:%d).", self.broker_host, self.broker_port)
            try:
                client.subscribe([(self.topic_dashboard_url, 1), (self.topic_commands, 1)])
                logger.info(
                    "MQTT abonelikleri aktif: %s, %s",
                    self.topic_dashboard_url,
                    self.topic_commands,
                )
            except Exception as exc:
                logger.warning("MQTT abonelik hatasi: %s", exc)
        else:
            logger.warning("MQTT baglanti reddedildi: reason=%s", reason_code)

    def _handle_disconnect(self, _client: Any, _userdata: Any, *_args: Any) -> None:
        with self._lock:
            self._connected = False
        logger.warning("MQTT broker baglantisi koptu; otomatik yeniden baglanilacak.")

    def _handle_message(self, _client: Any, _userdata: Any, msg: Any) -> None:
        try:
            topic = str(msg.topic)
            raw_payload = msg.payload.decode("utf-8", errors="ignore").strip()

            if topic == self.topic_dashboard_url:
                self._process_dashboard_url(raw_payload)
            elif topic == self.topic_commands:
                self._process_command(raw_payload)
        except Exception as exc:
            logger.warning("MQTT mesaj isleme hatasi: %s", exc)

    def _process_dashboard_url(self, raw_payload: str) -> None:
        url = ""
        if raw_payload.startswith("{"):
            try:
                data = json.loads(raw_payload)
                url = str(data.get("url", "")).strip()
            except Exception:
                return
        else:
            url = raw_payload

        if not (url.startswith("http://") or url.startswith("https://")):
            return

        url = url.rstrip("/")
        with self._lock:
            changed = url != self._dashboard_url
            self._dashboard_url = url
        if changed:
            logger.info("Dashboard HTTP adresi ogrenildi: %s", url)

    def _process_command(self, raw_payload: str) -> None:
        """Execute strictly whitelisted remote commands (rule-bounded safety)."""
        try:
            data = json.loads(raw_payload)
        except Exception:
            logger.warning("Gecersiz JSON komut yoksayildi: %s", raw_payload[:120])
            return

        cmd = str(data.get("command", "")).strip().upper()
        if cmd == "SILENCE":
            logger.info("MQTT uzaktan komut alindi: SILENCE")
            if self._on_silence is not None:
                try:
                    self._on_silence()
                except Exception as exc:
                    logger.warning("SILENCE komutu islenemedi: %s", exc)
        elif cmd == "RECALIBRATE":
            logger.info("MQTT uzaktan komut alindi: RECALIBRATE")
            if self._on_recalibrate is not None:
                try:
                    self._on_recalibrate()
                except Exception as exc:
                    logger.warning("RECALIBRATE komutu islenemedi: %s", exc)
        else:
            logger.warning("Bilinmeyen veya yetkisiz MQTT komutu engellendi: '%s'", cmd)

    def _publish_json(self, topic: str, payload: dict[str, Any], qos: int = 0) -> bool:
        client = self._client
        if client is None:
            return False
        try:
            body = json.dumps(payload, ensure_ascii=False)
            info = client.publish(topic, body, qos=qos)
            return getattr(info, "rc", 0) == 0
        except Exception as exc:
            logger.debug("MQTT yayin hatasi (%s): %s", topic, exc)
            return False

    def _telemetry_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._telemetry_provider is not None and self._client is not None:
                try:
                    payload = self._telemetry_provider()
                    if payload:
                        payload.setdefault("timestamp", _utc_iso_now())
                        self._publish_json(self.topic_telemetry, payload, qos=0)
                except Exception as exc:
                    logger.debug("Telemetri hazirlama/yayin hatasi: %s", exc)
            self._stop_event.wait(self.telemetry_interval_sec)

    def publish_alert(
        self,
        event_id: str,
        reason: str,
        confidence: float,
        sensors: dict[str, Any],
        timestamp: Optional[str] = None,
    ) -> bool:
        """Publish violation alert JSON packet to `<prefix>/alerts`."""
        payload = {
            "event_id": event_id,
            "reason": reason,
            "confidence": round(float(confidence), 3),
            "sensors": sensors,
            "timestamp": timestamp or _utc_iso_now(),
        }
        ok = self._publish_json(self.topic_alerts, payload, qos=1)
        if ok:
            logger.info("MQTT alarm yayinlandi: event_id=%s reason=%s", event_id, reason)
        return ok

    def upload_evidence_async(self, video_path: Path, event_id: str) -> None:
        """Upload completed MP4 video in a background thread (HTTP first, MQTT Base64 fallback)."""
        if not self.enabled:
            return
        threading.Thread(
            target=self.upload_evidence,
            args=(Path(video_path), event_id),
            name=f"PuffGuardUpload-{event_id}",
            daemon=True,
        ).start()

    def upload_evidence(self, video_path: Path, event_id: str) -> str:
        """Upload evidence MP4 via HTTP multipart/form-data (5s timeout) or MQTT Base64 chunks.

        Returns transport used: `"http"`, `"mqtt"`, or `"failed"`.
        """
        path = Path(video_path)
        if not path.is_file():
            logger.warning("Kanit videosu bulunamadi; yukleme atlandi: %s", path)
            return "failed"

        # 1. Primary path: Direct LAN/Hotspot HTTP multipart upload (fast, low overhead)
        target_base = self.dashboard_url
        if target_base and requests is not None:
            upload_url = f"{target_base}/api/upload_evidence"
            try:
                with path.open("rb") as fh:
                    resp = requests.post(
                        upload_url,
                        data={"event_id": event_id},
                        files={"file": (path.name, fh, "video/mp4")},
                        timeout=self.http_timeout_sec,
                    )
                if 200 <= resp.status_code < 300:
                    logger.info(
                        "Kanit videosu HTTP ile yuklendi (%s -> %s, status=%d)",
                        path.name,
                        upload_url,
                        resp.status_code,
                    )
                    return "http"
                logger.warning(
                    "HTTP kanit yukleme basarisiz (status=%d); MQTT yedegine geciliyor.",
                    resp.status_code,
                )
            except Exception as exc:
                logger.warning(
                    "Dashboard HTTP erisilemedi (%s); MQTT Base64 yedegine geciliyor: %s",
                    upload_url,
                    exc,
                )

        # 2. Fallback path: Chunked Base64 over MQTT `<prefix>/video_chunks`
        return self._upload_via_mqtt_chunks(path, event_id)

    def _upload_via_mqtt_chunks(self, video_path: Path, event_id: str) -> str:
        if self._client is None:
            logger.warning("MQTT bagli olmadigi icin yedek video yukleme yapilamadi: %s", video_path.name)
            return "failed"

        try:
            raw_bytes = video_path.read_bytes()
            if not raw_bytes:
                return "failed"

            chunk_size = self.CHUNK_RAW_BYTES
            total_chunks = max(1, math.ceil(len(raw_bytes) / chunk_size))

            for idx in range(total_chunks):
                if self._stop_event.is_set():
                    return "failed"
                slice_bytes = raw_bytes[idx * chunk_size : (idx + 1) * chunk_size]
                chunk_payload = {
                    "event_id": event_id,
                    "filename": video_path.name,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "data": base64.b64encode(slice_bytes).decode("ascii"),
                    "timestamp": _utc_iso_now(),
                }
                if not self._publish_json(self.topic_video_chunks, chunk_payload, qos=1):
                    logger.warning(
                        "MQTT video parcasi gonderilemedi (%s, %d/%d).",
                        video_path.name,
                        idx + 1,
                        total_chunks,
                    )
                    return "failed"
                time.sleep(0.03)

            logger.info(
                "Kanit videosu MQTT Base64 yedegiyle gonderildi (%s, %d parca).",
                video_path.name,
                total_chunks,
            )
            return "mqtt"
        except Exception as exc:
            logger.warning("MQTT video parcalama/gonderim hatasi (%s): %s", video_path.name, exc)
            return "failed"
