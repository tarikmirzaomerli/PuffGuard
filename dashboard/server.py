"""PuffGuard PC Web Dashboard Server (FastAPI + MQTT Bridge + Hybrid Evidence Receiver).

Features:
- Discovers local LAN / Mobile Hotspot IPv4 and publishes `http://<ip>:<port>`
  to `<prefix>/system/dashboard_url` every 5 seconds via MQTT.
- Subscribes to `<prefix>/telemetry`, `<prefix>/alerts`, and `<prefix>/video_chunks`.
- Automatically calls `llm_service.explain_violation_and_draft_alert()` on every
  incoming alert in a background thread and attaches the explanation to the event.
- Accepts fast HTTP `POST /api/upload_evidence` MP4 uploads and reassembles
  fallback Base64 MQTT video chunks into `dashboard/evidence/`.
- Exposes `POST /api/command` (`SILENCE`, `RECALIBRATE`), `POST /api/llm/advise`,
  and `POST /api/llm/summarize`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Optional

# Ensure project root is importable when executed as `python dashboard/server.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import (
    DASHBOARD_DIR,
    DASHBOARD_EVIDENCE_DIR,
    DASHBOARD_PORT,
    LIVE_FRAME_PATH,
    LIVE_STREAM_MAX_FPS,
    MQTT_BROKER_HOST,
    MQTT_BROKER_PORT,
    MQTT_TOPIC_PREFIX,
)
from dashboard.llm_service import PuffGuardLLMService

try:
    import paho.mqtt.client as mqtt
except Exception:
    mqtt = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("puffguard.dashboard")


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_local_ipv4() -> str:
    """Detect the primary LAN / Mobile Hotspot IPv4 address of this computer."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass

    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip:
            return ip
    except Exception:
        pass

    return "127.0.0.1"


def _sanitize_filename(name: str, fallback: str = "evidence.mp4") -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    if not cleaned.lower().endswith(".mp4"):
        cleaned += ".mp4"
    return cleaned


def _build_mqtt_client(client_id: str) -> Any:
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            clean_session=True,
        )
    return mqtt.Client(client_id=client_id, clean_session=True)


def build_ffmpeg_h264_command(src_path: Path, dst_path: Path) -> list[str]:
    """Build CPU-limited FFmpeg H.264 transcode command (-threads 1, -preset ultrafast, nice -n 15 on Linux)."""
    cmd = [
        "ffmpeg",
        "-y",
        "-threads", "1",
        "-i", str(src_path),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-threads", "1",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(dst_path),
    ]
    if sys.platform.startswith("linux") and shutil.which("nice"):
        cmd = ["nice", "-n", "15", *cmd]
    return cmd


class CommandRequest(BaseModel):
    command: str


class DashboardHub:
    """In-memory state, MQTT bridge, Base64 video assembler, and LLM dispatcher."""

    ALLOWED_COMMANDS = {"SILENCE", "RECALIBRATE"}
    MAX_EVENTS = 100
    DEVICE_ONLINE_TIMEOUT_SEC = 12.0

    def __init__(
        self,
        evidence_dir: Path = DASHBOARD_EVIDENCE_DIR,
        broker_host: str = MQTT_BROKER_HOST,
        broker_port: int = MQTT_BROKER_PORT,
        topic_prefix: str = MQTT_TOPIC_PREFIX,
        dashboard_port: int = DASHBOARD_PORT,
        llm_service: Optional[PuffGuardLLMService] = None,
    ) -> None:
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

        self.broker_host = broker_host
        self.broker_port = int(broker_port)
        self.topic_prefix = topic_prefix.rstrip("/")
        self.dashboard_port = int(dashboard_port)
        self.llm = llm_service or PuffGuardLLMService()

        # Topics
        self.topic_telemetry = f"{self.topic_prefix}/telemetry"
        self.topic_alerts = f"{self.topic_prefix}/alerts"
        self.topic_dashboard_url = f"{self.topic_prefix}/system/dashboard_url"
        self.topic_commands = f"{self.topic_prefix}/commands"
        self.topic_video_chunks = f"{self.topic_prefix}/video_chunks"

        self._lock = threading.Lock()
        self._transcode_semaphore = threading.Semaphore(1)
        self._stop_event = threading.Event()
        self._mqtt_client: Optional[Any] = None
        self._mqtt_connected = False
        self._url_broadcast_thread: Optional[threading.Thread] = None

        self.latest_telemetry: Optional[dict[str, Any]] = None
        self.telemetry_history: deque[dict[str, Any]] = deque(maxlen=200)
        self.last_telemetry_epoch: float = 0.0
        self.events: list[dict[str, Any]] = []
        self._events_by_id: dict[str, dict[str, Any]] = {}
        self._chunk_buffers: dict[str, dict[str, Any]] = {}
        self.latest_air_advice: Optional[dict[str, Any]] = None
        self.latest_history_summary: Optional[dict[str, Any]] = None
        self._local_command_handlers: dict[str, Callable[[], None]] = {}

    def register_local_command_handlers(
        self,
        on_silence: Optional[Callable[[], None]] = None,
        on_recalibrate: Optional[Callable[[], None]] = None,
    ) -> None:
        """Bind direct in-process callbacks when Dashboard runs embedded inside main.py."""
        with self._lock:
            if on_silence is not None:
                self._local_command_handlers["SILENCE"] = on_silence
            if on_recalibrate is not None:
                self._local_command_handlers["RECALIBRATE"] = on_recalibrate

    def get_dashboard_url(self) -> str:
        ip = detect_local_ipv4()
        return f"http://{ip}:{self.dashboard_port}"

    def start(self) -> None:
        self._stop_event.clear()
        if mqtt is None:
            logger.warning("paho-mqtt kurulu degil; Dashboard MQTT koprusu pasif.")
            return

        try:
            client_id = f"puffguard-dashboard-{int(time.time()) % 100000}"
            client = _build_mqtt_client(client_id)
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            client.reconnect_delay_set(min_delay=2, max_delay=30)

            client.connect_async(self.broker_host, self.broker_port, keepalive=60)
            client.loop_start()
            self._mqtt_client = client

            self._url_broadcast_thread = threading.Thread(
                target=self._broadcast_url_loop,
                name="DashboardUrlBroadcast",
                daemon=True,
            )
            self._url_broadcast_thread.start()
            logger.info(
                "Dashboard MQTT koprusu baslatildi -> %s:%d | URL=%s",
                self.broker_host,
                self.broker_port,
                self.get_dashboard_url(),
            )
        except Exception as exc:
            logger.warning("Dashboard MQTT baslatilamadi: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._url_broadcast_thread is not None and self._url_broadcast_thread.is_alive():
            self._url_broadcast_thread.join(timeout=2.0)
        client = self._mqtt_client
        self._mqtt_client = None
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
            self._mqtt_connected = False

    def _on_connect(self, client: Any, _userdata: Any, _flags: Any, reason_code: Any, *_args: Any) -> None:
        is_ok = (reason_code == 0) or (getattr(reason_code, "is_failure", False) is False)
        if is_ok:
            with self._lock:
                self._mqtt_connected = True
            client.subscribe([
                (self.topic_telemetry, 0),
                (self.topic_alerts, 1),
                (self.topic_video_chunks, 1),
            ])
            logger.info("Dashboard MQTT baglandi ve topic'lere abone oldu (%s).", self.topic_prefix)
            self._publish_dashboard_url()

    def _on_disconnect(self, _client: Any, _userdata: Any, *_args: Any) -> None:
        with self._lock:
            self._mqtt_connected = False

    def _publish_dashboard_url(self) -> None:
        client = self._mqtt_client
        if client is None:
            return
        try:
            url = self.get_dashboard_url()
            client.publish(self.topic_dashboard_url, url, qos=0, retain=True)
        except Exception as exc:
            logger.debug("dashboard_url yayin hatasi: %s", exc)

    def _broadcast_url_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._mqtt_client is not None:
                    self._publish_dashboard_url()
            except Exception as exc:
                logger.debug("URL yayin dongusu hatasi: %s", exc)
            self._stop_event.wait(5.0)

    def _on_message(self, _client: Any, _userdata: Any, msg: Any) -> None:
        try:
            topic = str(msg.topic)
            payload = json.loads(msg.payload.decode("utf-8", errors="ignore"))
            if topic == self.topic_telemetry:
                self.ingest_telemetry(payload)
            elif topic == self.topic_alerts:
                self.ingest_alert(payload)
            elif topic == self.topic_video_chunks:
                self.ingest_video_chunk(payload)
        except Exception as exc:
            logger.warning("Dashboard MQTT mesaj hatasi: %s", exc)

    def ingest_telemetry(self, payload: dict[str, Any]) -> None:
        payload.setdefault("timestamp", _utc_iso_now())
        with self._lock:
            self.latest_telemetry = payload
            self.telemetry_history.append(payload)
            self.last_telemetry_epoch = time.time()

    def ingest_alert(self, payload: dict[str, Any]) -> dict[str, Any]:
        event_id = str(payload.get("event_id") or f"evt_{int(time.time())}")
        with self._lock:
            existing = self._events_by_id.get(event_id)
            if existing is not None:
                existing.update({
                    "reason": payload.get("reason", existing.get("reason")),
                    "confidence": payload.get("confidence", existing.get("confidence")),
                    "sensors": payload.get("sensors", existing.get("sensors")),
                    "timestamp": payload.get("timestamp", existing.get("timestamp")),
                })
                event_obj = existing
            else:
                event_obj = {
                    "event_id": event_id,
                    "reason": str(payload.get("reason", "violation")),
                    "confidence": float(payload.get("confidence", 0.0) or 0.0),
                    "sensors": payload.get("sensors") or {},
                    "timestamp": str(payload.get("timestamp") or _utc_iso_now()),
                    "video_url": None,
                    "video_transport": None,
                    "llm_analysis": "LLM analizi hazirlaniyor...",
                    "llm_used_fallback": False,
                }
                self.events.insert(0, event_obj)
                self._events_by_id[event_id] = event_obj
                if len(self.events) > self.MAX_EVENTS:
                    removed = self.events.pop()
                    self._events_by_id.pop(removed["event_id"], None)

        # Run LLM violation explanation asynchronously so MQTT callback stays non-blocking
        threading.Thread(
            target=self._run_llm_for_event,
            args=(event_id, dict(event_obj)),
            name=f"DashboardLLM-{event_id}",
            daemon=True,
        ).start()
        return event_obj

    def _run_llm_for_event(self, event_id: str, event_snapshot: dict[str, Any]) -> None:
        try:
            result = self.llm.explain_violation_and_draft_alert(event_snapshot)
            with self._lock:
                ev = self._events_by_id.get(event_id)
                if ev is not None:
                    ev["llm_analysis"] = result["analysis"]
                    ev["llm_used_fallback"] = result["used_fallback"]
        except Exception as exc:
            logger.warning("Olay LLM analizi basarisiz (%s): %s", event_id, exc)
            with self._lock:
                ev = self._events_by_id.get(event_id)
                if ev is not None:
                    ev["llm_analysis"] = "LLM analizi gecici olarak kullanilamiyor."

    def _transcode_to_h264_worker(self, event_id: str, dest_path: Path, safe_name: str) -> None:
        """Transcode MP4 to browser-compatible H.264 on 1 low-priority CPU thread and cache-bust UI URL."""
        tmp_h264 = dest_path.with_name(f"{dest_path.stem}_h264{dest_path.suffix}")
        with self._transcode_semaphore:
            try:
                cmd = build_ffmpeg_h264_command(dest_path, tmp_h264)
                res = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                )
                if res.returncode == 0 and tmp_h264.exists() and tmp_h264.stat().st_size > 0:
                    tmp_h264.replace(dest_path)
                    # Bump cache-buster query param so browser <video> immediately reloads playable H.264
                    with self._lock:
                        ev = self._events_by_id.get(event_id)
                        if ev is not None:
                            ev["video_url"] = f"/evidence/{safe_name}?v={int(time.time())}"
                    logger.info("Kanit videosu H.264 formatina donusturuldu (1 thread): %s", dest_path.name)
                elif tmp_h264.exists():
                    tmp_h264.unlink()
            except Exception as exc:
                logger.debug("FFmpeg H.264 donusturme atlandi (%s): %s", dest_path.name, exc)
                if tmp_h264.exists():
                    try:
                        tmp_h264.unlink()
                    except Exception:
                        pass

    def attach_evidence_video(
        self,
        event_id: str,
        filename: str,
        raw_bytes: bytes,
        transport: str,
        already_h264: bool = False,
    ) -> str:
        safe_name = _sanitize_filename(filename, fallback=f"{event_id}.mp4")
        dest_path = self.evidence_dir / safe_name
        # Atomic write prevents browser or FFmpeg from reading a half-written MP4
        tmp_write = dest_path.with_name(f"{dest_path.stem}.write.tmp")
        tmp_write.write_bytes(raw_bytes)
        tmp_write.replace(dest_path)

        if not already_h264:
            threading.Thread(
                target=self._transcode_to_h264_worker,
                args=(event_id, dest_path, safe_name),
                name=f"PuffGuardFFmpeg-{event_id}",
                daemon=True,
            ).start()
        video_url = f"/evidence/{safe_name}?v={int(time.time())}"

        with self._lock:
            ev = self._events_by_id.get(event_id)
            if ev is None:
                ev = {
                    "event_id": event_id,
                    "reason": "recorded_evidence",
                    "confidence": 1.0,
                    "sensors": self.latest_telemetry or {},
                    "timestamp": _utc_iso_now(),
                    "video_url": video_url,
                    "video_transport": transport,
                    "llm_analysis": None,
                    "llm_used_fallback": False,
                }
                self.events.insert(0, ev)
                self._events_by_id[event_id] = ev
            else:
                ev["video_url"] = video_url
                ev["video_transport"] = transport

        logger.info("Kanit videosu kaydedildi (%s, %s -> %s)", transport.upper(), event_id, dest_path)
        return video_url

    def ingest_video_chunk(self, payload: dict[str, Any]) -> Optional[str]:
        event_id = str(payload.get("event_id") or "")
        filename = str(payload.get("filename") or f"{event_id}.mp4")
        chunk_index = int(payload.get("chunk_index", -1))
        total_chunks = int(payload.get("total_chunks", 0))
        b64_data = str(payload.get("data") or "")

        if not event_id or chunk_index < 0 or total_chunks <= 0 or not b64_data:
            return None

        try:
            raw_chunk = base64.b64decode(b64_data)
        except Exception:
            return None

        assembled: Optional[bytes] = None
        with self._lock:
            buf = self._chunk_buffers.setdefault(
                event_id,
                {"filename": filename, "total": total_chunks, "chunks": {}, "updated": time.time()},
            )
            buf["chunks"][chunk_index] = raw_chunk
            buf["updated"] = time.time()

            if len(buf["chunks"]) >= buf["total"]:
                try:
                    assembled = b"".join(buf["chunks"][i] for i in range(buf["total"]))
                    filename = buf["filename"]
                    self._chunk_buffers.pop(event_id, None)
                except KeyError:
                    assembled = None

        if assembled is not None:
            return self.attach_evidence_video(event_id, filename, assembled, transport="mqtt")
        return None

    def send_command(self, command: str) -> dict[str, Any]:
        cmd = command.strip().upper()
        if cmd not in self.ALLOWED_COMMANDS:
            raise HTTPException(
                status_code=400,
                detail=f"Desteklenmeyen komut: '{cmd}'. Izin verilenler: {sorted(self.ALLOWED_COMMANDS)}",
            )

        payload = {"command": cmd, "timestamp": _utc_iso_now()}
        published = False
        executed_locally = False

        # Direct in-process execution when Dashboard is embedded on Raspberry Pi 5 (works even offline)
        with self._lock:
            local_cb = self._local_command_handlers.get(cmd)
        if local_cb is not None:
            try:
                local_cb()
                executed_locally = True
            except Exception as exc:
                logger.warning("Yerel komut calistirma hatasi (%s): %s", cmd, exc)

        if self._mqtt_client is not None:
            try:
                info = self._mqtt_client.publish(
                    self.topic_commands,
                    json.dumps(payload, ensure_ascii=False),
                    qos=1,
                )
                published = getattr(info, "rc", 0) == 0
            except Exception as exc:
                logger.warning("Komut MQTT yayin hatasi (%s): %s", cmd, exc)

        logger.info(
            "Uzaktan/yerel komut gonderildi: %s (local=%s, mqtt_published=%s)",
            cmd,
            executed_locally,
            published,
        )
        return {
            "ok": True,
            "command": cmd,
            "executed_locally": executed_locally,
            "published": published,
            "timestamp": payload["timestamp"],
        }

    def get_state_snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            device_online = (now - self.last_telemetry_epoch) <= self.DEVICE_ONLINE_TIMEOUT_SEC
            return {
                "device_online": device_online,
                "mqtt_connected": self._mqtt_connected,
                "dashboard_url": self.get_dashboard_url(),
                "topic_prefix": self.topic_prefix,
                "latest_telemetry": self.latest_telemetry,
                "telemetry_count": len(self.telemetry_history),
                "events": list(self.events),
                "latest_air_advice": self.latest_air_advice,
                "latest_history_summary": self.latest_history_summary,
                "llm": self.llm.status(),
                "server_time": _utc_iso_now(),
            }


hub = DashboardHub()


def read_live_frame_bytes(live_path: Path = LIVE_FRAME_PATH) -> Optional[bytes]:
    """Safely read atomically written live preview JPEG without opening hardware camera."""
    try:
        if not live_path.is_file():
            return None
        data = live_path.read_bytes()
        # Basic JPEG SOI/EOI sanity check
        if len(data) < 64 or not data.startswith(b"\xff\xd8"):
            return None
        return data
    except (FileNotFoundError, PermissionError, OSError):
        return None
    except Exception as exc:
        logger.debug("Canli kare okuma hatasi (%s): %s", live_path, exc)
        return None


async def mjpeg_frame_generator(
    live_path: Path = LIVE_FRAME_PATH,
    max_fps: float = LIVE_STREAM_MAX_FPS,
) -> AsyncGenerator[bytes, None]:
    """Fault-tolerant MJPEG stream generator reading from shared `/dev/shm` JPEG file."""
    interval = 1.0 / max(1.0, float(max_fps))
    last_good_frame: Optional[bytes] = None
    try:
        while True:
            try:
                frame_bytes = read_live_frame_bytes(live_path)
                if frame_bytes is not None:
                    last_good_frame = frame_bytes

                if last_good_frame is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(last_good_frame)).encode("ascii") + b"\r\n\r\n"
                        + last_good_frame
                        + b"\r\n"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("MJPEG kare uretim hatasi (akis devam ediyor): %s", exc)

            await asyncio.sleep(interval)
    except asyncio.CancelledError:
        return


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        hub.start()
    except Exception as exc:
        logger.warning("Dashboard baslatma hatasi (servis yine de ayakta): %s", exc)
    try:
        yield
    finally:
        try:
            hub.stop()
        except Exception as exc:
            logger.debug("Dashboard kapatma hatasi: %s", exc)


app = FastAPI(title="PuffGuard IoT Dashboard", version="2.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.warning("Yakalanmayan sunucu hatasi (servis cokmeden devam ediyor): %s", exc)
    return JSONResponse(status_code=500, content={"ok": False, "detail": "Gecici sunucu hatasi."})


# Serve MP4 evidence videos for HTML5 <video controls>
try:
    DASHBOARD_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/evidence", StaticFiles(directory=str(DASHBOARD_EVIDENCE_DIR)), name="evidence")
except Exception as exc:
    logger.warning("Kanit klasoru baglanamadi: %s", exc)


@app.get("/")
async def serve_dashboard() -> Response:
    try:
        index_path = DASHBOARD_DIR / "index.html"
        if not index_path.is_file():
            return JSONResponse(status_code=404, content={"ok": False, "detail": "index.html bulunamadi."})
        return FileResponse(index_path)
    except Exception as exc:
        logger.warning("Ana sayfa sunum hatasi: %s", exc)
        return JSONResponse(status_code=500, content={"ok": False, "detail": str(exc)})


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    """Serve live MJPEG stream from shared JPEG file (never opens cv2.VideoCapture)."""
    return StreamingResponse(
        mjpeg_frame_generator(LIVE_FRAME_PATH, LIVE_STREAM_MAX_FPS),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
    )


@app.get("/api/live_frame")
async def api_live_frame() -> Response:
    """Return latest single live JPEG frame or 503 if camera stream has not written yet."""
    try:
        frame_bytes = read_live_frame_bytes(LIVE_FRAME_PATH)
        if frame_bytes is None:
            return JSONResponse(
                status_code=503,
                content={"ok": False, "detail": "Canli kamera karesi henuz hazir degil."},
            )
        return Response(
            content=frame_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    except Exception as exc:
        logger.warning("Canli kare endpoint hatasi: %s", exc)
        return JSONResponse(status_code=503, content={"ok": False, "detail": str(exc)})


@app.get("/api/state")
async def api_state() -> dict[str, Any]:
    try:
        state = hub.get_state_snapshot()
        state["live_feed_available"] = read_live_frame_bytes(LIVE_FRAME_PATH) is not None
        return state
    except Exception as exc:
        logger.warning("/api/state hatasi: %s", exc)
        return {
            "device_online": False,
            "mqtt_connected": False,
            "live_feed_available": False,
            "events": [],
            "error": str(exc),
        }


@app.post("/api/upload_evidence")
async def api_upload_evidence(
    event_id: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Bos video dosyasi yuklenemez.")

        video_url = hub.attach_evidence_video(
            event_id=event_id.strip(),
            filename=file.filename or f"{event_id}.mp4",
            raw_bytes=raw_bytes,
            transport="http",
        )
        return {"ok": True, "event_id": event_id, "video_url": video_url, "bytes": len(raw_bytes)}
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("/api/upload_evidence hatasi: %s", exc)
        raise HTTPException(status_code=500, detail="Kanit videosu kaydedilemedi.")


@app.post("/api/command")
async def api_command(req: CommandRequest) -> dict[str, Any]:
    try:
        return hub.send_command(req.command)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("/api/command hatasi: %s", exc)
        raise HTTPException(status_code=500, detail="Komut gonderilemedi.")


@app.post("/api/llm/advise")
async def api_llm_advise() -> dict[str, Any]:
    try:
        with hub._lock:
            history = list(hub.telemetry_history)
        result = hub.llm.advise_air_quality(history)
        with hub._lock:
            hub.latest_air_advice = result
        return result
    except Exception as exc:
        logger.warning("/api/llm/advise hatasi: %s", exc)
        return {"advice": "AI tavsiyesi su anda olusturulamadi.", "used_fallback": True, "error": str(exc)}


@app.post("/api/llm/summarize")
async def api_llm_summarize() -> dict[str, Any]:
    try:
        with hub._lock:
            events = list(hub.events)
        result = hub.llm.summarize_incident_history(events)
        with hub._lock:
            hub.latest_history_summary = result
        return result
    except Exception as exc:
        logger.warning("/api/llm/summarize hatasi: %s", exc)
        return {"summary": "Olay ozeti su anda olusturulamadi.", "used_fallback": True, "error": str(exc)}


def start_embedded_dashboard(port: int = DASHBOARD_PORT) -> tuple[Optional[Any], DashboardHub]:
    """Start FastAPI Dashboard on a background daemon thread inside main.py.

    Allows Raspberry Pi 5 to launch BOTH PuffGuard and the Web Dashboard from a
    single systemd service (`puffguard.service`) on boot without port-crash risks.
    """
    try:
        import uvicorn
    except Exception as exc:
        logger.warning("uvicorn yuklu degil; gomulu web dashboard baslatilamadi: %s", exc)
        return None, hub

    # Check if another instance is already bound to this port so we never crash main.py
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", int(port)))
    except OSError as exc:
        logger.warning(
            "Port %d zaten kullaniliyor (baska bir dashboard acik olabilir); gomulu sunucu atlandi: %s",
            port,
            exc,
        )
        return None, hub

    uv_config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=int(port),
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    # Keep SIGINT/SIGTERM handling owned by main.py
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    def _serve() -> None:
        try:
            server.run()
        except Exception as exc:
            logger.warning("Gomulu Dashboard sunucusu durdu: %s", exc)

    threading.Thread(
        target=_serve,
        name="PuffGuardEmbeddedDashboard",
        daemon=True,
    ).start()
    logger.info(
        "Gomulu Web Dashboard baslatildi -> http://%s:%d (ve http://localhost:%d)",
        detect_local_ipv4(),
        port,
        port,
    )
    return server, hub


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=DASHBOARD_PORT)
