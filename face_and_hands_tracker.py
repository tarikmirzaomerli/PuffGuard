"""PuffGuard - Cross-Platform Smoking, Drowsiness & Camera Obstruction Detector.

Designed to run reliably both on Windows desktops (GUI mode) and on headless
Raspberry Pi 5 (Raspberry Pi OS 64-bit / Debian Bookworm ARM64) with low CPU
usage, fail-safe V4L2 camera reconnection, flexible NCNN/ONNX/PyTorch YOLOv8
loading, safe TTS/logging, and modular hardware sensor hooks.
"""

from __future__ import annotations

import os

# Limit BLAS/OpenMP thread fan-out before importing OpenCV, NumPy, or PyTorch
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import gc
import logging
import math
import multiprocessing as mproc
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import (
    IS_LINUX,
    IS_WINDOWS,
    LOG_BACKUP_COUNT,
    LOG_MAX_BYTES,
    MAX_RECORDINGS_COUNT,
    MAX_RECORDINGS_MB,
    MIN_FREE_DISK_MB,
    OUTPUT_DIR,
    PuffGuardConfig,
    resolve_model_candidates,
)
from hardware_feedback import HardwareFeedbackController
from mqtt_edge_client import MqttEdgeClient
from sensors import create_sensor_manager

try:
    import mediapipe as mp
except Exception:
    mp = None

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None

try:
    import torch
except Exception:
    torch = None

try:
    import psutil
except Exception:
    psutil = None

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

# Optional desktop notification backends (Windows / GUI only; never required on Linux headless)
try:
    from win11toast import toast as win11_toast
except Exception:
    win11_toast = None

try:
    from plyer import notification as plyer_notification
except Exception:
    plyer_notification = None


logger = logging.getLogger("puffguard")


def configure_logging(
    log_file: Path,
    max_bytes: int = LOG_MAX_BYTES,
    backup_count: int = LOG_BACKUP_COUNT,
) -> logging.Logger:
    """Configure console + rotating file logger writing to puffguard.log."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger("puffguard")
    root_logger.setLevel(logging.INFO)

    if root_logger.handlers:
        return root_logger

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    try:
        file_handler = RotatingFileHandler(
            filename=str(log_file),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except Exception as exc:
        root_logger.warning("Log dosyasi acilamadi (%s): %s", log_file, exc)

    return root_logger


def apply_runtime_limits(config: PuffGuardConfig) -> None:
    """Apply cross-platform CPU thread caps and lower process priority safely."""
    try:
        cv2.setNumThreads(config.max_cpu_threads)
    except Exception:
        pass

    if torch is not None:
        try:
            torch.set_num_threads(config.max_cpu_threads)
        except Exception:
            pass

    if config.lower_process_priority and psutil is not None:
        try:
            proc = psutil.Process()
            if IS_WINDOWS and hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
                proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            elif IS_LINUX:
                proc.nice(10)
        except Exception as exc:
            logger.debug("Surec onceligi ayarlanamadi: %s", exc)


class SafeVoiceNotifier:
    """Non-blocking, crash-proof TTS wrapper supporting Windows OneCore and Linux espeak-ng."""

    def __init__(self, enabled: bool = True, rate: int = 160) -> None:
        self.enabled = enabled
        self.rate = rate
        self._lock = threading.Lock()
        self._disabled_due_to_error = False

    def speak_async(self, text: str) -> None:
        if not self.enabled or self._disabled_due_to_error:
            return
        if pyttsx3 is None:
            self._disabled_due_to_error = True
            logger.warning("pyttsx3 yuklu degil; sesli ikaz sessizce devre disi birakildi.")
            return

        threading.Thread(
            target=self._speak_worker,
            args=(text,),
            name="PuffGuardTTSThread",
            daemon=True,
        ).start()

    def _speak_worker(self, text: str) -> None:
        if not self._lock.acquire(blocking=False):
            # Drop overlapping utterance rather than blocking or deadlocking audio backend
            logger.debug("Onceki sesli ikaz surdugu icin yeni ikaz atlandi: %s", text)
            return

        engine = None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            self._select_turkish_voice(engine)
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            # On headless Raspberry Pi without espeak-ng or audio device, degrade gracefully
            logger.warning(
                "Sesli ikaz verilemedi (espeak-ng/ses cihazi eksik olabilir); sistem sessiz devam ediyor: %s",
                exc,
            )
            if IS_LINUX:
                self._disabled_due_to_error = True
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            self._lock.release()

    @staticmethod
    def _select_turkish_voice(engine: Any) -> None:
        if IS_WINDOWS:
            onecore_turkish_voices = (
                r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_trTR_Tolga",
                r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_trTR_Emel",
            )
            for voice_id in onecore_turkish_voices:
                try:
                    engine.setProperty("voice", voice_id)
                    return
                except Exception:
                    continue

        try:
            voices = engine.getProperty("voices") or []
            for voice in voices:
                vid = str(getattr(voice, "id", "")).lower()
                vname = str(getattr(voice, "name", "")).lower()
                if "tr" in vid or "turkish" in vname or "türk" in vname:
                    engine.setProperty("voice", voice.id)
                    return
        except Exception:
            pass


def send_alert_notification(title: str, message: str, config: PuffGuardConfig) -> None:
    """Log timestamped alert and optionally dispatch desktop notification in GUI mode."""
    logger.warning("[ALARM] %s | %s", title, message)

    if config.headless_mode or not config.enable_desktop_notifications:
        return

    def _notify() -> None:
        try:
            if IS_WINDOWS and win11_toast is not None:
                win11_toast(title, message, duration="short")
            elif plyer_notification is not None:
                plyer_notification.notify(title=title, message=message, timeout=4)
        except Exception as exc:
            logger.debug("Masaustu bildirimi gonderilemedi (log kaydedildi): %s", exc)

    threading.Thread(target=_notify, name="PuffGuardNotifyThread", daemon=True).start()


_cleanup_lock = threading.Lock()


def cleanup_old_recordings(
    recordings_dir: Path | str | None = None,
    max_recordings_mb: int = MAX_RECORDINGS_MB,
    max_recordings_count: int = MAX_RECORDINGS_COUNT,
    min_free_disk_mb: int = MIN_FREE_DISK_MB,
) -> int:
    """Enforce FIFO retention on `.mp4` recordings to protect SD card / disk space.

    Deletes oldest `.mp4` files (by `os.path.getmtime`) while any limit is exceeded:
    - Total folder size of `.mp4` files > `max_recordings_mb`
    - Total `.mp4` file count > `max_recordings_count`
    - Free disk space (`shutil.disk_usage`) < `min_free_disk_mb`

    Never raises: all I/O or permission errors are caught and logged safely.
    """
    deleted_count = 0
    try:
        target_dir = Path(recordings_dir) if recordings_dir is not None else OUTPUT_DIR
        if not target_dir.exists() or not target_dir.is_dir():
            return 0

        max_bytes = max(0, int(max_recordings_mb)) * 1024 * 1024
        max_count = max(0, int(max_recordings_count))
        min_free_bytes = max(0, int(min_free_disk_mb)) * 1024 * 1024

        with _cleanup_lock:
            entries: list[tuple[float, int, Path]] = []
            for path in target_dir.iterdir():
                if not path.is_file() or path.suffix.lower() != ".mp4":
                    continue
                try:
                    mtime = os.path.getmtime(path)
                    size = path.stat().st_size
                    entries.append((mtime, size, path))
                except OSError as exc:
                    logger.warning("FIFO temizlik dosya okuma hatasi (%s): %s", path.name, exc)

            if not entries:
                return 0

            # Oldest first (FIFO)
            entries.sort(key=lambda item: item[0])
            total_bytes = sum(size for _, size, _ in entries)
            remaining_count = len(entries)

            def _get_free_bytes() -> Optional[int]:
                try:
                    return shutil.disk_usage(str(target_dir)).free
                except OSError as exc:
                    logger.warning("FIFO temizlik disk alani okunamadi (%s): %s", target_dir, exc)
                    return None

            free_bytes = _get_free_bytes()

            for _mtime, file_size, file_path in entries:
                over_size = total_bytes > max_bytes
                over_count = remaining_count > max_count
                low_disk = free_bytes is not None and free_bytes < min_free_bytes

                if not (over_size or over_count or low_disk):
                    break

                try:
                    file_path.unlink()
                    total_bytes = max(0, total_bytes - file_size)
                    remaining_count = max(0, remaining_count - 1)
                    deleted_count += 1
                    logger.info("FIFO temizlik: %s silindi (alan acildi)", file_path.name)
                    free_bytes = _get_free_bytes()
                except OSError as exc:
                    logger.warning("FIFO temizlik silme hatasi (%s): %s", file_path.name, exc)

    except Exception as exc:
        logger.warning("FIFO temizlik sirasinda beklenmeyen hata: %s", exc)

    return deleted_count


_local_ffmpeg_semaphore = threading.Semaphore(1)


def _transcode_local_mp4_to_h264(video_path: Path) -> bool:
    """Transcode saved MP4 to browser-playable H.264 on 1 low-priority CPU thread (never blocks camera loop)."""
    if not video_path.is_file():
        return False
    if not shutil.which("ffmpeg"):
        logger.warning("ffmpeg bulunamadi; video ham mp4v olarak kaldi (%s)", video_path.name)
        return False
    tmp_h264 = video_path.with_name(f"{video_path.stem}_h264{video_path.suffix}")
    cmd = [
        "ffmpeg",
        "-y",
        "-threads", "1",
        "-i", str(video_path),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-threads", "1",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_h264),
    ]
    if IS_LINUX and shutil.which("nice"):
        cmd = ["nice", "-n", "15", *cmd]

    with _local_ffmpeg_semaphore:
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=60,
            )
            if res.returncode == 0 and tmp_h264.exists() and tmp_h264.stat().st_size > 0:
                tmp_h264.replace(video_path)
                logger.info("Yerel kanit videosu H.264 formatina donusturuldu (1 thread): %s", video_path.name)
                return True
            err_tail = (res.stderr or b"").decode("utf-8", errors="ignore").strip()[-200:]
            logger.warning("Yerel FFmpeg H.264 donusumu basarisiz (rc=%s, %s): %s", res.returncode, video_path.name, err_tail)
            if tmp_h264.exists():
                tmp_h264.unlink()
            return False
        except Exception as exc:
            logger.warning("Yerel FFmpeg donusturme hatasi (%s): %s", video_path.name, exc)
            if tmp_h264.exists():
                try:
                    tmp_h264.unlink()
                except Exception:
                    pass
            return False


class AsyncEvidenceVideoWriter:
    """Non-blocking background MP4 writer fed via bounded `queue.Queue`.

    Writes optional pre-event JPEG-compressed ring-buffer frames first, then
    streams live raw BGR frames without blocking `cap.read()`. If the writer
    thread ever falls behind disk I/O, the oldest queued frame is dropped so
    the main camera capture FPS remains completely stable.
    """

    def __init__(
        self,
        video_path: Path,
        width: int,
        height: int,
        fps: float,
        event_name: str = "VIDEO",
        pre_event_jpeg_frames: Optional[list[np.ndarray]] = None,
        config: Optional[PuffGuardConfig] = None,
        on_saved: Optional[Callable[[Path], None]] = None,
        max_queue_size: int = 240,
    ) -> None:
        self.video_path = Path(video_path)
        self.width = int(width)
        self.height = int(height)
        # Preserve true capture FPS (3..30) so low-FPS Pi captures play at real-time 1x speed (10s = 10s)
        self.fps = max(3.0, min(30.0, float(fps)))
        self.event_name = event_name
        self._pre_event_frames: list[np.ndarray] = list(pre_event_jpeg_frames or [])
        self._config = config
        self._on_saved = on_saved

        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=max(4, int(max_queue_size)))
        self._closed = False
        self.dropped_frames = 0
        self.written_frames = 0
        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"PuffGuardVideoWriter-{self.video_path.stem}",
            daemon=True,
        )
        self._thread.start()

    def enqueue_frame(self, raw_frame: np.ndarray) -> None:
        """Push a raw frame without blocking; drop oldest queued frame if full."""
        if self._closed or raw_frame is None:
            return
        frame_copy = raw_frame.copy()
        try:
            self._queue.put_nowait(frame_copy)
        except queue.Full:
            # Drop oldest queued frame to keep camera loop FPS steady
            try:
                self._queue.get_nowait()
                self.dropped_frames += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame_copy)
            except queue.Full:
                self.dropped_frames += 1

    def finish(self, wait: bool = False, timeout: float = 5.0) -> None:
        """Signal end-of-stream so background thread finalizes MP4 and runs callbacks."""
        if not self._closed:
            self._closed = True
            while True:
                try:
                    self._queue.put_nowait(None)
                    break
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        self.dropped_frames += 1
                    except queue.Empty:
                        break
        if wait and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _write_bgr(self, out: cv2.VideoWriter, raw_frame: np.ndarray) -> None:
        if raw_frame.shape[1] != self.width or raw_frame.shape[0] != self.height:
            raw_frame = cv2.resize(raw_frame, (self.width, self.height))
        out.write(raw_frame)
        self.written_frames += 1

    def _writer_loop(self) -> None:
        out: Optional[cv2.VideoWriter] = None
        saved_ok = False
        try:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(str(self.video_path), fourcc, self.fps, (self.width, self.height))
            if not out.isOpened():
                logger.error("VideoWriter acilamadi: %s", self.video_path)
                return

            # 1. Flush pre-event JPEG-compressed ring buffer frames first
            for enc_frame in self._pre_event_frames:
                raw_frame = cv2.imdecode(enc_frame, cv2.IMREAD_COLOR)
                if raw_frame is not None:
                    self._write_bgr(out, raw_frame)
            self._pre_event_frames.clear()

            # 2. Stream live raw frames until None sentinel arrives
            while True:
                item = self._queue.get()
                if item is None:
                    break
                self._write_bgr(out, item)

            saved_ok = True
            est_sec = self.written_frames / max(1.0, self.fps)
            logger.info(
                "%s KAYDEDILDI (%d kare, sure=~%.1fs, atlanan=%d, %.1f FPS) -> %s",
                self.event_name,
                self.written_frames,
                est_sec,
                self.dropped_frames,
                self.fps,
                self.video_path,
            )
        except Exception as exc:
            logger.error("Video kaydetme hatasi (%s): %s", self.video_path, exc)
        finally:
            self._pre_event_frames.clear()
            if out is not None:
                out.release()
            if saved_ok:
                is_h264 = _transcode_local_mp4_to_h264(self.video_path)
                self.is_h264 = is_h264
                if self._on_saved is not None:
                    try:
                        self._on_saved(self.video_path)
                    except Exception as exc:
                        logger.warning("Video kayit sonrasi callback hatasi (%s): %s", self.video_path.name, exc)
                if self._config is not None:
                    cleanup_old_recordings(
                        recordings_dir=self._config.output_dir,
                        max_recordings_mb=self._config.max_recordings_mb,
                        max_recordings_count=self._config.max_recordings_count,
                        min_free_disk_mb=self._config.min_free_disk_mb,
                    )
                else:
                    cleanup_old_recordings(recordings_dir=self.video_path.parent)
            gc.collect()


def extract_timed_buffer_frames(
    timed_buffer: deque[tuple[float, np.ndarray]],
    window_sec: float,
    fallback_fps: float,
) -> tuple[list[np.ndarray], float]:
    """Extract JPEG frames from the last `window_sec` real seconds and compute true capture FPS."""
    snapshot = list(timed_buffer)
    if not snapshot:
        return [], max(3.0, min(30.0, float(fallback_fps)))

    latest_ts = snapshot[-1][0]
    selected = [(ts, jpg) for ts, jpg in snapshot if (latest_ts - ts) <= window_sec]
    if not selected:
        selected = snapshot

    if len(selected) >= 2:
        span = selected[-1][0] - selected[0][0]
        if span >= 0.5:
            true_fps = len(selected) / span
        else:
            true_fps = float(fallback_fps)
    else:
        true_fps = float(fallback_fps)

    safe_fps = max(3.0, min(30.0, true_fps))
    return [jpg for _ts, jpg in selected], safe_fps


def save_compressed_video_async(
    compressed_frames_list: list[np.ndarray],
    video_path: Path,
    width: int,
    height: int,
    fps: float,
    event_name: str = "VIDEO",
    config: Optional[PuffGuardConfig] = None,
    on_saved: Optional[Callable[[Path], None]] = None,
) -> AsyncEvidenceVideoWriter:
    """Save a JPEG-compressed snapshot buffer asynchronously via AsyncEvidenceVideoWriter."""
    writer = AsyncEvidenceVideoWriter(
        video_path=video_path,
        width=width,
        height=height,
        fps=fps,
        event_name=event_name,
        pre_event_jpeg_frames=compressed_frames_list,
        config=config,
        on_saved=on_saved,
    )
    writer.finish(wait=False)
    return writer


def calculate_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def calculate_ear(eye_points: list[int], landmarks: Any, width: int, height: int) -> float:
    """Compute Eye Aspect Ratio (EAR) from MediaPipe FaceMesh landmarks."""
    coords = [(landmarks[idx].x * width, landmarks[idx].y * height) for idx in eye_points]
    v1 = calculate_distance(coords[1], coords[5])
    v2 = calculate_distance(coords[2], coords[4])
    h = calculate_distance(coords[0], coords[3])
    if h == 0:
        return 0.3
    return (v1 + v2) / (2.0 * h)


# Fixed MediaPipe landmark indices shared across both Legacy Solutions & Tasks API
LEFT_EYE_INDICES: list[int] = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES: list[int] = [362, 385, 387, 263, 373, 380]
INDEX_FINGER_TIP_INDEX: int = 8
LIP_LANDMARK_INDICES: tuple[int, ...] = (
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95,
    146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312,
    314, 317, 318, 321, 324, 375, 402, 405, 409, 415,
)

# Official Google MediaPipe Tasks model assets (auto-downloaded & cached if missing)
FACE_LANDMARKER_MODEL_NAME = "face_landmarker.task"
HAND_LANDMARKER_MODEL_NAME = "hand_landmarker.task"
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def _ensure_task_model(model_path: Path, url: str) -> Path:
    """Return cached MediaPipe .task file or download it atomically from Google storage."""
    if model_path.is_file() and model_path.stat().st_size > 1024:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")
    logger.info("MediaPipe Tasks modeli indiriliyor: %s -> %s", url, model_path)
    try:
        with urllib.request.urlopen(url, timeout=30) as resp, tmp_path.open("wb") as dst:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                dst.write(chunk)
        tmp_path.replace(model_path)
        logger.info("MediaPipe Tasks modeli indirildi: %s", model_path)
        return model_path
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise


class MediaPipeTracker:
    """Unified MediaPipe face/hand tracker supporting both mp.solutions and Tasks API.

    - Legacy mediapipe (<=0.10.21, has `mp.solutions`): uses FaceMesh & Hands.
    - Modern mediapipe (1.x / >=0.10.22, no `mp.solutions`): uses Tasks API
      `FaceLandmarker` & `HandLandmarker` with automatic `.task` asset caching.
    - Graceful fallback: if MediaPipe fails to load or run, disables itself
      without crashing so PuffGuard continues with YOLOv8-only detection.
    """

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir
        self.enabled: bool = False
        self.backend: str = "disabled"
        self._face_model: Optional[Any] = None
        self._hand_model: Optional[Any] = None
        self._last_ts_ms: int = 0
        self._consecutive_errors: int = 0

        if mp is None:
            logger.warning(
                "MediaPipe kutuphanesi yuklenemedi; yalnizca YOLOv8 sigara/nesne tespiti ile devam ediliyor."
            )
            return

        if hasattr(mp, "solutions"):
            self._init_solutions_backend()
        else:
            self._init_tasks_backend()

    def _init_solutions_backend(self) -> None:
        try:
            mp_face_mesh = mp.solutions.face_mesh
            mp_hands = mp.solutions.hands
            self._face_model = mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._hand_model = mp_hands.Hands(
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.enabled = True
            self.backend = "solutions"
            logger.info("MediaPipe baslatildi (backend=solutions: FaceMesh + Hands).")
        except Exception as exc:
            logger.warning(
                "MediaPipe solutions baslatilamadi; yalnizca YOLOv8 ile devam ediliyor: %s",
                exc,
            )
            self.close()

    def _init_tasks_backend(self) -> None:
        try:
            from mediapipe.tasks.python import BaseOptions, vision

            face_model_path = _ensure_task_model(
                self.project_dir / FACE_LANDMARKER_MODEL_NAME,
                FACE_LANDMARKER_MODEL_URL,
            )
            hand_model_path = _ensure_task_model(
                self.project_dir / HAND_LANDMARKER_MODEL_NAME,
                HAND_LANDMARKER_MODEL_URL,
            )

            face_options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(face_model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            hand_options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(hand_model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )

            self._face_model = vision.FaceLandmarker.create_from_options(face_options)
            self._hand_model = vision.HandLandmarker.create_from_options(hand_options)
            self.enabled = True
            self.backend = "tasks"
            logger.info("MediaPipe baslatildi (backend=tasks: FaceLandmarker + HandLandmarker).")
        except Exception as exc:
            logger.warning(
                "MediaPipe Tasks API baslatilamadi; yalnizca YOLOv8 ile devam ediliyor: %s",
                exc,
            )
            self.close()

    def process(self, rgb_frame: np.ndarray) -> tuple[Optional[Any], Optional[Any]]:
        """Process an RGB frame and return (face_landmarks, hand_landmarks) for the primary person."""
        if not self.enabled or self._face_model is None or self._hand_model is None:
            return None, None

        try:
            if self.backend == "solutions":
                rgb_frame.flags.writeable = False
                face_results = self._face_model.process(rgb_frame)
                hand_results = self._hand_model.process(rgb_frame)
                rgb_frame.flags.writeable = True

                face_lms = (
                    face_results.multi_face_landmarks[0].landmark
                    if getattr(face_results, "multi_face_landmarks", None)
                    else None
                )
                hand_lms = (
                    hand_results.multi_hand_landmarks[0].landmark
                    if getattr(hand_results, "multi_hand_landmarks", None)
                    else None
                )
                del face_results, hand_results
            else:
                contiguous_rgb = np.ascontiguousarray(rgb_frame)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
                ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
                self._last_ts_ms = ts_ms

                face_results = self._face_model.detect_for_video(mp_image, ts_ms)
                hand_results = self._hand_model.detect_for_video(mp_image, ts_ms)

                face_lms = (
                    face_results.face_landmarks[0]
                    if getattr(face_results, "face_landmarks", None)
                    else None
                )
                hand_lms = (
                    hand_results.hand_landmarks[0]
                    if getattr(hand_results, "hand_landmarks", None)
                    else None
                )
                del face_results, hand_results, mp_image

            self._consecutive_errors = 0
            return face_lms, hand_lms
        except Exception as exc:
            self._consecutive_errors += 1
            logger.warning("MediaPipe isleme hatasi (%d/5): %s", self._consecutive_errors, exc)
            if self._consecutive_errors >= 5:
                logger.warning(
                    "MediaPipe ust uste hata verdigi icin devre disi birakildi; yalnizca YOLOv8 ile devam ediliyor."
                )
                self.close()
            return None, None

    def close(self) -> None:
        self.enabled = False
        self.backend = "disabled"
        for attr in ("_face_model", "_hand_model"):
            model = getattr(self, attr, None)
            setattr(self, attr, None)
            if model is not None:
                try:
                    model.close()
                except Exception:
                    pass


class Picamera2Camera:
    """OpenCV-compatible wrapper around Raspberry Pi Picamera2 (CSI / OV5647).

    Note on color channels:
    In libcamera/Picamera2, requesting `format="RGB888"` produces 3-channel
    memory-ordered `[B, G, R]` frames, which directly matches OpenCV and
    Ultralytics YOLOv8's expected BGR NumPy input (Ultralytics converts BGR->RGB
    internally during preprocess, while MediaPipe explicitly receives
    `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`).
    """

    def __init__(self, width: int = 640, height: int = 480, swap_rb: bool = False) -> None:
        self._picam2: Optional[Any] = None
        self._opened = False
        self._swap_rb = swap_rb
        try:
            picam2 = Picamera2()
            preview_config = picam2.create_preview_configuration(
                main={"size": (width, height), "format": "RGB888"}
            )
            picam2.configure(preview_config)
            picam2.start()
            self._picam2 = picam2
            self._opened = True
        except Exception:
            self._picam2 = locals().get("picam2")
            self.release()
            raise

    def isOpened(self) -> bool:
        return self._opened and self._picam2 is not None

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None
        try:
            frame = self._picam2.capture_array()
            if frame is None or getattr(frame, "size", 0) == 0:
                return False, None

            # Guarantee 3-channel contiguous uint8 BGR for OpenCV & Ultralytics YOLOv8
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            if self._swap_rb:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame = np.ascontiguousarray(frame)
            return True, frame
        except Exception as exc:
            logger.warning("Picamera2 kare yakalama hatasi: %s", exc)
            return False, None

    def release(self) -> None:
        self._opened = False
        picam2 = self._picam2
        self._picam2 = None
        if picam2 is not None:
            try:
                picam2.stop()
            except Exception:
                pass
            try:
                picam2.close()
            except Exception:
                pass


def open_camera(config: PuffGuardConfig) -> Optional[Any]:
    """Open camera via Picamera2 (Raspberry Pi CSI) if available, else OpenCV VideoCapture."""
    if Picamera2 is not None:
        try:
            cam = Picamera2Camera(
                width=config.frame_width,
                height=config.frame_height,
                swap_rb=config.picamera2_swap_rb,
            )
            logger.info(
                "Kamera acildi (Picamera2 CSI) -> cozunurluk=%dx%d, format=RGB888(BGR), swap_rb=%s, hedef_fps=%d",
                config.frame_width,
                config.frame_height,
                config.picamera2_swap_rb,
                config.target_fps,
            )
            return cam
        except Exception as exc:
            logger.error("Picamera2 acilma hatasi: %s", exc)
            return None

    try:
        # Standard cross-platform OpenCV capture (Windows fallback / USB V4L2)
        cap = cv2.VideoCapture(config.camera_index)
        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
        cap.set(cv2.CAP_PROP_FPS, config.target_fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            "Kamera acildi (OpenCV VideoCapture, index=%d) -> cozunurluk=%dx%d, bildirim_fps=%.1f, hedef_fps=%d",
            config.camera_index,
            actual_w,
            actual_h,
            actual_fps,
            config.target_fps,
        )
        return cap
    except Exception as exc:
        logger.error("Kamera acilma hatasi (index=%d): %s", config.camera_index, exc)
        return None


def _load_yolo_with_fallback(candidate_paths: list[str], imgsz: int) -> tuple[Optional[Any], Optional[str]]:
    """Load YOLOv8 model trying NCNN -> ONNX -> PyTorch (.pt) in order."""
    from ultralytics import YOLO

    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for model_path in candidate_paths:
        try:
            model = YOLO(model_path, task="detect")
            # Warm up once to verify runtime backend (ncnn / onnxruntime / torch) actually works
            if torch is not None:
                with torch.no_grad():
                    model(dummy, conf=0.5, verbose=False, imgsz=imgsz)
            else:
                model(dummy, conf=0.5, verbose=False, imgsz=imgsz)
            return model, model_path
        except Exception as exc:
            print(f"[Worker] Model yuklenemedi ({model_path}), sonraki formata geciliyor: {exc}", flush=True)

    return None, None


def yolo_multiprocess_worker(
    input_queue: Any,
    output_queue: Any,
    candidate_paths: list[str],
    confidence_threshold: float,
    imgsz: int,
    allowed_classes: tuple[str, ...],
    worker_threads: int,
) -> None:
    """Isolated background worker for YOLOv8 inference so main capture loop never stalls."""
    os.environ["OMP_NUM_THREADS"] = str(worker_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(worker_threads)
    os.environ["MKL_NUM_THREADS"] = str(worker_threads)

    try:
        cv2.setNumThreads(worker_threads)
    except Exception:
        pass

    if torch is not None:
        try:
            torch.set_num_threads(worker_threads)
        except Exception:
            pass

    if psutil is not None:
        try:
            proc = psutil.Process()
            if IS_WINDOWS and hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
                proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            elif IS_LINUX:
                proc.nice(12)
        except Exception:
            pass

    allowed_set = {c.strip().lower() for c in allowed_classes}
    yolo_model, loaded_path = _load_yolo_with_fallback(candidate_paths, imgsz=imgsz)

    if yolo_model is None:
        print("[Worker] Hicbir YOLO modeli yuklenemedi; sigara cikarimi devre disi.", flush=True)
        return

    print(f"[Worker] YOLO arka plan sureci hazir -> {loaded_path} (imgsz={imgsz})", flush=True)

    while True:
        try:
            item = input_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        except (EOFError, OSError):
            break

        if item is None:
            break

        roi_img, orig_w, orig_h, offset_x, offset_y = item
        boxes_out: list[tuple[int, int, int, int, str, float]] = []

        try:
            resized_roi = cv2.resize(roi_img, (imgsz, imgsz))
            scale_x = orig_w / float(imgsz)
            scale_y = orig_h / float(imgsz)

            if torch is not None:
                with torch.no_grad():
                    results = yolo_model(resized_roi, conf=confidence_threshold, verbose=False, imgsz=imgsz)
            else:
                results = yolo_model(resized_roi, conf=confidence_threshold, verbose=False, imgsz=imgsz)

            for r in results:
                names = getattr(r, "names", {}) or {}
                for box in r.boxes:
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    if names:
                        cls_name = str(names.get(cls_id, "")).strip().lower()
                        is_target_class = cls_name in allowed_set
                    else:
                        # best.pt class map: {0: 'cigarette', 1: 'person', 2: 'smoke'}
                        cls_name = "cigarette" if cls_id == 0 else ("smoke" if cls_id == 2 else "")
                        is_target_class = cls_name in allowed_set

                    if is_target_class and conf >= confidence_threshold:
                        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                        fx1 = offset_x + int(bx1 * scale_x)
                        fy1 = offset_y + int(by1 * scale_y)
                        fx2 = offset_x + int(bx2 * scale_x)
                        fy2 = offset_y + int(by2 * scale_y)
                        boxes_out.append((fx1, fy1, fx2, fy2, cls_name, conf))

            del results, resized_roi
        except Exception as exc:
            print(f"[Worker] Cikarim hatasi: {exc}", flush=True)
        finally:
            del roi_img

        # Always keep only the latest result in output_queue
        try:
            while True:
                output_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            output_queue.put_nowait(boxes_out)
        except queue.Full:
            pass


def write_live_preview_frame_atomic(
    frame: np.ndarray,
    live_path: Path,
    roi_rect: Optional[tuple[int, int, int, int]],
    is_yolo_active: bool,
    detected_objects: list[tuple[int, int, int, int, str, float]],
    hand_pos: Optional[tuple[int, int]],
    has_face: bool,
    is_camera_obstructed: bool,
    fps: int,
    block_duration: float = 0.0,
    block_duration_req: float = 10.0,
    jpeg_quality: int = 60,
    preview_width: int = 480,
    preview_height: int = 360,
) -> bool:
    """Annotate a lightweight copy of the latest frame and atomically write it as JPEG.

    Allows `dashboard/server.py` to stream MJPEG without ever opening `cv2.VideoCapture`.
    On Linux/Raspberry Pi 5, `live_path` defaults to `/dev/shm/puffguard_live.jpg` (RAM tmpfs).
    """
    try:
        annotated = frame.copy()

        # Draw face/mouth ROI rectangle
        if roi_rect is not None and not is_camera_obstructed:
            rx1, ry1, rx2, ry2 = roi_rect
            has_cig = len(detected_objects) > 0
            box_col = (0, 0, 255) if has_cig else ((0, 255, 255) if is_yolo_active else (140, 140, 140))
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), box_col, 2)
            label = "FACE/MOUTH ROI" if has_face else "ROI"
            cv2.putText(annotated, label, (rx1, max(15, ry1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, box_col, 1)

        if hand_pos is not None:
            cv2.circle(annotated, hand_pos, 5, (0, 255, 0), cv2.FILLED)

        # Draw YOLO detections
        for fx1, fy1, fx2, fy2, cls_name, conf in detected_objects:
            txt = f"{str(cls_name).upper()} %{int(float(conf) * 100)}"
            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (0, 0, 255), 2)
            cv2.putText(annotated, txt, (fx1, max(16, fy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Compact live status bar
        if is_camera_obstructed:
            status_tag = f"OBSTRUCTED {min(block_duration, block_duration_req):.0f}/{int(block_duration_req)}s"
        else:
            status_tag = "FACE_DETECTED" if has_face else "NO_FACE"
        status_col = (0, 0, 255) if is_camera_obstructed else ((0, 255, 0) if has_face else (0, 200, 255))
        cv2.putText(
            annotated,
            f"PuffGuard LIVE | FPS:{fps} | {status_tag} | YOLO:{'ON' if is_yolo_active else 'OFF'}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            status_col,
            1,
        )

        if annotated.shape[1] != preview_width or annotated.shape[0] != preview_height:
            annotated = cv2.resize(annotated, (preview_width, preview_height))

        ok, enc = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, max(30, min(90, int(jpeg_quality)))])
        if not ok:
            return False

        live_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = live_path.with_suffix(".jpg.tmp")
        tmp_path.write_bytes(enc.tobytes())
        os.replace(str(tmp_path), str(live_path))
        return True
    except Exception as exc:
        logger.debug("Canli onizleme karesi yazilamadi (%s): %s", live_path, exc)
        return False


def _render_gui_overlays(
    frame: np.ndarray,
    h: int,
    w: int,
    fps: int,
    config: PuffGuardConfig,
    has_face: bool,
    is_camera_obstructed: bool,
    block_reason: str,
    block_duration: float,
    eyes_closed: bool,
    avg_ear: float,
    sleep_duration: float,
    in_sleep_cooldown: bool,
    sleep_cooldown_remaining: float,
    roi_rect: Optional[tuple[int, int, int, int]],
    is_yolo_active: bool,
    remaining_buf: float,
    detected_objects: list[tuple[int, int, int, int, str, float]],
    is_cig_confirmed: bool,
    best_score: float,
    consecutive_detection_count: int,
    in_cig_cooldown: bool,
    cig_cooldown_remaining: float,
    recording_post_event: bool,
    post_event_counter: int,
    last_saved_video_name: str,
    hand_pos: Optional[tuple[int, int]],
) -> None:
    """Draw interactive HUD overlays ONLY when running in GUI (non-headless) mode."""
    if hand_pos is not None:
        cv2.circle(frame, hand_pos, 6, (0, 255, 0), cv2.FILLED)

    if is_camera_obstructed:
        cv2.rectangle(frame, (20, h // 2 - 40), (w - 20, h // 2 + 40), (0, 0, 180), -1)
        cv2.putText(
            frame,
            f"UYARI: KAMERA ONU ENGELLENDI ({block_reason}) {block_duration:.1f}s / {int(config.block_duration_req_sec)}s",
            (20, h // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
        )

    if sleep_duration >= config.sleep_duration_req_sec:
        cv2.rectangle(frame, (20, h - 100), (w - 20, h - 55), (0, 0, 220), -1)
        cv2.putText(
            frame,
            "UYARI: 1 DAKIKADIR UYKU HALINDESINIZ!",
            (35, h - 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    if roi_rect is not None and not is_camera_obstructed:
        rx1, ry1, rx2, ry2 = roi_rect
        has_cig = len(detected_objects) > 0
        roi_box_color = (0, 0, 255) if has_cig else ((0, 255, 255) if is_yolo_active else (120, 120, 120))
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), roi_box_color, 2)
        roi_label = "YOLO" + (f" [{remaining_buf:.1f}s]" if is_yolo_active else " [BEKLEMEDE]")
        cv2.putText(frame, roi_label, (rx1, max(15, ry1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, roi_box_color, 1)

    if not is_camera_obstructed and is_yolo_active:
        for fx1, fy1, fx2, fy2, _label, conf in detected_objects:
            display_text = f"SIGARA %{int(conf * 100)}"
            cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 0, 255), 3)
            (tw, _th), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (fx1, max(0, fy1 - 22)), (fx1 + tw + 8, max(22, fy1)), (0, 0, 255), -1)
            cv2.putText(frame, display_text, (fx1 + 4, max(16, fy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    if is_cig_confirmed:
        cv2.putText(
            frame,
            f"DOGRULANDI: SIGARA (%{int(best_score * 100)})",
            (w // 2 - 210, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    panel_w, panel_h = 320, 115
    panel_x = w - panel_w - 10
    panel_y = 10

    overlay = frame.copy()
    bg_col = (0, 0, 200) if (is_cig_confirmed or sleep_duration >= config.sleep_duration_req_sec) else (40, 40, 40)
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), bg_col, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (255, 255, 255), 1)

    cv2.putText(frame, "PUFFGUARD TAKIP PANELI", (panel_x + 10, panel_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    counter_str = (
        f"Sigara: {consecutive_detection_count}/{config.required_consecutive_frames}"
        + (" (15dk Bekleme)" if in_cig_cooldown else " (Hazir)")
    )
    cv2.putText(frame, counter_str, (panel_x + 10, panel_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

    ear_status_color = (0, 0, 255) if eyes_closed else (0, 255, 0)
    ear_str = f"Goz (EAR): {avg_ear:.2f} | Kapali: {sleep_duration:.1f}s / {int(config.sleep_duration_req_sec)}s"
    cv2.putText(frame, ear_str, (panel_x + 10, panel_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ear_status_color, 1)

    sleep_prog = min(1.0, sleep_duration / config.sleep_duration_req_sec)
    s_bar_w = int((panel_w - 20) * sleep_prog)
    cv2.rectangle(frame, (panel_x + 10, panel_y + 75), (panel_x + panel_w - 10, panel_y + 86), (60, 60, 60), -1)
    cv2.rectangle(frame, (panel_x + 10, panel_y + 75), (panel_x + 10 + s_bar_w, panel_y + 86), (0, 165, 255), -1)

    sleep_cd_text = f"Uyku CD: {int(sleep_cooldown_remaining)}s" if in_sleep_cooldown else "Uyku Modu: Aktif (1dk)"
    cv2.putText(frame, sleep_cd_text, (panel_x + 10, panel_y + 103), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    if recording_post_event:
        rec_progress = int((post_event_counter / config.post_event_frames_required) * 100)
        cv2.rectangle(frame, (10, h - 60), (320, h - 20), (0, 0, 180), -1)
        cv2.putText(frame, f"KAYDEDILIYOR (+5sn): %{rec_progress}", (20, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    if last_saved_video_name and not recording_post_event:
        cv2.putText(frame, f"Son Video: {last_saved_video_name}", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)

    if in_cig_cooldown:
        mins = int(cig_cooldown_remaining // 60)
        secs = int(cig_cooldown_remaining % 60)
        cd_str = f" | Sigara 15dk CD: {mins}d {secs:02d}s"
    elif recording_post_event:
        cd_str = f" | Video ({post_event_counter}/{config.post_event_frames_required})"
    else:
        cd_str = " | Sigara: Hazir"

    if is_camera_obstructed:
        system_status_tag = "KAMERA ENGELLENDI!"
        system_status_color = (0, 0, 255)
    elif not has_face:
        system_status_tag = "MASADAN AYRILDI (BEKLEMEDE)"
        system_status_color = (255, 200, 0)
    elif sleep_duration >= config.sleep_duration_req_sec:
        system_status_tag = "1DK UYKU ALARMI!"
        system_status_color = (0, 0, 255)
    elif is_cig_confirmed:
        system_status_tag = "SIGARA ONAYLANDI!"
        system_status_color = (0, 0, 255)
    else:
        system_status_tag = "NORMAL (AKTIF)"
        system_status_color = (0, 255, 0)

    status_text = f"FPS: {fps} | {system_status_tag}{cd_str}"
    cv2.putText(frame, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.40, system_status_color, 1)


def is_valid_cigarette_box(
    fx1: int,
    fy1: int,
    fx2: int,
    fy2: int,
    cls_name: str,
    frame_w: int,
    frame_h: int,
    min_area_px: int = 250,
    max_cig_area_ratio: float = 0.25,
    min_cig_aspect: float = 1.20,
    max_cig_aspect: float = 10.0,
) -> bool:
    """Reject tiny noise specks and non-cigarette background bounding boxes."""
    bw = max(0, int(fx2) - int(fx1))
    bh = max(0, int(fy2) - int(fy1))
    if bw < 8 or bh < 8:
        return False

    area = bw * bh
    frame_area = max(1, int(frame_w) * int(frame_h))
    if area < min_area_px:
        return False

    label = str(cls_name).strip().lower()
    if label == "smoke":
        return area <= int(frame_area * 0.50)

    if label != "cigarette":
        return False

    if area > int(frame_area * max_cig_area_ratio):
        return False

    aspect = max(bw / float(bh), bh / float(bw))
    if aspect < min_cig_aspect or aspect > max_cig_aspect:
        return False

    return True


def update_cigarette_detection_state(
    fresh_yolo_result: Optional[list[tuple[int, int, int, int, str, float]]],
    detected_objects: list[tuple[int, int, int, int, str, float]],
    best_score: float,
    consecutive_detection_count: int,
    recent_yolo_hits: deque[bool],
    last_seen_time: float,
    current_time: float,
    is_yolo_active: bool,
    is_camera_obstructed: bool,
    frame_w: int = 640,
    frame_h: int = 480,
    has_face_or_hand: bool = False,
    hand_mouth_active: bool = False,
    base_yolo_conf: float = 0.62,
    context_yolo_conf: float = 0.52,
    no_context_yolo_conf: float = 0.72,
    debounce_min_hits: int = 3,
    hand_mouth_min_consecutive: int = 2,
    no_context_min_consecutive: int = 5,
    stale_timeout_sec: float = 1.5,
    min_box_area_px: int = 250,
    max_cig_area_ratio: float = 0.25,
    min_cig_aspect: float = 1.20,
    max_cig_aspect: float = 10.0,
) -> tuple[list[tuple[int, int, int, int, str, float]], float, int, float, bool, str, float]:
    """Face-gated, temporal-debounced smoking confirmation with geometry filtering.

    Rules:
    - When `is_yolo_active` is False (e.g., `NO_FACE`), immediately resets all detection state.
    - NEVER triggers on a single frame.
    - Only accepts `cigarette` / `smoke` boxes passing area & aspect-ratio checks.
    - When face is detected (`has_face_or_hand=True`, threshold `>= 0.52`):
        * Confirms on `>= 2` consecutive hits if hand+mouth proximity is active
          (`cigarette_face_hand_mouth_2consec`)
        * Or `>= 3` consecutive hits in face/mouth ROI (`cigarette_face_3consec`)
    - Fallback when MediaPipe is completely disabled (`has_face_or_hand=False`):
        * Requires `>= 0.72` for `>= 5` consecutive hits (`cigarette_no_context_high_conf_5consec`).
    """
    active_threshold = context_yolo_conf if (has_face_or_hand or hand_mouth_active) else max(base_yolo_conf, no_context_yolo_conf)

    if is_camera_obstructed or not is_yolo_active:
        recent_yolo_hits.clear()
        return [], 0.0, 0, last_seen_time, False, "", active_threshold

    if fresh_yolo_result is not None:
        valid_detections: list[tuple[int, int, int, int, str, float]] = []
        for box in fresh_yolo_result:
            fx1, fy1, fx2, fy2, cls_name, conf = box
            conf_f = float(conf)
            if conf_f < active_threshold:
                continue
            if not is_valid_cigarette_box(
                fx1, fy1, fx2, fy2, cls_name, frame_w, frame_h,
                min_area_px=min_box_area_px,
                max_cig_area_ratio=max_cig_area_ratio,
                min_cig_aspect=min_cig_aspect,
                max_cig_aspect=max_cig_aspect,
            ):
                continue
            valid_detections.append((fx1, fy1, fx2, fy2, cls_name, conf_f))

        if valid_detections:
            detected_objects = valid_detections
            best_score = max(float(box[5]) for box in valid_detections)
            last_seen_time = current_time
            consecutive_detection_count += 1
            recent_yolo_hits.append(True)
        else:
            detected_objects = []
            best_score = 0.0
            consecutive_detection_count = 0
            recent_yolo_hits.append(False)
    elif detected_objects and (current_time - last_seen_time) > stale_timeout_sec:
        detected_objects = []
        best_score = 0.0
        consecutive_detection_count = 0
        recent_yolo_hits.clear()

    is_cig_confirmed = False
    trigger_reason = ""

    if bool(detected_objects) and best_score >= active_threshold:
        if not (has_face_or_hand or hand_mouth_active):
            if consecutive_detection_count >= no_context_min_consecutive:
                is_cig_confirmed = True
                trigger_reason = "cigarette_no_context_high_conf_5consec"
        else:
            if hand_mouth_active and consecutive_detection_count >= hand_mouth_min_consecutive:
                is_cig_confirmed = True
                trigger_reason = "cigarette_face_hand_mouth_2consec"
            elif consecutive_detection_count >= debounce_min_hits:
                is_cig_confirmed = True
                trigger_reason = "cigarette_face_3consec"

    return (
        detected_objects,
        best_score,
        consecutive_detection_count,
        last_seen_time,
        is_cig_confirmed,
        trigger_reason,
        active_threshold,
    )


def main(
    config: Optional[PuffGuardConfig] = None,
    feedback: Optional[HardwareFeedbackController] = None,
) -> None:
    """Run the PuffGuard monitoring loop."""
    cfg = config or PuffGuardConfig()
    configure_logging(
        cfg.log_file,
        max_bytes=cfg.log_max_bytes,
        backup_count=cfg.log_backup_count,
    )
    apply_runtime_limits(cfg)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_old_recordings(
        recordings_dir=cfg.output_dir,
        max_recordings_mb=cfg.max_recordings_mb,
        max_recordings_count=cfg.max_recordings_count,
        min_free_disk_mb=cfg.min_free_disk_mb,
    )
    logger.info(
        "PuffGuard baslatiliyor | platform=%s | headless=%s | cozunurluk=%dx%d @ %d FPS | kayit=%s",
        sys.platform,
        cfg.headless_mode,
        cfg.frame_width,
        cfg.frame_height,
        cfg.target_fps,
        cfg.output_dir,
    )

    # Graceful shutdown on SIGINT / SIGTERM (required for systemd & nohup)
    stop_event = threading.Event()

    def _handle_shutdown_signal(signum: int, _frame: Any) -> None:
        logger.info("Kapatma sinyali alindi (%s). Guvenli cikis yapiliyor...", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_shutdown_signal)
        except Exception:
            pass

    # Safe TTS, local GPIO feedback, modular hardware sensors & MQTT edge client
    voice = SafeVoiceNotifier(enabled=cfg.enable_tts, rate=cfg.tts_rate)
    if feedback is None:
        feedback = HardwareFeedbackController(
            enabled=cfg.enable_local_feedback,
            buzzer_pin=cfg.buzzer_pin,
            red_pin=cfg.rgb_red_pin,
            green_pin=cfg.rgb_green_pin,
            blue_pin=cfg.rgb_blue_pin,
            buzzer_frequency=cfg.buzzer_pwm_frequency,
            play_startup_beep=True,
        )
    sensor_manager = create_sensor_manager(
        enable_hardware=cfg.enable_hardware_sensors,
        poll_interval_sec=cfg.sensor_poll_interval_sec,
        ads_i2c_address=cfg.ads1115_i2c_address,
        mq_ads_channel=cfg.mq_ads_channel,
        mq_smoke_voltage_threshold=cfg.mq_smoke_voltage_threshold,
        mq_calibration_seconds=cfg.mq_calibration_seconds,
        mq_dynamic_delta_volt=cfg.mq_dynamic_delta_volt,
        mq_min_threshold_volt=cfg.mq_min_threshold_volt,
        mq_max_threshold_volt=cfg.mq_max_threshold_volt,
        dht22_gpio_pin=cfg.dht22_gpio_pin,
    )
    sensor_manager.start()

    # Sistem hazir oldugunda baslangic durumunu aktif olarak CLEAN (sabit Yesil LED) yap
    feedback.set_clean()

    def _build_sensor_dict() -> dict[str, Any]:
        snap = sensor_manager.get_latest()
        return {
            "temperature_c": snap.temperature_c,
            "humidity_pct": snap.humidity_pct,
            "mq_voltage": snap.gas_voltage,
            "mq_threshold": snap.smoke_threshold_voltage,
            "gas_ppm": snap.gas_ppm,
            "smoke_detected": snap.smoke_detected,
        }

    def _telemetry_provider() -> dict[str, Any]:
        payload = _build_sensor_dict()
        payload["state"] = feedback.current_state
        return payload

    def _handle_remote_recalibrate() -> None:
        sensor_manager.recalibrate()
        if sensor_manager.is_enabled:
            feedback.set_calibrating()

    mqtt_client = MqttEdgeClient(
        enabled=cfg.enable_mqtt,
        broker_host=cfg.mqtt_broker_host,
        broker_port=cfg.mqtt_broker_port,
        topic_prefix=cfg.mqtt_topic_prefix,
        telemetry_interval_sec=cfg.mqtt_telemetry_interval_sec,
        telemetry_provider=_telemetry_provider,
        on_silence=feedback.silence_alarm,
        on_recalibrate=_handle_remote_recalibrate,
    )
    mqtt_client.start()

    # Gomulu Web Dashboard: Pi acildiginda tek servisle hem PuffGuard hem Web arayuzu (port 8000) otomatik baslar
    embedded_dashboard_server: Optional[Any] = None
    embedded_dashboard_hub: Optional[Any] = None
    if cfg.enable_embedded_dashboard:
        try:
            from dashboard.server import start_embedded_dashboard

            embedded_dashboard_server, embedded_dashboard_hub = start_embedded_dashboard(port=cfg.dashboard_port)
            if embedded_dashboard_hub is not None:
                embedded_dashboard_hub.register_local_command_handlers(
                    on_silence=feedback.silence_alarm,
                    on_recalibrate=_handle_remote_recalibrate,
                )
        except Exception as exc:
            logger.warning("Gomulu Web Dashboard baslatilamadi (PuffGuard izlemeye devam ediyor): %s", exc)

    def _publish_violation_event(event_id: str, reason: str, confidence: float) -> None:
        sensors_dict = _build_sensor_dict()
        mqtt_client.publish_alert(
            event_id=event_id,
            reason=reason,
            confidence=confidence,
            sensors=sensors_dict,
        )
        if embedded_dashboard_hub is not None:
            try:
                embedded_dashboard_hub.ingest_alert(
                    {
                        "event_id": event_id,
                        "reason": reason,
                        "confidence": round(float(confidence), 3),
                        "sensors": sensors_dict,
                    }
                )
            except Exception:
                pass

    def _on_evidence_saved(saved_path: Path, event_id: str) -> None:
        local_attached = False
        local_url = ""
        if embedded_dashboard_hub is not None:
            try:
                local_url = embedded_dashboard_hub.get_dashboard_url().rstrip("/")
                embedded_dashboard_hub.attach_evidence_video(
                    event_id=event_id,
                    filename=saved_path.name,
                    raw_bytes=saved_path.read_bytes(),
                    transport="local",
                    already_h264=True,
                )
                local_attached = True
            except Exception as exc:
                logger.warning("Yerel dashboard video ekleme hatasi: %s", exc)

        # Kendi gomulu dashboard'umuza zaten yerel eklendiyse kendimize tekrar HTTP/MQTT yukleme yapma (cakismayi onler)
        remote_url = (mqtt_client.dashboard_url or "").rstrip("/")
        if local_attached and (not remote_url or remote_url == local_url):
            return
        mqtt_client.upload_evidence_async(saved_path, event_id)

    # Resolve YOLOv8 model candidates (NCNN -> ONNX -> PT fallback)
    model_candidates = resolve_model_candidates(cfg.project_dir, cfg.model_candidates)
    candidate_strs = [str(p) for p in model_candidates]
    if candidate_strs:
        logger.info("YOLO model adaylari (oncelik sirasiyla): %s", candidate_strs)
    else:
        logger.warning(
            "Proje dizininde hicbir YOLO modeli bulunamadi (%s). Sadece uyku ve kamera engelleme takibi calisacak.",
            cfg.project_dir,
        )

    # Spawn isolated YOLO worker process ('spawn' prevents Linux fork deadlocks with OpenCV/MediaPipe)
    mp_ctx = mproc.get_context("spawn")
    yolo_in_queue: Any = mp_ctx.Queue(maxsize=1)
    yolo_out_queue: Any = mp_ctx.Queue(maxsize=1)
    worker_proc: Optional[Any] = None

    if candidate_strs:
        # Worker uses context floor (0.52) so main loop applies geometry + context thresholds cleanly
        effective_yolo_conf = min(cfg.yolo_confidence, cfg.context_yolo_conf, cfg.min_yolo_conf)
        worker_proc = mp_ctx.Process(
            target=yolo_multiprocess_worker,
            args=(
                yolo_in_queue,
                yolo_out_queue,
                candidate_strs,
                effective_yolo_conf,
                cfg.yolo_input_size,
                cfg.allowed_classes,
                cfg.worker_cpu_threads,
            ),
            daemon=True,
        )
        worker_proc.start()

    # MediaPipe tracker (auto-selects mp.solutions vs Tasks API, or graceful YOLOv8-only fallback)
    mp_tracker = MediaPipeTracker(cfg.project_dir)

    # Ring buffer storing (timestamp, JPEG bytes) for true real-time 10s evidence video
    frame_buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=max(300, cfg.ring_buffer_maxlen * 2))
    recording_post_event = False
    active_video_writer: Optional[AsyncEvidenceVideoWriter] = None
    active_video_name = ""
    post_event_counter = 0
    post_event_start_time = 0.0
    event_timestamp_str = ""
    current_cig_event_id = ""
    last_mq_smoke_alert_time = 0.0
    last_gc_time = time.time()
    last_live_frame_write_time = 0.0
    last_local_telemetry_push_time = 0.0
    live_frame_min_interval = 1.0 / max(1.0, float(cfg.live_stream_max_fps))
    prev_calibrated_state = sensor_manager.is_calibrated

    # State & cooldown timers
    consecutive_detection_count = 0
    sleep_start_time: Optional[float] = None
    block_start_time: Optional[float] = None
    last_obstructed_seen_time: float = 0.0
    camera_loss_start_time: Optional[float] = None
    last_hand_near_mouth_time = 0.0
    last_cigarette_notification_time = 0.0
    last_sleep_notification_time = 0.0
    last_camera_loss_time = 0.0
    last_blocked_notification_time = 0.0
    last_heartbeat_time = time.time()
    last_valid_frame: Optional[np.ndarray] = None
    last_saved_video_name = ""

    frame_counter = 0
    fps_frame_counter = 0
    yolo_dispatch_counter = 0
    fps_start_time = time.time()
    fps = cfg.target_fps
    consecutive_read_failures = 0

    detected_objects: list[tuple[int, int, int, int, str, float]] = []
    recent_yolo_hits: deque[bool] = deque(maxlen=cfg.debounce_window_size)
    best_score = 0.0
    last_seen_time = 0.0
    prev_yolo_active = False

    # Cached MediaPipe state across skipped frames
    cached_has_face = False
    cached_lip_center: Optional[tuple[int, int]] = None
    cached_eye_distance = 80.0
    cached_avg_ear = 0.35
    cached_eyes_closed = False
    cached_is_obstructed = False
    cached_block_reason = ""
    cached_hand_pos: Optional[tuple[int, int]] = None

    cap: Optional[Any] = open_camera(cfg)
    if cap is None:
        logger.warning(
            "Baslangicta kamera acilamadi (index=%d). Her %.1fs yeniden baglanilmaya calisilacak.",
            cfg.camera_index,
            cfg.camera_reconnect_delay_sec,
        )
        camera_loss_start_time = time.time()

    try:
        logger.info(
            "Izleme basladi | mediapipe=%s | ai_frame_skip=%d | yolo_frame_skip=%d | ring_buffer=%d kare (~%dsn) | headless=%s",
            mp_tracker.backend,
            cfg.ai_frame_skip,
            cfg.yolo_frame_skip,
            cfg.ring_buffer_maxlen,
            cfg.ring_buffer_seconds,
            cfg.headless_mode,
        )

        while not stop_event.is_set():
            loop_start = time.perf_counter()
            current_time = time.time()

            # --- 1. FAIL-SAFE KAMERA BAGLANTISI VE YENIDEN BAGLANMA ---
            if cap is None or not cap.isOpened():
                if camera_loss_start_time is None:
                    camera_loss_start_time = current_time

                loss_duration = current_time - camera_loss_start_time
                if loss_duration >= cfg.block_duration_req_sec:
                    if (current_time - last_camera_loss_time) >= cfg.security_cooldown_sec:
                        if last_valid_frame is not None:
                            now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                            closed_photo_path = cfg.output_dir / f"camera_closed_{now_str}.jpg"
                            cv2.imwrite(str(closed_photo_path), last_valid_frame)
                            logger.info("Kapanmadan onceki kare kaydedildi: %s", closed_photo_path)

                        send_alert_notification(
                            f"UYARI: Kamera {int(cfg.block_duration_req_sec)} Saniyedir Engellendi!",
                            f"Kamera görüntüsü {int(cfg.block_duration_req_sec)} saniyedir alınamıyor. Yeniden bağlanma deneniyor.",
                            cfg,
                        )
                        voice.speak_async("Uyarı! Kamera görüşü engellendi.")
                        last_camera_loss_time = current_time

                logger.warning(
                    "Kamera baglantisi yok; %.1f saniye sonra yeniden baglanilacak...",
                    cfg.camera_reconnect_delay_sec,
                )
                if stop_event.wait(cfg.camera_reconnect_delay_sec):
                    break

                cap = open_camera(cfg)
                if cap is not None:
                    consecutive_read_failures = 0
                    camera_loss_start_time = None
                    logger.info("Kamera baglantisi yeniden kuruldu.")
                continue

            success, frame = cap.read()
            if not success or frame is None:
                consecutive_read_failures += 1
                if camera_loss_start_time is None:
                    camera_loss_start_time = current_time

                if consecutive_read_failures >= cfg.camera_max_consecutive_failures:
                    logger.warning(
                        "Kamera kare okuma %d kez ust uste basarisiz oldu; cihaz sifirlaniyor.",
                        consecutive_read_failures,
                    )
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    consecutive_read_failures = 0
                else:
                    if stop_event.wait(0.1):
                        break
                continue

            consecutive_read_failures = 0
            camera_loss_start_time = None

            # Ensure 640x480 geometry even if driver ignored CAP_PROP_FRAME_*
            if frame.shape[1] != cfg.frame_width or frame.shape[0] != cfg.frame_height:
                frame = cv2.resize(frame, (cfg.frame_width, cfg.frame_height))

            frame = cv2.flip(frame, 1)
            last_valid_frame = frame
            h, w = frame.shape[:2]

            frame_counter += 1
            fps_frame_counter += 1

            # --- 2. NON-BLOCKING VIDEO KAYDI VE ZAMAN DAMGALI RING BUFFER ---
            if recording_post_event and active_video_writer is not None:
                # Akici video icin ham kareyi bloklamadan arka plan kuyruguna gonder (gercek 5.0 sn boyunca)
                active_video_writer.enqueue_frame(frame)
                post_event_counter += 1
                if (current_time - post_event_start_time) >= float(cfg.post_event_seconds):
                    active_video_writer.finish(wait=False)
                    active_video_writer = None
                    last_saved_video_name = active_video_name

                    sensor_snapshot = sensor_manager.get_latest()
                    send_alert_notification(
                        "Uyarı: Sigara Doğrulandı!",
                        f"10 saniyelik video '{active_video_name}' kaydedildi. ({sensor_snapshot.summary()})",
                        cfg,
                    )

                    last_cigarette_notification_time = time.time()
                    recording_post_event = False
                    post_event_counter = 0
            else:
                # Normal izlemede bellek dostu zaman damgali JPEG ring-buffer (10sn)
                ok_enc, enc_frame = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality],
                )
                if ok_enc:
                    frame_buffer.append((current_time, enc_frame))

            # --- 2B. KALIBRASYON LED GECISI VE DONANIMSAL MQ DUMAN KURALI ---
            is_cal_now = sensor_manager.is_calibrated
            if is_cal_now != prev_calibrated_state:
                if is_cal_now:
                    feedback.set_normal()
                elif sensor_manager.is_enabled:
                    feedback.set_calibrating()
                prev_calibrated_state = is_cal_now

            live_sensor_snap = sensor_manager.get_latest()
            if (
                not live_sensor_snap.is_mock
                and live_sensor_snap.smoke_detected
                and (current_time - last_mq_smoke_alert_time) >= cfg.security_cooldown_sec
            ):
                mq_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                mq_event_id = f"mq_{mq_ts}"
                mq_video_name = f"mq_smoke_10s_{mq_ts}.mp4"
                mq_video_path = cfg.output_dir / mq_video_name
                mq_frames, save_fps = extract_timed_buffer_frames(
                    frame_buffer,
                    window_sec=float(cfg.ring_buffer_seconds),
                    fallback_fps=max(3.0, float(fps)),
                )

                feedback.trigger_violation_alert()
                _publish_violation_event(
                    event_id=mq_event_id,
                    reason="mq_smoke_threshold_exceeded",
                    confidence=1.0,
                )
                save_compressed_video_async(
                    mq_frames,
                    mq_video_path,
                    width=w,
                    height=h,
                    fps=save_fps,
                    event_name="MQ DUMAN VIDEOSU",
                    config=cfg,
                    on_saved=lambda saved_p, eid=mq_event_id: _on_evidence_saved(saved_p, eid),
                )
                send_alert_notification(
                    "UYARI: Gaz/Duman Eşiği Aşıldı!",
                    f"MQ sensörü duman tespit etti ({live_sensor_snap.summary()}). Video: '{mq_video_name}'",
                    cfg,
                )
                voice.speak_async("Uyarı! Ortamda duman veya gaz tespit edildi.")
                last_mq_smoke_alert_time = current_time

            # FPS hesaplama & seyrek GC (her 1sn yerine 15sn'de bir; kayit sirasinda stutter onler)
            now_fps = time.time()
            if now_fps - fps_start_time >= 1.0:
                fps = fps_frame_counter
                fps_frame_counter = 0
                fps_start_time = now_fps
            if not recording_post_event and (now_fps - last_gc_time) >= 15.0:
                gc.collect()
                last_gc_time = now_fps

            # --- 3. FRAME SKIPPING: MEDIAPIPE (SOLUTIONS / TASKS) + OBSTRUCTION ---
            # Kayit aktifken agir AI cikarimini seyrelterek video kaydini akici tut
            effective_ai_skip = max(cfg.ai_frame_skip, 3) if recording_post_event else cfg.ai_frame_skip
            if frame_counter % effective_ai_skip == 0:
                face_lms = None
                hand_lms = None
                if mp_tracker.enabled:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    face_lms, hand_lms = mp_tracker.process(rgb_frame)
                    del rgb_frame

                cached_has_face = face_lms is not None

                # Obstruction analysis (strictly reject empty-room/wall false positives;
                # only trigger on truly dark covered lens OR completely out-of-focus uniform surface)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0)
                avg_brightness = float(np.mean(gray_smooth))
                std_brightness = float(np.std(gray_smooth))
                laplacian_var = float(cv2.Laplacian(gray_smooth, cv2.CV_64F).var())
                edges = cv2.Canny(gray_smooth, 50, 140)
                edge_count = int(np.count_nonzero(edges))

                if cached_has_face:
                    cached_is_obstructed = False
                    cached_block_reason = ""
                elif avg_brightness < cfg.brightness_obstruction_threshold and std_brightness < 16.0:
                    cached_is_obstructed = True
                    cached_block_reason = "Karartma / Siyah Kapak"
                elif (
                    edge_count < cfg.edge_count_threshold
                    and std_brightness < 10.0
                    and laplacian_var < 10.0
                ):
                    cached_is_obstructed = True
                    cached_block_reason = "Kagit / Lense Yapisik Engel"
                else:
                    cached_is_obstructed = False
                    cached_block_reason = ""

                del gray, gray_smooth, edges

                cached_lip_center = None
                cached_eyes_closed = False

                if face_lms is not None:
                    p_left_eye = (face_lms[33].x * w, face_lms[33].y * h)
                    p_right_eye = (face_lms[263].x * w, face_lms[263].y * h)
                    cached_eye_distance = calculate_distance(p_left_eye, p_right_eye)

                    lip_x = [int(face_lms[idx].x * w) for idx in LIP_LANDMARK_INDICES]
                    lip_y = [int(face_lms[idx].y * h) for idx in LIP_LANDMARK_INDICES]
                    if lip_x and lip_y:
                        cached_lip_center = (sum(lip_x) // len(lip_x), sum(lip_y) // len(lip_y))

                    left_ear = calculate_ear(LEFT_EYE_INDICES, face_lms, w, h)
                    right_ear = calculate_ear(RIGHT_EYE_INDICES, face_lms, w, h)
                    cached_avg_ear = (left_ear + right_ear) / 2.0
                    cached_eyes_closed = cached_avg_ear < cfg.ear_threshold

                cached_hand_pos = None
                if hand_lms is not None:
                    index_tip = hand_lms[INDEX_FINGER_TIP_INDEX]
                    cached_hand_pos = (int(index_tip.x * w), int(index_tip.y * h))

            has_face = cached_has_face
            is_camera_obstructed = cached_is_obstructed
            block_reason = cached_block_reason
            lip_center = cached_lip_center
            eye_distance = cached_eye_distance
            avg_ear = cached_avg_ear
            eyes_closed = cached_eyes_closed
            hand_pos = cached_hand_pos

            # --- 4. KAMERA ENGELLEME SAYACI (TOLERANSLI + 10 SN KANIT VIDEOSU) ---
            block_duration = 0.0
            if is_camera_obstructed:
                last_obstructed_seen_time = current_time
                if block_start_time is None:
                    block_start_time = current_time
                block_duration = current_time - block_start_time

                if block_duration >= cfg.block_duration_req_sec:
                    if (current_time - last_blocked_notification_time) >= cfg.security_cooldown_sec:
                        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                        block_event_id = f"block_{now_str}"
                        blocked_photo_name = f"camera_blocked_{now_str}.jpg"
                        blocked_photo_path = cfg.output_dir / blocked_photo_name
                        cv2.imwrite(str(blocked_photo_path), frame)
                        logger.info("Kamera engelleme fotografi kaydedildi: %s", blocked_photo_path)

                        block_video_name = f"camera_blocked_10s_{now_str}.mp4"
                        block_video_path = cfg.output_dir / block_video_name
                        block_frames, save_fps = extract_timed_buffer_frames(
                            frame_buffer,
                            window_sec=float(cfg.ring_buffer_seconds),
                            fallback_fps=max(3.0, float(fps)),
                        )

                        send_alert_notification(
                            "UYARI: Kamera Önü Engellendi!",
                            f"Kamera görüşü {int(cfg.block_duration_req_sec)} saniyedir kapalı/engelli ({block_reason}). Video: {block_video_name}",
                            cfg,
                        )
                        feedback.trigger_violation_alert()
                        _publish_violation_event(
                            event_id=block_event_id,
                            reason=f"camera_obstructed:{block_reason}",
                            confidence=1.0,
                        )
                        save_compressed_video_async(
                            block_frames,
                            block_video_path,
                            width=w,
                            height=h,
                            fps=save_fps,
                            event_name="KAMERA ENGEL VIDEOSU",
                            config=cfg,
                            on_saved=lambda saved_p, eid=block_event_id: _on_evidence_saved(saved_p, eid),
                        )
                        voice.speak_async("Uyarı! Kamera görüşü engellendi.")
                        last_blocked_notification_time = current_time
            elif block_start_time is not None:
                # Kisa sureli otomatik pozlama titremelerinde (1.5 sn alti) sayaci sifirlama
                if (current_time - last_obstructed_seen_time) > 1.5:
                    block_start_time = None
                else:
                    block_duration = current_time - block_start_time

            # --- 5. UYKU SAYACI (1 DAKIKA) ---
            sleep_cooldown_remaining = max(0.0, cfg.sleep_cooldown_sec - (current_time - last_sleep_notification_time))
            in_sleep_cooldown = (current_time - last_sleep_notification_time) < cfg.sleep_cooldown_sec

            sleep_duration = 0.0
            if mp_tracker.enabled and eyes_closed and not is_camera_obstructed and has_face:
                if sleep_start_time is None:
                    sleep_start_time = current_time
                sleep_duration = current_time - sleep_start_time

                if sleep_duration >= cfg.sleep_duration_req_sec and not in_sleep_cooldown:
                    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    sleep_video_name = f"sleep_alert_{now_str}.mp4"
                    sleep_video_path = cfg.output_dir / sleep_video_name
                    sleep_frames, save_fps = extract_timed_buffer_frames(
                        frame_buffer,
                        window_sec=float(cfg.ring_buffer_seconds),
                        fallback_fps=max(3.0, float(fps)),
                    )

                    sleep_event_id = f"sleep_{now_str}"
                    save_compressed_video_async(
                        sleep_frames,
                        sleep_video_path,
                        width=w,
                        height=h,
                        fps=save_fps,
                        event_name="1 DAKIKALIK UYKU VIDEOSU",
                        config=cfg,
                        on_saved=lambda saved_p, eid=sleep_event_id: _on_evidence_saved(saved_p, eid),
                    )
                    last_saved_video_name = sleep_video_name

                    send_alert_notification(
                        "UYARI: 1 Dakikadır Uyku Halindesiniz!",
                        f"Gözler kesintisiz 1 dakikadır kapalı tespit edildi! Video: '{sleep_video_name}'",
                        cfg,
                    )
                    feedback.trigger_violation_alert()
                    _publish_violation_event(
                        event_id=sleep_event_id,
                        reason="drowsiness_1min",
                        confidence=1.0,
                    )
                    voice.speak_async("Lütfen uyanın! Bir dakikadır uyku halindesiniz.")
                    last_sleep_notification_time = current_time
            else:
                sleep_start_time = None

            # --- 6. YUZ-TETIKLEMELI MULTIPROCESSING YOLO (NO_FACE -> yolo_aktif=False) ---
            # Orijinal mimari: Yalnizca MediaPipe yuz/agiz algiladiginda (FACE_DETECTED) YOLO aktif olur.
            is_yolo_active = False
            hand_mouth_active = False
            roi_rect: Optional[tuple[int, int, int, int]] = None
            remaining_buf = 0.0
            fresh_yolo_result: Optional[list[tuple[int, int, int, int, str, float]]] = None

            if not is_camera_obstructed:
                if mp_tracker.enabled:
                    if has_face and lip_center is not None:
                        # Yuz algilandigi an gecikmesiz yolo_aktif=True!
                        is_yolo_active = True
                        roi_size = max(180, int(eye_distance * 2.6))
                        half_sz = roi_size // 2

                        rx1 = max(0, lip_center[0] - half_sz)
                        ry1 = max(0, lip_center[1] - half_sz)
                        rx2 = min(w, rx1 + roi_size)
                        ry2 = min(h, ry1 + roi_size)

                        if rx2 - rx1 < roi_size and rx1 > 0:
                            rx1 = max(0, rx2 - roi_size)
                        if ry2 - ry1 < roi_size and ry1 > 0:
                            ry1 = max(0, ry2 - roi_size)

                        roi_rect = (rx1, ry1, rx2, ry2)

                        if hand_pos is not None:
                            hand_dist = calculate_distance(hand_pos, lip_center)
                            if hand_dist <= (roi_size * 1.25):
                                last_hand_near_mouth_time = current_time

                        remaining_buf = max(0.0, cfg.yolo_buffer_window_sec - (current_time - last_hand_near_mouth_time))
                        hand_mouth_active = remaining_buf > 0.0
                    else:
                        # NO_FACE -> YOLOv8 kesinlikle calismaz
                        is_yolo_active = False
                else:
                    # Graceful fallback: MediaPipe tamamen devre disiysa tam karede calis
                    roi_rect = (0, 0, w, h)
                    is_yolo_active = True

                just_activated_yolo = is_yolo_active and not prev_yolo_active
                prev_yolo_active = is_yolo_active

                # Yuz kilitlendiginde ilk kareyi gecikmesiz gonder, sonrasinda MediaPipe ile cakismayacak sekilde 3 karede 1 (frame_counter % 3 == 1)
                effective_yolo_skip = max(cfg.yolo_frame_skip, 3)
                should_dispatch_yolo = just_activated_yolo or ((frame_counter % effective_yolo_skip) == 1)
                if (
                    is_yolo_active
                    and roi_rect is not None
                    and worker_proc is not None
                    and worker_proc.is_alive()
                    and should_dispatch_yolo
                    and yolo_in_queue.empty()
                ):
                    rx1, ry1, rx2, ry2 = roi_rect
                    roi_crop = frame[ry1:ry2, rx1:rx2]
                    cw = rx2 - rx1
                    ch = ry2 - ry1
                    if roi_crop.size > 0:
                        try:
                            yolo_in_queue.put_nowait((roi_crop.copy(), cw, ch, rx1, ry1))
                        except queue.Full:
                            pass

                if is_yolo_active:
                    try:
                        fresh_yolo_result = yolo_out_queue.get_nowait()
                    except queue.Empty:
                        pass
                else:
                    # NO_FACE durumunda kuyruktaki eski YOLO sonuclarini temizle
                    try:
                        while True:
                            yolo_out_queue.get_nowait()
                    except queue.Empty:
                        pass
            else:
                prev_yolo_active = False
                try:
                    while True:
                        yolo_out_queue.get_nowait()
                except queue.Empty:
                    pass

            # --- 7. SIKI SIGARA DOGRULAMA (TEMPORAL DEBOUNCE + GEOMETRI + YUZ/EL BAGLAMI) ---
            has_face_or_hand = bool(has_face or (hand_pos is not None))
            raw_yolo_conf = (
                max((float(box[5]) for box in fresh_yolo_result), default=0.0)
                if fresh_yolo_result
                else 0.0
            )
            (
                detected_objects,
                best_score,
                consecutive_detection_count,
                last_seen_time,
                is_cig_confirmed,
                trigger_reason,
                active_conf_threshold,
            ) = update_cigarette_detection_state(
                fresh_yolo_result=fresh_yolo_result,
                detected_objects=detected_objects,
                best_score=best_score,
                consecutive_detection_count=consecutive_detection_count,
                recent_yolo_hits=recent_yolo_hits,
                last_seen_time=last_seen_time,
                current_time=current_time,
                is_yolo_active=is_yolo_active,
                is_camera_obstructed=is_camera_obstructed,
                frame_w=w,
                frame_h=h,
                has_face_or_hand=has_face_or_hand,
                hand_mouth_active=hand_mouth_active,
                base_yolo_conf=cfg.min_yolo_conf,
                context_yolo_conf=cfg.context_yolo_conf,
                no_context_yolo_conf=cfg.no_context_yolo_conf,
                debounce_min_hits=cfg.debounce_min_hits,
                hand_mouth_min_consecutive=cfg.hand_mouth_min_consecutive,
                no_context_min_consecutive=cfg.no_context_min_consecutive,
                stale_timeout_sec=cfg.detection_stale_timeout_sec,
                min_box_area_px=cfg.min_box_area_px,
                max_cig_area_ratio=cfg.max_cigarette_area_ratio,
                min_cig_aspect=cfg.min_cigarette_aspect_ratio,
                max_cig_aspect=cfg.max_cigarette_aspect_ratio,
            )

            cig_cooldown_remaining = max(0.0, cfg.cigarette_cooldown_sec - (current_time - last_cigarette_notification_time))
            in_cig_cooldown = (current_time - last_cigarette_notification_time) < cfg.cigarette_cooldown_sec

            alarm_triggered = bool(
                is_cig_confirmed
                and best_score >= active_conf_threshold
                and not in_cig_cooldown
                and not recording_post_event
            )
            if raw_yolo_conf > 0.0 or alarm_triggered:
                logger.info(
                    "[TESPIT] yolo_conf=%.2f hand_mouth=%s smoke=%s alarm_triggered=%s "
                    "(reason=%s, consecutive_hits=%d, window_hits=%d/%d, threshold=%.2f, face_or_hand=%s)",
                    raw_yolo_conf,
                    hand_mouth_active,
                    live_sensor_snap.smoke_detected,
                    alarm_triggered,
                    trigger_reason or "none",
                    consecutive_detection_count,
                    sum(1 for h_flag in recent_yolo_hits if h_flag),
                    cfg.debounce_window_size,
                    active_conf_threshold,
                    has_face_or_hand,
                )

            if alarm_triggered:
                recording_post_event = True
                post_event_counter = 0
                post_event_start_time = current_time
                event_timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                current_cig_event_id = f"cig_{event_timestamp_str}"
                active_video_name = f"cigarette_video_10s_{event_timestamp_str}.mp4"
                active_video_path = cfg.output_dir / active_video_name
                pre_frames, save_fps = extract_timed_buffer_frames(
                    frame_buffer,
                    window_sec=float(cfg.post_event_seconds),
                    fallback_fps=max(3.0, float(fps)),
                )

                # 5sn oncesi tamponu + gercek 5sn canli ham kareleri gercek FPS ile kesintisiz yaz
                active_video_writer = AsyncEvidenceVideoWriter(
                    video_path=active_video_path,
                    width=w,
                    height=h,
                    fps=save_fps,
                    event_name="10s SIGARA VIDEOSU",
                    pre_event_jpeg_frames=pre_frames,
                    config=cfg,
                    on_saved=lambda saved_p, eid=current_cig_event_id: _on_evidence_saved(saved_p, eid),
                )
                logger.warning(
                    "[ALARM_TRIGGER] reason=%s yolo_conf=%.2f consecutive_hits=%d smoke_sensor=%s | "
                    "SIGARA DOGRULANDI (guven=%%%.0f)! +5 saniyelik kanit videosu kaydediliyor...",
                    trigger_reason or "cigarette_detected",
                    best_score,
                    consecutive_detection_count,
                    live_sensor_snap.smoke_detected,
                    best_score * 100.0,
                )
                feedback.trigger_violation_alert()
                _publish_violation_event(
                    event_id=current_cig_event_id,
                    reason=trigger_reason or "cigarette_detected",
                    confidence=best_score,
                )
                voice.speak_async("Sigara kullanımı tespit edildi. Kayıt alınıyor.")

            # --- 8. CANLI ONIZLEME KARE PAYLASIMI (ATOMIK /dev/shm JPEG) & YEREL DASHBOARD TELEMETRI ---
            if embedded_dashboard_hub is not None and (current_time - last_local_telemetry_push_time) >= 2.0:
                try:
                    embedded_dashboard_hub.ingest_telemetry(_telemetry_provider())
                except Exception:
                    pass
                last_local_telemetry_push_time = current_time

            if (current_time - last_live_frame_write_time) >= live_frame_min_interval:
                write_live_preview_frame_atomic(
                    frame=frame,
                    live_path=cfg.live_frame_path,
                    roi_rect=roi_rect,
                    is_yolo_active=is_yolo_active,
                    detected_objects=detected_objects,
                    hand_pos=hand_pos,
                    has_face=has_face,
                    is_camera_obstructed=is_camera_obstructed,
                    fps=fps,
                    block_duration=block_duration,
                    block_duration_req=cfg.block_duration_req_sec,
                    jpeg_quality=cfg.live_stream_jpeg_quality,
                )
                last_live_frame_write_time = current_time

            if not cfg.headless_mode:
                _render_gui_overlays(
                    frame=frame,
                    h=h,
                    w=w,
                    fps=fps,
                    config=cfg,
                    has_face=has_face,
                    is_camera_obstructed=is_camera_obstructed,
                    block_reason=block_reason,
                    block_duration=block_duration,
                    eyes_closed=eyes_closed,
                    avg_ear=avg_ear,
                    sleep_duration=sleep_duration,
                    in_sleep_cooldown=in_sleep_cooldown,
                    sleep_cooldown_remaining=sleep_cooldown_remaining,
                    roi_rect=roi_rect,
                    is_yolo_active=is_yolo_active,
                    remaining_buf=remaining_buf,
                    detected_objects=detected_objects,
                    is_cig_confirmed=is_cig_confirmed,
                    best_score=best_score,
                    consecutive_detection_count=consecutive_detection_count,
                    in_cig_cooldown=in_cig_cooldown,
                    cig_cooldown_remaining=cig_cooldown_remaining,
                    recording_post_event=recording_post_event,
                    post_event_counter=post_event_counter,
                    last_saved_video_name=last_saved_video_name,
                    hand_pos=hand_pos,
                )
                cv2.imshow("PuffGuard - Sigara & Uyku Takip Sistemi", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                # Periodic health heartbeat log in headless mode (no X11/OpenCV GUI calls)
                if (current_time - last_heartbeat_time) >= cfg.headless_heartbeat_sec:
                    sensor_snapshot = sensor_manager.get_latest()
                    if is_camera_obstructed:
                        state_label = "OBSTRUCTED"
                    elif not mp_tracker.enabled:
                        state_label = "YOLO_ONLY"
                    elif not has_face:
                        state_label = "NO_FACE"
                    else:
                        state_label = "ACTIVE"
                    logger.info(
                        "[HEARTBEAT] durum=%s mp=%s fps=%d ear=%.2f yolo_aktif=%s buffer=%d/%d | %s",
                        state_label,
                        mp_tracker.backend,
                        fps,
                        avg_ear,
                        is_yolo_active,
                        len(frame_buffer),
                        cfg.ring_buffer_maxlen,
                        sensor_snapshot.summary(),
                    )
                    last_heartbeat_time = current_time

            # --- 9. HEDEF FPS SABITLEME (15-20 FPS CPU DENGESI) ---
            elapsed = time.perf_counter() - loop_start
            sleep_time = cfg.target_frame_interval - elapsed
            if sleep_time > 0.001:
                time.sleep(sleep_time)

    finally:
        logger.info("Kaynaklar temizleniyor...")
        if active_video_writer is not None:
            try:
                active_video_writer.finish(wait=True, timeout=3.0)
            except Exception:
                pass
        if embedded_dashboard_server is not None:
            try:
                embedded_dashboard_server.should_exit = True
            except Exception:
                pass
        mqtt_client.stop()
        feedback.close()
        mp_tracker.close()
        sensor_manager.stop()

        if worker_proc is not None:
            try:
                yolo_in_queue.put_nowait(None)
            except Exception:
                pass
            try:
                worker_proc.join(timeout=2.0)
                if worker_proc.is_alive():
                    worker_proc.terminate()
            except Exception:
                pass

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

        if not cfg.headless_mode:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        gc.collect()
        logger.info("PuffGuard temiz sekilde kapatildi.")


if __name__ == "__main__":
    mproc.freeze_support()
    main()
