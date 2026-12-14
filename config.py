"""Cross-platform configuration for PuffGuard (Windows Desktop & Raspberry Pi 5 Headless)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Platform detection
IS_WINDOWS: bool = sys.platform == "win32"
IS_LINUX: bool = sys.platform.startswith("linux")
IS_MACOS: bool = sys.platform == "darwin"

# Base paths (strictly relative to project root via pathlib)
PROJECT_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = PROJECT_DIR / "cigarettes-foto"
LOG_FILE: Path = PROJECT_DIR / "puffguard.log"


def _parse_bool_env(name: str, default: bool) -> bool:
    """Parse boolean environment variable safely."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_headless_mode() -> bool:
    """Default to headless on Linux/Raspberry Pi and GUI on Windows."""
    if IS_LINUX:
        return True
    if IS_WINDOWS:
        return False
    # macOS or other POSIX without DISPLAY
    return not bool(os.environ.get("DISPLAY"))


# Default runtime mode: Linux -> True (headless), Windows -> False (GUI)
HEADLESS_MODE: bool = _parse_bool_env("PUFFGUARD_HEADLESS", _default_headless_mode())

# SD card / disk protection (FIFO recording rotation)
MAX_RECORDINGS_MB: int = int(os.environ.get("PUFFGUARD_MAX_RECORDINGS_MB", "1024"))
MAX_RECORDINGS_COUNT: int = int(os.environ.get("PUFFGUARD_MAX_RECORDINGS_COUNT", "250"))
MIN_FREE_DISK_MB: int = int(os.environ.get("PUFFGUARD_MIN_FREE_DISK_MB", "1500"))

# Log rotation settings (puffguard.log)
LOG_MAX_BYTES: int = 5 * 1024 * 1024  # 5 MB per log file
LOG_BACKUP_COUNT: int = 3

# Hardware sensors (Raspberry Pi 5: ADS1115 I2C ADC + MQ-2/MQ-135 + GPIO 4 DHT22)
ENABLE_HARDWARE_SENSORS: bool = _parse_bool_env("PUFFGUARD_ENABLE_SENSORS", True)
SENSOR_POLL_INTERVAL_SEC: float = float(os.environ.get("PUFFGUARD_SENSOR_POLL_SEC", "2.0"))
ADS1115_I2C_ADDRESS: int = int(os.environ.get("PUFFGUARD_ADS1115_ADDR", "0x48"), 0)
MQ_ADS_CHANNEL: int = int(os.environ.get("PUFFGUARD_MQ_ADS_CHANNEL", "0"))
MQ_CALIBRATION_SECONDS: float = float(os.environ.get("PUFFGUARD_MQ_CALIBRATION_SEC", "15.0"))
MQ_DYNAMIC_DELTA_VOLT: float = float(os.environ.get("PUFFGUARD_MQ_DYNAMIC_DELTA_VOLT", "0.35"))
MQ_MIN_THRESHOLD_VOLT: float = float(os.environ.get("PUFFGUARD_MQ_MIN_THRESHOLD_VOLT", "0.85"))
MQ_MAX_THRESHOLD_VOLT: float = float(os.environ.get("PUFFGUARD_MQ_MAX_THRESHOLD_VOLT", "1.15"))
MQ_SMOKE_VOLTAGE_THRESHOLD: float = float(os.environ.get("PUFFGUARD_MQ_VOLTAGE_THRESHOLD", "0.95"))
DHT22_GPIO_PIN: int = int(os.environ.get("PUFFGUARD_DHT22_GPIO_PIN", "4"))


@dataclass
class PuffGuardConfig:
    """Centralized runtime settings for PuffGuard."""

    # Runtime / Platform
    headless_mode: bool = HEADLESS_MODE
    project_dir: Path = PROJECT_DIR
    output_dir: Path = OUTPUT_DIR
    log_file: Path = LOG_FILE

    # CPU & Threading (tuned for Raspberry Pi 5 ARM64 4-core Cortex-A76)
    max_cpu_threads: int = 2
    worker_cpu_threads: int = 1
    lower_process_priority: bool = True

    # Camera settings (V4L2 on Linux, default backend on Windows; no CAP_DSHOW)
    camera_index: int = int(os.environ.get("PUFFGUARD_CAMERA_INDEX", "0"))
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 18  # Stable 15-20 FPS range for low Pi 5 CPU usage
    camera_reconnect_delay_sec: float = 2.0
    camera_max_consecutive_failures: int = 5
    # Picamera2 "RGB888" yields memory-ordered [B, G, R] matching OpenCV/Ultralytics BGR.
    # Set PUFFGUARD_PICAMERA2_SWAP_RB=1 only if a custom sensor/ISP format outputs RGB.
    picamera2_swap_rb: bool = _parse_bool_env("PUFFGUARD_PICAMERA2_SWAP_RB", False)

    # Frame skipping & AI cadence
    ai_frame_skip: int = 3       # Run MediaPipe FaceMesh + Hands every 3rd frame (~6 Hz at 18 FPS)
    yolo_frame_skip: int = 2     # Throttle YOLO dispatch while mouth-trigger is active
    yolo_input_size: int = 320
    yolo_confidence: float = 0.50
    min_yolo_conf: float = 0.50  # Hard minimum YOLOv8 confidence required to confirm smoking
    yolo_buffer_window_sec: float = 3.0
    allowed_classes: tuple[str, ...] = ("cigarette", "vape", "e-cigarette")

    # Model priority order (NCNN dir -> ONNX -> PyTorch fallback)
    model_candidates: tuple[str, ...] = (
        "best_ncnn_model",
        "best.onnx",
        "best.pt",
    )

    # Ring buffer & evidence recording (memory-friendly JPEG compressed deque)
    ring_buffer_seconds: int = 10
    post_event_seconds: int = 5
    jpeg_quality: int = 70

    # SD card protection (FIFO recording rotation)
    max_recordings_mb: int = MAX_RECORDINGS_MB
    max_recordings_count: int = MAX_RECORDINGS_COUNT
    min_free_disk_mb: int = MIN_FREE_DISK_MB

    # Log rotation
    log_max_bytes: int = LOG_MAX_BYTES
    log_backup_count: int = LOG_BACKUP_COUNT

    # Smoking confirmation & cooldown
    # Counts REAL consecutive positive YOLOv8 inferences (>= min_yolo_conf), never empty/stale frames
    required_consecutive_frames: int = 3
    detection_stale_timeout_sec: float = 1.5
    cigarette_cooldown_sec: float = 900.0      # 15 minutes

    # Drowsiness (EAR) detection
    ear_threshold: float = 0.20
    sleep_duration_req_sec: float = 60.0       # Continuous 1 minute
    sleep_cooldown_sec: float = 120.0          # 2 minutes

    # Camera obstruction / loss detection
    block_duration_req_sec: float = 60.0       # Continuous 1 minute
    security_cooldown_sec: float = 120.0       # 2 minutes
    brightness_obstruction_threshold: float = 22.0
    edge_count_threshold: int = 150

    # Notifications & TTS
    enable_tts: bool = _parse_bool_env("PUFFGUARD_ENABLE_TTS", True)
    tts_rate: int = 160
    enable_desktop_notifications: bool = not HEADLESS_MODE
    headless_heartbeat_sec: float = 60.0       # Periodic health log interval in headless mode

    # Hardware sensors (ADS1115 I2C ADC + MQ-2/MQ-135 + GPIO 4 DHT22)
    enable_hardware_sensors: bool = ENABLE_HARDWARE_SENSORS
    sensor_poll_interval_sec: float = SENSOR_POLL_INTERVAL_SEC
    ads1115_i2c_address: int = ADS1115_I2C_ADDRESS
    mq_ads_channel: int = MQ_ADS_CHANNEL
    mq_calibration_seconds: float = MQ_CALIBRATION_SECONDS
    mq_dynamic_delta_volt: float = MQ_DYNAMIC_DELTA_VOLT
    mq_min_threshold_volt: float = MQ_MIN_THRESHOLD_VOLT
    mq_max_threshold_volt: float = MQ_MAX_THRESHOLD_VOLT
    mq_smoke_voltage_threshold: float = MQ_SMOKE_VOLTAGE_THRESHOLD
    dht22_gpio_pin: int = DHT22_GPIO_PIN

    @property
    def ring_buffer_maxlen(self) -> int:
        return max(30, int(self.target_fps * self.ring_buffer_seconds))

    @property
    def post_event_frames_required(self) -> int:
        return max(15, int(self.target_fps * self.post_event_seconds))

    @property
    def target_frame_interval(self) -> float:
        return 1.0 / max(1, self.target_fps)


def resolve_model_candidates(project_dir: Path, candidates: tuple[str, ...] | None = None) -> list[Path]:
    """Return existing model paths in priority order (NCNN -> ONNX -> PT)."""
    names = candidates or PuffGuardConfig.model_candidates
    found: list[Path] = []

    for name in names:
        candidate = project_dir / name
        if candidate.is_dir():
            # Valid Ultralytics NCNN export directory contains .param and .bin files
            has_param = any(candidate.glob("*.param"))
            has_bin = any(candidate.glob("*.bin"))
            if has_param and has_bin:
                found.append(candidate)
        elif candidate.is_file():
            found.append(candidate)

    return found
