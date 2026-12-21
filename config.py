"""Cross-platform configuration for PuffGuard (Windows Desktop & Raspberry Pi 5 Headless)."""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# Base paths (strictly relative to project root via pathlib)
PROJECT_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = PROJECT_DIR / "cigarettes-foto"
LOG_FILE: Path = PROJECT_DIR / "puffguard.log"
DASHBOARD_DIR: Path = PROJECT_DIR / "dashboard"
DASHBOARD_EVIDENCE_DIR: Path = DASHBOARD_DIR / "evidence"
LLM_TEST_LOG_FILE: Path = DASHBOARD_DIR / "llm_test_logs.json"

# Load environment variables from `.env` (never hardcode API keys in source files)
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_DIR / ".env", override=False)
except Exception:
    pass

# Platform detection
IS_WINDOWS: bool = sys.platform == "win32"
IS_LINUX: bool = sys.platform.startswith("linux")
IS_MACOS: bool = sys.platform == "darwin"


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
    return not bool(os.environ.get("DISPLAY"))


# Default runtime mode: Linux -> True (headless), Windows -> False (GUI)
HEADLESS_MODE: bool = _parse_bool_env("PUFFGUARD_HEADLESS", _default_headless_mode())


def _default_live_frame_path() -> Path:
    """Use RAM-backed /dev/shm on Linux/Raspberry Pi 5 (zero SD wear), temp dir on Windows."""
    if IS_LINUX and Path("/dev/shm").is_dir():
        return Path("/dev/shm/puffguard_live.jpg")
    return Path(tempfile.gettempdir()) / "puffguard_live.jpg"


# Single-camera-owner shared live preview frame (written atomically by main.py, served as MJPEG by dashboard)
LIVE_FRAME_PATH: Path = Path(os.environ.get("PUFFGUARD_LIVE_FRAME_PATH", str(_default_live_frame_path())))
LIVE_STREAM_MAX_FPS: float = float(os.environ.get("PUFFGUARD_LIVE_STREAM_FPS", "8.0"))
LIVE_STREAM_JPEG_QUALITY: int = int(os.environ.get("PUFFGUARD_LIVE_JPEG_QUALITY", "60"))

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

# Local actuator feedback (Raspberry Pi 5 GPIO: Passive PWM Buzzer + Common-Cathode RGB LED)
ENABLE_LOCAL_FEEDBACK: bool = _parse_bool_env("PUFFGUARD_ENABLE_LOCAL_FEEDBACK", True)
BUZZER_PIN: int = int(os.environ.get("PUFFGUARD_BUZZER_PIN", "25"))       # Passive PWM Buzzer (GPIO 25)
BUZZER_PWM_FREQUENCY: int = int(os.environ.get("PUFFGUARD_BUZZER_FREQ", "2000"))
RGB_RED_PIN: int = int(os.environ.get("PUFFGUARD_RGB_RED_PIN", "11"))     # Common Cathode (active_high=True)
RGB_GREEN_PIN: int = int(os.environ.get("PUFFGUARD_RGB_GREEN_PIN", "7"))  # Common Cathode (active_high=True)
RGB_BLUE_PIN: int = int(os.environ.get("PUFFGUARD_RGB_BLUE_PIN", "8"))    # Common Cathode (active_high=True)

# MQTT & Hybrid Local/Hotspot/Cloud Transport (loaded from `.env`)
ENABLE_MQTT: bool = _parse_bool_env("PUFFGUARD_ENABLE_MQTT", True)
MQTT_BROKER_HOST: str = os.environ.get("MQTT_BROKER_HOST", "broker.emqx.io")
MQTT_BROKER_PORT: int = int(os.environ.get("MQTT_BROKER_PORT", "1883"))
MQTT_TOPIC_PREFIX: str = os.environ.get("MQTT_TOPIC_PREFIX", "puffguard/tarikmirza_cabin01").rstrip("/")
MQTT_TELEMETRY_INTERVAL_SEC: float = float(os.environ.get("PUFFGUARD_MQTT_TELEMETRY_SEC", "3.0"))

# PC / Embedded Pi Web Dashboard & LLM Configuration (loaded strictly from `.env`)
ENABLE_EMBEDDED_DASHBOARD: bool = _parse_bool_env("PUFFGUARD_ENABLE_DASHBOARD", True)
DASHBOARD_PORT: int = int(os.environ.get("DASHBOARD_PORT", "8000"))
LLM_PROVIDER: str = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()
LLM_API_KEY: str = os.environ.get("LLM_API_KEY", "").strip()
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gemini-2.5-flash").strip()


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

    # Camera settings (V4L2/Picamera2 on Linux, default backend on Windows)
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
    yolo_frame_skip: int = 3     # Run YOLOv8 every 3rd frame (frame_counter % 3 == 0); preserve last result in between
    yolo_input_size: int = 320
    yolo_confidence: float = 0.52         # Worker floor (matches face/hand context threshold)
    min_yolo_conf: float = 0.62           # Base cigarette/smoke confidence threshold
    context_yolo_conf: float = 0.52       # Lowered threshold when face or hand is present
    no_context_yolo_conf: float = 0.72    # Strict threshold when neither face nor hand is detected
    yolo_buffer_window_sec: float = 3.0
    allowed_classes: tuple[str, ...] = ("cigarette", "smoke")

    # Bounding-box geometry filters (reject tiny noise specks & non-cigarette background shapes)
    min_box_area_px: int = 250
    max_cigarette_area_ratio: float = 0.25
    min_cigarette_aspect_ratio: float = 1.20
    max_cigarette_aspect_ratio: float = 10.0

    # Temporal debounce (never trigger on a single frame)
    debounce_window_size: int = 5         # Sliding window of last 5 YOLO inferences
    debounce_min_hits: int = 3            # Require >= 3 consecutive hits in face/mouth ROI
    hand_mouth_min_consecutive: int = 2   # Require >= 2 consecutive hits when hand+mouth corroborated
    no_context_min_consecutive: int = 5   # Fallback only if MediaPipe is completely disabled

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
    # Counts REAL consecutive positive YOLOv8 inferences (2-3 hits in face region; never 1-frame glitch)
    required_consecutive_frames: int = 3
    detection_stale_timeout_sec: float = 1.5
    cigarette_cooldown_sec: float = 900.0      # 15 minutes

    # Drowsiness (EAR) detection
    ear_threshold: float = 0.20
    sleep_duration_req_sec: float = 60.0       # Continuous 1 minute
    sleep_cooldown_sec: float = 120.0          # 2 minutes

    # Camera obstruction / loss detection
    block_duration_req_sec: float = float(os.environ.get("PUFFGUARD_BLOCK_DURATION_SEC", "10.0"))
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

    # Local hardware feedback (Passive PWM Buzzer + Common-Cathode RGB LED)
    enable_local_feedback: bool = ENABLE_LOCAL_FEEDBACK
    buzzer_pin: int = BUZZER_PIN
    buzzer_pwm_frequency: int = BUZZER_PWM_FREQUENCY
    rgb_red_pin: int = RGB_RED_PIN
    rgb_green_pin: int = RGB_GREEN_PIN
    rgb_blue_pin: int = RGB_BLUE_PIN

    # MQTT & Dashboard transport
    enable_mqtt: bool = ENABLE_MQTT
    mqtt_broker_host: str = MQTT_BROKER_HOST
    mqtt_broker_port: int = MQTT_BROKER_PORT
    mqtt_topic_prefix: str = MQTT_TOPIC_PREFIX
    mqtt_telemetry_interval_sec: float = MQTT_TELEMETRY_INTERVAL_SEC
    enable_embedded_dashboard: bool = ENABLE_EMBEDDED_DASHBOARD
    dashboard_port: int = DASHBOARD_PORT

    # Shared live MJPEG frame (single camera owner: main.py writes atomically, dashboard streams)
    live_frame_path: Path = LIVE_FRAME_PATH
    live_stream_max_fps: float = LIVE_STREAM_MAX_FPS
    live_stream_jpeg_quality: int = LIVE_STREAM_JPEG_QUALITY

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
            has_param = any(candidate.glob("*.param"))
            has_bin = any(candidate.glob("*.bin"))
            if has_param and has_bin:
                found.append(candidate)
        elif candidate.is_file():
            found.append(candidate)

    return found
