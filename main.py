"""Entry point for PuffGuard (Windows GUI & Raspberry Pi 5 Headless)."""

from __future__ import annotations

import argparse
import multiprocessing as mproc

from config import PuffGuardConfig
from face_and_hands_tracker import main
from hardware_feedback import HardwareFeedback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PuffGuard - Smoking, Drowsiness & Camera Obstruction Detector"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--headless",
        action="store_true",
        help="Force headless mode (no OpenCV GUI windows; default on Linux).",
    )
    mode_group.add_argument(
        "--gui",
        action="store_true",
        help="Force GUI mode (OpenCV preview window; default on Windows).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Camera device index (default: 0 -> /dev/video0 on Linux).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Target capture/processing FPS (recommended 15-20 on Raspberry Pi 5).",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable local pyttsx3 voice alerts.",
    )
    sensor_group = parser.add_mutually_exclusive_group()
    sensor_group.add_argument(
        "--enable-sensors",
        action="store_true",
        help="Enable Raspberry Pi hardware sensors (ADS1115 + MQ + DHT22; default per config.py).",
    )
    sensor_group.add_argument(
        "--disable-sensors",
        action="store_true",
        help="Force passive MockSensorManager instead of hardware sensors.",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable embedded Web Dashboard server on port 8000.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    mproc.freeze_support()
    args = parse_args()

    cfg = PuffGuardConfig()
    if args.headless:
        cfg.headless_mode = True
        cfg.enable_desktop_notifications = False
    elif args.gui:
        cfg.headless_mode = False
        cfg.enable_desktop_notifications = True

    if args.camera is not None:
        cfg.camera_index = args.camera
    if args.fps is not None:
        cfg.target_fps = max(5, min(30, args.fps))
    if args.no_tts:
        cfg.enable_tts = False
    if args.enable_sensors:
        cfg.enable_hardware_sensors = True
    elif args.disable_sensors:
        cfg.enable_hardware_sensors = False
    if args.no_dashboard:
        cfg.enable_embedded_dashboard = False

    feedback = HardwareFeedback(
        enabled=cfg.enable_local_feedback,
        buzzer_pin=cfg.buzzer_pin,
        red_pin=cfg.rgb_red_pin,
        green_pin=cfg.rgb_green_pin,
        blue_pin=cfg.rgb_blue_pin,
        buzzer_frequency=cfg.buzzer_pwm_frequency,
        play_startup_beep=True,
    )
    feedback.set_clean()

    main(cfg, feedback=feedback)
