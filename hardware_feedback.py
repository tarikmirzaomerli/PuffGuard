"""Local GPIO actuator feedback for PuffGuard on Raspberry Pi 5.

Controls a Passive PWM Buzzer (BCM GPIO 25, 2000 Hz via `PWMOutputDevice`) and
Common-Cathode RGB LEDs (R=11, G=7, B=8, `active_high=True`) using `gpiozero`.
Strictly rule-based (LLM never directly drives actuators).
Falls back silently to no-op mode when running on Windows or systems without GPIO.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from config import (
    BUZZER_PIN,
    BUZZER_PWM_FREQUENCY,
    ENABLE_LOCAL_FEEDBACK,
    RGB_BLUE_PIN,
    RGB_GREEN_PIN,
    RGB_RED_PIN,
)

try:
    from gpiozero import LED, PWMOutputDevice
except Exception:
    LED = None
    PWMOutputDevice = None

logger = logging.getLogger("puffguard.hardware_feedback")


class HardwareFeedbackController:
    """Thread-safe, rule-based local feedback controller for RGB LED and Passive PWM Buzzer."""

    BUZZER_DUTY_CYCLE = 0.5

    def __init__(
        self,
        enabled: bool = ENABLE_LOCAL_FEEDBACK,
        buzzer_pin: int = BUZZER_PIN,
        red_pin: int = RGB_RED_PIN,
        green_pin: int = RGB_GREEN_PIN,
        blue_pin: int = RGB_BLUE_PIN,
        buzzer_frequency: int = BUZZER_PWM_FREQUENCY,
        play_startup_beep: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.buzzer_pin = int(buzzer_pin)
        self.red_pin = int(red_pin)
        self.green_pin = int(green_pin)
        self.blue_pin = int(blue_pin)
        self.buzzer_frequency = int(buzzer_frequency)

        self._lock = threading.Lock()
        self._hardware_ready = False
        self._buzzer: Optional[Any] = None
        self._red_led: Optional[Any] = None
        self._green_led: Optional[Any] = None
        self._blue_led: Optional[Any] = None

        self._base_state: str = "CLEAN"  # "CLEAN" or "calibrating"
        self._current_state: str = "idle"
        self._alert_cancel_event = threading.Event()
        self._alert_thread: Optional[threading.Thread] = None
        self._closed = False

        if not self.enabled:
            logger.info("Yerel GPIO geri bildirim devre disi (ENABLE_LOCAL_FEEDBACK=False).")
            return

        if LED is None or PWMOutputDevice is None:
            logger.info("gpiozero bulunamadi; yerel LED/Buzzer sessiz no-op modunda calisiyor.")
            return

        try:
            # Common-Cathode RGB LEDs (active_high=True)
            self._red_led = LED(self.red_pin, active_high=True)
            self._green_led = LED(self.green_pin, active_high=True)
            self._blue_led = LED(self.blue_pin, active_high=True)

            # Passive PWM Buzzer (duty 0.5 = ON, off()/0 = OFF)
            self._buzzer = PWMOutputDevice(self.buzzer_pin, frequency=self.buzzer_frequency)
            self._all_off_unlocked()
            self._hardware_ready = True
            logger.info(
                "Yerel GPIO geri bildirim hazir | PassivePWM Buzzer=GPIO%d(%dHz) | RGB=(R:%d,G:%d,B:%d, active_high=True)",
                self.buzzer_pin,
                self.buzzer_frequency,
                self.red_pin,
                self.green_pin,
                self.blue_pin,
            )
            if play_startup_beep:
                self.startup_beep()
        except Exception as exc:
            logger.info(
                "GPIO baslatilamadi (PC veya erisimsiz ortam); sessiz no-op moduna gecildi: %s",
                exc,
            )
            self._close_devices_unlocked()

    @property
    def is_hardware_ready(self) -> bool:
        return self._hardware_ready

    @property
    def current_state(self) -> str:
        with self._lock:
            return self._current_state

    def _safe_call(self, device: Optional[Any], method_name: str, *args: Any, **kwargs: Any) -> None:
        if device is None:
            return
        try:
            getattr(device, method_name)(*args, **kwargs)
        except Exception as exc:
            logger.debug("GPIO cihaz cagrisi basarisiz (%s): %s", method_name, exc)

    def _buzzer_on_unlocked(self) -> None:
        if self._buzzer is None:
            return
        try:
            self._buzzer.value = self.BUZZER_DUTY_CYCLE
        except Exception as exc:
            logger.debug("PWM buzzer acma hatasi: %s", exc)

    def _buzzer_off_unlocked(self) -> None:
        if self._buzzer is None:
            return
        try:
            self._buzzer.off()
        except Exception:
            try:
                self._buzzer.value = 0
            except Exception as exc:
                logger.debug("PWM buzzer kapatma hatasi: %s", exc)

    def _all_off_unlocked(self) -> None:
        self._safe_call(self._red_led, "off")
        self._safe_call(self._green_led, "off")
        self._safe_call(self._blue_led, "off")
        self._buzzer_off_unlocked()

    def _close_devices_unlocked(self) -> None:
        self._hardware_ready = False
        self._all_off_unlocked()
        for attr in ("_buzzer", "_red_led", "_green_led", "_blue_led"):
            dev = getattr(self, attr, None)
            setattr(self, attr, None)
            if dev is not None:
                try:
                    if attr == "_buzzer":
                        try:
                            dev.off()
                        except Exception:
                            dev.value = 0
                    dev.close()
                except Exception:
                    pass

    def startup_beep(self, duration_sec: float = 0.15) -> None:
        """Emit a short confirmation beep synchronously on startup so subsequent LED changes never cut it off."""
        if not self._hardware_ready or self._closed:
            return
        try:
            self._buzzer_on_unlocked()
            time.sleep(max(0.05, float(duration_sec)))
        finally:
            self._buzzer_off_unlocked()

    def _apply_base_state_unlocked(self) -> None:
        if self._base_state == "calibrating":
            self._current_state = "calibrating"
            if self._hardware_ready:
                self._safe_call(self._red_led, "off")
                self._safe_call(self._green_led, "off")
                self._buzzer_off_unlocked()
                self._safe_call(self._blue_led, "blink", on_time=0.4, off_time=0.4, background=True)
        else:
            self._current_state = "CLEAN"
            if self._hardware_ready:
                self._safe_call(self._red_led, "off")
                self._safe_call(self._blue_led, "off")
                self._buzzer_off_unlocked()
                self._safe_call(self._green_led, "on")

    def set_calibrating(self) -> None:
        """Blue LED blinks (0.4s on/off), buzzer silent."""
        with self._lock:
            if self._closed:
                return
            self._base_state = "calibrating"
            if self._current_state != "violation":
                self._apply_base_state_unlocked()

    def set_clean(self) -> None:
        """CLEAN state: Steady Green LED, red/blue off, buzzer silent."""
        with self._lock:
            if self._closed:
                return
            self._base_state = "CLEAN"
            if self._current_state != "violation":
                self._apply_base_state_unlocked()

    def set_normal(self) -> None:
        """Alias for set_clean() (steady Green LED, buzzer silent)."""
        self.set_clean()

    def trigger_violation_alert(self, repeats: int = 6) -> None:
        """Fast-blinking Red LED (0.2s) + intermittent PWM buzzer (0.25s on/off x 6), then restore."""
        with self._lock:
            if self._closed:
                return
            self._alert_cancel_event.set()
            prev_thread = self._alert_thread

        if prev_thread is not None and prev_thread.is_alive() and prev_thread is not threading.current_thread():
            prev_thread.join(timeout=1.0)

        with self._lock:
            if self._closed:
                return
            self._alert_cancel_event.clear()
            self._current_state = "violation"
            cancel_evt = self._alert_cancel_event
            count = max(1, int(repeats))

            if self._hardware_ready:
                self._safe_call(self._green_led, "off")
                self._safe_call(self._blue_led, "off")
                self._safe_call(self._red_led, "blink", on_time=0.2, off_time=0.2, background=True)

            def _alert_worker() -> None:
                try:
                    for _ in range(count):
                        if cancel_evt.is_set() or self._closed:
                            break
                        if self._hardware_ready:
                            self._buzzer_on_unlocked()
                        if cancel_evt.wait(0.25):
                            break
                        if self._hardware_ready:
                            self._buzzer_off_unlocked()
                        if cancel_evt.wait(0.25):
                            break
                finally:
                    with self._lock:
                        if self._hardware_ready:
                            self._buzzer_off_unlocked()
                        if not self._closed and self._current_state == "violation":
                            self._apply_base_state_unlocked()

            self._alert_thread = threading.Thread(
                target=_alert_worker,
                name="PuffGuardViolationAlert",
                daemon=True,
            )
            self._alert_thread.start()

    def silence_alarm(self) -> None:
        """Immediately silence active violation alert and restore baseline LED state."""
        with self._lock:
            self._alert_cancel_event.set()
            alert_thread = self._alert_thread
            if self._hardware_ready:
                self._buzzer_off_unlocked()
                self._safe_call(self._red_led, "off")
            if not self._closed:
                self._apply_base_state_unlocked()

        if alert_thread is not None and alert_thread.is_alive() and alert_thread is not threading.current_thread():
            alert_thread.join(timeout=1.0)

        logger.info("Yerel alarm susturuldu; cihaz '%s' durumuna dondu.", self._base_state)

    def close(self) -> None:
        """Stop threads and safely shut down PWM buzzer (value=0/off) and RGB LEDs."""
        with self._lock:
            self._closed = True
            self._alert_cancel_event.set()
            alert_thread = self._alert_thread

        if alert_thread is not None and alert_thread.is_alive() and alert_thread is not threading.current_thread():
            alert_thread.join(timeout=1.5)

        with self._lock:
            self._close_devices_unlocked()
            self._current_state = "closed"


# Public alias for concise imports
HardwareFeedback = HardwareFeedbackController
