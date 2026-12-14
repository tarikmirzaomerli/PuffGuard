"""Modular sensor interface for PuffGuard.

Provides a non-blocking sensor abstraction for Raspberry Pi 5 hardware sensors
(ADS1115 I2C ADC + MQ-2/MQ-135 analog gas/smoke sensor + GPIO 4 DHT22) while
remaining safely importable and crash-proof on non-Pi / Windows systems.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from config import (
    ADS1115_I2C_ADDRESS,
    DHT22_GPIO_PIN,
    ENABLE_HARDWARE_SENSORS,
    MQ_ADS_CHANNEL,
    MQ_CALIBRATION_SECONDS,
    MQ_DYNAMIC_DELTA_VOLT,
    MQ_MAX_THRESHOLD_VOLT,
    MQ_MIN_THRESHOLD_VOLT,
    MQ_SMOKE_VOLTAGE_THRESHOLD,
    SENSOR_POLL_INTERVAL_SEC,
)

logger = logging.getLogger("puffguard.sensors")


@dataclass(frozen=True)
class SensorReading:
    """Immutable snapshot of environmental sensor values."""

    timestamp: float = field(default_factory=time.time)
    gas_ppm: float = 0.0
    gas_voltage: Optional[float] = None
    smoke_threshold_voltage: Optional[float] = None
    smoke_detected: bool = False
    temperature_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    source: str = "mock"
    is_mock: bool = True
    healthy: bool = True

    def summary(self) -> str:
        temp_str = f"{self.temperature_c:.1f}C" if self.temperature_c is not None else "N/A"
        hum_str = f"{self.humidity_pct:.1f}%" if self.humidity_pct is not None else "N/A"
        volt_str = f" ({self.gas_voltage:.2f}V)" if self.gas_voltage is not None else ""
        thr_str = f" thr={self.smoke_threshold_voltage:.2f}V" if self.smoke_threshold_voltage is not None else ""
        return (
            f"src={self.source} gas={self.gas_ppm:.1f}ppm{volt_str}{thr_str} "
            f"smoke={self.smoke_detected} temp={temp_str} hum={hum_str}"
        )


class BaseSensorManager(ABC):
    """Abstract base class for background-polled sensor managers."""

    def __init__(self, poll_interval_sec: float = SENSOR_POLL_INTERVAL_SEC) -> None:
        self.poll_interval_sec = max(0.5, float(poll_interval_sec))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: SensorReading = SensorReading()

    @property
    @abstractmethod
    def is_enabled(self) -> bool:
        """Whether real hardware sensors are active."""

    @property
    def is_calibrated(self) -> bool:
        """Whether initial baseline calibration has completed."""
        return True

    def recalibrate(self) -> None:
        """Request sensor recalibration (overridden by hardware managers)."""
        pass

    def start(self) -> None:
        """Start background polling thread if needed."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="PuffGuardSensorThread",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop background polling thread cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def get_latest(self) -> SensorReading:
        """Non-blocking read of the most recent sensor snapshot."""
        with self._lock:
            return self._latest

    def _set_latest(self, reading: SensorReading) -> None:
        with self._lock:
            self._latest = reading

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                reading = self._read_once()
                self._set_latest(reading)
            except Exception as exc:
                logger.warning("Sensor okuma hatasi (kamera dongusu etkilenmedi): %s", exc)
                self._set_latest(
                    SensorReading(
                        timestamp=time.time(),
                        source=self.__class__.__name__,
                        is_mock=not self.is_enabled,
                        healthy=False,
                    )
                )
            self._stop_event.wait(self.poll_interval_sec)

    @abstractmethod
    def _read_once(self) -> SensorReading:
        """Perform a single sensor read inside the background thread."""


class MockSensorManager(BaseSensorManager):
    """Passive sensor manager returning safe dummy data with zero hardware dependencies."""

    def __init__(self, poll_interval_sec: float = 5.0) -> None:
        super().__init__(poll_interval_sec=poll_interval_sec)
        self._latest = SensorReading(
            timestamp=time.time(),
            gas_ppm=0.0,
            gas_voltage=None,
            smoke_detected=False,
            temperature_c=None,
            humidity_pct=None,
            source="mock",
            is_mock=True,
            healthy=True,
        )

    @property
    def is_enabled(self) -> bool:
        return False

    def start(self) -> None:
        logger.info("Sensor yoneticisi pasif modda baslatildi (MockSensorManager).")

    def stop(self) -> None:
        pass

    def _read_once(self) -> SensorReading:
        return SensorReading(
            timestamp=time.time(),
            gas_ppm=0.0,
            gas_voltage=None,
            smoke_detected=False,
            temperature_c=None,
            humidity_pct=None,
            source="mock",
            is_mock=True,
            healthy=True,
        )


def _resolve_ads_channel(ads_module: Any, channel: int) -> Any:
    """Resolve ADS1115 channel constant across adafruit-circuitpython-ads1x15 versions."""
    ch = max(0, min(3, int(channel)))
    if hasattr(ads_module, f"P{ch}"):
        return getattr(ads_module, f"P{ch}")
    pin_enum = getattr(ads_module, "Pin", None)
    if pin_enum is not None and hasattr(pin_enum, f"A{ch}"):
        return getattr(pin_enum, f"A{ch}")
    return ch


class RaspberryPiSensorManager(BaseSensorManager):
    """Real Raspberry Pi 5 hardware sensor manager (ADS1115 + MQ-2/MQ-135 + GPIO 4 DHT22).

    Each sensor is initialized and polled in isolated try/except blocks so transient
    DHT22 checksum/timeout RuntimeErrors or missing hardware never crash the monitor.
    """

    def __init__(
        self,
        poll_interval_sec: float = SENSOR_POLL_INTERVAL_SEC,
        ads_i2c_address: int = ADS1115_I2C_ADDRESS,
        mq_ads_channel: int = MQ_ADS_CHANNEL,
        mq_smoke_voltage_threshold: float = MQ_SMOKE_VOLTAGE_THRESHOLD,
        mq_calibration_seconds: float = MQ_CALIBRATION_SECONDS,
        mq_dynamic_delta_volt: float = MQ_DYNAMIC_DELTA_VOLT,
        mq_min_threshold_volt: float = MQ_MIN_THRESHOLD_VOLT,
        mq_max_threshold_volt: float = MQ_MAX_THRESHOLD_VOLT,
        dht22_gpio_pin: int = DHT22_GPIO_PIN,
        log_interval_sec: float = 30.0,
    ) -> None:
        super().__init__(poll_interval_sec=poll_interval_sec)
        self.ads_i2c_address = ads_i2c_address
        self.mq_ads_channel = mq_ads_channel
        self.mq_smoke_voltage_threshold = float(mq_smoke_voltage_threshold)
        self.mq_calibration_seconds = max(0.0, float(mq_calibration_seconds))
        self.mq_dynamic_delta_volt = float(mq_dynamic_delta_volt)
        self.mq_min_threshold_volt = float(mq_min_threshold_volt)
        self.mq_max_threshold_volt = float(mq_max_threshold_volt)
        self.dht22_gpio_pin = int(dht22_gpio_pin)
        self.log_interval_sec = max(2.0, float(log_interval_sec))

        self._i2c: Optional[Any] = None
        self._ads: Optional[Any] = None
        self._mq_channel: Optional[Any] = None
        self._dht_device: Optional[Any] = None
        self._hw_initialized: bool = False

        # Hybrid dynamic MQ baseline calibration state
        self._calibration_start_time: Optional[float] = None
        self._calibration_samples: list[float] = []
        self._baseline_voltage: Optional[float] = None
        self._current_threshold: float = self.mq_smoke_voltage_threshold
        self._is_calibrated: bool = False

        # Last valid values preserved across transient read failures (e.g. DHT22 RuntimeError)
        self._last_gas_voltage: Optional[float] = None
        self._last_gas_ppm: float = 0.0
        self._last_smoke_detected: bool = False
        self._last_temperature_c: Optional[float] = None
        self._last_humidity_pct: Optional[float] = None
        self._has_real_reading: bool = False

        # Logging throttle / change tracking
        self._last_log_time: float = 0.0
        self._last_logged_temp: Optional[float] = None
        self._last_logged_hum: Optional[float] = None
        self._last_logged_volt: Optional[float] = None
        self._last_logged_threshold: Optional[float] = None
        self._last_logged_smoke: Optional[bool] = None

    @property
    def is_enabled(self) -> bool:
        return True

    @property
    def is_calibrated(self) -> bool:
        with self._lock:
            return self._is_calibrated

    def recalibrate(self) -> None:
        """Restart the initial clean-air MQ baseline calibration window safely."""
        with self._lock:
            self._calibration_start_time = None
            self._calibration_samples.clear()
            self._baseline_voltage = None
            self._current_threshold = self.mq_smoke_voltage_threshold
            self._is_calibrated = False
            self._last_logged_threshold = None
        logger.info(
            "MQ yeniden kalibrasyon baslatildi (%.1f sn; gecici esik=%.2fV).",
            self.mq_calibration_seconds,
            self.mq_smoke_voltage_threshold,
        )

    def _init_hardware(self) -> None:
        """Initialize ADS1115 (I2C) and DHT22 (GPIO 4) independently and safely."""
        if self._hw_initialized:
            return
        self._hw_initialized = True

        board_mod: Optional[Any] = None
        try:
            import board as _board

            board_mod = _board
        except Exception as exc:
            logger.warning(
                "Raspberry Pi board modulu yuklenemedi (Windows/desteklenmeyen platform olabilir); "
                "donanim sensorleri pasif calisacak: %s",
                exc,
            )
            return

        # 1. ADS1115 I2C ADC + MQ-2/MQ-135 analog channel
        try:
            import busio
            import adafruit_ads1x15.ads1115 as ADS
            from adafruit_ads1x15.analog_in import AnalogIn

            self._i2c = busio.I2C(board_mod.SCL, board_mod.SDA)
            self._ads = ADS.ADS1115(self._i2c, address=self.ads_i2c_address)
            ads_pin = _resolve_ads_channel(ADS, self.mq_ads_channel)
            self._mq_channel = AnalogIn(self._ads, ads_pin)
            logger.info(
                "ADS1115 hazir (adres=0x%02X, kanal=A%d, duman_esigi=%.2fV).",
                self.ads_i2c_address,
                self.mq_ads_channel,
                self.mq_smoke_voltage_threshold,
            )
        except Exception as exc:
            logger.warning(
                "ADS1115 (0x%02X) baslatilamadi (MQ sensoru pas gecilecek): %s",
                self.ads_i2c_address,
                exc,
            )
            self._mq_channel = None

        # 2. DHT22 on BCM GPIO 4 (use_pulseio=False for Raspberry Pi 5 compatibility)
        try:
            import adafruit_dht

            dht_pin = getattr(board_mod, f"D{self.dht22_gpio_pin}", getattr(board_mod, "D4"))
            self._dht_device = adafruit_dht.DHT22(dht_pin, use_pulseio=False)
            logger.info("DHT22 hazir (GPIO %d, use_pulseio=False).", self.dht22_gpio_pin)
        except Exception as exc:
            logger.warning(
                "DHT22 (GPIO %d) baslatilamadi (sicaklik/nem pas gecilecek): %s",
                self.dht22_gpio_pin,
                exc,
            )
            self._dht_device = None

    def start(self) -> None:
        logger.info(
            "Donanim sensor yoneticisi baslatiliyor (ADS1115=0x%02X A%d, DHT22=GPIO%d, aralik=%.1fs).",
            self.ads_i2c_address,
            self.mq_ads_channel,
            self.dht22_gpio_pin,
            self.poll_interval_sec,
        )
        self._init_hardware()
        super().start()

    def stop(self) -> None:
        super().stop()
        if self._dht_device is not None:
            try:
                self._dht_device.exit()
            except Exception:
                pass
            self._dht_device = None
        if self._i2c is not None:
            try:
                self._i2c.deinit()
            except Exception:
                pass
            self._i2c = None
        self._ads = None
        self._mq_channel = None
        self._hw_initialized = False

    def _maybe_log_reading(self, reading: SensorReading) -> None:
        """Log telemetry cleanly on meaningful changes, smoke transitions, or periodic intervals."""
        if reading.is_mock:
            return

        now = reading.timestamp
        smoke_changed = (
            self._last_logged_smoke is not None and reading.smoke_detected != self._last_logged_smoke
        )
        first_log = self._last_log_time == 0.0
        temp_changed = (
            reading.temperature_c is not None
            and (self._last_logged_temp is None or abs(reading.temperature_c - self._last_logged_temp) >= 0.5)
        )
        hum_changed = (
            reading.humidity_pct is not None
            and (self._last_logged_hum is None or abs(reading.humidity_pct - self._last_logged_hum) >= 2.0)
        )
        volt_changed = (
            reading.gas_voltage is not None
            and (self._last_logged_volt is None or abs(reading.gas_voltage - self._last_logged_volt) >= 0.15)
        )
        threshold_changed = (
            reading.smoke_threshold_voltage is not None
            and (
                self._last_logged_threshold is None
                or abs(reading.smoke_threshold_voltage - self._last_logged_threshold) >= 0.01
            )
        )
        periodic_due = (now - self._last_log_time) >= self.log_interval_sec

        if not (
            first_log
            or smoke_changed
            or temp_changed
            or hum_changed
            or volt_changed
            or threshold_changed
            or periodic_due
        ):
            return

        temp_str = f"{reading.temperature_c:.1f}C" if reading.temperature_c is not None else "N/A"
        hum_str = f"%{reading.humidity_pct:.1f}" if reading.humidity_pct is not None else "N/A"
        volt_str = f"{reading.gas_voltage:.2f}V" if reading.gas_voltage is not None else "N/A"
        thr_val = (
            reading.smoke_threshold_voltage
            if reading.smoke_threshold_voltage is not None
            else self._current_threshold
        )
        smoke_str = "TESPIT EDILDI" if reading.smoke_detected else "YOK"

        log_msg = (
            "Sensor verisi | Sicaklik: %s | Nem: %s | MQ Voltaj: %s | Esik: %.2fV | Gaz: %.1f ppm | Duman: %s"
        )
        if reading.smoke_detected and (smoke_changed or first_log):
            logger.warning(log_msg, temp_str, hum_str, volt_str, thr_val, reading.gas_ppm, smoke_str)
        else:
            logger.info(log_msg, temp_str, hum_str, volt_str, thr_val, reading.gas_ppm, smoke_str)

        self._last_log_time = now
        self._last_logged_temp = reading.temperature_c
        self._last_logged_hum = reading.humidity_pct
        self._last_logged_volt = reading.gas_voltage
        self._last_logged_threshold = thr_val
        self._last_logged_smoke = reading.smoke_detected

    def _update_mq_calibration(self, voltage: float, now_monotonic: float) -> float:
        """Collect initial clean-air samples and lock clamped dynamic threshold once."""
        if not self._is_calibrated:
            if self._calibration_start_time is None:
                self._calibration_start_time = now_monotonic
            self._calibration_samples.append(voltage)

            if (now_monotonic - self._calibration_start_time) >= self.mq_calibration_seconds:
                baseline_voltage = sum(self._calibration_samples) / len(self._calibration_samples)
                dynamic_threshold = min(
                    max(baseline_voltage + self.mq_dynamic_delta_volt, self.mq_min_threshold_volt),
                    self.mq_max_threshold_volt,
                )
                self._baseline_voltage = baseline_voltage
                self._current_threshold = dynamic_threshold
                self._is_calibrated = True
                self._calibration_samples.clear()
                logger.info(
                    "MQ kalibrasyonu tamamlandi | Baz: %.2fV | Dinamik Esik: %.2fV",
                    baseline_voltage,
                    dynamic_threshold,
                )

        return self._current_threshold

    def _read_once(self) -> SensorReading:
        """Read ADS1115 (MQ) and DHT22 independently without ever crashing on transient errors."""
        if not self._hw_initialized:
            self._init_hardware()

        ads_ok = False
        dht_ok = False

        # 1. ADS1115 A0 -> MQ-2 / MQ-135 voltage, dynamic calibration & scaled ppm
        if self._mq_channel is not None:
            try:
                voltage = float(self._mq_channel.voltage)
                current_threshold = self._update_mq_calibration(voltage, time.monotonic())
                gas_ppm = round(voltage * 300.0, 1)
                smoke_detected = voltage >= current_threshold
                self._last_gas_voltage = round(voltage, 3)
                self._last_gas_ppm = gas_ppm
                self._last_smoke_detected = smoke_detected
                ads_ok = True
            except Exception as exc:
                logger.warning("ADS1115 (MQ) okuma hatasi (onceki deger korunuyor): %s", exc)

        # 2. DHT22 (GPIO 4) -> temperature & humidity (preserve previous values on RuntimeError)
        if self._dht_device is not None:
            try:
                temp = self._dht_device.temperature
                hum = self._dht_device.humidity
                if temp is not None:
                    self._last_temperature_c = round(float(temp), 1)
                if hum is not None:
                    self._last_humidity_pct = round(float(hum), 1)
                if temp is not None or hum is not None:
                    dht_ok = True
            except RuntimeError as exc:
                # Transient DHT22 checksum/timeout errors are expected; keep previous valid reading
                logger.debug("DHT22 gecici okuma hatasi (onceki deger korunuyor): %s", exc)
            except Exception as exc:
                logger.warning("DHT22 beklenmeyen okuma hatasi (onceki deger korunuyor): %s", exc)

        if ads_ok or dht_ok:
            self._has_real_reading = True

        if self._has_real_reading:
            reading = SensorReading(
                timestamp=time.time(),
                gas_ppm=self._last_gas_ppm,
                gas_voltage=self._last_gas_voltage,
                smoke_threshold_voltage=self._current_threshold,
                smoke_detected=self._last_smoke_detected,
                temperature_c=self._last_temperature_c,
                humidity_pct=self._last_humidity_pct,
                source="rpi-ads1115+dht22",
                is_mock=False,
                healthy=(ads_ok or dht_ok),
            )
            self._maybe_log_reading(reading)
            return reading

        # Neither hardware sensor initialized/read successfully yet (e.g. non-Pi dev machine)
        return SensorReading(
            timestamp=time.time(),
            gas_ppm=0.0,
            gas_voltage=None,
            smoke_threshold_voltage=self._current_threshold,
            smoke_detected=False,
            temperature_c=None,
            humidity_pct=None,
            source="rpi-sensors-unavailable",
            is_mock=True,
            healthy=False,
        )


def create_sensor_manager(
    enable_hardware: bool = ENABLE_HARDWARE_SENSORS,
    poll_interval_sec: float = SENSOR_POLL_INTERVAL_SEC,
    ads_i2c_address: int = ADS1115_I2C_ADDRESS,
    mq_ads_channel: int = MQ_ADS_CHANNEL,
    mq_smoke_voltage_threshold: float = MQ_SMOKE_VOLTAGE_THRESHOLD,
    mq_calibration_seconds: float = MQ_CALIBRATION_SECONDS,
    mq_dynamic_delta_volt: float = MQ_DYNAMIC_DELTA_VOLT,
    mq_min_threshold_volt: float = MQ_MIN_THRESHOLD_VOLT,
    mq_max_threshold_volt: float = MQ_MAX_THRESHOLD_VOLT,
    dht22_gpio_pin: int = DHT22_GPIO_PIN,
) -> BaseSensorManager:
    """Factory returning either the Raspberry Pi hardware manager or passive MockSensorManager."""
    if enable_hardware:
        return RaspberryPiSensorManager(
            poll_interval_sec=poll_interval_sec,
            ads_i2c_address=ads_i2c_address,
            mq_ads_channel=mq_ads_channel,
            mq_smoke_voltage_threshold=mq_smoke_voltage_threshold,
            mq_calibration_seconds=mq_calibration_seconds,
            mq_dynamic_delta_volt=mq_dynamic_delta_volt,
            mq_min_threshold_volt=mq_min_threshold_volt,
            mq_max_threshold_volt=mq_max_threshold_volt,
            dht22_gpio_pin=dht22_gpio_pin,
        )
    return MockSensorManager(poll_interval_sec=poll_interval_sec)
