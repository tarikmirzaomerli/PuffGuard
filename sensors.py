"""Modular sensor interface for PuffGuard.

Provides a non-blocking sensor abstraction so future Raspberry Pi GPIO/I2C
gas, smoke, or temperature sensors (e.g., MQ-2, SGP30, BME280) can be attached
without blocking the main camera pipeline.

By default, MockSensorManager is used and returns safe dummy telemetry.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("puffguard.sensors")


@dataclass(frozen=True)
class SensorReading:
    """Immutable snapshot of environmental sensor values."""

    timestamp: float = field(default_factory=time.time)
    gas_ppm: float = 0.0
    smoke_detected: bool = False
    temperature_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    source: str = "mock"
    is_mock: bool = True
    healthy: bool = True

    def summary(self) -> str:
        temp_str = f"{self.temperature_c:.1f}C" if self.temperature_c is not None else "N/A"
        hum_str = f"{self.humidity_pct:.0f}%" if self.humidity_pct is not None else "N/A"
        return (
            f"src={self.source} gas={self.gas_ppm:.1f}ppm "
            f"smoke={self.smoke_detected} temp={temp_str} hum={hum_str}"
        )


class BaseSensorManager(ABC):
    """Abstract base class for background-polled sensor managers."""

    def __init__(self, poll_interval_sec: float = 2.0) -> None:
        self.poll_interval_sec = max(0.2, float(poll_interval_sec))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: SensorReading = SensorReading()

    @property
    @abstractmethod
    def is_enabled(self) -> bool:
        """Whether real hardware sensors are active."""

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
    """Default passive sensor manager returning safe dummy data with zero hardware dependencies."""

    def __init__(self, poll_interval_sec: float = 5.0) -> None:
        super().__init__(poll_interval_sec=poll_interval_sec)
        self._latest = SensorReading(
            timestamp=time.time(),
            gas_ppm=0.0,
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
        # Passive mock needs no active background polling thread
        logger.info("Sensor yoneticisi pasif modda baslatildi (MockSensorManager).")

    def stop(self) -> None:
        pass

    def _read_once(self) -> SensorReading:
        return SensorReading(
            timestamp=time.time(),
            gas_ppm=0.0,
            smoke_detected=False,
            temperature_c=None,
            humidity_pct=None,
            source="mock",
            is_mock=True,
            healthy=True,
        )


class RaspberryPiSensorManager(BaseSensorManager):
    """Template for future Raspberry Pi 5 GPIO/I2C gas/smoke/temperature sensors.

    Replace `_read_once()` with actual `smbus2` / `gpiod` / `adafruit-circuitpython`
    reads when physical sensors (e.g., MQ-2 via ADC, SGP30, BME280) are connected.
    """

    def __init__(self, poll_interval_sec: float = 2.0, i2c_bus: int = 1) -> None:
        super().__init__(poll_interval_sec=poll_interval_sec)
        self.i2c_bus = i2c_bus

    @property
    def is_enabled(self) -> bool:
        return True

    def start(self) -> None:
        logger.info(
            "Donanim sensor yoneticisi baslatiliyor (I2C bus=%s, aralik=%.1fs).",
            self.i2c_bus,
            self.poll_interval_sec,
        )
        super().start()

    def _read_once(self) -> SensorReading:
        # Placeholder for future I2C/GPIO sensor implementation.
        # Kept safe so enabling hardware flag without attached hardware never crashes.
        return SensorReading(
            timestamp=time.time(),
            gas_ppm=0.0,
            smoke_detected=False,
            temperature_c=None,
            humidity_pct=None,
            source=f"rpi-i2c-{self.i2c_bus}-placeholder",
            is_mock=True,
            healthy=True,
        )


def create_sensor_manager(
    enable_hardware: bool = False,
    poll_interval_sec: float = 2.0,
) -> BaseSensorManager:
    """Factory returning either the passive MockSensorManager or hardware manager."""
    if enable_hardware:
        return RaspberryPiSensorManager(poll_interval_sec=poll_interval_sec)
    return MockSensorManager(poll_interval_sec=poll_interval_sec)
