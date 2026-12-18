"""Interfaces for the hardware around the camera on a test rig.

A typical Pi camera test rig has more than the camera: an LED panel to light
the target, a motor that moves the lens or the target, a push button or
external trigger, and a temperature sensor because sensor noise rises with
heat. Each piece has an abstract interface here and a mock implementation in
:mod:`picamtest.hardware.mock`.
"""

from __future__ import annotations

import abc
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class DeviceState(str, Enum):
    DISCONNECTED = "disconnected"
    READY = "ready"
    BUSY = "busy"
    FAULT = "fault"


class HardwareError(RuntimeError):
    """Raised when a device is used in the wrong state or reports a fault."""


@dataclass
class SelfTestResult:
    device: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"device": self.device, "passed": self.passed, "details": self.details}


class Device(abc.ABC):
    """Common lifecycle for every device on the rig."""

    kind = "device"

    def __init__(self, name: str) -> None:
        self.name = name
        self._state = DeviceState.DISCONNECTED
        self._lock = threading.RLock()
        self._fault: str | None = None

    @property
    def state(self) -> DeviceState:
        return self._state

    def connect(self) -> None:
        with self._lock:
            self._on_connect()
            self._state = DeviceState.READY
            self._fault = None

    def disconnect(self) -> None:
        with self._lock:
            self._on_disconnect()
            self._state = DeviceState.DISCONNECTED

    def _on_connect(self) -> None:
        """Hook for subclasses."""

    def _on_disconnect(self) -> None:
        """Hook for subclasses."""

    def require_ready(self) -> None:
        if self._state is DeviceState.DISCONNECTED:
            raise HardwareError(f"{self.name} is not connected")
        if self._state is DeviceState.FAULT:
            raise HardwareError(f"{self.name} is in fault state: {self._fault}")

    def set_fault(self, reason: str) -> None:
        with self._lock:
            self._state = DeviceState.FAULT
            self._fault = reason

    def clear_fault(self) -> None:
        with self._lock:
            if self._state is DeviceState.FAULT:
                self._state = DeviceState.READY
                self._fault = None

    def status(self) -> dict[str, Any]:
        info = {"name": self.name, "kind": self.kind, "state": self._state.value}
        if self._fault:
            info["fault"] = self._fault
        info.update(self._extra_status())
        return info

    def _extra_status(self) -> dict[str, Any]:
        return {}

    @abc.abstractmethod
    def self_test(self) -> SelfTestResult:
        """Exercise the device and report whether it behaves."""


class Illuminator(Device):
    """Dimmable light source used to light the test target."""

    kind = "illuminator"

    @abc.abstractmethod
    def set_level(self, level: float) -> None:
        """Set brightness in [0, 1]."""

    @property
    @abc.abstractmethod
    def level(self) -> float: ...

    def on(self) -> None:
        self.set_level(1.0)

    def off(self) -> None:
        self.set_level(0.0)


class FocusMotor(Device):
    """Stepper that drives the lens; positions are in dioptres."""

    kind = "focus_motor"

    @abc.abstractmethod
    def move_to(self, position: float) -> float:
        """Move and return the position actually reached."""

    @abc.abstractmethod
    def home(self) -> None: ...

    @property
    @abc.abstractmethod
    def position(self) -> float: ...


class TriggerInput(Device):
    """Digital input such as a push button or an external trigger line."""

    kind = "trigger"

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._callbacks: list[Callable[[float], None]] = []

    def on_trigger(self, callback: Callable[[float], None]) -> None:
        self._callbacks.append(callback)

    def _fire(self) -> None:
        stamp = time.time()
        for cb in list(self._callbacks):
            cb(stamp)

    @abc.abstractmethod
    def wait(self, timeout: float) -> bool:
        """Block until triggered or until ``timeout`` seconds pass."""


class TemperatureSensor(Device):
    """Board or sensor temperature probe."""

    kind = "temperature"

    @abc.abstractmethod
    def read_celsius(self) -> float: ...
