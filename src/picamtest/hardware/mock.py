"""Mock implementations of the rig hardware.

The mocks behave like real devices in the ways tests care about: they must be
connected before use, they can be put into a fault state, the focus motor has
travel limits and a step size, and the temperature sensor warms up as the
camera captures frames. Faults can be scheduled with ``fail_next`` so error
paths in the service and web layers can be tested.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

from picamtest.camera.base import Frame
from picamtest.camera.scene import Rendered, Target
from picamtest.camera.simulated import SimulatedCamera
from picamtest.config import CameraConfig
from picamtest.hardware.base import (
    Device,
    DeviceState,
    FocusMotor,
    HardwareError,
    Illuminator,
    SelfTestResult,
    TemperatureSensor,
    TriggerInput,
)


class _FaultInjector:
    """Mixin that lets tests schedule a failure on the next N operations."""

    def __init__(self) -> None:
        self._fail_remaining = 0
        self._fail_reason = "injected fault"

    def fail_next(self, count: int = 1, reason: str = "injected fault") -> None:
        self._fail_remaining = count
        self._fail_reason = reason

    def _maybe_fail(self, device: Device) -> None:
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            raise HardwareError(f"{device.name}: {self._fail_reason}")


class MockIlluminator(Illuminator, _FaultInjector):
    """LED panel with a PWM-style brightness level."""

    def __init__(self, name: str = "led_panel", max_lux: float = 1000.0) -> None:
        Illuminator.__init__(self, name)
        _FaultInjector.__init__(self)
        self.max_lux = max_lux
        self._level = 0.0
        self.history: list[float] = []

    @property
    def level(self) -> float:
        return self._level

    def set_level(self, level: float) -> None:
        self.require_ready()
        if not 0.0 <= level <= 1.0:
            raise HardwareError(f"{self.name}: level must be in [0, 1], got {level}")
        self._maybe_fail(self)
        self._level = float(level)
        self.history.append(self._level)

    def _extra_status(self) -> dict[str, Any]:
        return {"level": self._level, "lux": self._level * self.max_lux}

    def self_test(self) -> SelfTestResult:
        try:
            previous = self._level
            for value in (0.0, 0.5, 1.0):
                self.set_level(value)
                if abs(self._level - value) > 1e-9:
                    return SelfTestResult(self.name, False, {"stuck_at": self._level})
            self.set_level(previous)
        except HardwareError as exc:
            return SelfTestResult(self.name, False, {"error": str(exc)})
        return SelfTestResult(self.name, True, {"levels_tested": [0.0, 0.5, 1.0]})


class MockFocusMotor(FocusMotor, _FaultInjector):
    """Stepper motor with finite resolution and travel limits."""

    def __init__(
        self,
        name: str = "focus_motor",
        min_position: float = 0.0,
        max_position: float = 10.0,
        step: float = 0.05,
    ) -> None:
        FocusMotor.__init__(self, name)
        _FaultInjector.__init__(self)
        if step <= 0 or max_position <= min_position:
            raise ValueError("invalid motor geometry")
        self.min_position = min_position
        self.max_position = max_position
        self.step = step
        self._position = min_position
        self.moves = 0

    @property
    def position(self) -> float:
        return self._position

    def _quantise(self, position: float) -> float:
        steps = round((position - self.min_position) / self.step)
        return round(self.min_position + steps * self.step, 6)

    def move_to(self, position: float) -> float:
        self.require_ready()
        if not self.min_position <= position <= self.max_position:
            raise HardwareError(
                f"{self.name}: position {position} outside [{self.min_position}, {self.max_position}]"
            )
        self._maybe_fail(self)
        self._state = DeviceState.BUSY
        try:
            self._position = self._quantise(position)
            self.moves += 1
        finally:
            self._state = DeviceState.READY
        return self._position

    def home(self) -> None:
        self.move_to(self.min_position)

    def _extra_status(self) -> dict[str, Any]:
        return {"position": self._position, "range": [self.min_position, self.max_position], "step": self.step}

    def self_test(self) -> SelfTestResult:
        try:
            start = self._position
            self.home()
            far = self.move_to(self.max_position)
            self.move_to(start)
        except HardwareError as exc:
            return SelfTestResult(self.name, False, {"error": str(exc)})
        ok = abs(far - self.max_position) <= self.step
        return SelfTestResult(self.name, ok, {"reached": far})


class MockTrigger(TriggerInput):
    """Software-pressable trigger. ``press()`` stands in for the GPIO edge."""

    def __init__(self, name: str = "trigger_button") -> None:
        super().__init__(name)
        self._event = threading.Event()
        self.presses = 0

    def press(self) -> None:
        self.require_ready()
        self.presses += 1
        self._event.set()
        self._fire()

    def wait(self, timeout: float) -> bool:
        self.require_ready()
        fired = self._event.wait(timeout)
        self._event.clear()
        return fired

    def _extra_status(self) -> dict[str, Any]:
        return {"presses": self.presses}

    def self_test(self) -> SelfTestResult:
        try:
            self.press()
            ok = self.wait(0.1)
        except HardwareError as exc:
            return SelfTestResult(self.name, False, {"error": str(exc)})
        return SelfTestResult(self.name, ok, {})


class MockTemperatureSensor(TemperatureSensor, _FaultInjector):
    """Temperature that rises with each capture and relaxes toward ambient."""

    def __init__(
        self,
        name: str = "sensor_temp",
        ambient: float = 25.0,
        heat_per_capture: float = 0.4,
        cooling: float = 0.05,
        max_safe: float = 70.0,
    ) -> None:
        TemperatureSensor.__init__(self, name)
        _FaultInjector.__init__(self)
        self.ambient = ambient
        self.heat_per_capture = heat_per_capture
        self.cooling = cooling
        self.max_safe = max_safe
        self._temp = ambient

    def read_celsius(self) -> float:
        self.require_ready()
        self._maybe_fail(self)
        return round(self._temp, 2)

    def add_heat(self, amount: float | None = None) -> None:
        self._temp += self.heat_per_capture if amount is None else amount
        self._temp -= (self._temp - self.ambient) * self.cooling

    def set_temperature(self, value: float) -> None:
        self._temp = value

    @property
    def overheated(self) -> bool:
        return self._temp > self.max_safe

    def _extra_status(self) -> dict[str, Any]:
        return {"celsius": round(self._temp, 2), "max_safe": self.max_safe}

    def self_test(self) -> SelfTestResult:
        try:
            value = self.read_celsius()
        except HardwareError as exc:
            return SelfTestResult(self.name, False, {"error": str(exc)})
        ok = -20.0 <= value <= self.max_safe
        return SelfTestResult(self.name, ok, {"celsius": value})


class _LitTarget(Target):
    """Wraps a target and scales its radiance by the illuminator level."""

    def __init__(self, inner: Target, level: float) -> None:
        self.inner = inner
        self.level = level
        self.name = inner.name

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        rendered = self.inner.render(width, height, frame_index)
        return Rendered(rendered.radiance * self.level, dict(rendered.truth))

    def describe(self) -> str:
        return self.inner.describe()


class MockCamera(Device, _FaultInjector):
    """Camera module device backed by :class:`SimulatedCamera`.

    The other mock devices feed into the simulation: the illuminator level
    scales scene brightness, the focus motor sets ``LensPosition`` and the
    temperature raises read noise (roughly doubling every 10 degrees above
    ambient, as dark current does on real sensors).
    """

    kind = "camera"

    def __init__(
        self,
        config: CameraConfig | None = None,
        name: str = "camera0",
        illuminator: Illuminator | None = None,
        focus: FocusMotor | None = None,
        thermometer: MockTemperatureSensor | None = None,
    ) -> None:
        Device.__init__(self, name)
        _FaultInjector.__init__(self)
        self.base_config = config or CameraConfig()
        self.illuminator = illuminator
        self.focus = focus
        self.thermometer = thermometer
        self._sim = SimulatedCamera(self.base_config)
        self.captures = 0

    @property
    def simulator(self) -> SimulatedCamera:
        return self._sim

    @property
    def resolution(self) -> tuple[int, int]:
        return self._sim.resolution

    def _on_connect(self) -> None:
        self._sim.start()

    def _on_disconnect(self) -> None:
        self._sim.stop()

    def set_controls(self, controls: dict[str, Any]) -> None:
        self.require_ready()
        self._sim.set_controls(controls)

    def _thermal_noise(self) -> float:
        if self.thermometer is None:
            return self.base_config.read_noise
        delta = max(0.0, self.thermometer._temp - self.thermometer.ambient)
        return self.base_config.read_noise * (2.0 ** (delta / 10.0))

    def capture(self, target: Target, frame_index: int | None = None) -> Frame:
        self.require_ready()
        if self.thermometer is not None and self.thermometer.overheated:
            self.set_fault("sensor over temperature")
            raise HardwareError(f"{self.name}: sensor over temperature")
        self._maybe_fail(self)
        self._state = DeviceState.BUSY
        try:
            noise = self._thermal_noise()
            if noise != self._sim.config.read_noise:
                self._sim.config = replace(self._sim.config, read_noise=noise)
            if self.focus is not None:
                self._sim.set_controls({"LensPosition": self.focus.position})
            lit: Target = target
            if self.illuminator is not None:
                lit = _LitTarget(target, self.illuminator.level)
            frame = self._sim.capture(lit, frame_index)
            self.captures += 1
            if self.thermometer is not None:
                self.thermometer.add_heat()
                frame.metadata["SensorTemperature"] = round(self.thermometer._temp, 2)
            if self.illuminator is not None:
                frame.metadata["IlluminatorLevel"] = self.illuminator.level
            return frame
        finally:
            if self._state is DeviceState.BUSY:
                self._state = DeviceState.READY

    def _extra_status(self) -> dict[str, Any]:
        w, h = self.resolution
        return {
            "sensor": self.base_config.sensor,
            "resolution": [w, h],
            "captures": self.captures,
            "controls": {k: v for k, v in self._sim.controls.items() if not isinstance(v, tuple)},
        }

    def self_test(self) -> SelfTestResult:
        from picamtest.camera.scene import FlatField

        try:
            frame = self._sim.capture(FlatField(level=0.4))
        except Exception as exc:  # noqa: BLE001 - report any failure
            return SelfTestResult(self.name, False, {"error": str(exc)})
        mean = float(frame.image.mean())
        ok = 20.0 < mean < 235.0
        return SelfTestResult(self.name, ok, {"flat_field_mean": round(mean, 2)})
