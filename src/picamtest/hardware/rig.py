"""The test rig: the camera plus the devices around it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from picamtest.config import CameraConfig, HardwareConfig
from picamtest.hardware.base import Device, HardwareError, SelfTestResult
from picamtest.hardware.mock import (
    MockCamera,
    MockFocusMotor,
    MockIlluminator,
    MockTemperatureSensor,
    MockTrigger,
)


@dataclass
class HardwareRig:
    """Groups every device so they can be connected, tested and listed together."""

    camera: MockCamera
    illuminator: MockIlluminator
    focus: MockFocusMotor
    trigger: MockTrigger
    thermometer: MockTemperatureSensor
    extra: list[Device] = field(default_factory=list)

    def devices(self) -> Iterator[Device]:
        yield self.illuminator
        yield self.focus
        yield self.trigger
        yield self.thermometer
        yield self.camera
        yield from self.extra

    def device(self, name: str) -> Device:
        for d in self.devices():
            if d.name == name:
                return d
        raise HardwareError(f"no device named {name!r}")

    def connect_all(self) -> None:
        for d in self.devices():
            d.connect()

    def disconnect_all(self) -> None:
        for d in reversed(list(self.devices())):
            d.disconnect()

    def self_test(self) -> list[SelfTestResult]:
        return [d.self_test() for d in self.devices()]

    def status(self) -> list[dict[str, Any]]:
        return [d.status() for d in self.devices()]

    def __enter__(self) -> "HardwareRig":
        self.connect_all()
        return self

    def __exit__(self, *exc: object) -> None:
        self.disconnect_all()


def build_mock_rig(
    camera_config: CameraConfig | None = None,
    hardware_config: HardwareConfig | None = None,
    connect: bool = True,
) -> HardwareRig:
    """Create a rig of mock devices wired together like a real bench."""
    cfg = camera_config or CameraConfig()
    hw = hardware_config or HardwareConfig()
    hw.validate()
    illuminator = MockIlluminator()
    focus = MockFocusMotor(min_position=hw.focus_min, max_position=hw.focus_max, step=hw.focus_step)
    thermometer = MockTemperatureSensor(ambient=hw.ambient_celsius, max_safe=hw.max_safe_celsius)
    trigger = MockTrigger()
    camera = MockCamera(cfg, illuminator=illuminator, focus=focus, thermometer=thermometer)
    rig = HardwareRig(camera, illuminator, focus, trigger, thermometer)
    if connect:
        rig.connect_all()
        illuminator.set_level(hw.illuminator_level)
        focus.move_to(min(max(cfg.lens_position, hw.focus_min), hw.focus_max))
    return rig
