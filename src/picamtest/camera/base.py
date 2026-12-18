"""Backend-independent camera interface.

The interface mirrors the parts of Picamera2 the checks need: start/stop,
``set_controls`` with libcamera control names, and capturing an RGB array
together with per-frame metadata. A check never talks to hardware directly, so
the same check code runs against the simulator and against a real Pi camera.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from picamtest.camera.scene import Target

# libcamera control names the framework understands.
KNOWN_CONTROLS = frozenset(
    {
        "AeEnable",
        "AwbEnable",
        "ExposureTime",
        "AnalogueGain",
        "ColourGains",
        "LensPosition",
        "AfMode",
    }
)


class CameraError(RuntimeError):
    """Raised when the camera is misused or a capture fails."""


@dataclass
class Frame:
    """One captured frame plus the metadata the ISP reported for it."""

    image: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    # Ground truth from the simulator (object boxes, patch locations, defect
    # coordinates...). Empty for real hardware.
    truth: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class CameraBackend(abc.ABC):
    """Abstract camera. Subclasses implement ``_capture``."""

    def __init__(self) -> None:
        self._started = False
        self._controls: dict[str, Any] = {}
        self._frame_count = 0

    # Lifecycle -----------------------------------------------------------

    def start(self) -> None:
        self._started = True

    def stop(self) -> None:
        self._started = False

    @property
    def started(self) -> bool:
        return self._started

    def __enter__(self) -> "CameraBackend":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # Controls ------------------------------------------------------------

    def set_controls(self, controls: dict[str, Any]) -> None:
        unknown = set(controls) - KNOWN_CONTROLS
        if unknown:
            raise CameraError(f"unknown control(s): {sorted(unknown)}")
        self._validate_controls(controls)
        self._controls.update(controls)

    def _validate_controls(self, controls: dict[str, Any]) -> None:
        if "ExposureTime" in controls and controls["ExposureTime"] <= 0:
            raise CameraError("ExposureTime must be positive")
        if "AnalogueGain" in controls and controls["AnalogueGain"] < 1.0:
            raise CameraError("AnalogueGain must be >= 1.0")
        if "ColourGains" in controls:
            gains = controls["ColourGains"]
            if len(gains) != 2 or any(g <= 0 for g in gains):
                raise CameraError("ColourGains must be (red_gain, blue_gain), both positive")

    @property
    def controls(self) -> dict[str, Any]:
        return dict(self._controls)

    # Capture -------------------------------------------------------------

    def capture(self, target: Target, frame_index: int | None = None) -> Frame:
        """Capture one frame of ``target``.

        On real hardware the target describes what the test rig should be
        showing; on the simulator it is rendered directly.
        """
        if not self._started:
            raise CameraError("camera not started")
        index = self._frame_count if frame_index is None else frame_index
        frame = self._capture(target, index)
        self._frame_count += 1
        frame.metadata.setdefault("FrameIndex", index)
        return frame

    def capture_sequence(self, target: Target, count: int) -> list[Frame]:
        """Capture ``count`` consecutive frames of a (possibly moving) target."""
        if count < 1:
            raise CameraError("count must be >= 1")
        return [self.capture(target, frame_index=i) for i in range(count)]

    def settle(self, target: Target, frames: int) -> Frame:
        """Capture ``frames`` frames so AE/AWB can converge, return the last one."""
        last: Frame | None = None
        for _ in range(max(1, frames)):
            last = self.capture(target)
        assert last is not None
        return last

    @abc.abstractmethod
    def _capture(self, target: Target, frame_index: int) -> Frame:
        """Produce one frame. Implemented by each backend."""

    @property
    @abc.abstractmethod
    def resolution(self) -> tuple[int, int]:
        """``(width, height)`` of captured frames."""

    @property
    def name(self) -> str:
        return type(self).__name__
