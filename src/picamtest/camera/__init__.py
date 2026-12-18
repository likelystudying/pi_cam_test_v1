"""Camera backends and synthetic test targets."""

from __future__ import annotations

from picamtest.camera.base import CameraBackend, CameraError, Frame
from picamtest.camera.scene import (
    FlatField,
    FocusChart,
    GrayChart,
    MovingObject,
    NaturalScene,
    ObjectScene,
    Target,
    dark_frame,
)
from picamtest.camera.simulated import SimulatedCamera
from picamtest.config import CameraConfig


def create_camera(config: CameraConfig) -> CameraBackend:
    """Instantiate the backend named in ``config.backend``."""
    config.validate()
    if config.backend == "simulated":
        return SimulatedCamera(config)
    if config.backend == "picamera2":
        from picamtest.camera.picamera2_backend import Picamera2Camera

        return Picamera2Camera(config)
    raise CameraError(f"unsupported backend {config.backend!r}")


__all__ = [
    "CameraBackend",
    "CameraError",
    "FlatField",
    "FocusChart",
    "Frame",
    "GrayChart",
    "MovingObject",
    "NaturalScene",
    "ObjectScene",
    "SimulatedCamera",
    "Target",
    "create_camera",
    "dark_frame",
]
