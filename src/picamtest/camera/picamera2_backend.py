"""Hardware backend built on Picamera2.

This module is only imported when ``backend = "picamera2"`` is configured, so
the rest of the framework (and the whole test suite) works without the
library installed. On hardware the ``target`` passed to ``capture`` is not
rendered: it tells the operator or the test fixture what should be in front of
the lens, and no ground truth is available.
"""

from __future__ import annotations

from typing import Any

from picamtest.camera.base import CameraBackend, CameraError, Frame
from picamtest.camera.scene import Target
from picamtest.config import CameraConfig


class Picamera2Camera(CameraBackend):
    """Thin adapter from :class:`CameraBackend` to ``picamera2.Picamera2``."""

    def __init__(self, config: CameraConfig, prompt: Any = None) -> None:
        super().__init__()
        try:
            from picamera2 import Picamera2  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise CameraError("picamera2 is not installed; use backend = 'simulated'") from exc
        self.config = config
        self._prompt = prompt or (lambda message: input(f"{message} [enter] "))
        self._cam = Picamera2()
        cfg = self._cam.create_still_configuration(main={"size": (config.width, config.height), "format": "RGB888"})
        self._cam.configure(cfg)
        self._last_target: str | None = None

    @property
    def resolution(self) -> tuple[int, int]:
        return self.config.width, self.config.height

    def start(self) -> None:  # pragma: no cover - hardware only
        self._cam.start()
        super().start()

    def stop(self) -> None:  # pragma: no cover - hardware only
        self._cam.stop()
        super().stop()

    def set_controls(self, controls: dict[str, Any]) -> None:  # pragma: no cover - hardware only
        super().set_controls(controls)
        self._cam.set_controls(controls)

    def _capture(self, target: Target, frame_index: int) -> Frame:  # pragma: no cover - hardware only
        description = target.describe()
        if description != self._last_target:
            self._prompt(f"Place target '{description}' in front of the camera")
            self._last_target = description
        request = self._cam.capture_request()
        try:
            # Picamera2's RGB888 is BGR in memory; flip to RGB.
            image = request.make_array("main")[..., ::-1].copy()
            metadata = dict(request.get_metadata())
        finally:
            request.release()
        return Frame(image=image, metadata=metadata, truth={"target": description})
