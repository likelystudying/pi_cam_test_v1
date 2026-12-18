"""Capture service: drive the rig, store frames, run processors.

This is the one place that knows the order of operations for a capture, so
the web layer, the CLI and the trigger button all behave the same way:

1. validate the request
2. set the light level, lens position and camera controls
3. capture one or more frames
4. store each frame as PNG with its metadata
5. run the processor pipeline and store the results
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from picamtest.camera.base import Frame
from picamtest.config import ConfigError, SuiteConfig
from picamtest.hardware.base import HardwareError
from picamtest.hardware.rig import HardwareRig
from picamtest.processors import Pipeline, PipelineResult, ProcessorContext, get_processor_class
from picamtest.services.events import EventLog
from picamtest.services.targets import TargetSpecError, build_target
from picamtest.storage.store import ImageRecord, ImageStore


class CaptureError(RuntimeError):
    """Raised when a capture request is invalid or the rig fails."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class CaptureRequest:
    target: dict[str, Any] | str | None = None
    count: int = 1
    illuminator_level: float | None = None
    lens_position: float | None = None
    controls: dict[str, Any] = field(default_factory=dict)
    processors: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    sequence: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaptureRequest":
        if not isinstance(data, dict):
            raise CaptureError("request body must be a JSON object")
        allowed = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - allowed
        if unknown:
            raise CaptureError(f"unknown field(s): {sorted(unknown)}")
        req = cls(**data)
        if not isinstance(req.count, int) or isinstance(req.count, bool) or req.count < 1:
            raise CaptureError("count must be a positive integer")
        for name in ("processors", "tags"):
            value = getattr(req, name)
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise CaptureError(f"{name} must be a list of strings")
        if not isinstance(req.controls, dict):
            raise CaptureError("controls must be an object")
        return req


@dataclass
class CapturedImage:
    record: ImageRecord
    pipeline: PipelineResult

    def to_dict(self) -> dict[str, Any]:
        data = self.record.to_dict()
        data["processing"] = self.pipeline.to_dict()
        return data


@dataclass
class CaptureOutcome:
    images: list[CapturedImage]

    @property
    def ids(self) -> list[str]:
        return [i.record.id for i in self.images]

    def to_dict(self) -> dict[str, Any]:
        return {"count": len(self.images), "images": [i.to_dict() for i in self.images]}


def _truth_summary(frame: Frame) -> dict[str, Any]:
    """Ground truth kept with the image, minus the bulky defect map when empty."""
    truth = dict(frame.truth)
    defects = truth.get("defects")
    if isinstance(defects, dict) and not any(defects.values()):
        truth.pop("defects")
    return truth


class CaptureService:
    def __init__(self, config: SuiteConfig, rig: HardwareRig, store: ImageStore, events: EventLog | None = None) -> None:
        self.config = config
        self.rig = rig
        self.store = store
        # EventLog defines __len__, so an empty log is falsy; compare to None.
        self.events = events if events is not None else EventLog()
        self._lock = threading.Lock()
        self._trigger_spec: CaptureRequest | None = None
        self.last_trigger_outcome: CaptureOutcome | None = None
        rig.trigger.on_trigger(self._on_trigger)

    # Validation ----------------------------------------------------------

    def _processor_names(self, requested: list[str]) -> list[str]:
        names = list(self.config.processing.default_processors)
        for name in requested:
            if name not in names:
                names.append(name)
        for name in names:
            try:
                get_processor_class(name)
            except ConfigError as exc:
                raise CaptureError(str(exc)) from exc
        return names

    def _pipeline(self, names: list[str]) -> Pipeline:
        try:
            return Pipeline.from_names(names, self.config.processors)
        except ConfigError as exc:
            raise CaptureError(str(exc)) from exc

    # Capture -------------------------------------------------------------

    def capture(self, request: CaptureRequest) -> CaptureOutcome:
        limit = self.config.web.max_capture_count
        if request.count > limit:
            raise CaptureError(f"count must be <= {limit}")
        pipeline = self._pipeline(self._processor_names(request.processors))
        try:
            target = build_target(request.target, self.rig.camera.resolution)
        except TargetSpecError as exc:
            raise CaptureError(str(exc)) from exc

        with self._lock:
            try:
                self._prepare(request)
                frames = [
                    self.rig.camera.capture(target, frame_index=i if request.sequence else None)
                    for i in range(request.count)
                ]
            except HardwareError as exc:
                self.events.emit("fault", str(exc))
                raise CaptureError(str(exc), status=503) from exc

        images = [self._persist(frame, target.describe(), request, pipeline) for frame in frames]
        self._enforce_retention()
        self.events.emit("capture", f"captured {len(images)} image(s) of {target.describe()}", ids=[i.record.id for i in images])
        return CaptureOutcome(images)

    def _prepare(self, request: CaptureRequest) -> None:
        if request.illuminator_level is not None:
            self.rig.illuminator.set_level(float(request.illuminator_level))
        if request.lens_position is not None:
            self.rig.focus.move_to(float(request.lens_position))
        if request.controls:
            try:
                self.rig.camera.set_controls(request.controls)
            except Exception as exc:  # CameraError from the simulator
                raise CaptureError(str(exc)) from exc

    def _persist(self, frame: Frame, target: str, request: CaptureRequest, pipeline: Pipeline) -> CapturedImage:
        metadata = dict(frame.metadata)
        truth = _truth_summary(frame)
        metadata["truth"] = truth
        record = self.store.save(
            frame.image,
            target=target,
            source=self.rig.camera.name,
            metadata=metadata,
            tags=request.tags,
        )
        result = self._run_pipeline(record, frame.image, pipeline, metadata, truth)
        return CapturedImage(self.store.get(record.id), result)

    def _run_pipeline(self, record: ImageRecord, image, pipeline: Pipeline, metadata, truth) -> PipelineResult:
        ctx = ProcessorContext(image_id=record.id, metadata=metadata, truth=truth, target=record.target)
        result = pipeline.run(image, ctx)
        for r in result.results:
            self.store.save_check_result(record.id, r.processor, r.status.value, r.score, r.to_dict())
        return result

    def _enforce_retention(self) -> None:
        excess = self.store.count() - self.config.storage.max_images
        if excess <= 0:
            return
        oldest = self.store.list(limit=min(1000, self.store.count()), offset=0)[-excess:]
        for record in oldest:
            self.store.delete(record.id)
        self.events.emit("retention", f"deleted {len(oldest)} old image(s)")

    # Reprocessing ----------------------------------------------------------

    def reprocess(self, image_id: str, processors: list[str]) -> PipelineResult:
        if not processors:
            raise CaptureError("processors must not be empty")
        record = self.store.get(image_id)
        pipeline = self._pipeline(list(dict.fromkeys(processors)))
        image = self.store.load(image_id)
        return self._run_pipeline(record, image, pipeline, record.metadata, record.metadata.get("truth", {}))

    # Trigger -------------------------------------------------------------

    def arm_trigger(self, request: CaptureRequest | None) -> None:
        """Capture with ``request`` whenever the trigger fires; ``None`` disarms."""
        self._trigger_spec = request
        self.events.emit("trigger", "armed" if request else "disarmed")

    @property
    def trigger_armed(self) -> bool:
        return self._trigger_spec is not None

    def _on_trigger(self, stamp: float) -> None:
        request = self._trigger_spec
        if request is None:
            return
        try:
            self.last_trigger_outcome = self.capture(request)
        except CaptureError as exc:
            self.events.emit("fault", f"trigger capture failed: {exc}")

    # Status --------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        devices = self.rig.status()
        ok = all(d["state"] in ("ready", "busy") for d in devices)
        return {"ok": ok, "devices": devices, "images": self.store.count(), "trigger_armed": self.trigger_armed}
