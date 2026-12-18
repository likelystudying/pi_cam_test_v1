"""Background capture jobs: bursts and time-lapses.

Each job runs on its own thread and calls :meth:`CaptureService.capture`, so
it shares the hardware lock with interactive captures. Jobs can be cancelled
between frames.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from picamtest.services.capture import CaptureError, CaptureRequest, CaptureService


class JobState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
    kind: str
    frames: int
    interval_s: float
    request: CaptureRequest
    state: JobState = JobState.PENDING
    image_ids: list[str] = field(default_factory=list)
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)

    @property
    def progress(self) -> float:
        return len(self.image_ids) / self.frames if self.frames else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state.value,
            "frames": self.frames,
            "interval_s": self.interval_s,
            "progress": round(self.progress, 3),
            "image_ids": list(self.image_ids),
            "error": self.error,
        }


class JobManager:
    KINDS = ("burst", "timelapse")

    def __init__(self, service: CaptureService, max_frames: int = 500, max_active: int = 2) -> None:
        self.service = service
        self.max_frames = max_frames
        self.max_active = max_active
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, data: dict[str, Any]) -> Job:
        if not isinstance(data, dict):
            raise CaptureError("job must be a JSON object")
        data = dict(data)
        kind = data.pop("kind", "burst")
        if kind not in self.KINDS:
            raise CaptureError(f"kind must be one of {self.KINDS}")
        frames = data.pop("frames", 5)
        interval = data.pop("interval_s", 0.0 if kind == "burst" else 1.0)
        if not isinstance(frames, int) or isinstance(frames, bool) or not 1 <= frames <= self.max_frames:
            raise CaptureError(f"frames must be an integer in [1, {self.max_frames}]")
        if not isinstance(interval, (int, float)) or not 0 <= interval <= 3600:
            raise CaptureError("interval_s must be in [0, 3600]")
        request = CaptureRequest.from_dict(data)
        if request.count != 1:
            raise CaptureError("jobs capture one frame per step; use frames instead of count")
        with self._lock:
            active = sum(1 for j in self._jobs.values() if j.state in (JobState.PENDING, JobState.RUNNING))
            if active >= self.max_active:
                raise CaptureError("too many active jobs", status=429)
            job = Job(uuid.uuid4().hex[:12], kind, frames, float(interval), request)
            self._jobs[job.id] = job
        job._thread = threading.Thread(target=self._run, args=(job,), name=f"job-{job.id}", daemon=True)
        job._thread.start()
        self.service.events.emit("job", f"{kind} job {job.id} started", job=job.id, frames=frames)
        return job

    def _run(self, job: Job) -> None:
        job.state = JobState.RUNNING
        try:
            for i in range(job.frames):
                if job._cancel.is_set():
                    job.state = JobState.CANCELLED
                    break
                step = CaptureRequest(**{**job.request.__dict__, "sequence": False})
                outcome = self.service.capture(step)
                job.image_ids.extend(outcome.ids)
                if i < job.frames - 1 and job.interval_s > 0 and job._cancel.wait(job.interval_s):
                    job.state = JobState.CANCELLED
                    break
            else:
                job.state = JobState.DONE
        except CaptureError as exc:
            job.state = JobState.FAILED
            job.error = str(exc)
        finally:
            job.finished = time.time()
            self.service.events.emit("job", f"job {job.id} {job.state.value}", job=job.id)

    def get(self, job_id: str) -> Job:
        with self._lock:
            if job_id not in self._jobs:
                raise CaptureError(f"no job with id {job_id!r}", status=404)
            return self._jobs[job_id]

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        job._cancel.set()
        return job

    def wait(self, job_id: str, timeout: float = 10.0) -> Job:
        job = self.get(job_id)
        if job._thread is not None:
            job._thread.join(timeout)
        return job

    def shutdown(self, timeout: float = 5.0) -> None:
        for job in self.list():
            job._cancel.set()
        for job in self.list():
            if job._thread is not None:
                job._thread.join(timeout)
