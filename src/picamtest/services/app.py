"""Wires configuration, hardware, storage and services into one object."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from picamtest.config import SuiteConfig
from picamtest.hardware.rig import HardwareRig, build_mock_rig
from picamtest.processors import load_plugins
from picamtest.services.capture import CaptureService
from picamtest.services.events import EventLog
from picamtest.services.jobs import JobManager
from picamtest.storage.store import ImageStore


@dataclass
class Application:
    config: SuiteConfig
    rig: HardwareRig
    store: ImageStore
    events: EventLog
    capture: CaptureService
    jobs: JobManager

    def close(self) -> None:
        self.jobs.shutdown()
        self.rig.disconnect_all()
        self.store.close()


def create_app(config: SuiteConfig | None = None, rig: HardwareRig | None = None) -> Application:
    """Build the application. Only the mock rig exists for now."""
    cfg = config or SuiteConfig()
    cfg.validate()
    load_plugins(cfg.processing.plugins)
    rig = rig or build_mock_rig(cfg.camera, cfg.hardware)
    store = ImageStore(Path(cfg.storage.root))
    events = EventLog()
    capture = CaptureService(cfg, rig, store, events)
    jobs = JobManager(capture)
    events.emit("startup", f"application started with config {cfg.name!r}")
    return Application(cfg, rig, store, events, capture, jobs)
