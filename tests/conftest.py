from __future__ import annotations

import pytest

from picamtest.config import CameraConfig, SuiteConfig
from picamtest.hardware import build_mock_rig
from picamtest.services import create_app
from picamtest.storage import ImageStore


@pytest.fixture
def small_camera() -> CameraConfig:
    return CameraConfig(width=96, height=72, seed=42)


@pytest.fixture
def config(tmp_path, small_camera) -> SuiteConfig:
    cfg = SuiteConfig(camera=small_camera)
    return cfg.with_storage_root(str(tmp_path / "data"))


@pytest.fixture
def rig(small_camera):
    rig = build_mock_rig(small_camera)
    yield rig
    rig.disconnect_all()


@pytest.fixture
def store(tmp_path):
    s = ImageStore(tmp_path / "store")
    yield s
    s.close()


@pytest.fixture
def app(config):
    application = create_app(config)
    yield application
    application.close()
