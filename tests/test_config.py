import pytest

from picamtest.config import (
    CameraConfig,
    ConfigError,
    SuiteConfig,
    config_from_dict,
    load_config,
    merge_params,
)
from picamtest.processors.builtin import ImageStats


def test_defaults_validate():
    SuiteConfig().validate()


def test_load_shipped_configs():
    for name in ("default", "defective_sensor"):
        cfg = load_config(f"configs/{name}.toml")
        assert cfg.camera.width == 320


def test_defects_and_lists_parsed():
    cfg = config_from_dict({"camera": {"color_cast": [1.1, 1.0, 0.9], "defects": {"hot_pixels": 3}}})
    assert cfg.camera.color_cast == (1.1, 1.0, 0.9)
    assert cfg.camera.defects.hot_pixels == 3


@pytest.mark.parametrize(
    "data",
    [
        {"bogus": 1},
        {"camera": {"widht": 10}},
        {"camera": {"backend": "usb"}},
        {"camera": {"width": 4}},
        {"camera": {"analog_gain": 0.5}},
        {"camera": {"color_cast": [1, 1]}},
        {"web": {"port": 70000}},
        {"hardware": {"focus_min": 5, "focus_max": 1}},
        {"processing": {"report_formats": ["pdf"]}},
        {"processors": {"image_stats": 3}},
        {"storage": {"max_images": 0}},
    ],
)
def test_invalid_configs_rejected(data):
    with pytest.raises(ConfigError):
        config_from_dict(data)


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[camera\n")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_merge_params():
    params = merge_params(ImageStats.Params(), {"min_std": 0.1}, "image_stats")
    assert params.min_std == 0.1
    with pytest.raises(ConfigError):
        merge_params(ImageStats.Params(), {"nope": 1}, "image_stats")


def test_with_helpers():
    cfg = SuiteConfig().with_camera(width=64).with_storage_root("/tmp/x")
    assert cfg.camera.width == 64 and cfg.storage.root == "/tmp/x"
    assert CameraConfig().width == 320
