import numpy as np
import pytest

from picamtest.camera import (
    CameraError,
    FlatField,
    FocusChart,
    GrayChart,
    MovingObject,
    NaturalScene,
    ObjectScene,
    SimulatedCamera,
    create_camera,
    dark_frame,
)
from picamtest.config import CameraConfig, DefectConfig
from picamtest.imaging import laplacian_variance, luminance


def cam(**kw) -> SimulatedCamera:
    c = SimulatedCamera(CameraConfig(width=96, height=72, **kw))
    c.start()
    return c


def test_capture_requires_start():
    c = SimulatedCamera(CameraConfig(width=32, height=32))
    with pytest.raises(CameraError):
        c.capture(FlatField())


def test_frame_shape_and_metadata():
    frame = cam().capture(FlatField(0.4))
    assert frame.image.shape == (72, 96, 3) and frame.image.dtype == np.uint8
    assert frame.metadata["ExposureTime"] == 10000
    assert frame.truth["target"] == "flat_field"


def test_same_seed_is_deterministic():
    a = cam(seed=5).capture(GrayChart()).image
    b = cam(seed=5).capture(GrayChart()).image
    assert np.array_equal(a, b)


def test_exposure_scales_brightness():
    c = cam()
    dim = c.capture(FlatField(0.3)).image.mean()
    c.set_controls({"ExposureTime": 20000})
    bright = c.capture(FlatField(0.3)).image.mean()
    assert bright == pytest.approx(2 * dim, rel=0.05)


def test_dark_frame_is_dark():
    assert cam().capture(dark_frame()).image.mean() < 3


def test_defocus_reduces_sharpness():
    c = cam(focus_target=1.0)
    sharp = laplacian_variance(luminance(c.capture(FocusChart()).image))
    c.set_controls({"LensPosition": 4.0})
    blurry = laplacian_variance(luminance(c.capture(FocusChart()).image))
    assert blurry < sharp / 3


def test_colour_cast_and_gains():
    c = cam(color_cast=(1.3, 1.0, 0.7))
    means = c.capture(FlatField(0.4)).image.reshape(-1, 3).mean(axis=0)
    assert means[0] > means[1] > means[2]
    c.set_controls({"ColourGains": (1 / 1.3, 1 / 0.7)})
    means = c.capture(FlatField(0.4)).image.reshape(-1, 3).mean(axis=0)
    assert np.ptp(means) < 3


def test_auto_exposure_converges():
    c = cam()
    c.set_controls({"AeEnable": True})
    frame = c.settle(FlatField(0.1), 12)
    assert abs(luminance(frame.image).mean() - 0.45) < 0.05


def test_auto_white_balance_converges():
    c = cam(color_cast=(1.25, 1.0, 0.8))
    c.set_controls({"AwbEnable": True})
    frame = c.settle(GrayChart(), 10)
    means = frame.image.reshape(-1, 3).mean(axis=0)
    assert np.ptp(means) / means.mean() < 0.03


def test_defects_injected_where_reported():
    c = cam(defects=DefectConfig(dead_pixels=4, hot_pixels=4))
    img = c.capture(FlatField(0.5)).image
    for x, y in c.defect_map["dead"]:
        assert img[y, x].max() < 20
    for x, y in c.defect_map["hot"]:
        assert img[y, x].min() > 240


@pytest.mark.parametrize("controls", [{"Bogus": 1}, {"ExposureTime": 0}, {"AnalogueGain": 0.5}, {"ColourGains": (1,)}])
def test_bad_controls_rejected(controls):
    with pytest.raises(CameraError):
        cam().set_controls(controls)


def test_targets_report_truth():
    obj = ObjectScene.random(4, 96, 72, seed=3)
    r = obj.render(96, 72)
    assert len(r.truth["boxes"]) == len(obj.objects) >= 3
    for kind in ("indoor", "outdoor", "low_light"):
        assert NaturalScene(kind=kind).render(96, 72).truth["label"] == kind
    with pytest.raises(ValueError):
        NaturalScene(kind="space")


def test_low_light_is_darker_than_indoor():
    indoor = NaturalScene(kind="indoor").render(64, 48).radiance.mean()
    low = NaturalScene(kind="low_light").render(64, 48).radiance.mean()
    assert low < indoor / 5


def test_moving_object_visibility_window():
    m = MovingObject(appear=2, disappear=4)
    assert [m.render(96, 72, i).truth["visible"] for i in range(5)] == [False, False, True, True, False]
    b2 = m.render(96, 72, 2).truth["box"]
    b3 = m.render(96, 72, 3).truth["box"]
    assert b3.x0 > b2.x0


def test_capture_sequence_and_factory():
    c = create_camera(CameraConfig(width=48, height=48))
    with c:
        frames = c.capture_sequence(MovingObject(appear=0), 3)
    assert [f.metadata["FrameIndex"] for f in frames] == [0, 1, 2]
    with pytest.raises(CameraError):
        c.capture_sequence(FlatField(), 0)
