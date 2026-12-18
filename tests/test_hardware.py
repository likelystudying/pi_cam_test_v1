import pytest

from picamtest.camera import FlatField
from picamtest.config import CameraConfig, HardwareConfig
from picamtest.hardware import (
    DeviceState,
    HardwareError,
    MockFocusMotor,
    MockIlluminator,
    MockTrigger,
    build_mock_rig,
)


def test_device_must_be_connected():
    led = MockIlluminator()
    with pytest.raises(HardwareError, match="not connected"):
        led.set_level(0.5)
    led.connect()
    led.set_level(0.5)
    assert led.status()["lux"] == 500


def test_illuminator_range_and_fault_injection():
    led = MockIlluminator()
    led.connect()
    with pytest.raises(HardwareError):
        led.set_level(1.5)
    led.fail_next(1, "pwm stuck")
    with pytest.raises(HardwareError, match="pwm stuck"):
        led.set_level(0.2)
    led.set_level(0.2)
    assert led.level == 0.2


def test_focus_motor_quantises_and_limits():
    m = MockFocusMotor(step=0.1, max_position=5)
    m.connect()
    assert m.move_to(1.234) == pytest.approx(1.2)
    with pytest.raises(HardwareError):
        m.move_to(6)
    m.home()
    assert m.position == 0.0
    with pytest.raises(ValueError):
        MockFocusMotor(step=0)


def test_fault_state_blocks_use_until_cleared():
    m = MockFocusMotor()
    m.connect()
    m.set_fault("stall")
    assert m.state is DeviceState.FAULT
    with pytest.raises(HardwareError, match="stall"):
        m.move_to(1)
    m.clear_fault()
    m.move_to(1)


def test_trigger_calls_callbacks():
    t = MockTrigger()
    t.connect()
    seen = []
    t.on_trigger(seen.append)
    t.press()
    assert len(seen) == 1 and t.wait(0.01)
    assert not t.wait(0.01)


def test_rig_self_test_all_pass(rig):
    results = rig.self_test()
    assert {r.device for r in results} == {"led_panel", "focus_motor", "trigger_button", "sensor_temp", "camera0"}
    assert all(r.passed for r in results)


def test_self_test_reports_failure(rig):
    rig.illuminator.fail_next(1)
    by_name = {r.device: r for r in rig.self_test()}
    assert not by_name["led_panel"].passed


def test_light_level_scales_capture(rig):
    bright = rig.camera.capture(FlatField(0.5)).image.mean()
    rig.illuminator.set_level(0.5)
    dim = rig.camera.capture(FlatField(0.5)).image.mean()
    assert dim == pytest.approx(bright / 2, rel=0.08)


def test_focus_motor_drives_lens(rig):
    frame = rig.camera.capture(FlatField())
    assert frame.metadata["LensPosition"] == rig.focus.position
    rig.focus.move_to(3.0)
    assert rig.camera.capture(FlatField()).metadata["LensPosition"] == 3.0


def test_camera_heats_and_overheats(rig):
    start = rig.thermometer.read_celsius()
    for _ in range(5):
        rig.camera.capture(FlatField())
    assert rig.thermometer.read_celsius() > start
    rig.thermometer.set_temperature(90)
    with pytest.raises(HardwareError, match="over temperature"):
        rig.camera.capture(FlatField())
    assert rig.camera.state is DeviceState.FAULT


def test_rig_lookup_and_disconnect():
    rig = build_mock_rig(CameraConfig(width=32, height=32), HardwareConfig(illuminator_level=0.3))
    assert rig.illuminator.level == 0.3
    assert rig.device("camera0") is rig.camera
    with pytest.raises(HardwareError):
        rig.device("nope")
    rig.disconnect_all()
    assert all(d.state is DeviceState.DISCONNECTED for d in rig.devices())


def test_unconnected_rig():
    rig = build_mock_rig(CameraConfig(width=32, height=32), connect=False)
    with pytest.raises(HardwareError):
        rig.camera.capture(FlatField())
