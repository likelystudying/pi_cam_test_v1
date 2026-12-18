import pytest

from picamtest.processors import Status
from picamtest.services import (
    CaptureError,
    CaptureRequest,
    EventLog,
    JobState,
    TargetSpecError,
    build_target,
    describe_targets,
)


def test_build_targets_from_specs():
    size = (64, 48)
    for t in describe_targets():
        assert build_target({"type": t["type"]}, size) is not None
    assert build_target("dark", size).describe() == "dark_frame"
    assert build_target(None, size).describe() == "gray_chart"


@pytest.mark.parametrize(
    "spec",
    [{"type": "laser"}, {"type": "flat", "level": "hi"}, {"type": "flat", "level": 5}, {"type": "gray_chart", "illuminant": [1]}, {"type": "scene", "kind": "moon"}, 7],
)
def test_bad_target_specs(spec):
    with pytest.raises(TargetSpecError):
        build_target(spec, (64, 48))


def test_capture_request_validation():
    assert CaptureRequest.from_dict({"count": 2}).count == 2
    for bad in ({"count": 0}, {"count": True}, {"tags": "a"}, {"processors": [1]}, {"controls": []}, {"x": 1}):
        with pytest.raises(CaptureError):
            CaptureRequest.from_dict(bad)
    with pytest.raises(CaptureError):
        CaptureRequest.from_dict([])


def test_capture_stores_and_processes(app):
    out = app.capture.capture(CaptureRequest(target={"type": "objects", "count": 3}, count=2, processors=["histogram"], tags=["t1"]))
    assert len(out.ids) == 2 and app.store.count() == 2
    rec = app.store.get(out.ids[0])
    assert set(rec.checks) == {"image_stats", "histogram"}
    assert rec.tags == ["t1"] and rec.target == "object_scene"
    assert len(rec.metadata["truth"]["boxes"]) >= 2
    assert "SensorTemperature" in rec.metadata
    assert app.events.since(0, kind="capture")


def test_capture_applies_light_focus_and_controls(app):
    app.capture.capture(CaptureRequest(target="flat", illuminator_level=0.25, lens_position=2.0, controls={"ExposureTime": 5000}))
    rec = app.store.list()[0]
    assert rec.metadata["IlluminatorLevel"] == 0.25
    assert rec.metadata["LensPosition"] == 2.0
    assert rec.metadata["ExposureTime"] == 5000


def test_capture_errors(app):
    with pytest.raises(CaptureError):
        app.capture.capture(CaptureRequest(processors=["nope"]))
    with pytest.raises(CaptureError):
        app.capture.capture(CaptureRequest(count=10_000))
    with pytest.raises(CaptureError):
        app.capture.capture(CaptureRequest(controls={"Bogus": 1}))
    app.rig.camera.fail_next(1, "ribbon cable")
    with pytest.raises(CaptureError) as exc:
        app.capture.capture(CaptureRequest())
    assert exc.value.status == 503
    assert app.store.count() == 0
    assert app.events.since(0, kind="fault")


def test_sequence_capture_follows_moving_object(app):
    out = app.capture.capture(CaptureRequest(target={"type": "moving", "appear": 0, "velocity": [5, 0]}, count=3, sequence=True))
    boxes = [app.store.get(i).metadata["truth"]["box"] for i in out.ids]
    assert boxes[0]["x0"] < boxes[1]["x0"] < boxes[2]["x0"]


def test_reprocess(app):
    image_id = app.capture.capture(CaptureRequest()).ids[0]
    result = app.capture.reprocess(image_id, ["frame_integrity", "white_balance"])
    assert result.by_name()["frame_integrity"].status is Status.PASS
    assert app.store.get(image_id).checks["white_balance"]["status"] == "skipped"
    with pytest.raises(CaptureError):
        app.capture.reprocess(image_id, [])


def test_retention_deletes_oldest(tmp_path, small_camera):
    from dataclasses import replace

    from picamtest.config import SuiteConfig
    from picamtest.services import create_app

    cfg = SuiteConfig(camera=small_camera).with_storage_root(str(tmp_path / "r"))
    cfg = replace(cfg, storage=replace(cfg.storage, max_images=3))
    app = create_app(cfg)
    try:
        first = app.capture.capture(CaptureRequest()).ids[0]
        app.capture.capture(CaptureRequest(count=3))
        assert app.store.count() == 3 and not app.store.exists(first)
    finally:
        app.close()


def test_trigger_capture(app):
    app.rig.trigger.press()
    assert app.store.count() == 0
    app.capture.arm_trigger(CaptureRequest(target="dark", tags=["trig"]))
    app.rig.trigger.press()
    assert app.store.count() == 1 and app.store.list()[0].tags == ["trig"]
    app.capture.arm_trigger(None)
    assert not app.capture.trigger_armed


def test_health_reflects_faults(app):
    assert app.capture.health()["ok"]
    app.rig.focus.set_fault("stall")
    assert not app.capture.health()["ok"]


def test_burst_job(app):
    job = app.jobs.submit({"kind": "burst", "frames": 3, "target": "flat"})
    job = app.jobs.wait(job.id)
    assert job.state is JobState.DONE and len(job.image_ids) == 3
    assert job.to_dict()["progress"] == 1.0


def test_timelapse_cancel(app):
    job = app.jobs.submit({"kind": "timelapse", "frames": 50, "interval_s": 5})
    app.jobs.cancel(job.id)
    job = app.jobs.wait(job.id)
    assert job.state is JobState.CANCELLED and len(job.image_ids) < 50


def test_job_failure_and_validation(app):
    app.rig.camera.set_fault("dead")
    job = app.jobs.wait(app.jobs.submit({"frames": 2}).id)
    assert job.state is JobState.FAILED and "dead" in job.error
    for bad in ({"kind": "video"}, {"frames": 0}, {"interval_s": -1}, {"count": 2}):
        with pytest.raises(CaptureError):
            app.jobs.submit(bad)
    with pytest.raises(CaptureError):
        app.jobs.get("missing")


def test_event_log_bounds_and_since():
    log = EventLog(capacity=3)
    for i in range(5):
        log.emit("k", f"m{i}")
    assert len(log) == 3
    events = log.since(3)
    assert [e.message for e in events] == ["m3", "m4"]
    with pytest.raises(ValueError):
        EventLog(0)
