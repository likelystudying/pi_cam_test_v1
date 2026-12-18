from dataclasses import dataclass

import numpy as np
import pytest

from picamtest.config import ConfigError
from picamtest.processors import (
    PLANNED_FEATURES,
    Pipeline,
    Processor,
    ProcessorContext,
    ProcessorResult,
    Status,
    available,
    create,
    load_plugins,
    register,
    unregister,
)


def noisy(seed=0):
    return np.random.default_rng(seed).integers(20, 230, (24, 32, 3), dtype=np.uint8)


def test_all_planned_slots_registered_and_skip():
    reg = available()
    assert len(PLANNED_FEATURES) == 10
    for name in PLANNED_FEATURES:
        assert not reg[name].implemented
        assert create(name).run(noisy()).status is Status.SKIPPED


def test_image_stats_metrics_and_warnings():
    res = create("image_stats").run(noisy())
    assert res.status is Status.INFO and len(res.metrics["mean_rgb"]) == 3
    flat = np.full((10, 10, 3), 128, dtype=np.uint8)
    assert create("image_stats").run(flat).status is Status.WARN
    clipped = np.full((10, 10, 3), 255, dtype=np.uint8)
    assert create("image_stats").run(clipped).message == "many clipped pixels"


def test_frame_integrity():
    assert create("frame_integrity").run(noisy()).status is Status.PASS
    blank = np.zeros((10, 10, 3), dtype=np.uint8)
    assert create("frame_integrity").run(blank).status is Status.FAIL
    res = create("frame_integrity", {"expected_width": 99}).run(noisy())
    assert res.status is Status.FAIL and "resolution" in res.message


def test_histogram_sums_to_one_and_validates_bins():
    res = create("histogram", {"bins": 8}).run(noisy())
    assert sum(res.metrics["counts"]) == pytest.approx(1.0, abs=1e-4)
    assert create("histogram", {"bins": 1}).run(noisy()).status is Status.ERROR


def test_sharpness_probe_scores_noise_higher_than_flat():
    flat = np.full((24, 32, 3), 100, dtype=np.uint8)
    assert create("sharpness_probe").run(noisy()).score > create("sharpness_probe").run(flat).score


def test_bad_input_becomes_error_result():
    res = create("image_stats").run(np.zeros((4, 4), dtype=np.float64))
    assert res.status is Status.ERROR and "uint8" in res.message


def test_unknown_processor_and_params():
    with pytest.raises(ConfigError):
        create("nope")
    with pytest.raises(ConfigError):
        create("image_stats", {"bogus": 1})


def test_register_replaces_placeholder_and_protects_real():
    @register
    class RealExposure(Processor):
        name = "auto_exposure"
        description = "test implementation"

        def process(self, image, context):
            return ProcessorResult(self.name, Status.PASS, 1.0)

    try:
        assert create("auto_exposure").run(noisy()).status is Status.PASS
        with pytest.raises(ValueError):

            @register
            class Another(Processor):
                name = "auto_exposure"

                def process(self, image, context):
                    raise AssertionError

    finally:
        from picamtest.processors.planned import PLANNED_SLOTS

        unregister("auto_exposure")
        register(PLANNED_SLOTS["auto_exposure"])
    assert not available()["auto_exposure"].implemented


def test_pipeline_overall_and_stop_on_failure():
    blank = np.zeros((10, 10, 3), dtype=np.uint8)
    pipe = Pipeline.from_names(["frame_integrity", "image_stats"])
    assert pipe.run(noisy()).overall is Status.PASS
    result = pipe.run(blank, stop_on_failure=True)
    assert result.overall is Status.FAIL and len(result.results) == 1
    assert Pipeline.from_names(["lens_shading"]).run(noisy()).overall is Status.SKIPPED
    with pytest.raises(ValueError):
        Pipeline.from_names(["histogram", "histogram"])
    ctx = ProcessorContext(image_id="x")
    assert pipe.run(noisy(), ctx).by_name()["frame_integrity"].status is Status.PASS


def test_load_plugins():
    assert load_plugins(["picamtest.processors.builtin"]) == ["picamtest.processors.builtin"]
    with pytest.raises(ConfigError):
        load_plugins(["does.not.exist"])


def test_describe_lists_params():
    info = available()["image_stats"].describe()
    assert info["implemented"] and "max_clipped_ratio" in info["params"]
