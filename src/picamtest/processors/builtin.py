"""Small working processors that show the plugin pattern end to end."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from picamtest.imaging import channel_means, histogram, laplacian_variance, luminance
from picamtest.processors.base import (
    Processor,
    ProcessorContext,
    ProcessorResult,
    Status,
    register,
)


@register
class ImageStats(Processor):
    """Basic statistics, useful as a smoke test that capture produced a real image."""

    name = "image_stats"
    description = "Per-channel mean and standard deviation, clipping ratios"

    @dataclass(frozen=True)
    class Params:
        max_clipped_ratio: float = 0.05
        min_std: float = 0.002

    def process(self, image: np.ndarray, context: ProcessorContext) -> ProcessorResult:
        f = image.astype(np.float64) / 255.0
        means = channel_means(image)
        stds = f.reshape(-1, f.shape[-1]).std(axis=0) if f.ndim == 3 else np.array([f.std()] * 3)
        dark = float((image <= 2).mean())
        bright = float((image >= 253).mean())
        metrics = {
            "mean_rgb": [round(float(v), 4) for v in means],
            "std_rgb": [round(float(v), 4) for v in stds],
            "clipped_dark": round(dark, 4),
            "clipped_bright": round(bright, 4),
        }
        p = self.params
        if float(stds.max()) < p.min_std and 0.02 < float(means.mean()) < 0.98:
            return ProcessorResult(self.name, Status.WARN, metrics=metrics, message="image looks flat")
        if dark + bright > p.max_clipped_ratio:
            return ProcessorResult(self.name, Status.WARN, metrics=metrics, message="many clipped pixels")
        return ProcessorResult(self.name, Status.INFO, metrics=metrics)


@register
class Histogram(Processor):
    """Luma histogram, returned in a small number of bins for the web UI."""

    name = "histogram"
    description = "Luma histogram (default 32 bins)"

    @dataclass(frozen=True)
    class Params:
        bins: int = 32

    def process(self, image: np.ndarray, context: ProcessorContext) -> ProcessorResult:
        if self.params.bins < 2 or self.params.bins > 256:
            raise ValueError("bins must be in [2, 256]")
        hist = histogram(luminance(image), self.params.bins)
        return ProcessorResult(
            self.name,
            Status.INFO,
            metrics={"bins": self.params.bins, "counts": [round(float(v), 5) for v in hist]},
        )


@register
class FrameIntegrity(Processor):
    """Detects frames that are all one value or obviously corrupted.

    A camera that returns a blank or constant buffer is a common failure on
    real rigs (ribbon cable seated badly, sensor not streaming yet).
    """

    name = "frame_integrity"
    description = "Fails blank, black, constant or wrong-size frames"

    @dataclass(frozen=True)
    class Params:
        min_unique_values: int = 4
        # A frame whose brightest pixel is below this has no usable signal
        # (lens cap on, light off). Set to 0 when capturing dark frames on purpose.
        min_peak_value: int = 8
        expected_width: int = 0
        expected_height: int = 0

    def process(self, image: np.ndarray, context: ProcessorContext) -> ProcessorResult:
        p = self.params
        h, w = image.shape[:2]
        unique = int(np.unique(image).size)
        metrics = {"width": w, "height": h, "unique_values": unique}
        if p.expected_width and w != p.expected_width or p.expected_height and h != p.expected_height:
            return ProcessorResult(self.name, Status.FAIL, 0.0, metrics, "unexpected resolution")
        if unique < p.min_unique_values:
            return ProcessorResult(self.name, Status.FAIL, 0.0, metrics, "frame is blank or constant")
        if int(image.max()) < p.min_peak_value:
            return ProcessorResult(self.name, Status.FAIL, 0.0, metrics, "frame has no signal")
        return ProcessorResult(self.name, Status.PASS, 1.0, metrics)


@register
class SharpnessProbe(Processor):
    """Laplacian variance of the luma plane. A starting point, not a feature."""

    name = "sharpness_probe"
    description = "Raw Laplacian variance, no pass/fail threshold"

    def process(self, image: np.ndarray, context: ProcessorContext) -> ProcessorResult:
        value = laplacian_variance(luminance(image))
        return ProcessorResult(self.name, Status.INFO, score=value, metrics={"laplacian_variance": value})
