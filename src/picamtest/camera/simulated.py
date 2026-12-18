"""Simulated Raspberry Pi camera.

The simulator applies a simplified sensor and ISP model to a rendered target:

1. scale radiance by exposure time and analogue gain
2. apply the lens colour cast and vignetting
3. blur according to how far the lens is from the in-focus position
4. add photon shot noise and read noise
5. inject sensor defects (dead, hot and stuck pixels, dust)
6. apply white-balance gains, then clip and quantise to 8 bits

It also runs very small AE and AWB loops when ``AeEnable`` / ``AwbEnable`` are
set, so checks can verify convergence behaviour the same way they would on a
real camera.
"""

from __future__ import annotations

import numpy as np

from picamtest.camera.base import CameraBackend, Frame
from picamtest.camera.scene import Target
from picamtest.config import CameraConfig
from picamtest.imaging import channel_means, gaussian_blur, luminance, to_uint8

# Exposure that maps radiance 1.0 to full scale at unit gain.
REFERENCE_EXPOSURE_US = 10_000
AE_TARGET = 0.45
AE_MAX_EXPOSURE_US = 200_000
AE_MAX_GAIN = 16.0


class SimulatedCamera(CameraBackend):
    """Camera backend that renders synthetic frames with numpy."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        super().__init__()
        self.config = config or CameraConfig()
        self.config.validate()
        self._rng = np.random.default_rng(self.config.seed)
        self._controls = {
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": self.config.exposure_us,
            "AnalogueGain": self.config.analog_gain,
            "ColourGains": (self.config.awb_gains[0], self.config.awb_gains[2]),
            "LensPosition": self.config.lens_position,
        }
        self._defect_map = self._build_defect_map()

    @property
    def resolution(self) -> tuple[int, int]:
        return self.config.width, self.config.height

    @property
    def defect_map(self) -> dict[str, list[tuple[int, int]]]:
        """Ground-truth defect coordinates as ``(x, y)`` lists."""
        return {k: list(v) for k, v in self._defect_map.items()}

    def reseed(self, seed: int) -> None:
        """Reset the noise generator, e.g. to make one check reproducible."""
        self._rng = np.random.default_rng(seed)

    # Sensor model --------------------------------------------------------

    def _build_defect_map(self) -> dict[str, list[tuple[int, int]]]:
        d = self.config.defects
        rng = np.random.default_rng(self.config.seed + 1)
        w, h = self.config.width, self.config.height
        total = d.dead_pixels + d.hot_pixels + d.stuck_pixels
        if total > w * h // 4:
            raise ValueError("too many defects for the sensor size")
        # Keep defects away from the border so 3x3 neighbourhoods exist.
        flat = rng.choice((w - 4) * (h - 4), size=total, replace=False)
        coords = [(int(i % (w - 4)) + 2, int(i // (w - 4)) + 2) for i in flat]
        dust = []
        for _ in range(d.dust_spots):
            dust.append((int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))))
        return {
            "dead": coords[: d.dead_pixels],
            "hot": coords[d.dead_pixels : d.dead_pixels + d.hot_pixels],
            "stuck": coords[d.dead_pixels + d.hot_pixels :],
            "dust": dust,
        }

    def _vignette(self, h: int, w: int) -> np.ndarray:
        if self.config.vignetting <= 0:
            return np.ones((h, w))
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / np.sqrt(2)
        return 1.0 - self.config.vignetting * r**2

    def _defocus_sigma(self) -> float:
        error = abs(float(self._controls["LensPosition"]) - self.config.focus_target)
        return error * self.config.defocus_blur_per_dioptre

    def _apply_defects(self, img: np.ndarray) -> np.ndarray:
        for x, y in self._defect_map["dead"]:
            img[y, x] = 0.0
        for x, y in self._defect_map["hot"]:
            img[y, x] = np.maximum(img[y, x], 0.98)
        for i, (x, y) in enumerate(self._defect_map["stuck"]):
            channel = i % 3
            img[y, x] = 0.0
            img[y, x, channel] = 1.0
        if self._defect_map["dust"]:
            h, w = img.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            for x, y in self._defect_map["dust"]:
                shadow = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 4.0**2))
                img *= (1.0 - 0.35 * shadow)[..., None]
        return img

    def _expose(self, radiance: np.ndarray) -> np.ndarray:
        exposure = float(self._controls["ExposureTime"]) / REFERENCE_EXPOSURE_US
        gain = float(self._controls["AnalogueGain"])
        signal = radiance * exposure * np.asarray(self.config.color_cast)
        signal = signal * self._vignette(*radiance.shape[:2])[..., None]
        sigma = self._defocus_sigma()
        if sigma > 0.05:
            signal = gaussian_blur(signal, sigma)
        signal = np.clip(signal, 0.0, None)
        # Shot noise scales with sqrt(signal); both noise terms are amplified by gain.
        shot = self.config.shot_noise * np.sqrt(signal) * self._rng.standard_normal(signal.shape)
        read = self.config.read_noise * self._rng.standard_normal(signal.shape)
        return (signal + shot + read) * gain

    def _isp(self, raw: np.ndarray) -> np.ndarray:
        r_gain, b_gain = self._controls["ColourGains"]
        gains = np.array([r_gain, 1.0, b_gain])
        return np.clip(raw * gains, 0.0, 1.0)

    # Control loops -------------------------------------------------------

    def _run_ae(self, measured_luma: float) -> None:
        """One step of a proportional AE loop, applied after each frame."""
        measured = max(measured_luma, 1e-4)
        ratio = AE_TARGET / measured
        # Damp the update so the loop converges over a few frames like libcamera.
        ratio = float(np.clip(ratio, 0.25, 4.0)) ** 0.7
        total = float(self._controls["ExposureTime"]) * float(self._controls["AnalogueGain"]) * ratio
        exposure = min(total, AE_MAX_EXPOSURE_US)
        gain = float(np.clip(total / exposure, 1.0, AE_MAX_GAIN))
        self._controls["ExposureTime"] = max(1, int(exposure))
        self._controls["AnalogueGain"] = gain

    def _run_awb(self, raw: np.ndarray) -> None:
        """Gray-world AWB with smoothing, applied after each frame."""
        means = channel_means(np.clip(raw, 0.0, 1.0))
        if means[0] <= 1e-4 or means[2] <= 1e-4:
            return
        target_r = means[1] / means[0]
        target_b = means[1] / means[2]
        r, b = self._controls["ColourGains"]
        alpha = 0.5
        self._controls["ColourGains"] = (
            float(np.clip(r + alpha * (target_r - r), 0.25, 8.0)),
            float(np.clip(b + alpha * (target_b - b), 0.25, 8.0)),
        )

    # Capture -------------------------------------------------------------

    def _capture(self, target: Target, frame_index: int) -> Frame:
        w, h = self.resolution
        rendered = target.render(w, h, frame_index)
        raw = self._expose(rendered.radiance)
        raw = self._apply_defects(raw)
        image = self._isp(raw)
        metadata = {
            "ExposureTime": int(self._controls["ExposureTime"]),
            "AnalogueGain": float(self._controls["AnalogueGain"]),
            "ColourGains": tuple(self._controls["ColourGains"]),
            "LensPosition": float(self._controls["LensPosition"]),
            "Lux": float(luminance(rendered.radiance).mean() * 1000.0),
            "SensorModel": self.config.sensor,
        }
        if self._controls.get("AeEnable"):
            self._run_ae(float(luminance(image).mean()))
        if self._controls.get("AwbEnable"):
            self._run_awb(raw)
        truth = dict(rendered.truth)
        truth["defects"] = self.defect_map
        truth["target"] = target.describe()
        return Frame(image=to_uint8(image), metadata=metadata, truth=truth)
