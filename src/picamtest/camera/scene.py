"""Synthetic test targets.

A :class:`Target` describes what is in front of the lens. The simulator renders
it to a linear radiance image in roughly [0, 1] before applying the sensor
model. Every target also returns ground truth (object boxes, the scene label,
patch locations...) so checks can score themselves against known answers.

Targets are deterministic: the same parameters and ``frame_index`` always give
the same radiance image, independent of the camera's noise seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from picamtest.imaging import BBox, gaussian_blur

Rgb = tuple[float, float, float]


@dataclass
class Rendered:
    """Radiance image plus ground truth for one frame."""

    radiance: np.ndarray
    truth: dict[str, Any] = field(default_factory=dict)


class Target:
    """Base class for anything the camera can be pointed at."""

    name = "target"

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


def _canvas(width: int, height: int, color: Rgb) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.float64)
    img[:] = np.asarray(color, dtype=np.float64)
    return img


def _texture(width: int, height: int, seed: int, sigma: float = 1.0, amplitude: float = 0.15) -> np.ndarray:
    """Smoothed random texture with zero mean, used to give scenes fine detail."""
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((height, width))
    t = gaussian_blur(t, sigma)
    t /= max(1e-9, float(np.abs(t).max()))
    return t * amplitude


def _ellipse_mask(width: int, height: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


@dataclass
class FlatField(Target):
    """Uniform illumination, e.g. a diffuser in front of the lens."""

    level: float = 0.5
    color: Rgb = (1.0, 1.0, 1.0)
    name: str = "flat_field"

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        rgb = tuple(self.level * c for c in self.color)
        return Rendered(_canvas(width, height, rgb), {"level": self.level})


def dark_frame() -> FlatField:
    """Lens cap on: no light reaches the sensor."""
    return FlatField(level=0.0, name="dark_frame")


@dataclass
class GrayChart(Target):
    """A row of neutral gray patches lit by a (possibly tinted) illuminant."""

    levels: tuple[float, ...] = (0.05, 0.18, 0.35, 0.5, 0.7, 0.9)
    illuminant: Rgb = (1.0, 1.0, 1.0)
    background: float = 0.4
    name: str = "gray_chart"

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        img = _canvas(width, height, (self.background,) * 3)
        n = len(self.levels)
        margin_x = width // (4 * n + 2)
        patch_w = (width - 2 * margin_x) // n
        y0, y1 = height // 3, 2 * height // 3
        patches = []
        for i, level in enumerate(self.levels):
            x0 = margin_x + i * patch_w + patch_w // 8
            x1 = margin_x + (i + 1) * patch_w - patch_w // 8
            img[y0:y1, x0:x1] = level
            patches.append({"bbox": BBox(x0, y0, x1, y1), "level": level})
        img *= np.asarray(self.illuminant)
        return Rendered(img, {"patches": patches, "illuminant": self.illuminant})


@dataclass
class FocusChart(Target):
    """Siemens star over a fine checkerboard; rich in high frequencies."""

    spokes: int = 36
    checker: int = 4
    contrast: float = 0.8
    name: str = "focus_chart"

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
        cx, cy = width / 2.0, height / 2.0
        angle = np.arctan2(yy - cy, xx - cx)
        star = (np.sin(angle * self.spokes / 2.0) > 0).astype(np.float64)
        checker = (((xx // self.checker) + (yy // self.checker)) % 2).astype(np.float64)
        radius = np.hypot(xx - cx, yy - cy)
        inside = radius < min(width, height) * 0.45
        pattern = np.where(inside, star, checker)
        lo = 0.5 - self.contrast / 2.0
        gray = lo + self.contrast * pattern
        return Rendered(np.repeat(gray[..., None], 3, axis=2), {"center": (cx, cy)})


@dataclass
class SceneObject:
    """A coloured shape placed in an object-detection scene."""

    bbox: BBox
    color: Rgb
    shape: str = "rect"
    label: str = "object"


@dataclass
class ObjectScene(Target):
    """Textured background with a set of high-contrast objects."""

    objects: list[SceneObject] = field(default_factory=list)
    background: Rgb = (0.25, 0.25, 0.28)
    texture_seed: int = 7
    name: str = "object_scene"

    @classmethod
    def random(cls, count: int, width: int, height: int, seed: int = 0) -> "ObjectScene":
        """Place ``count`` non-overlapping objects at random positions."""
        rng = np.random.default_rng(seed)
        objects: list[SceneObject] = []
        palette = [(0.9, 0.2, 0.2), (0.2, 0.8, 0.3), (0.2, 0.4, 0.9), (0.95, 0.85, 0.2), (0.9, 0.9, 0.9)]
        attempts = 0
        while len(objects) < count and attempts < 500:
            attempts += 1
            w = int(rng.integers(max(8, width // 12), max(9, width // 5)))
            h = int(rng.integers(max(8, height // 12), max(9, height // 5)))
            x0 = int(rng.integers(2, width - w - 2))
            y0 = int(rng.integers(2, height - h - 2))
            box = BBox(x0, y0, x0 + w, y0 + h)
            grown = BBox(x0 - 6, y0 - 6, x0 + w + 6, y0 + h + 6)
            if any(grown.iou(o.bbox) > 0 or _overlaps(grown, o.bbox) for o in objects):
                continue
            shape = "ellipse" if rng.random() < 0.4 else "rect"
            color = palette[int(rng.integers(0, len(palette)))]
            objects.append(SceneObject(box, color, shape))
        return cls(objects=objects, texture_seed=seed + 1)

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        img = _canvas(width, height, self.background)
        img += _texture(width, height, self.texture_seed, amplitude=0.03)[..., None]
        boxes = []
        for obj in self.objects:
            b = obj.bbox
            if obj.shape == "ellipse":
                mask = _ellipse_mask(width, height, *b.center, b.width / 2.0, b.height / 2.0)
                img[mask] = obj.color
            else:
                img[b.y0 : b.y1, b.x0 : b.x1] = obj.color
            boxes.append(b)
        return Rendered(img, {"boxes": boxes, "labels": [o.label for o in self.objects]})


def _overlaps(a: BBox, b: BBox) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


@dataclass
class MovingObject(Target):
    """A square moving at constant velocity over a static textured background.

    The object is visible only for frames in ``[appear, disappear)``, which
    lets the motion check verify that static periods produce no detections.
    """

    size: int = 20
    start: tuple[float, float] = (10.0, 40.0)
    velocity: tuple[float, float] = (6.0, 0.0)
    appear: int = 3
    disappear: int = 10_000
    color: Rgb = (0.9, 0.9, 0.85)
    flicker: float = 0.0
    name: str = "moving_object"

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        img = _canvas(width, height, (0.3, 0.3, 0.3))
        img += _texture(width, height, 99, amplitude=0.05)[..., None]
        if self.flicker:
            # Global illumination flicker, e.g. mains-powered lighting.
            img *= 1.0 + self.flicker * np.sin(frame_index * 2.1)
        visible = self.appear <= frame_index < self.disappear
        box = None
        if visible:
            t = frame_index - self.appear
            x0 = int(round(self.start[0] + self.velocity[0] * t))
            y0 = int(round(self.start[1] + self.velocity[1] * t))
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(width, x0 + self.size), min(height, y0 + self.size)
            if x1c > x0c and y1c > y0c:
                img[y0c:y1c, x0c:x1c] = self.color
                box = BBox(x0c, y0c, x1c, y1c)
        return Rendered(img, {"box": box, "visible": box is not None})


SCENE_KINDS = ("indoor", "outdoor", "low_light")


@dataclass
class NaturalScene(Target):
    """A coarse stand-in for real scenes, used by the scene classifier.

    * ``outdoor``: bright blue sky above textured ground, daylight white point.
    * ``indoor``: medium brightness walls and furniture under warm light.
    * ``low_light``: an indoor layout at a few percent of normal brightness.
    """

    kind: str = "outdoor"
    variant: int = 0
    name: str = "natural_scene"

    def __post_init__(self) -> None:
        if self.kind not in SCENE_KINDS:
            raise ValueError(f"unknown scene kind {self.kind!r}")

    def render(self, width: int, height: int, frame_index: int = 0) -> Rendered:
        rng = np.random.default_rng(self.variant * 31 + SCENE_KINDS.index(self.kind))
        if self.kind == "outdoor":
            img = self._outdoor(width, height, rng)
        else:
            img = self._indoor(width, height, rng)
            if self.kind == "low_light":
                img *= 0.04 + 0.02 * rng.random()
        return Rendered(np.clip(img, 0.0, None), {"label": self.kind})

    def _outdoor(self, width: int, height: int, rng: np.random.Generator) -> np.ndarray:
        horizon = int(height * (0.4 + 0.2 * rng.random()))
        img = np.empty((height, width, 3))
        sky_top = np.array([0.45, 0.65, 0.95])
        sky_bottom = np.array([0.75, 0.85, 0.98])
        ramp = np.linspace(0.0, 1.0, horizon)[:, None, None]
        img[:horizon] = sky_top * (1 - ramp) + sky_bottom * ramp
        ground = np.array([0.35, 0.5, 0.2]) if rng.random() < 0.6 else np.array([0.55, 0.45, 0.3])
        img[horizon:] = ground
        tex = _texture(width, height, int(rng.integers(0, 10_000)), sigma=1.5, amplitude=0.2)
        img[horizon:] += tex[horizon:, :, None]
        return img * (0.95 + 0.1 * rng.random())

    def _indoor(self, width: int, height: int, rng: np.random.Generator) -> np.ndarray:
        wall = np.array([0.55, 0.45, 0.35]) * (0.7 + 0.3 * rng.random())
        img = _canvas(width, height, tuple(wall))
        floor = int(height * 0.7)
        img[floor:] = np.array([0.35, 0.25, 0.18])
        for _ in range(int(rng.integers(2, 5))):
            w = int(rng.integers(width // 8, width // 3))
            h = int(rng.integers(height // 8, height // 3))
            x0 = int(rng.integers(0, width - w))
            y0 = int(rng.integers(0, height - h))
            shade = rng.uniform(0.15, 0.6)
            img[y0 : y0 + h, x0 : x0 + w] = np.array([shade * 1.1, shade, shade * 0.8])
        img += _texture(width, height, int(rng.integers(0, 10_000)), amplitude=0.04)[..., None]
        # Warm tungsten-ish illuminant.
        return img * np.array([1.15, 1.0, 0.75]) * 0.55
