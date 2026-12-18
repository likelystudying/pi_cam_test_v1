"""Build camera targets from JSON specs sent by the web layer or the CLI.

A spec is a dict with a ``type`` key and optional parameters, e.g.::

    {"type": "gray_chart", "illuminant": [1.1, 1.0, 0.8]}
    {"type": "objects", "count": 4, "seed": 3}
"""

from __future__ import annotations

from typing import Any, Callable

from picamtest.camera.scene import (
    SCENE_KINDS,
    FlatField,
    FocusChart,
    GrayChart,
    MovingObject,
    NaturalScene,
    ObjectScene,
    Target,
    dark_frame,
)


class TargetSpecError(ValueError):
    """Raised for unknown target types or bad parameters."""


def _floats(value: Any, n: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise TargetSpecError(f"{field} must be a list of {n} numbers")
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise TargetSpecError(f"{field} must contain numbers") from exc


def _number(spec: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    value = spec.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TargetSpecError(f"{key} must be a number")
    if not lo <= value <= hi:
        raise TargetSpecError(f"{key} must be in [{lo}, {hi}]")
    return float(value)


def _flat(spec: dict[str, Any], size: tuple[int, int]) -> Target:
    color = _floats(spec.get("color", [1, 1, 1]), 3, "color")
    return FlatField(level=_number(spec, "level", 0.5, 0.0, 2.0), color=color)  # type: ignore[arg-type]


def _dark(spec: dict[str, Any], size: tuple[int, int]) -> Target:
    return dark_frame()


def _gray(spec: dict[str, Any], size: tuple[int, int]) -> Target:
    illuminant = _floats(spec.get("illuminant", [1, 1, 1]), 3, "illuminant")
    return GrayChart(illuminant=illuminant)  # type: ignore[arg-type]


def _focus(spec: dict[str, Any], size: tuple[int, int]) -> Target:
    return FocusChart(spokes=int(_number(spec, "spokes", 36, 4, 360)))


def _objects(spec: dict[str, Any], size: tuple[int, int]) -> Target:
    count = int(_number(spec, "count", 3, 0, 20))
    seed = int(_number(spec, "seed", 0, 0, 2**31))
    return ObjectScene.random(count, size[0], size[1], seed=seed)


def _moving(spec: dict[str, Any], size: tuple[int, int]) -> Target:
    velocity = _floats(spec.get("velocity", [6, 0]), 2, "velocity")
    return MovingObject(
        size=int(_number(spec, "size", 20, 2, 200)),
        velocity=velocity,  # type: ignore[arg-type]
        appear=int(_number(spec, "appear", 0, 0, 10_000)),
    )


def _scene(spec: dict[str, Any], size: tuple[int, int]) -> Target:
    kind = spec.get("kind", "outdoor")
    if kind not in SCENE_KINDS:
        raise TargetSpecError(f"kind must be one of {SCENE_KINDS}")
    return NaturalScene(kind=kind, variant=int(_number(spec, "variant", 0, 0, 10_000)))


BUILDERS: dict[str, tuple[Callable[[dict[str, Any], tuple[int, int]], Target], str]] = {
    "flat": (_flat, "Uniform field; params: level, color"),
    "dark": (_dark, "Lens cap on"),
    "gray_chart": (_gray, "Six neutral patches; params: illuminant"),
    "focus_chart": (_focus, "Siemens star over a checkerboard; params: spokes"),
    "objects": (_objects, "Random coloured shapes; params: count, seed"),
    "moving": (_moving, "Moving square for sequences; params: size, velocity, appear"),
    "scene": (_scene, "Indoor, outdoor or low-light scene; params: kind, variant"),
}


def build_target(spec: dict[str, Any] | str | None, size: tuple[int, int]) -> Target:
    """Turn a spec (or a bare type name) into a :class:`Target`."""
    if spec is None:
        spec = {"type": "gray_chart"}
    if isinstance(spec, str):
        spec = {"type": spec}
    if not isinstance(spec, dict):
        raise TargetSpecError("target must be an object with a 'type' field")
    kind = spec.get("type")
    if kind not in BUILDERS:
        raise TargetSpecError(f"unknown target type {kind!r}; expected one of {sorted(BUILDERS)}")
    builder, _ = BUILDERS[kind]
    return builder(spec, size)


def describe_targets() -> list[dict[str, str]]:
    return [{"type": name, "description": text} for name, (_, text) in sorted(BUILDERS.items())]
