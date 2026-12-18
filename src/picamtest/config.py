"""Configuration loading for camera test suites.

A configuration is a TOML file with these tables:

``[camera]``
    Which backend to use and, for the simulator, the sensor characteristics to
    emulate (resolution, noise, colour cast, defects and so on).

``[hardware]``, ``[storage]``, ``[web]``
    Mock rig settings, where images are stored, and the HTTP server.

``[processing]``
    Processors run on every capture and plugin modules to import.

``[processors.<name>]``
    Per-processor parameter overrides. Unknown keys are rejected so typos in a
    threshold name fail loudly instead of silently using the default.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

SUPPORTED_BACKENDS = ("simulated", "picamera2")
SUPPORTED_FORMATS = ("json", "markdown", "junit")


class ConfigError(ValueError):
    """Raised for invalid or inconsistent configuration."""


@dataclass(frozen=True)
class DefectConfig:
    """Sensor defects injected by the simulator."""

    dead_pixels: int = 0
    hot_pixels: int = 0
    stuck_pixels: int = 0
    dust_spots: int = 0


@dataclass(frozen=True)
class CameraConfig:
    """Camera backend settings. Most fields only apply to the simulator."""

    backend: str = "simulated"
    sensor: str = "imx708"
    width: int = 320
    height: int = 240
    seed: int = 1234
    exposure_us: int = 10000
    analog_gain: float = 1.0
    # Multiplicative per-channel cast applied before white balance (R, G, B).
    color_cast: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Per-channel gains the ISP applies; (1, 1, 1) means AWB disabled.
    awb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Photon shot noise scale and constant read noise, both in [0, 1] units.
    shot_noise: float = 0.01
    read_noise: float = 0.004
    # Lens position in dioptres; the simulated scene is in focus at ``focus_target``.
    lens_position: float = 1.0
    focus_target: float = 1.0
    # Gaussian blur sigma per dioptre of defocus.
    defocus_blur_per_dioptre: float = 1.5
    vignetting: float = 0.0
    defects: DefectConfig = field(default_factory=DefectConfig)

    def validate(self) -> None:
        if self.backend not in SUPPORTED_BACKENDS:
            raise ConfigError(f"unknown camera backend {self.backend!r}; expected one of {SUPPORTED_BACKENDS}")
        if self.width < 16 or self.height < 16:
            raise ConfigError("camera resolution must be at least 16x16")
        if self.exposure_us <= 0:
            raise ConfigError("exposure_us must be positive")
        if self.analog_gain < 1.0:
            raise ConfigError("analog_gain must be >= 1.0")
        for name in ("color_cast", "awb_gains"):
            value = getattr(self, name)
            if len(value) != 3 or any(v <= 0 for v in value):
                raise ConfigError(f"{name} must be three positive numbers")
        if self.shot_noise < 0 or self.read_noise < 0:
            raise ConfigError("noise parameters must be non-negative")
        if not 0.0 <= self.vignetting < 1.0:
            raise ConfigError("vignetting must be in [0, 1)")


@dataclass(frozen=True)
class HardwareConfig:
    """Mock rig settings applied when the rig is built."""

    illuminator_level: float = 1.0
    focus_min: float = 0.0
    focus_max: float = 10.0
    focus_step: float = 0.05
    ambient_celsius: float = 25.0
    max_safe_celsius: float = 70.0

    def validate(self) -> None:
        if not 0.0 <= self.illuminator_level <= 1.0:
            raise ConfigError("illuminator_level must be in [0, 1]")
        if self.focus_max <= self.focus_min or self.focus_step <= 0:
            raise ConfigError("focus range must be increasing and focus_step positive")
        if self.max_safe_celsius <= self.ambient_celsius:
            raise ConfigError("max_safe_celsius must be above ambient_celsius")


@dataclass(frozen=True)
class StorageConfig:
    """Where captured images and the index live."""

    root: str = "data"
    max_images: int = 10_000

    def validate(self) -> None:
        if not self.root:
            raise ConfigError("storage root must not be empty")
        if self.max_images < 1:
            raise ConfigError("max_images must be >= 1")


@dataclass(frozen=True)
class WebConfig:
    """HTTP server settings."""

    host: str = "127.0.0.1"
    port: int = 8080
    max_body_bytes: int = 1_000_000
    max_capture_count: int = 50

    def validate(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ConfigError("port must be in [0, 65535]")
        if self.max_body_bytes < 1024:
            raise ConfigError("max_body_bytes must be at least 1024")
        if self.max_capture_count < 1:
            raise ConfigError("max_capture_count must be >= 1")


@dataclass(frozen=True)
class ProcessingConfig:
    """Processors run automatically on every capture, and plugin modules to import."""

    default_processors: tuple[str, ...] = ("image_stats",)
    plugins: tuple[str, ...] = ()
    report_formats: tuple[str, ...] = ("json",)

    def validate(self) -> None:
        bad = [f for f in self.report_formats if f not in SUPPORTED_FORMATS]
        if bad:
            raise ConfigError(f"unknown report format(s) {bad}; expected {SUPPORTED_FORMATS}")


@dataclass(frozen=True)
class SuiteConfig:
    """Top-level configuration."""

    name: str = "default"
    camera: CameraConfig = field(default_factory=CameraConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    web: WebConfig = field(default_factory=WebConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    processors: dict[str, dict[str, Any]] = field(default_factory=dict)

    def validate(self) -> None:
        self.camera.validate()
        self.hardware.validate()
        self.storage.validate()
        self.web.validate()
        self.processing.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_camera(self, **changes: Any) -> "SuiteConfig":
        """Return a copy with some camera fields replaced."""
        return replace(self, camera=replace(self.camera, **changes))

    def with_storage_root(self, root: str) -> "SuiteConfig":
        return replace(self, storage=replace(self.storage, root=root))


def _build_dataclass(cls: type, data: dict[str, Any], section: str) -> Any:
    """Construct a frozen dataclass from a dict, rejecting unknown keys."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"unknown key(s) in [{section}]: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> SuiteConfig:
    """Build and validate a :class:`SuiteConfig` from parsed TOML or JSON data."""
    data = dict(data)
    sections = {"hardware": HardwareConfig, "storage": StorageConfig, "web": WebConfig, "processing": ProcessingConfig}
    top_known = {"name", "camera", "processors", *sections}
    unknown = set(data) - top_known
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {sorted(unknown)}")

    camera_data = dict(data.get("camera", {}))
    defects = _build_dataclass(DefectConfig, camera_data.pop("defects", {}), "camera.defects")
    camera = replace(_build_dataclass(CameraConfig, camera_data, "camera"), defects=defects)

    built = {key: _build_dataclass(cls, data.get(key, {}), key) for key, cls in sections.items()}

    processors = data.get("processors", {})
    if not isinstance(processors, dict) or not all(isinstance(v, dict) for v in processors.values()):
        raise ConfigError("[processors] must be a table of tables, e.g. [processors.image_stats]")

    cfg = SuiteConfig(name=str(data.get("name", "default")), camera=camera, processors=dict(processors), **built)
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> SuiteConfig:
    """Load a suite configuration from a TOML file."""
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    try:
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {p}: {exc}") from exc
    return config_from_dict(data)


def merge_params(defaults: Any, overrides: dict[str, Any], check_name: str) -> Any:
    """Apply a ``[processors.<name>]`` table onto a processor's parameter dataclass."""
    known = {f.name for f in fields(defaults)}
    unknown = set(overrides) - known
    if unknown:
        raise ConfigError(f"unknown parameter(s) for processor {check_name!r}: {sorted(unknown)}")
    cleaned = {k: tuple(v) if isinstance(v, list) else v for k, v in overrides.items()}
    return replace(defaults, **cleaned)
