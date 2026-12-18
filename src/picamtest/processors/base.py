"""Processor plugin interface.

A processor takes one stored image (plus its capture metadata) and returns a
:class:`ProcessorResult`. Feature work, such as exposure or sharpness checks,
plugs in here: subclass :class:`Processor`, decorate it with :func:`register`, and list
its name in ``[processing] default_processors`` or pass it to the capture API.

Parameters are a frozen dataclass declared as ``Params`` on the class. Values
from ``[processors.<name>]`` in the config are merged onto the defaults, and
unknown keys are rejected.
"""

from __future__ import annotations

import abc
import importlib
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, ClassVar

import numpy as np

from picamtest.config import ConfigError, merge_params


class Status(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    WARN = "warn"
    INFO = "info"
    SKIPPED = "skipped"
    ERROR = "error"

    @property
    def is_failure(self) -> bool:
        return self in (Status.FAIL, Status.ERROR)


@dataclass
class ProcessorResult:
    processor: str
    status: Status
    score: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "processor": self.processor,
            "status": self.status.value,
            "score": self.score,
            "metrics": self.metrics,
            "message": self.message,
            "duration_ms": round(self.duration_ms, 3),
        }


@dataclass(frozen=True)
class NoParams:
    """Placeholder for processors without parameters."""


@dataclass
class ProcessorContext:
    """Everything a processor may look at besides the pixels."""

    image_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    truth: dict[str, Any] = field(default_factory=dict)
    target: str = "unknown"


class Processor(abc.ABC):
    """Base class for every image processor."""

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    version: ClassVar[str] = "0.1"
    implemented: ClassVar[bool] = True
    Params: ClassVar[type] = NoParams

    def __init__(self, overrides: dict[str, Any] | None = None) -> None:
        self.params = merge_params(self.Params(), overrides or {}, self.name)

    def run(self, image: np.ndarray, context: ProcessorContext | None = None) -> ProcessorResult:
        """Validate input, time the call and turn exceptions into ERROR results."""
        ctx = context or ProcessorContext()
        start = time.perf_counter()
        try:
            self._check_image(image)
            result = self.process(image, ctx)
        except Exception as exc:  # noqa: BLE001 - a bad plugin must not kill the server
            result = ProcessorResult(self.name, Status.ERROR, message=f"{type(exc).__name__}: {exc}")
        result.processor = self.name
        result.duration_ms = (time.perf_counter() - start) * 1000.0
        return result

    @staticmethod
    def _check_image(image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a numpy array")
        if image.dtype != np.uint8:
            raise TypeError(f"image must be uint8, got {image.dtype}")
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError(f"unsupported image shape {image.shape}")

    @abc.abstractmethod
    def process(self, image: np.ndarray, context: ProcessorContext) -> ProcessorResult:
        """Analyse one image."""

    @classmethod
    def describe(cls) -> dict[str, Any]:
        params = asdict(cls.Params()) if cls.Params is not NoParams else {}
        return {
            "name": cls.name,
            "description": cls.description,
            "version": cls.version,
            "implemented": cls.implemented,
            "params": params,
        }


class NotImplementedProcessor(Processor):
    """A named slot for a planned feature. Always returns SKIPPED."""

    implemented = False

    def process(self, image: np.ndarray, context: ProcessorContext) -> ProcessorResult:
        return ProcessorResult(self.name, Status.SKIPPED, message="not implemented yet")


# Registry ----------------------------------------------------------------

_REGISTRY: dict[str, type[Processor]] = {}


def register(cls: type[Processor]) -> type[Processor]:
    """Class decorator that adds a processor to the registry.

    A later registration with the same name replaces an unimplemented
    placeholder, so a real implementation can take over a planned slot.
    """
    if not cls.name:
        raise ValueError(f"{cls.__name__} must define a name")
    existing = _REGISTRY.get(cls.name)
    if existing is not None and not cls.implemented and existing.implemented:
        # A real implementation was imported first; keep it.
        return cls
    if existing is not None and existing is not cls and existing.implemented:
        raise ValueError(f"processor {cls.name!r} is already registered by {existing.__name__}")
    _REGISTRY[cls.name] = cls
    return cls


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def available() -> dict[str, type[Processor]]:
    return dict(sorted(_REGISTRY.items()))


def get_processor_class(name: str) -> type[Processor]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ConfigError(f"unknown processor {name!r}; available: {sorted(_REGISTRY)}") from None


def create(name: str, overrides: dict[str, Any] | None = None) -> Processor:
    return get_processor_class(name)(overrides)


def load_plugins(modules: tuple[str, ...] | list[str]) -> list[str]:
    """Import plugin modules so their ``@register`` decorators run."""
    loaded = []
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError as exc:
            raise ConfigError(f"cannot import processor plugin {module!r}: {exc}") from exc
        loaded.append(module)
    return loaded
