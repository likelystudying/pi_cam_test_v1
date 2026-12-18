"""Image processors: the plugin point for camera features."""

from picamtest.processors import builtin, planned  # noqa: F401 - registers processors
from picamtest.processors.base import (
    NotImplementedProcessor,
    Processor,
    ProcessorContext,
    ProcessorResult,
    Status,
    available,
    create,
    get_processor_class,
    load_plugins,
    register,
    unregister,
)
from picamtest.processors.pipeline import Pipeline, PipelineResult
from picamtest.processors.planned import PLANNED_FEATURES

__all__ = [
    "PLANNED_FEATURES",
    "NotImplementedProcessor",
    "Pipeline",
    "PipelineResult",
    "Processor",
    "ProcessorContext",
    "ProcessorResult",
    "Status",
    "available",
    "create",
    "get_processor_class",
    "load_plugins",
    "register",
    "unregister",
]
