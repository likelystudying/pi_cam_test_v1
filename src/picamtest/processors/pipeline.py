"""Run a list of processors over an image and summarise the outcome."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from picamtest.processors.base import Processor, ProcessorContext, ProcessorResult, Status, create


@dataclass
class PipelineResult:
    results: list[ProcessorResult] = field(default_factory=list)

    @property
    def overall(self) -> Status:
        statuses = [r.status for r in self.results]
        if any(s is Status.ERROR for s in statuses):
            return Status.ERROR
        if any(s is Status.FAIL for s in statuses):
            return Status.FAIL
        if any(s is Status.WARN for s in statuses):
            return Status.WARN
        if statuses and all(s is Status.SKIPPED for s in statuses):
            return Status.SKIPPED
        return Status.PASS

    def by_name(self) -> dict[str, ProcessorResult]:
        return {r.processor: r for r in self.results}

    def to_dict(self) -> dict[str, Any]:
        return {"overall": self.overall.value, "results": [r.to_dict() for r in self.results]}


class Pipeline:
    """Ordered processors; built from names plus per-processor overrides."""

    def __init__(self, processors: list[Processor]) -> None:
        names = [p.name for p in processors]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate processors in pipeline: {sorted(dupes)}")
        self.processors = processors

    @classmethod
    def from_names(cls, names: list[str] | tuple[str, ...], overrides: dict[str, dict[str, Any]] | None = None) -> "Pipeline":
        overrides = overrides or {}
        return cls([create(n, overrides.get(n)) for n in names])

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.processors]

    def run(self, image: np.ndarray, context: ProcessorContext | None = None, stop_on_failure: bool = False) -> PipelineResult:
        out = PipelineResult()
        for proc in self.processors:
            result = proc.run(image, context)
            out.results.append(result)
            if stop_on_failure and result.status.is_failure:
                break
        return out
