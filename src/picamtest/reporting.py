"""Reports over stored images and their processor results.

A report covers a set of image records (for example, everything tagged with
one bench run) and can be written as JSON, Markdown or JUnit XML. JUnit lets
CI systems show each image/processor pair as a test case.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picamtest.storage.store import ImageRecord, dumps

FAILING = {"fail", "error"}


@dataclass
class Report:
    title: str
    images: list[ImageRecord]
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def status_counts(self) -> Counter:
        return Counter(r["status"] for img in self.images for r in img.checks.values())

    @property
    def failures(self) -> list[tuple[str, str, dict[str, Any]]]:
        return [
            (img.id, name, res)
            for img in self.images
            for name, res in sorted(img.checks.items())
            if res["status"] in FAILING
        ]

    @property
    def passed(self) -> bool:
        return not self.failures

    def summary(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "generated_at": self.generated_at,
            "images": len(self.images),
            "results": sum(self.status_counts.values()),
            "status_counts": dict(sorted(self.status_counts.items())),
            "passed": self.passed,
        }


def to_json(report: Report) -> str:
    data = report.summary()
    data["image_records"] = [img.to_dict() for img in report.images]
    return json.dumps(json.loads(dumps(data)), indent=2, sort_keys=True)


def _md_escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def to_markdown(report: Report) -> str:
    s = report.summary()
    lines = [
        f"# {report.title}",
        "",
        f"Generated {s['generated_at']}. Overall: **{'PASS' if s['passed'] else 'FAIL'}**.",
        "",
        f"- Images: {s['images']}",
        f"- Results: {s['results']}",
    ]
    for status, count in s["status_counts"].items():
        lines.append(f"- {status}: {count}")
    lines += ["", "| Image | Target | Processor | Status | Score | Message |", "|---|---|---|---|---|---|"]
    for img in report.images:
        for name, res in sorted(img.checks.items()):
            score = "" if res["score"] is None else f"{res['score']:.4g}"
            message = res.get("details", {}).get("message", "")
            lines.append(
                f"| `{img.id}` | {_md_escape(img.target)} | {name} | {res['status']} | {score} | {_md_escape(message)} |"
            )
    if not report.images:
        lines.append("| – | – | – | – | – | no images |")
    return "\n".join(lines) + "\n"


def to_junit(report: Report) -> str:
    counts = report.status_counts
    suite = ET.Element(
        "testsuite",
        name=report.title,
        tests=str(sum(counts.values())),
        failures=str(counts.get("fail", 0)),
        errors=str(counts.get("error", 0)),
        skipped=str(counts.get("skipped", 0)),
        timestamp=report.generated_at,
    )
    for img in report.images:
        for name, res in sorted(img.checks.items()):
            duration = res.get("details", {}).get("duration_ms", 0.0) / 1000.0
            case = ET.SubElement(suite, "testcase", classname=f"{img.target}.{img.id}", name=name, time=f"{duration:.4f}")
            message = res.get("details", {}).get("message", "") or res["status"]
            if res["status"] == "fail":
                ET.SubElement(case, "failure", message=message)
            elif res["status"] == "error":
                ET.SubElement(case, "error", message=message)
            elif res["status"] == "skipped":
                ET.SubElement(case, "skipped", message=message)
    ET.indent(suite)
    return ET.tostring(suite, encoding="unicode", xml_declaration=True) + "\n"


WRITERS = {"json": (to_json, "json"), "markdown": (to_markdown, "md"), "junit": (to_junit, "xml")}


def write_reports(report: Report, out_dir: str | Path, formats: tuple[str, ...] | list[str]) -> list[Path]:
    """Write the report in each format and return the paths written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        if fmt not in WRITERS:
            raise ValueError(f"unknown report format {fmt!r}")
        writer, ext = WRITERS[fmt]
        path = out / f"report.{ext}"
        path.write_text(writer(report), encoding="utf-8")
        paths.append(path)
    return paths
