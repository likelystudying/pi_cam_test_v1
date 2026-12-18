import json
import xml.etree.ElementTree as ET

import pytest

from picamtest.cli import main
from picamtest.reporting import Report, to_json, to_junit, to_markdown, write_reports
from picamtest.services import CaptureRequest


@pytest.fixture
def records(app):
    app.capture.capture(CaptureRequest(count=2, processors=["frame_integrity", "lens_shading"]))
    app.capture.capture(CaptureRequest(target="dark", processors=["frame_integrity"]))
    return [app.store.get(r.id) for r in app.store.list()]


def test_report_summary_counts_failures(records):
    report = Report("bench", records)
    s = report.summary()
    assert s["images"] == 3
    assert not report.passed  # the dark frame fails frame_integrity
    assert report.status_counts["skipped"] == 2


def test_report_formats(records, tmp_path):
    report = Report("bench | 1", records)
    data = json.loads(to_json(report))
    assert data["images"] == 3 and len(data["image_records"]) == 3
    md = to_markdown(report)
    assert "bench | 1" in md and "**FAIL**" in md
    suite = ET.fromstring(to_junit(report).split("?>", 1)[1])
    assert suite.get("failures") == "1" and suite.get("skipped") == "2"
    paths = write_reports(report, tmp_path / "out", ["json", "markdown", "junit"])
    assert [p.name for p in paths] == ["report.json", "report.md", "report.xml"]
    with pytest.raises(ValueError):
        write_reports(report, tmp_path, ["pdf"])


def test_empty_report():
    assert "no images" in to_markdown(Report("empty", []))
    assert Report("empty", []).passed


def test_cli_capture_list_show_report(tmp_path, capsys):
    data = str(tmp_path / "d")
    assert main(["--data", data, "capture", "objects", "--params", '{"count": 2}', "-n", "2", "-t", "cli"]) == 0
    ids = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert len(ids) == 2
    assert main(["--data", data, "list", "--tag", "cli"]) == 0
    assert ids[0] in capsys.readouterr().out
    assert main(["--data", data, "show", ids[0]]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == ids[0]
    assert main(["--data", data, "report", "--out", str(tmp_path / "r"), "-f", "markdown"]) == 0
    assert (tmp_path / "r" / "report.md").exists()


def test_cli_failure_exit_codes(tmp_path, capsys):
    data = str(tmp_path / "d")
    assert main(["--data", data, "capture", "dark", "-p", "frame_integrity"]) == 1
    assert main(["--data", data, "capture", "laser"]) == 2
    assert "unknown target" in capsys.readouterr().err
    assert main(["--data", data, "show", "missing"]) == 2


def test_cli_info_commands(tmp_path, capsys):
    data = str(tmp_path / "d")
    assert main(["processors"]) == 0
    assert "(planned)" in capsys.readouterr().out
    assert main(["targets"]) == 0
    assert main(["--data", data, "selftest"]) == 0
    assert main(["--data", data, "verify"]) == 0
    assert main(["-c", "configs/default.toml", "--data", data, "selftest"]) == 0
