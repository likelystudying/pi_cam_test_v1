"""Command-line entry point: ``picamtest <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Sequence

from picamtest import __version__
from picamtest.config import ConfigError, SuiteConfig, load_config
from picamtest.processors import available
from picamtest.reporting import Report, write_reports
from picamtest.services import CaptureError, CaptureRequest, create_app, describe_targets
from picamtest.storage.store import StoreError


def _load(args: argparse.Namespace) -> SuiteConfig:
    cfg = load_config(args.config) if args.config else SuiteConfig()
    if args.data:
        cfg = cfg.with_storage_root(args.data)
    return cfg


def _print(data: Any) -> None:
    from picamtest.storage.store import dumps

    print(json.dumps(json.loads(dumps(data)), indent=2))


def cmd_serve(args: argparse.Namespace) -> int:
    from picamtest.web import WebServer

    app = create_app(_load(args))
    server = WebServer(app, host=args.host, port=args.port)
    print(f"picamtest serving on {server.url} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        app.close()
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    app = create_app(_load(args))
    try:
        target: dict[str, Any] = json.loads(args.params) if args.params else {}
        target["type"] = args.target
        request = CaptureRequest(
            target=target,
            count=args.count,
            processors=args.processor or [],
            tags=args.tag or [],
            sequence=args.sequence,
        )
        outcome = app.capture.capture(request)
        for image in outcome.images:
            print(f"{image.record.id}  {image.record.target:<14} {image.pipeline.overall.value}")
        return 1 if any(i.pipeline.overall.is_failure for i in outcome.images) else 0
    finally:
        app.close()


def cmd_list(args: argparse.Namespace) -> int:
    app = create_app(_load(args))
    try:
        for rec in app.store.list(limit=args.limit, target=args.target_filter, tag=args.tag_filter):
            print(f"{rec.id}  {rec.created_at}  {rec.target:<14} {rec.width}x{rec.height}  {','.join(rec.tags)}")
        return 0
    finally:
        app.close()


def cmd_show(args: argparse.Namespace) -> int:
    app = create_app(_load(args))
    try:
        _print(app.store.get(args.image_id).to_dict())
        return 0
    finally:
        app.close()


def cmd_report(args: argparse.Namespace) -> int:
    app = create_app(_load(args))
    try:
        records = [app.store.get(r.id) for r in app.store.list(limit=1000, tag=args.tag_filter)]
        report = Report(title=args.title, images=records)
        formats = args.format or list(app.config.processing.report_formats)
        for path in write_reports(report, args.out, formats):
            print(path)
        return 0 if report.passed else 1
    finally:
        app.close()


def cmd_selftest(args: argparse.Namespace) -> int:
    app = create_app(_load(args))
    try:
        results = app.rig.self_test()
        for r in results:
            print(f"{'PASS' if r.passed else 'FAIL'}  {r.device:<16} {json.dumps(r.details)}")
        return 0 if all(r.passed for r in results) else 1
    finally:
        app.close()


def cmd_verify(args: argparse.Namespace) -> int:
    app = create_app(_load(args))
    try:
        problems = app.store.verify()
        for p in problems:
            print(f"{p['id']}  {p['problem']}")
        print(f"{app.store.count()} images checked, {len(problems)} problem(s)")
        return 1 if problems else 0
    finally:
        app.close()


def cmd_processors(args: argparse.Namespace) -> int:
    for name, cls in available().items():
        flag = "" if cls.implemented else "  (planned)"
        print(f"{name:<22} {cls.description}{flag}")
    return 0


def cmd_targets(args: argparse.Namespace) -> int:
    for t in describe_targets():
        print(f"{t['type']:<12} {t['description']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="picamtest", description="Raspberry Pi camera test framework (simulated rig)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-c", "--config", help="TOML config file")
    parser.add_argument("--data", help="storage directory (overrides [storage] root)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the web server")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("capture", help="capture and store images")
    p.add_argument("target", help="target type, see 'picamtest targets'")
    p.add_argument("--params", help="target parameters as JSON")
    p.add_argument("-n", "--count", type=int, default=1)
    p.add_argument("-p", "--processor", action="append", help="extra processor to run (repeatable)")
    p.add_argument("-t", "--tag", action="append", help="tag to attach (repeatable)")
    p.add_argument("--sequence", action="store_true", help="number frames 0..n-1 (for moving targets)")
    p.set_defaults(func=cmd_capture)

    p = sub.add_parser("list", help="list stored images")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--target", dest="target_filter")
    p.add_argument("--tag", dest="tag_filter")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="print one image record as JSON")
    p.add_argument("image_id")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("report", help="write reports for stored images")
    p.add_argument("--out", default="reports")
    p.add_argument("--title", default="picamtest report")
    p.add_argument("--tag", dest="tag_filter")
    p.add_argument("-f", "--format", action="append", choices=["json", "markdown", "junit"])
    p.set_defaults(func=cmd_report)

    sub.add_parser("selftest", help="run hardware self-tests").set_defaults(func=cmd_selftest)
    sub.add_parser("verify", help="check stored files against the index").set_defaults(func=cmd_verify)
    sub.add_parser("processors", help="list processors").set_defaults(func=cmd_processors)
    sub.add_parser("targets", help="list target types").set_defaults(func=cmd_targets)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        return int(args.func(args))
    except (ConfigError, CaptureError, StoreError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
