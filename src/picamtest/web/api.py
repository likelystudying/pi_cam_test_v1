"""JSON API handlers. Each handler takes a :class:`Request` and returns a :class:`Response`."""

from __future__ import annotations

from importlib import resources
from typing import Any

from picamtest.hardware.base import HardwareError
from picamtest.processors import available
from picamtest.services.app import Application
from picamtest.services.capture import CaptureError, CaptureRequest
from picamtest.services.targets import describe_targets
from picamtest.storage.store import StoreError
from picamtest.web.router import HttpError, Request, Response, Router

STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}


def _static(name: str) -> bytes:
    try:
        return resources.files("picamtest.web").joinpath("static", name).read_bytes()
    except (FileNotFoundError, IsADirectoryError):
        raise HttpError(404, f"no static file {name!r}") from None


def build_router(app: Application) -> Router:
    r = Router()

    # Static UI -------------------------------------------------------------

    @r.route("GET", "/")
    def index(req: Request) -> Response:
        return Response(200, _static("index.html"), STATIC_TYPES[".html"])

    @r.route("GET", "/static/{name}")
    def static(req: Request, name: str) -> Response:
        suffix = name[name.rfind(".") :] if "." in name else ""
        if suffix not in STATIC_TYPES or "/" in name or ".." in name:
            raise HttpError(404, "not found")
        return Response(200, _static(name), STATIC_TYPES[suffix])

    # Health and hardware -------------------------------------------------

    @r.route("GET", "/api/health")
    def health(req: Request) -> Response:
        data = app.capture.health()
        return Response.json(data, 200 if data["ok"] else 503)

    @r.route("GET", "/api/hardware")
    def hardware(req: Request) -> Response:
        return Response.json({"devices": app.rig.status()})

    @r.route("POST", "/api/hardware/selftest")
    def selftest(req: Request) -> Response:
        results = [res.to_dict() for res in app.rig.self_test()]
        return Response.json({"passed": all(x["passed"] for x in results), "results": results})

    @r.route("POST", "/api/hardware/{name}/connect")
    def connect(req: Request, name: str) -> Response:
        device = _device(name)
        device.connect()
        app.events.emit("hardware", f"{name} connected")
        return Response.json(device.status())

    @r.route("POST", "/api/hardware/{name}/disconnect")
    def disconnect(req: Request, name: str) -> Response:
        device = _device(name)
        device.disconnect()
        app.events.emit("hardware", f"{name} disconnected")
        return Response.json(device.status())

    @r.route("POST", "/api/hardware/{name}/fault")
    def inject_fault(req: Request, name: str) -> Response:
        body = _object(req)
        device = _device(name)
        device.set_fault(str(body.get("reason", "simulated fault")))
        app.events.emit("fault", f"{name} fault injected")
        return Response.json(device.status())

    @r.route("DELETE", "/api/hardware/{name}/fault")
    def clear_fault(req: Request, name: str) -> Response:
        device = _device(name)
        device.clear_fault()
        return Response.json(device.status())

    @r.route("POST", "/api/hardware/illuminator")
    def illuminator(req: Request) -> Response:
        level = _object(req).get("level")
        if not isinstance(level, (int, float)) or isinstance(level, bool):
            raise HttpError(400, "level must be a number")
        app.rig.illuminator.set_level(float(level))
        return Response.json(app.rig.illuminator.status())

    @r.route("POST", "/api/hardware/focus")
    def focus(req: Request) -> Response:
        position = _object(req).get("position")
        if not isinstance(position, (int, float)) or isinstance(position, bool):
            raise HttpError(400, "position must be a number")
        app.rig.focus.move_to(float(position))
        return Response.json(app.rig.focus.status())

    @r.route("POST", "/api/hardware/trigger/press")
    def press(req: Request) -> Response:
        before = app.store.count()
        app.rig.trigger.press()
        return Response.json({"armed": app.capture.trigger_armed, "captured": app.store.count() - before})

    @r.route("POST", "/api/trigger/arm")
    def arm(req: Request) -> Response:
        app.capture.arm_trigger(_capture_request(_object(req)))
        return Response.json({"armed": True})

    @r.route("POST", "/api/trigger/disarm")
    def disarm(req: Request) -> Response:
        app.capture.arm_trigger(None)
        return Response.json({"armed": False})

    # Capture and images --------------------------------------------------

    @r.route("GET", "/api/targets")
    def targets(req: Request) -> Response:
        return Response.json({"targets": describe_targets()})

    @r.route("GET", "/api/processors")
    def processors(req: Request) -> Response:
        return Response.json(
            {
                "default": list(app.config.processing.default_processors),
                "processors": [cls.describe() for cls in available().values()],
            }
        )

    @r.route("POST", "/api/capture")
    def capture(req: Request) -> Response:
        outcome = app.capture.capture(_capture_request(_object(req)))
        return Response.json(outcome.to_dict(), 201)

    @r.route("GET", "/api/images")
    def list_images(req: Request) -> Response:
        limit = req.int_arg("limit", 20, 1, 200)
        offset = req.int_arg("offset", 0, 0, 10**9)
        records = app.store.list(limit=limit, offset=offset, target=req.arg("target"), tag=req.arg("tag"))
        return Response.json(
            {"total": app.store.count(), "limit": limit, "offset": offset, "images": [x.to_dict() for x in records]}
        )

    # Registered before the JSON route so "<id>.png" is not taken as an id.
    @r.route("GET", "/api/images/{image_id}.png")
    def get_png(req: Request, image_id: str) -> Response:
        blob = app.store.read_bytes(image_id)
        return Response(200, blob, "image/png", {"Cache-Control": "max-age=3600"})

    @r.route("GET", "/api/images/{image_id}")
    def get_image(req: Request, image_id: str) -> Response:
        return Response.json(app.store.get(image_id).to_dict())

    @r.route("DELETE", "/api/images/{image_id}")
    def delete_image(req: Request, image_id: str) -> Response:
        app.store.delete(image_id)
        app.events.emit("delete", f"deleted image {image_id}")
        return Response(204, b"")

    @r.route("POST", "/api/images/{image_id}/tags")
    def add_tags(req: Request, image_id: str) -> Response:
        tags = _object(req).get("tags")
        if not isinstance(tags, list) or not all(isinstance(t, str) and t for t in tags):
            raise HttpError(400, "tags must be a list of non-empty strings")
        return Response.json(app.store.add_tags(image_id, tags).to_dict())

    @r.route("POST", "/api/images/{image_id}/process")
    def process(req: Request, image_id: str) -> Response:
        names = _object(req).get("processors")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise HttpError(400, "processors must be a list of strings")
        result = app.capture.reprocess(image_id, names)
        return Response.json(result.to_dict())

    @r.route("GET", "/api/stats")
    def stats(req: Request) -> Response:
        return Response.json(app.store.stats())

    @r.route("GET", "/api/verify")
    def verify(req: Request) -> Response:
        problems = app.store.verify()
        return Response.json({"ok": not problems, "problems": problems})

    # Jobs and events -----------------------------------------------------

    @r.route("POST", "/api/jobs")
    def submit_job(req: Request) -> Response:
        return Response.json(app.jobs.submit(_object(req)).to_dict(), 202)

    @r.route("GET", "/api/jobs")
    def list_jobs(req: Request) -> Response:
        return Response.json({"jobs": [j.to_dict() for j in app.jobs.list()]})

    @r.route("GET", "/api/jobs/{job_id}")
    def get_job(req: Request, job_id: str) -> Response:
        return Response.json(app.jobs.get(job_id).to_dict())

    @r.route("DELETE", "/api/jobs/{job_id}")
    def cancel_job(req: Request, job_id: str) -> Response:
        return Response.json(app.jobs.cancel(job_id).to_dict())

    @r.route("GET", "/api/events")
    def events(req: Request) -> Response:
        since = req.int_arg("since", 0, 0, 10**12)
        items = app.events.since(since, kind=req.arg("kind"))
        return Response.json({"events": [e.to_dict() for e in items]})

    # Helpers -------------------------------------------------------------

    def _device(name: str):
        try:
            return app.rig.device(name)
        except HardwareError as exc:
            raise HttpError(404, str(exc)) from exc

    return r


def _object(req: Request) -> dict[str, Any]:
    body = req.json()
    if not isinstance(body, dict):
        raise HttpError(400, "request body must be a JSON object")
    return body


def _capture_request(body: dict[str, Any]) -> CaptureRequest:
    try:
        return CaptureRequest.from_dict(body)
    except TypeError as exc:
        raise HttpError(400, str(exc)) from exc


def handle(router: Router, request: Request) -> Response:
    """Dispatch and map domain errors to HTTP status codes."""
    try:
        return router.dispatch(request)
    except HttpError as exc:
        return Response.error(exc.status, exc.message)
    except CaptureError as exc:
        return Response.error(exc.status, str(exc))
    except StoreError as exc:
        status = 404 if "no image" in str(exc) else 500
        return Response.error(status, str(exc))
    except HardwareError as exc:
        return Response.error(409, str(exc))
