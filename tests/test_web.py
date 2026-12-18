"""End-to-end tests: real HTTP server on a free port, real requests."""

import json
import urllib.error
import urllib.request

import pytest

from picamtest.storage import decode_png
from picamtest.web import WebServer
from picamtest.web.router import HttpError, Request, Router


@pytest.fixture
def server(app):
    srv = WebServer(app, host="127.0.0.1", port=0)
    srv.start_background()
    yield srv
    srv.shutdown()


def call(server, method, path, body=None, raw=False):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(server.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            payload = res.read()
            status, ctype = res.status, res.headers["Content-Type"]
    except urllib.error.HTTPError as err:
        payload, status, ctype = err.read(), err.code, err.headers["Content-Type"]
    if raw:
        return status, ctype, payload
    return status, (json.loads(payload) if payload else None)


def test_index_and_static(server):
    status, ctype, body = call(server, "GET", "/", raw=True)
    assert status == 200 and ctype.startswith("text/html") and b"picamtest" in body
    status, ctype, _ = call(server, "GET", "/static/app.js", raw=True)
    assert status == 200 and ctype == "text/javascript"
    assert call(server, "GET", "/static/secret.py")[0] == 404


def test_capture_store_view_delete_flow(server):
    status, data = call(server, "POST", "/api/capture", {"target": {"type": "objects", "count": 2}, "count": 2, "processors": ["frame_integrity"], "tags": ["e2e"]})
    assert status == 201 and data["count"] == 2
    image_id = data["images"][0]["id"]
    assert data["images"][0]["processing"]["overall"] == "pass"

    status, listing = call(server, "GET", "/api/images?limit=10&tag=e2e")
    assert status == 200 and listing["total"] == 2 and len(listing["images"]) == 2

    status, record = call(server, "GET", f"/api/images/{image_id}")
    assert record["checks"]["frame_integrity"]["status"] == "pass"

    status, ctype, png = call(server, "GET", f"/api/images/{image_id}.png", raw=True)
    assert status == 200 and ctype == "image/png"
    assert decode_png(png)[0].shape == (72, 96, 3)

    assert call(server, "DELETE", f"/api/images/{image_id}")[0] == 204
    assert call(server, "GET", f"/api/images/{image_id}")[0] == 404


def test_validation_errors(server):
    assert call(server, "POST", "/api/capture", {"target": "laser"})[0] == 400
    assert call(server, "POST", "/api/capture", b"{not json")[0] == 400
    assert call(server, "POST", "/api/capture", [1, 2])[0] == 400
    assert call(server, "POST", "/api/capture", {"count": 999})[0] == 400
    assert call(server, "GET", "/api/images?limit=abc")[0] == 400
    assert call(server, "GET", "/api/nothing")[0] == 404
    assert call(server, "DELETE", "/api/health")[0] == 405


def test_body_size_limit(server):
    big = b"{" + b" " * 2_000_000 + b"}"
    assert call(server, "POST", "/api/capture", big)[0] == 413


def test_hardware_endpoints(server, app):
    status, data = call(server, "GET", "/api/hardware")
    assert status == 200 and len(data["devices"]) == 5
    status, data = call(server, "POST", "/api/hardware/selftest")
    assert data["passed"]
    assert call(server, "POST", "/api/hardware/illuminator", {"level": 0.4})[1]["level"] == 0.4
    assert call(server, "POST", "/api/hardware/illuminator", {"level": 3})[0] == 409
    assert call(server, "POST", "/api/hardware/illuminator", {"level": "x"})[0] == 400
    assert call(server, "POST", "/api/hardware/focus", {"position": 2.0})[1]["position"] == 2.0
    assert call(server, "POST", "/api/hardware/nope/fault")[0] == 404


def test_fault_then_recover(server):
    call(server, "POST", "/api/hardware/camera0/fault", {"reason": "cable"})
    status, data = call(server, "GET", "/api/health")
    assert status == 503 and not data["ok"]
    status, data = call(server, "POST", "/api/capture", {})
    assert status == 503 and "cable" in data["error"]
    call(server, "DELETE", "/api/hardware/camera0/fault")
    assert call(server, "POST", "/api/capture", {})[0] == 201


def test_disconnect_and_reconnect(server):
    call(server, "POST", "/api/hardware/led_panel/disconnect")
    assert call(server, "POST", "/api/hardware/illuminator", {"level": 0.5})[0] == 409
    call(server, "POST", "/api/hardware/led_panel/connect")
    assert call(server, "POST", "/api/hardware/illuminator", {"level": 0.5})[0] == 200


def test_trigger_flow(server):
    assert call(server, "POST", "/api/hardware/trigger/press")[1] == {"armed": False, "captured": 0}
    call(server, "POST", "/api/trigger/arm", {"target": "dark"})
    assert call(server, "POST", "/api/hardware/trigger/press")[1]["captured"] == 1
    call(server, "POST", "/api/trigger/disarm")


def test_metadata_endpoints(server):
    assert len(call(server, "GET", "/api/targets")[1]["targets"]) == 7
    procs = call(server, "GET", "/api/processors")[1]
    planned = [p["name"] for p in procs["processors"] if not p["implemented"]]
    assert len(planned) == 10 and procs["default"] == ["image_stats"]


def test_tags_reprocess_stats_verify(server):
    image_id = call(server, "POST", "/api/capture", {})[1]["images"][0]["id"]
    assert call(server, "POST", f"/api/images/{image_id}/tags", {"tags": ["x"]})[1]["tags"] == ["x"]
    assert call(server, "POST", f"/api/images/{image_id}/tags", {"tags": [""]})[0] == 400
    status, data = call(server, "POST", f"/api/images/{image_id}/process", {"processors": ["histogram"]})
    assert status == 200 and data["results"][0]["processor"] == "histogram"
    assert call(server, "GET", "/api/stats")[1]["images"] == 1
    assert call(server, "GET", "/api/verify")[1]["ok"]


def test_jobs_and_events(server, app):
    status, job = call(server, "POST", "/api/jobs", {"kind": "burst", "frames": 2})
    assert status == 202
    app.jobs.wait(job["id"])
    assert call(server, "GET", f"/api/jobs/{job['id']}")[1]["state"] == "done"
    assert len(call(server, "GET", "/api/jobs")[1]["jobs"]) == 1
    assert call(server, "GET", "/api/jobs/missing")[0] == 404
    assert call(server, "POST", "/api/jobs", {"kind": "video"})[0] == 400
    events = call(server, "GET", "/api/events?kind=job")[1]["events"]
    assert events and all(e["kind"] == "job" for e in events)


def test_router_unit():
    r = Router()
    r.add("GET", "/a/{x}.png", lambda req, x: x)
    r.add("GET", "/a/{x}", lambda req, x: "json:" + x)
    assert r.dispatch(Request("GET", "/a/abc.png")) == "abc"
    assert r.dispatch(Request("GET", "/a/abc")) == "json:abc"
    with pytest.raises(HttpError) as exc:
        r.dispatch(Request("POST", "/a/abc"))
    assert exc.value.status == 405
