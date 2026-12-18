# pi_cam_test_v1 (picamtest)

Repository: https://github.com/likelystudying/pi_cam_test_v1

A camera test framework for Raspberry Pi camera modules. Everything runs in
simulation: a numpy-based camera model and mock rig hardware stand in for the
real devices, so you can develop and test the full stack on any machine.

The end-to-end flow:

```
browser / CLI ──► web API ──► CaptureService ──► mock rig (camera, LED, focus motor, trigger, thermometer)
                                    │
                                    ├──► ImageStore (PNG files + SQLite index)
                                    └──► processor pipeline ──► results stored with the image
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest                                  # 125 tests, ~6 s
picamtest serve --port 8080             # then open http://127.0.0.1:8080
```

Only `numpy` is required at runtime. The web layer uses the standard library's
`http.server`, and PNG encoding uses `zlib`, so nothing else needs installing.

## CLI

| Command | What it does |
|---|---|
| `picamtest serve` | Run the web UI and JSON API |
| `picamtest capture <target> [-n N] [-p proc] [-t tag] [--params JSON]` | Capture, store and process images |
| `picamtest list [--tag T] [--target T]` | List stored images |
| `picamtest show <id>` | Print one image record |
| `picamtest report [-f json\|markdown\|junit] [--tag T]` | Write reports; exit 1 if any result failed |
| `picamtest selftest` | Run hardware self-tests |
| `picamtest verify` | Check stored files against their SHA-256 |
| `picamtest processors` / `targets` | List processors and target types |

Global options: `-c configs/default.toml`, `--data DIR`.

## Web API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Rig status; 503 if any device is faulted or disconnected |
| GET | `/api/hardware` | All devices and their state |
| POST | `/api/hardware/selftest` | Self-test every device |
| POST | `/api/hardware/illuminator` | `{"level": 0..1}` |
| POST | `/api/hardware/focus` | `{"position": dioptres}` |
| POST | `/api/hardware/{name}/fault` / DELETE | Inject or clear a fault (for testing error paths) |
| POST | `/api/hardware/{name}/connect` / `disconnect` | Device lifecycle |
| POST | `/api/trigger/arm` / `disarm`, `/api/hardware/trigger/press` | Capture on trigger |
| GET | `/api/targets`, `/api/processors` | Available targets and processors |
| POST | `/api/capture` | Capture → store → process. Body below |
| GET | `/api/images?limit&offset&tag&target` | List images |
| GET | `/api/images/{id}` / `{id}.png` | Record with results / the PNG |
| DELETE | `/api/images/{id}` | Delete record and file |
| POST | `/api/images/{id}/tags`, `/api/images/{id}/process` | Tag, re-run processors |
| POST/GET/DELETE | `/api/jobs`, `/api/jobs/{id}` | Burst and time-lapse jobs |
| GET | `/api/events?since=N&kind=K` | Event log |
| GET | `/api/stats`, `/api/verify` | Store statistics, integrity check |

Capture request body (every field is optional):

```json
{
  "target": {"type": "objects", "count": 3, "seed": 1},
  "count": 2,
  "illuminator_level": 0.8,
  "lens_position": 1.0,
  "controls": {"ExposureTime": 8000, "AeEnable": false},
  "processors": ["histogram", "auto_exposure"],
  "tags": ["bench-a"],
  "sequence": false
}
```

Errors are JSON `{"error": ..., "status": ...}`: 400 bad input, 404 unknown
id, 409 a device rejected the command, 413 body too large, 503 a rig fault.

## Layout

```
src/picamtest/
  camera/       simulated sensor + ISP, synthetic targets, Picamera2 adapter
  hardware/     device interfaces, mock devices, HardwareRig
  storage/      PNG codec, ImageStore (files + SQLite)
  processors/   plugin interface, pipeline, example processors, planned slots
  services/     CaptureService, JobManager, EventLog, target specs, app wiring
  web/          router, API handlers, HTTP server, static UI
  reporting.py  JSON / Markdown / JUnit reports
  cli.py
configs/        example TOML configs
tests/          unit + end-to-end tests (real HTTP server on a free port)
```

## Adding a feature

The ten planned features are registered as placeholder slots that return
`skipped`: `auto_exposure`, `autofocus`, `white_balance`, `noise_level`,
`target_localization`, `lens_shading`, `motion_detection`, `pixel_defects`,
`sharpness_mtf`, `color_accuracy`. All are classical image-processing
measurements; the project uses no machine-learning models. To implement one, register a
processor under the same name; it replaces the placeholder.

```python
from dataclasses import dataclass
import numpy as np
from picamtest.processors import Processor, ProcessorResult, Status, register

@register
class AutoExposure(Processor):
    name = "auto_exposure"
    description = "Mean luma within a target band"

    @dataclass(frozen=True)
    class Params:
        low: float = 0.35
        high: float = 0.55

    def process(self, image, context):
        mean = float(image.mean()) / 255.0
        ok = self.params.low <= mean <= self.params.high
        return ProcessorResult(self.name, Status.PASS if ok else Status.FAIL, mean, {"mean": mean})
```

Then list the module under `[processing] plugins` in the config. Ground truth
from the simulator, such as object boxes, patch locations and defect
coordinates, is available in `context.truth` so checks can be verified against
known answers.

## Running on a real Pi

`camera/picamera2_backend.py` adapts the same `CameraBackend` interface to
Picamera2 (`pip install -e '.[pi]'`, `backend = "picamera2"`). Real rig
devices (GPIO LED driver, stepper, temperature probe) still need
implementations of the interfaces in `hardware/base.py`. The rig is mock-only
for now.

## License

MIT. See [LICENSE](LICENSE).
