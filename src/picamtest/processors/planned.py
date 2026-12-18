"""Named slots for the features that will be built on this framework.

Each slot is registered as a :class:`NotImplementedProcessor`, so it shows up
in ``/api/processors`` and can already be requested; it returns SKIPPED until
a real implementation registers under the same name.
"""

from __future__ import annotations

from picamtest.processors.base import NotImplementedProcessor, register

PLANNED_FEATURES: dict[str, str] = {
    "auto_exposure": "Auto-exposure check: brightness and clipping against a target range",
    "autofocus": "Autofocus and sharpness scoring",
    "white_balance": "White balance validation: colour cast on neutral targets",
    "noise_level": "Noise level estimation from flat and dark frames",
    "target_localization": "Locate known chart features by template matching against the target layout",
    "lens_shading": "Lens shading and vignetting measurement on flat-field frames",
    "motion_detection": "Motion detection across frame sequences by frame differencing",
    "pixel_defects": "Lens defect and dead or hot pixel detection",
    "sharpness_mtf": "Slanted-edge MTF / SFR resolution measurement",
    "color_accuracy": "Colour accuracy against reference chart patches (delta E)",
}


def _make_slot(slot_name: str, text: str) -> type[NotImplementedProcessor]:
    cls = type(
        f"Planned_{slot_name}",
        (NotImplementedProcessor,),
        {"name": slot_name, "description": text, "__doc__": text},
    )
    return register(cls)


PLANNED_SLOTS = {name: _make_slot(name, text) for name, text in PLANNED_FEATURES.items()}
