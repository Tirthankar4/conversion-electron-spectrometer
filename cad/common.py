"""Shared STEP loading helpers for the Low Energy Lens scripts."""
import math
import re
from pathlib import Path

import cadquery as cq

STEP_PATH = Path(__file__).resolve().parent.parent.parent / "server files" / "spice_magnet_lens_GRIFFIN_LEL_magnets_only_named_for_comsol.step"


def load_parts(step_path=STEP_PATH):
    """Return list of (name, cq.Solid). Names come from the STEP PRODUCT records,
    which are written in the same order as the solids."""
    text = Path(step_path).read_text(errors="ignore")
    names = re.findall(r"PRODUCT\('([^']*)'", text)
    solids = cq.importers.importStep(str(step_path)).solids().vals()
    names = [n for n in names if n != "SPICE_named"]  # drop the top-level assembly
    if len(names) != len(solids):
        names = [f"solid_{i}" for i in range(len(solids))]
    return list(zip(names, solids))


def material(name):
    m = re.search(r"(N\d+)", name)
    return m.group(1) if m else "?"


def radial_info(solid):
    """Min/max distance of the solid's vertices from the z axis, and azimuth of centroid (deg)."""
    pts = [v.toTuple() for v in solid.Vertices()]
    r = [math.hypot(x, y) for x, y, _ in pts]
    c = solid.Center()
    return min(r), max(r), math.degrees(math.atan2(c.y, c.x)) % 360
