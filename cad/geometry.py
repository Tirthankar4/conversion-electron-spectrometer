"""Source - lens - detector geometry in Geant4 (simulation) coordinates, all lengths in mm.

Source, shield and detector numbers mirror 22nd oct config/src/DetectorConstruction.cc and
PrimaryGeneratorAction.cc.  The lens magnets come from the STEP file and are shifted
along z by LENS_Z_SHIFT (STEP frame -> simulation frame).
"""
import math
from pathlib import Path

import cadquery as cq

ROOT = Path(__file__).resolve().parent.parent
_STEP_NAME = "spice_magnet_lens_GRIFFIN_LEL_magnets_only_named_for_comsol.step"
# "server files" sits next to this config folder (project root), or inside it.
STEP_PATH = next((d / "server files" / _STEP_NAME for d in (ROOT, ROOT.parent)
                  if (d / "server files" / _STEP_NAME).is_file()),
                 ROOT.parent / "server files" / _STEP_NAME)

# STEP frame -> simulation frame.  Inferred by matching the extent of the field in
# new files/jun16_10mm.TABLE to the magnet ends (half-max edges z = -18 .. +34 mm).
LENS_Z_SHIFT = 37.0

SOURCE_Z = 43.0                      # /gun/position 0 0 4.3 cm

# Photon shield: (name, material, z_lo, z_hi, r_in, r_out_at_z_lo, r_out_at_z_hi)
SHIELD = [
    ("Tantalum shield", "Ta", -15.0, 15.0, 5.0, 26.031, 13.889),
]

DET_AREA = 300.0                     # active area per detector [mm^2]
DET_R = math.sqrt(DET_AREA / math.pi)  # active radius (9.77 mm)
DET_HALF_T = 0.75
DET_MOUNT_R = 13.55                  # alumina ring mount outer radius
DET_MOUNT_HALF_T = 2.6
DET_Z = -72.0
CENTRAL_R = 25.0                     # empty central region radius (5 cm diameter)
DET_RING = CENTRAL_R + DET_MOUNT_R   # detector-centre radius (38.55 mm)
N_DET = 8
DETECTORS = [
    (i + 1, DET_RING * math.cos(2 * math.pi * i / N_DET), DET_RING * math.sin(2 * math.pi * i / N_DET))
    for i in range(N_DET)]           # (copy number, x, y)

COLORS = {"N42": "#d1495b", "N52": "#2e86ab", "Ta": "#4a4e69",
          "Si": "#2a9d8f", "Al2O3": "#b0b5bd", "source": "#e9c46a"}


def load_lens(z_shift=LENS_Z_SHIFT, step_path=STEP_PATH):
    """List of (name, cq.Solid) with the z-shift applied."""
    from common import load_parts   # copied below
    return [(n, s.translate(cq.Vector(0, 0, z_shift))) for n, s in load_parts(step_path)]
