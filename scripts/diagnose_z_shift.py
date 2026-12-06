#!/usr/bin/env python3
"""
diagnose_z_shift.py - Definitively determines the correct z-shift for the field map.

Ground truth from the simulation:
  - Electrons fire from target at Z = +43 mm  (from PrimaryGeneratorAction.cc)
  - Detector sits at Z = -72 mm               (from DetectorConstruction.cc)
  - Paper: magnet cluster CENTER is 45.7 mm upstream from the target  (SPICE paper, Fig. 3 caption)
    NOTE: The paper states "-45.7 mm in Z (upstream from the target)" as the field
    measurement plane, which is 22.5 deg away from the center of a magnet cluster.
    This is the CLUSTER CENTER, not the upstream face.
    The STEP CAD magnet body spans z = [-58, -13] mm in COMSOL frame (center = -35.5 mm).

Therefore in Geant4 coords:
  - Magnet cluster center must be at Z = 43 - 45.7 = -2.7 mm  (near shield center at z=0)
  - STEP magnet center in COMSOL frame = -35.5 mm
  - Correct z-shift = -2.7 - (-35.5) = +32.8 mm  ≈ 33 mm
  - However, z-shift = 35.5 places the magnet center exactly at z=0 (shield center),
    consistent with paper saying magnets are "assembled with the photon shield".
"""

import numpy as np
import sys
import os

# ─── Ground truth (hard-coded from source files) ───────────────────────────────
TARGET_Z_MM          = 43.0    # from PrimaryGeneratorAction.cc
DETECTOR_Z_MM        = -72.0   # from DetectorConstruction.cc
LENS_CENTER_DIST_MM  = 45.7    # from SPICE paper Fig.3: cluster center to target (NOT face)
SHIELD_CENTER_Z_MM   = 0.0     # photon shield center in Geant4 frame

# STEP CAD magnet body bounding box in COMSOL frame (measured from .step file)
STEP_Z_MIN_MM = -58.0
STEP_Z_MAX_MM = -13.0
STEP_CENTER_MM = (STEP_Z_MIN_MM + STEP_Z_MAX_MM) / 2.0  # = -35.5 mm

# Two physically motivated reference shifts:
# (A) Paper-derived: place cluster center 45.7 mm upstream of target
LENS_CENTER_G4_MM = TARGET_Z_MM - LENS_CENTER_DIST_MM  # = -2.7 mm
ZSHIFT_PAPER_MM   = LENS_CENTER_G4_MM - STEP_CENTER_MM  # ≈ +32.8 mm

# (B) Shield-aligned: place magnet centroid at shield center (z=0)
ZSHIFT_SHIELD_MM  = SHIELD_CENTER_Z_MM - STEP_CENTER_MM  # = +35.5 mm

REQUIRED_FACE_MM = LENS_CENTER_G4_MM  # kept for legacy prints below

print("="*65)
print("GROUND TRUTH FROM SOURCE FILES + PAPER:")
print(f"  Target position (Geant4 Z):           +{TARGET_Z_MM:.1f} mm")
print(f"  Detector position (Geant4 Z):          {DETECTOR_Z_MM:.1f} mm")
print(f"  Paper: cluster center to target:       {LENS_CENTER_DIST_MM:.1f} mm  (Fig.3 caption)")
print(f"  => Cluster center in Geant4 frame:     {LENS_CENTER_G4_MM:.1f} mm")
print()
print(f"  STEP magnet z range (COMSOL frame):    [{STEP_Z_MIN_MM:.1f}, {STEP_Z_MAX_MM:.1f}] mm")
print(f"  STEP magnet center (COMSOL frame):     {STEP_CENTER_MM:.1f} mm")
print()
print(f"  (A) Paper-derived z-shift:            +{ZSHIFT_PAPER_MM:.1f} mm  (cluster center at {LENS_CENTER_G4_MM:.1f} mm)")
print(f"  (B) Shield-aligned z-shift:           +{ZSHIFT_SHIELD_MM:.1f} mm  (cluster center at z=0, shield center)")
print()
print(f"  Difference between (A) and (B):        {ZSHIFT_SHIELD_MM - ZSHIFT_PAPER_MM:.1f} mm")
print(f"  => Both are physically reasonable; 35.5 is the cleaner reference point.")
print("="*65)

# ─── Step 1: Read raw COMSOL data ──────────────────────────────────────────────
comsol_file = "comsol field output/field_data_jun8.txt"
if not os.path.isfile(comsol_file):
    print(f"ERROR: {comsol_file} not found"); sys.exit(1)

print(f"\nReading {comsol_file} ...")
data = np.loadtxt(comsol_file, comments='%')
x_raw = data[:, 0]   # cm
y_raw = data[:, 1]   # cm
z_raw = data[:, 2]   # cm
b_mag = np.sqrt(data[:, 3]**2 + data[:, 4]**2 + data[:, 5]**2)   # Tesla

print(f"  Total data points: {len(data)}")
print(f"\nRaw COMSOL bounding box:")
print(f"  X: {x_raw.min():.3f} to {x_raw.max():.3f} cm  (centre: {(x_raw.min()+x_raw.max())/2:.3f} cm)")
print(f"  Y: {y_raw.min():.3f} to {y_raw.max():.3f} cm  (centre: {(y_raw.min()+y_raw.max())/2:.3f} cm)")
print(f"  Z: {z_raw.min():.3f} to {z_raw.max():.3f} cm  (centre: {(z_raw.min()+z_raw.max())/2:.3f} cm)")

# ─── Step 2: Find the actual physical lens (high-field region) ─────────────────
B_THRESHOLD = 1.0  # Tesla - this is clearly inside the magnet material
magnet_mask = b_mag > B_THRESHOLD
z_magnet = z_raw[magnet_mask]

print(f"\nHigh field region (B > {B_THRESHOLD} T = inside magnet material):")
print(f"  Z extent in COMSOL coords: {z_magnet.min():.3f} to {z_magnet.max():.3f} cm")
print(f"  => 'Upstream' face (higher Z, toward target): Z = {z_magnet.max():.3f} cm  [COMSOL]")
print(f"  => 'Downstream' face (lower Z):              Z = {z_magnet.min():.3f} cm  [COMSOL]")
print(f"  => Lens axial extent (length): {z_magnet.max()-z_magnet.min():.3f} cm = {(z_magnet.max()-z_magnet.min())*10:.1f} mm")
print(f"  => Lens axial centre in COMSOL: {(z_magnet.min()+z_magnet.max())/2:.3f} cm")

# ─── Step 3: Compute correct z-shift ──────────────────────────────────────────
# NOTE: In Geant4 coords, electrons travel from +43mm toward -z (the detector).
# The 'upstream' face is the one with the LARGER z in Geant4 (first face electrons hit).
# Since we only apply a shift (no flip), the upstream COMSOL face (max z) maps to
# the upstream Geant4 face.
#
# comsol_to_table.py: z_geant4_cm = z_comsol_cm + z_shift
# => z_shift = z_geant4_cm - z_comsol_cm

z_upstream_comsol_cm = z_magnet.max()                 # cm, in COMSOL
z_upstream_geant4_cm = REQUIRED_FACE_MM / 10.0        # cm, what we need

z_shift_correct = z_upstream_geant4_cm - z_upstream_comsol_cm

print(f"\n{'='*65}")
print(f"Z-SHIFT CALCULATION:")
print(f"  COMSOL upstream face:     {z_upstream_comsol_cm:.3f} cm")
print(f"  Required Geant4 position: {z_upstream_geant4_cm:.3f} cm  ({REQUIRED_FACE_MM:.1f} mm)")
print(f"  z-shift = {z_upstream_geant4_cm:.3f} - {z_upstream_comsol_cm:.3f} = {z_shift_correct:.3f} cm")
print(f"\n  >>> USE: --z-shift {z_shift_correct:.3f} <<<")
print(f"{'='*65}")

# ─── Step 4: Verify where previous TABLE files actually place the lens ──────────
print(f"\nVERIFYING EXISTING TABLE FILES:")
for table_name in ["fieldmap_2mm.TABLE", "fieldmap_2mm_new.TABLE", "fieldmap_current.TABLE"]:
    table_path = os.path.join("data", table_name)
    if not os.path.isfile(table_path):
        continue
    # Read just enough to find the lens
    try:
        with open(table_path) as f:
            nx, ny, nz = map(int, f.readline().split())
            # Read all data to find high-field z
            all_z = []
            all_b = []
            for line in f:
                p = line.split()
                if len(p) >= 6:
                    z_val = float(p[2])
                    bx, by, bz_val = float(p[3]), float(p[4]), float(p[5])
                    b = np.sqrt(bx**2 + by**2 + bz_val**2)
                    all_z.append(z_val)
                    all_b.append(b)
        all_z = np.array(all_z)
        all_b = np.array(all_b)
        high_mask = all_b > 1.0  # 1 Tesla threshold (in Tesla)
        if high_mask.any():
            z_up_m = all_z[high_mask].max()     # metres
            z_dn_m = all_z[high_mask].min()     # metres
            face_mm = z_up_m * 1000
            dist_mm = TARGET_Z_MM - face_mm
            print(f"\n  {table_name}:")
            print(f"    Lens upstream face in Geant4: {face_mm:+.1f} mm")
            print(f"    Lens-to-target distance:       {dist_mm:.1f} mm  (paper needs 40.7 mm)")
            print(f"    Lens downstream face:          {z_dn_m*1000:+.1f} mm")
            implied_shift = (z_up_m * 100) - z_upstream_comsol_cm
            print(f"    => This implies a z-shift of:  {implied_shift:.3f} cm")
        else:
            print(f"\n  {table_name}: No field > 1 T found (wrong file or zero field)")
    except Exception as e:
        print(f"\n  {table_name}: Error reading - {e}")

# ─── Step 5: Show the y-shift situation ───────────────────────────────────────
y_center_comsol = (y_raw.min() + y_raw.max()) / 2.0
y_magnet = y_raw[magnet_mask]
y_center_magnets = (y_magnet.min() + y_magnet.max()) / 2.0

print(f"\n{'='*65}")
print(f"Y-SHIFT SITUATION:")
print(f"  Bounding box Y centre:    {y_center_comsol:.3f} cm")
print(f"  Magnet ring Y centre:     {y_center_magnets:.3f} cm  (should map to Y=0 in Geant4)")
print(f"  --y-shift needed:         {-y_center_magnets:.3f} cm")
print(f"  --y-shift -10 uses:       -10.000 cm  (is this correct? {abs(y_center_magnets-10.0) < 0.5})")
print(f"{'='*65}")

print("\nDONE.")
