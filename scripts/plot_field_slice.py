#!/usr/bin/env python3
"""
plot_field_slice.py  —  Plot Bx, By, Bz vs radius at a fixed z-slice,
replicating Fig. 3 of the SPICE paper.

Paper Fig. 3: field measured at z = -45.7 mm from target.
  In Geant4 coords: target is at z = +43 mm, so z_geant4 = 43 - 45.7 = -2.7 mm
  The slice is taken at phi = 22.5 degrees (between adjacent magnets).

Usage (run from Rocky/ or Rocky/build/):
    python3 scripts/plot_field_slice.py
    python3 scripts/plot_field_slice.py --field data/fieldmap_2mm.TABLE
    python3 scripts/plot_field_slice.py --z-mm -2.7 --phi-deg 22.5
    python3 scripts/plot_field_slice.py --z-mm 39.5   # center of current (wrong) field
"""

import argparse
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator


def read_table(filename):
    """Read a Geant4 .TABLE field map. Returns (xs, ys, zs, Bx, By, Bz) arrays.
    Units are as stored in the file (metres for positions, tesla for fields)."""
    with open(filename) as f:
        nx, ny, nz = map(int, f.readline().split())
        rows = []
        for line in f:
            p = line.split()
            if len(p) >= 6:
                rows.append([float(v) for v in p[:6]])

    data = np.array(rows)
    if len(data) != nx * ny * nz:
        print(f"WARNING: expected {nx*ny*nz} points, got {len(data)}")

    xs = np.unique(data[:, 0])
    ys = np.unique(data[:, 1])
    zs = np.unique(data[:, 2])

    # TABLE ordering: x slowest, z fastest  → reshape accordingly
    Bx = data[:, 3].reshape(len(xs), len(ys), len(zs))
    By = data[:, 4].reshape(len(xs), len(ys), len(zs))
    Bz = data[:, 5].reshape(len(xs), len(ys), len(zs))

    return xs, ys, zs, Bx, By, Bz


def main():
    p = argparse.ArgumentParser(description="Plot field slice vs radius (like SPICE Fig. 3)")
    p.add_argument("--field", default=None,
                   help="Path to .TABLE file (default: auto-locate data/fieldmap_2mm.TABLE)")
    p.add_argument("--z-mm", type=float, default=-2.7,
                   help="Geant4 z (mm) for the slice. Paper uses -2.7 mm (= -45.7mm from target). Default: -2.7")
    p.add_argument("--phi-deg", type=float, default=22.5,
                   help="Azimuthal angle of radial line in degrees. Paper uses 22.5. Default: 22.5")
    p.add_argument("--r-max-mm", type=float, default=110.0)
    p.add_argument("--output", default=None, help="Output image path (default: scripts/field_slice.png)")
    args = p.parse_args()

    # --- locate field file ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rocky_dir  = os.path.dirname(script_dir)
    if args.field:
        field_path = os.path.abspath(args.field)
    else:
        field_path = os.path.join(rocky_dir, "data", "fieldmap_2mm.TABLE")
    if not os.path.isfile(field_path):
        print(f"ERROR: field map not found: {field_path}")
        sys.exit(1)

    print(f"Reading: {field_path}")
    xs, ys, zs, Bx, By, Bz = read_table(field_path)

    zs_mm = zs * 1e3
    xs_mm = xs * 1e3
    ys_mm = ys * 1e3

    print(f"Field map extents:")
    print(f"  X: {xs_mm[0]:.1f} to {xs_mm[-1]:.1f} mm")
    print(f"  Y: {ys_mm[0]:.1f} to {ys_mm[-1]:.1f} mm")
    print(f"  Z: {zs_mm[0]:.1f} to {zs_mm[-1]:.1f} mm")

    z_m = args.z_mm * 1e-3
    inside = (zs[0] <= z_m <= zs[-1])
    if not inside:
        print(f"\n*** WARNING: z = {args.z_mm:.1f} mm is OUTSIDE the field map! ***")
        print(f"    Field map Z range: {zs_mm[0]:.1f} to {zs_mm[-1]:.1f} mm")
        print(f"    This confirms the field is misaligned — it does not cover z = {args.z_mm:.1f} mm.")
        print(f"    Plotting at nearest boundary z = {zs_mm[0]:.1f} mm instead.\n")
        z_m = zs[0]
    else:
        iz = np.argmin(np.abs(zs - z_m))
        z_m = zs[iz]
        print(f"Nearest grid z: {z_m*1e3:.2f} mm  (requested {args.z_mm:.1f} mm)")

    # --- build interpolators ---
    kw = dict(bounds_error=False, fill_value=0.0)
    ifx = RegularGridInterpolator((xs, ys, zs), Bx, **kw)
    ify = RegularGridInterpolator((xs, ys, zs), By, **kw)
    ifz = RegularGridInterpolator((xs, ys, zs), Bz, **kw)

    # --- radial profile at given phi ---
    phi = np.deg2rad(args.phi_deg)
    r_mm = np.linspace(0, args.r_max_mm, 600)
    r_m  = r_mm * 1e-3
    pts  = np.column_stack([r_m * np.cos(phi),
                            r_m * np.sin(phi),
                            np.full_like(r_m, z_m)])

    bx_mT = ifx(pts) * 1e3   # T → mT
    by_mT = ify(pts) * 1e3
    bz_mT = ifz(pts) * 1e3

    # --- print summary ---
    for r_check in [0, 30, 48, 70]:
        i = np.argmin(np.abs(r_mm - r_check))
        print(f"  r={r_check:3d} mm: Bx={bx_mT[i]:7.2f} mT  By={by_mT[i]:7.2f} mT  Bz={bz_mT[i]:7.2f} mT")

    # --- plot ---
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(r_mm, bx_mT, 'b-',  lw=1.5, label='Mag. field in x-direction')
    ax.plot(r_mm, by_mT, 'r--', lw=1.5, label='Mag. field in y-direction')
    ax.plot(r_mm, bz_mT, 'g-.', lw=1.5, label='Mag. field in z-direction')

    # auto-scale y with 15% padding
    all_vals = np.concatenate([bx_mT, by_mT, bz_mT])
    ymin, ymax = all_vals.min(), all_vals.max()
    pad = 0.15 * (ymax - ymin)
    ax.set_xlim(0, args.r_max_mm)
    ax.set_ylim(ymin - pad, ymax + pad)

    ax.axhline(0, color='k', lw=0.5)

    # mark detector radii
    for rv, lbl in [(8, 'Det. inner r'), (48, 'Det. outer r')]:
        ax.axvline(rv, color='gray', lw=0.8, linestyle=':')
        ax.text(rv + 1, ymax + pad * 0.5, lbl, fontsize=7, color='gray', va='top')
    ax.set_xlabel('Radius (mm)')
    ax.set_ylabel('Magnetic Field Strength (mT)')

    if not inside:
        title = (f"Field slice at z = {z_m*1e3:.1f} mm  (φ = {args.phi_deg:.1f}°)\n"
                 f"[WARNING: paper's z = {args.z_mm:.1f} mm was OUTSIDE field map — showing boundary]")
    else:
        title = (f"Field slice at z = {z_m*1e3:.1f} mm  (φ = {args.phi_deg:.1f}°)\n"
                 f"[Paper Fig. 3: z = −45.7 mm from target → Geant4 z = −2.7 mm]")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = args.output or os.path.join(script_dir, "field_slice.png")
    plt.savefig(out, dpi=150)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
