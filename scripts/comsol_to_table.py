#!/usr/bin/env python3
"""
comsol_to_table.py  —  Convert COMSOL magnetic field export (.txt) to
the .TABLE format expected by MagLensTabulatedField3D.cc.

COMSOL exports:  header lines starting with '%', then rows of
    x  y  z  Bx  By  Bz  [Bnorm]     (units: cm or mm, T)

.TABLE format expected by Geant4 loader:
    Line 1:  nx  ny  nz
    Data:    x  y  z  Bx  By  Bz       (units: metres, T)
    Ordering: x varies slowest, z varies fastest
              i.e.  for ix: for iy: for iz: ...

Coordinate convention (SPICE Rocky simulation):
    COMSOL origin (z=0) = physical source/target position
    Geant4  source position = +4.3 cm = +43 mm
    Therefore:  --z-shift +43  (mm)   or  --z-shift +4.3  (cm)

    Cylindrical COMSOL exports produce NaN at grid points outside the
    cylinder. These are replaced by 0.0 (zero field outside domain).

    Grid resolution is read from the data itself (nx, ny, nz are the number
    of distinct x, y, z values) — nothing is hardcoded, so exports of any
    resolution work. If an export omits grid nodes entirely (e.g. corners
    outside a cylindrical domain, or a reduced-resolution run), the Geant4
    loader still needs a complete nx*ny*nz grid, so the absent nodes are
    reconstructed from the real data via --missing-fill (default: nearest
    neighbour; use 'zero' for the old zero-field behaviour).

Usage:
    # New cylindrical export (mm), COMSOL z=0 at source:
    python3 comsol_to_table.py MagneticField_SPICE_v4.txt data/v4.TABLE --units mm --z-shift 43

    # Old box export (cm), with one-sided y:
    python3 comsol_to_table.py field_data_jun8_N42.txt data/jun8.TABLE --units cm --y-shift -10 --z-shift -5.755
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Convert COMSOL field export to Geant4 .TABLE format.")
    parser.add_argument("input", help="COMSOL .txt export file")
    parser.add_argument("output", help="Output .TABLE file")
    parser.add_argument("--units", choices=["cm", "mm"], default="cm",
                        help="Spatial units used in the COMSOL export (default: cm)")
    parser.add_argument("--x-shift", type=float, default=0.0,
                        help="Shift X coordinates by this amount (same unit as --units)")
    parser.add_argument("--y-shift", type=float, default=0.0,
                        help="Shift Y coordinates by this amount (same unit as --units)")
    parser.add_argument("--z-shift", type=float, default=0.0,
                        help="Shift Z coordinates by this amount (same unit as --units)")
    parser.add_argument("--b-scale", type=float, default=1.0,
                        help="Multiply ALL field components (Bx,By,Bz) by this factor. "
                             "Use to test sensitivity of the transmission peak to field "
                             "strength without re-running COMSOL (default: 1.0)")
    parser.add_argument("--missing-fill", choices=["nearest", "zero"], default="nearest",
                        help="How to fill grid nodes absent from the export (e.g. corners "
                             "outside a cylindrical domain, or any export at reduced "
                             "resolution). 'nearest' copies the closest available data point "
                             "(physically smooth, no boundary discontinuity); 'zero' sets them "
                             "to zero field (old behaviour). Default: nearest")

    args = parser.parse_args()

    # Conversion factor: input unit → metres
    unit = args.units
    to_metres = 1.0 / 100.0 if unit == "cm" else 1.0 / 1000.0

    print(f"Reading {args.input} ...  (coordinate units: {unit})")

    # ── Pass 1: read all data points ──────────────────────────────────────
    # NaN values appear in cylindrical COMSOL exports at grid points that
    # lie outside the cylinder. They are replaced with 0.0 (no field there).
    rows = []
    nan_count = 0
    with open(args.input) as f:
        for line in f:
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            xu = float(parts[0])
            yu = float(parts[1])
            zu = float(parts[2])
            # Replace NaN field values with 0.0
            raw = [parts[3], parts[4], parts[5]]
            is_nan = any(v.lower() == 'nan' for v in raw)
            if is_nan:
                bx, by, bz = 0.0, 0.0, 0.0
                nan_count += 1
            else:
                bx = float(parts[3]) * args.b_scale
                by = float(parts[4]) * args.b_scale
                bz = float(parts[5]) * args.b_scale
            rows.append((xu, yu, zu, bx, by, bz))

    print(f"  Total data points : {len(rows)}")
    if nan_count:
        print(f"  NaN points (→0.0) : {nan_count}  ({100*nan_count/len(rows):.1f}% outside domain, zeroed)")

    # ── Determine grid dimensions (before shifting) ───────────────────────
    xs_raw = sorted(set(round(r[0], 6) for r in rows))
    ys_raw = sorted(set(round(r[1], 6) for r in rows))
    zs_raw = sorted(set(round(r[2], 6) for r in rows))
    nx, ny, nz = len(xs_raw), len(ys_raw), len(zs_raw)

    print(f"  Grid: nx={nx}, ny={ny}, nz={nz}  ({nx*ny*nz} expected)")
    print()
    print(f"  Raw X: {xs_raw[0]:.2f} to {xs_raw[-1]:.2f} {unit}  (centre: {(xs_raw[0]+xs_raw[-1])/2:.2f} {unit})")
    print(f"  Raw Y: {ys_raw[0]:.2f} to {ys_raw[-1]:.2f} {unit}  (centre: {(ys_raw[0]+ys_raw[-1])/2:.2f} {unit})")
    print(f"  Raw Z: {zs_raw[0]:.2f} to {zs_raw[-1]:.2f} {unit}  (centre: {(zs_raw[0]+zs_raw[-1])/2:.2f} {unit})")

    missing_count = nx * ny * nz - len(rows)
    if missing_count < 0:
        print(f"  ERROR: nx*ny*nz={nx*ny*nz} < data points={len(rows)} "
              f"(duplicate or inconsistent coordinates in input)")
        sys.exit(1)
    elif missing_count > 0:
        print(f"  Incomplete grid     : {missing_count} of {nx*ny*nz} nodes "
              f"absent from export ({100*missing_count/(nx*ny*nz):.1f}%).")
        print(f"  These will be filled by '{args.missing_fill}' "
              f"(see --missing-fill).")

    # ── Collect shifts ────────────────────────────────────────────────────
    x_shift = args.x_shift
    y_shift = args.y_shift
    z_shift = args.z_shift

    if x_shift != 0 or y_shift != 0 or z_shift != 0:
        print()
        print(f"  Applying shifts:  X {x_shift:+.2f} {unit},  Y {y_shift:+.2f} {unit},  Z {z_shift:+.2f} {unit}")

    if args.b_scale != 1.0:
        print(f"  Scaling field:    Bx,By,Bz x {args.b_scale:.4f}  (peak energy ~ proportional to this)")

    # ── Apply shifts and convert input unit → metres ─────────────────────
    shifted = []
    for xu, yu, zu, bx, by, bz in rows:
        xm = (xu + x_shift) * to_metres
        ym = (yu + y_shift) * to_metres
        zm = (zu + z_shift) * to_metres
        shifted.append((round(xm, 8), round(ym, 8), round(zm, 8), bx, by, bz))

    # ── Build sorted grid coordinates ─────────────────────────────────────
    xs = sorted(set(r[0] for r in shifted))
    ys = sorted(set(r[1] for r in shifted))
    zs = sorted(set(r[2] for r in shifted))

    inv = 1.0 / to_metres   # metres → input unit (for display)
    print()
    print(f"  Final X: {xs[0]*inv:.2f} to {xs[-1]*inv:.2f} {unit}  (step {(xs[-1]-xs[0])/(nx-1)*inv:.3f} {unit})")
    print(f"  Final Y: {ys[0]*inv:.2f} to {ys[-1]*inv:.2f} {unit}  (step {(ys[-1]-ys[0])/(ny-1)*inv:.3f} {unit})")
    print(f"  Final Z: {zs[0]*inv:.2f} to {zs[-1]*inv:.2f} {unit}  (step {(zs[-1]-zs[0])/(nz-1)*inv:.3f} {unit})")

    # ── Index data into a lookup dict ─────────────────────────────────────
    lookup = {}
    for r in shifted:
        key = (r[0], r[1], r[2])
        lookup[key] = (r[3], r[4], r[5])

    # ── Fill grid nodes absent from the export ────────────────────────────
    # The Geant4 trilinear loader needs a *complete* nx*ny*nz grid. COMSOL
    # exports may omit nodes (e.g. corners outside a cylindrical domain, or a
    # reduced-resolution run). Missing nodes are reconstructed from the real
    # data — 'nearest' copies the closest exported point (smooth, no boundary
    # discontinuity), 'zero' sets them to zero field.
    if missing_count > 0:
        missing_keys = [(xv, yv, zv)
                        for xv in xs for yv in ys for zv in zs
                        if (xv, yv, zv) not in lookup]
        print()
        if args.missing_fill == "nearest":
            print(f"Filling {len(missing_keys)} missing nodes by nearest neighbour ...")
            import numpy as np
            from scipy.spatial import cKDTree
            present_keys = list(lookup.keys())
            tree = cKDTree(np.asarray(present_keys))
            _, idx = tree.query(np.asarray(missing_keys), k=1)
            for mk, j in zip(missing_keys, idx):
                lookup[mk] = lookup[present_keys[j]]
        else:  # zero
            print(f"Filling {len(missing_keys)} missing nodes with zero field ...")
            for mk in missing_keys:
                lookup[mk] = (0.0, 0.0, 0.0)

    # ── Write .TABLE: x slowest, z fastest ────────────────────────────────
    print()
    print(f"Writing {args.output} ...")
    with open(args.output, "w") as f:
        f.write(f"{nx} {ny} {nz}\n")
        for xv in xs:
            for yv in ys:
                for zv in zs:
                    bx, by, bz = lookup[(xv, yv, zv)]
                    f.write(f"{xv} {yv} {zv} {bx} {by} {bz}\n")

    print("Done.")


if __name__ == "__main__":
    main()
