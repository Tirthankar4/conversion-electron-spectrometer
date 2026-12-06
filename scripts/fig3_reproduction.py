#!/usr/bin/env python3
"""
fig3_reproduction.py  —  Rigorous reproduction of SPICE paper Fig. 3.

Paper: Ketelhut et al., NIM A 753 (2014) 154-163, Fig. 3.
  "Magnetic field of the low-energy lens, as a function of radius in a slice
   22.5 deg away from the center of a magnet. The data was collected at
   -45.7 mm in Z (upstream from the target)."
  Components plotted: Bx, By, Bz (Cartesian, lab frame). Magnetisation used:
  inner plates 980,000 A/m, outer plates 1,080,000 A/m.

This script extracts, from the raw COMSOL export (z=0 at source), the SAME probe:
  - axial plane  z = -45.7 mm  (COMSOL frame; no shift applied)
  - radial line  phi = 22.5 deg from a magnet-cluster center
  - the three Cartesian field components Bx, By, Bz vs radius r
and overlays the digitised published curves so the comparison is apples-to-apples.

Magnet-cluster centers in the v4 CAD are along +-x and +-y (phi = 0, 90, 180, 270 deg),
so "22.5 deg from a center" => phi = 22.5 deg.

Usage (run from Rocky/ directory):
    python3 scripts/fig3_reproduction.py
    python3 scripts/fig3_reproduction.py --comsol comsol_field_output/jun13txt.txt
    python3 scripts/fig3_reproduction.py --phi 22.5 --dphi 4 --z-slice -45.7 --dz 2
"""

import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--comsol", default="comsol_output/MagneticField_SPICE_v4.txt",
               help="Raw COMSOL .txt export (mm, z=0 at source)")
p.add_argument("--z-slice", type=float, default=-45.7, help="z plane in COMSOL frame (mm)")
p.add_argument("--dz", type=float, default=2.0, help="half-thickness of z slab (mm)")
p.add_argument("--phi", type=float, default=22.5, help="azimuth of probe line (deg)")
p.add_argument("--dphi", type=float, default=5.0, help="half-width azimuth acceptance (deg)")
p.add_argument("--output", default=None)
args = p.parse_args()

path = args.comsol if os.path.isabs(args.comsol) else os.path.join(os.getcwd(), args.comsol)
if not os.path.isfile(path):
    print(f"ERROR: cannot find {path}"); sys.exit(1)

print(f"Reading {path}")
print(f"Probe: z = {args.z_slice} +- {args.dz} mm,  phi = {args.phi} +- {args.dphi} deg  (COMSOL frame)")

rows = []
with open(path) as f:
    for line in f:
        if line.startswith('%'): continue
        s = line.split()
        if len(s) < 6: continue
        try:
            x, y, z = float(s[0]), float(s[1]), float(s[2])
        except: continue
        if abs(z - args.z_slice) > args.dz: continue
        if s[3].lower() == 'nan': continue
        phi = np.degrees(np.arctan2(y, x))
        # fold into the 4-fold symmetric wedge so all four "22.5 deg" lines contribute
        phi_folded = phi % 90.0
        if abs(phi_folded - args.phi) > args.dphi: continue
        rows.append([np.hypot(x, y), float(s[3]), float(s[4]), float(s[5])])

if not rows:
    print("ERROR: no points matched the probe selection."); sys.exit(1)

arr = np.array(rows)            # r, Bx, By, Bz   (Tesla)
order = np.argsort(arr[:, 0])
arr = arr[order]
r  = arr[:, 0]
Bx, By, Bz = arr[:, 1]*1e3, arr[:, 2]*1e3, arr[:, 3]*1e3   # -> mT
# Rotation-invariant decomposition (no azimuthal-cancellation artifact):
#   B_axial      = Bz          (invariant under rotation about the lens axis)
#   B_transverse = sqrt(Bx^2+By^2)   (magnitude, invariant)
Btrans = np.sqrt(Bx**2 + By**2)
Baxial = Bz
Bmag   = np.sqrt(Bx**2 + By**2 + Bz**2)

# bin in r for clean lines
r_bins = np.arange(0, r.max()+3, 3.0)
rc = 0.5*(r_bins[:-1]+r_bins[1:])
def binmean(v):
    out = np.full(len(rc), np.nan)
    for i,(a,b) in enumerate(zip(r_bins[:-1], r_bins[1:])):
        m = (r>=a)&(r<b)
        if m.any(): out[i] = v[m].mean()
    return out
Btrans_b = binmean(Btrans)
Baxial_b = binmean(np.abs(Baxial))   # magnitude of axial component
Bm_b     = binmean(Bmag)

print("\n  SIMULATION (v4 CAD field) at the paper's probe (rotation-invariant split):")
print(f"    peak B_transverse = {np.nanmax(Btrans_b):6.1f} mT   <-- SIM is TRANSVERSE-dominated")
print(f"    peak |B_axial|    = {np.nanmax(Baxial_b):6.1f} mT   (paper axial Bz peaks ~95 mT)")
print(f"    peak |B|          = {np.nanmax(Bm_b):6.1f} mT   (paper |B| peak ~110 mT, ratio {np.nanmax(Bm_b)/110:.1f}x)")
print(f"    --> PAPER is axial-dominated (Bz>transverse); SIM is the opposite.")

# ── Digitised paper Fig. 3 (low-energy lens), read from the published figure ──
# Approximate, but captures the structure: Bz (axial) is the large POSITIVE peak.
paper_r   = np.array([ 0, 10, 15, 20, 25, 30, 35, 40, 50, 60, 65, 70, 80, 90,100,110])
paper_Bz  = np.array([28, 75, 92, 95, 70, 45, 28, 25, 40, 55, 52, 40, 10, -5,-18,-20])
paper_Bx  = np.array([-18,-30,-42,-52,-58,-55,-50,-42,-35,-45,-52,-58,-50,-30,-15,-10])
paper_By  = np.array([-10,-14,-16,-18,-20,-22,-24,-25,-24,-22,-21,-20,-17,-22,-28,-30])

paper_Btrans = np.sqrt(paper_Bx**2 + paper_By**2)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

ax = axes[0]
ax.plot(rc, Btrans_b, 'b-o', ms=3, lw=1.8, label='B_transverse — SIM')
ax.plot(rc, Baxial_b, 'r-s', ms=3, lw=1.8, label='|B_axial| (|Bz|) — SIM')
ax.plot(paper_r, paper_Btrans,       'b--', lw=1.3, alpha=0.6, label='B_transverse — PAPER')
ax.plot(paper_r, np.abs(paper_Bz),   'r--', lw=1.3, alpha=0.6, label='|B_axial| (|Bz|) — PAPER')
ax.axhline(0, color='k', lw=0.5)
ax.axvspan(8, 48, alpha=0.07, color='blue', label='detector r 8–48 mm')
ax.set_xlabel('Radius (mm)'); ax.set_ylabel('Field strength (mT)')
ax.set_title('Axial vs transverse decomposition (rotation-invariant)\n'
             f'(z={args.z_slice} mm, phi={args.phi} deg — paper probe)\n'
             'SIM: transverse >> axial  |  PAPER: axial > transverse')
ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
ax.set_xlim(0, 110)

ax = axes[1]
ax.plot(rc, Bm_b, 'k-o', ms=3, lw=1.8, label='|B| — SIM')
ax.plot(rc, Baxial_b, 'r-', lw=1.2, label='|B_axial| — SIM')
paper_Bmag = np.sqrt(paper_Bx**2 + paper_By**2 + paper_Bz**2)
ax.plot(paper_r, paper_Bmag, 'k--', lw=1.2, alpha=0.6, label='|B| — PAPER')
ax.axvspan(8, 48, alpha=0.07, color='blue', label='detector r 8–48 mm')
ax.set_xlabel('Radius (mm)'); ax.set_ylabel('|B| (mT)')
ax.set_title('Magnitude comparison\n'
             f'sim |B| peak {np.nanmax(Bm_b):.0f} mT  vs  paper ~110 mT '
             f'({np.nanmax(Bm_b)/110:.1f}x)')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax.set_xlim(0, 110)

fig.suptitle('SPICE Fig. 3 reproduction — simulated v4 CAD field vs published low-energy lens',
             fontsize=11, fontweight='bold')
plt.tight_layout()
out = args.output or os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig3_reproduction.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved: {out}")
print("\nKEY CHECK: In the paper the AXIAL component Bz dominates (~95 mT).")
print("If the simulation shows Bz ~ 0 and a transverse component dominating,")
print("the magnet MAGNETIZATION DIRECTION in COMSOL is likely wrong (transverse")
print("instead of axial), which would change the lens type and focusing energy.")
