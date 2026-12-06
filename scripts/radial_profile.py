#!/usr/bin/env python3
"""
radial_profile.py  —  Extract B(r) at the paper's measurement plane and
compare against the published Fig. 3 values.

Paper (Ketelhut et al. 2014, Fig. 3):
  Measurement at z = -45.7 mm from target  =  COMSOL z = -45.7 mm  (COMSOL z=0 at source)
  Angular position: 22.5 deg from cluster centre  (between clusters, i.e. along x=y diagonal)
  Components plotted: |B|, Bx (radial), Bz (axial)

Paper digitised peak values (approximate, read from Fig. 3):
  r ~  6 mm : |B| ~ 320 mT
  r ~ 15 mm : |B| ~ 220 mT  (local min between inner/outer rings)
  r ~ 35 mm : |B| ~ 270 mT  (outer ring peak)
  r ~ 70 mm : |B| ~  40 mT  (fringe)

Usage (run from Rocky/ directory):
    python3 scripts/radial_profile.py
    python3 scripts/radial_profile.py --comsol comsol_field_output/jun13txt.txt
    python3 scripts/radial_profile.py --comsol comsol_field_output/jun13txt.txt --z-slice -45.7 --output scripts/radial_profile.png
"""

import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--comsol", default="comsol_field_output/jun13txt.txt",
                    help="Raw COMSOL .txt export (mm units, z=0 at source)")
parser.add_argument("--z-slice", type=float, default=-45.7,
                    help="z plane in COMSOL frame to slice (mm, default: -45.7 = paper Fig.3)")
parser.add_argument("--dz", type=float, default=2.0,
                    help="Half-thickness of z slab to average over (mm, default: 2.0)")
parser.add_argument("--output", default=None)
args = parser.parse_args()

comsol_path = args.comsol if os.path.isabs(args.comsol) else os.path.join(os.getcwd(), args.comsol)
if not os.path.isfile(comsol_path):
    print(f"ERROR: cannot find {comsol_path}"); sys.exit(1)

print(f"Reading {comsol_path} ...")
print(f"Extracting z = {args.z_slice} ± {args.dz} mm  (COMSOL frame)")

rows = []
with open(comsol_path) as f:
    for line in f:
        if line.startswith('%'): continue
        p = line.split()
        if len(p) < 6: continue
        try:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
        except: continue
        if abs(z - args.z_slice) > args.dz: continue
        bx_s, by_s, bz_s = p[3], p[4], p[5]
        if bx_s.lower() == 'nan': continue
        rows.append([x, y, float(bx_s), float(by_s), float(bz_s)])

if not rows:
    print("ERROR: no data found in z slab. Check --z-slice and --dz."); sys.exit(1)

arr = np.array(rows)   # x, y, Bx, By, Bz
r   = np.sqrt(arr[:,0]**2 + arr[:,1]**2)
phi = np.degrees(np.arctan2(arr[:,1], arr[:,0]))

Bx, By, Bz = arr[:,2], arr[:,3], arr[:,4]
Bmag   = np.sqrt(Bx**2 + By**2 + Bz**2)
Bperp  = np.sqrt(Bx**2 + By**2)   # transverse (radial) component magnitude

print(f"  Points in slab: {len(arr)}")
print(f"  r range: {r.min():.1f} – {r.max():.1f} mm")
print(f"  Peak |B|: {Bmag.max()*1e3:.1f} mT  at r={r[np.argmax(Bmag)]:.1f} mm")
print(f"  Peak Bperp: {Bperp.max()*1e3:.1f} mT")
print(f"  Peak |Bz|: {np.abs(Bz).max()*1e3:.1f} mT")

# ── Bin by r for a cleaner radial profile ──────────────────────────────────
r_bins = np.arange(0, r.max() + 2, 2.0)
r_cen  = 0.5 * (r_bins[:-1] + r_bins[1:])
Bmag_r  = np.zeros(len(r_cen))
Bperp_r = np.zeros(len(r_cen))
Bz_r    = np.zeros(len(r_cen))
n_r     = np.zeros(len(r_cen))
for i, (rlo, rhi) in enumerate(zip(r_bins[:-1], r_bins[1:])):
    mask = (r >= rlo) & (r < rhi)
    if mask.any():
        Bmag_r[i]  = Bmag[mask].mean()
        Bperp_r[i] = Bperp[mask].mean()
        Bz_r[i]    = Bz[mask].mean()
        n_r[i]     = mask.sum()

# ── Paper Fig. 3 digitised reference values ────────────────────────────────
# NOTE: these are approximate (read by eye from Fig. 3, low-energy lens, at 22.5 deg)
# Use only to judge factor-of-X discrepancies, not for fine calibration.
paper_r_mm    = np.array([ 6,  9, 13, 18, 25, 32, 40, 50, 60, 70])
paper_Bmag_mT = np.array([310,370,290,220,210,260,240,150, 80, 40])
paper_Br_mT   = np.array([190,280,230,180,170,210,200,130, 60, 30])
paper_Bz_mT   = np.array([250,250,180,130, 90,140,130, 60, 40, 20])

# ── Plot ───────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(r_cen, Bmag_r*1e3,  'b-o',  ms=3, lw=1.5, label='|B| simulation')
ax.plot(r_cen, Bperp_r*1e3, 'r-s',  ms=3, lw=1.2, label='B⊥ (transverse) sim')
ax.plot(r_cen, Bz_r*1e3,    'g--^', ms=3, lw=1.2, label='Bz sim')
ax.plot(paper_r_mm, paper_Bmag_mT, 'b--', lw=1, alpha=0.6, label='|B| paper Fig.3 (approx)')
ax.plot(paper_r_mm, paper_Br_mT,   'r--', lw=1, alpha=0.6, label='Br paper Fig.3 (approx)')
ax.plot(paper_r_mm, paper_Bz_mT,   'g:',  lw=1, alpha=0.6, label='Bz paper Fig.3 (approx)')
ax.axvspan(8, 48, alpha=0.07, color='blue', label='Detector r range 8–48 mm')
ax.axvspan(3, 3,  alpha=0.0)  # placeholder
ax.set_xlabel('r (mm)'); ax.set_ylabel('|B| (mT)')
ax.set_title(f'B(r) at COMSOL z = {args.z_slice} mm\n(paper Fig.3 plane: 45.7 mm from target)')
ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
ax.set_xlim(0, 80)

ax = axes[1]
# scatter coloured by phi to show azimuthal variation (4 clusters → 4-fold pattern)
sc = ax.scatter(r, Bmag*1e3, c=phi, cmap='hsv', s=2, alpha=0.4, vmin=-180, vmax=180)
plt.colorbar(sc, ax=ax, label='φ (deg)')
ax.set_xlabel('r (mm)'); ax.set_ylabel('|B| (mT)')
ax.set_title('|B| vs r (all points, coloured by azimuth φ)\n4-fold cluster pattern visible if correct')
ax.axvspan(8, 48, alpha=0.07, color='blue')
ax.set_xlim(0, 80); ax.grid(True, alpha=0.3)

fig.suptitle(
    f'Radial field profile at z = {args.z_slice} mm (COMSOL frame)\n'
    f'Ratio sim/paper peak: {Bmag_r.max()*1e3 / paper_Bmag_mT.max():.2f}x  '
    f'(expect ~1.0 if magnetization correct; ~1.6x if over-spec)',
    fontsize=10)
plt.tight_layout()
out = args.output or os.path.join(os.path.dirname(os.path.abspath(__file__)), "radial_profile.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved: {out}")
print(f"\nRatio sim/paper peak |B|: {Bmag_r.max()*1e3 / paper_Bmag_mT.max():.3f}x")
print("If this is ~1.6, COMSOL magnetization is ~1.6x the paper's measured values.")
print("Paper values: inner plates 980,000 A/m, outer plates 1,080,000 A/m")
