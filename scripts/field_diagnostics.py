#!/usr/bin/env python3
"""
field_diagnostics.py — Find where the field actually is and what it looks like.
Run from Rocky/ directory.
Usage:
    python3 scripts/field_diagnostics.py
    python3 scripts/field_diagnostics.py --field data/AD_fieldmap_4Jun26.TABLE --output scripts/diag_AD.png
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--field", default=None, help="Path to .TABLE file")
parser.add_argument("--output", default=None, help="Output PNG path")
args = parser.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
rocky_dir  = os.path.dirname(script_dir)
if args.field:
    field_path = os.path.abspath(args.field) if os.path.isabs(args.field) else os.path.join(os.getcwd(), args.field)
else:
    field_path = os.path.join(rocky_dir, "data", "fieldmap_2mm.TABLE")

with open(field_path) as f:
    nx, ny, nz = map(int, f.readline().split())
    rows = np.array([[float(v) for v in ln.split()[:6]] for ln in f if len(ln.split()) >= 6])

xs = np.unique(rows[:,0]); ys = np.unique(rows[:,1]); zs = np.unique(rows[:,2])
Bmag = np.sqrt(rows[:,3]**2 + rows[:,4]**2 + rows[:,5]**2)
Bmag3 = Bmag.reshape(len(xs), len(ys), len(zs))
Bx3 = rows[:,3].reshape(len(xs), len(ys), len(zs))
By3 = rows[:,4].reshape(len(xs), len(ys), len(zs))
Bz3 = rows[:,5].reshape(len(xs), len(ys), len(zs))

xs_mm = xs*1e3; ys_mm = ys*1e3; zs_mm = zs*1e3

# --- peak field location ---
idx = np.unravel_index(np.argmax(Bmag3), Bmag3.shape)
print(f"Peak |B| = {Bmag3[idx]*1e3:.1f} mT at x={xs_mm[idx[0]]:.1f}, y={ys_mm[idx[1]]:.1f}, z={zs_mm[idx[2]]:.1f} mm")

# --- |B| along beam axis (x=0, y=0) vs z ---
ix0 = np.argmin(np.abs(xs)); iy0 = np.argmin(np.abs(ys))
Baxis = Bmag3[ix0, iy0, :] * 1e3  # mT

# --- |B| along z at r≈30mm (expected magnet radius) ---
# use x=30mm, y=0
ix30 = np.argmin(np.abs(xs_mm - 30)); 
Br30 = Bmag3[ix30, iy0, :] * 1e3

# --- 2D heatmap: |B| in xz-plane at y=0 ---
Bxz = Bmag3[:, iy0, :] * 1e3  # shape (nx, nz)

# --- 2D heatmap: |B| in xy-plane at z where axis field is max ---
iz_max_axis = np.argmax(Baxis)
Bxy_at_zmaxaxis = Bmag3[:, :, iz_max_axis] * 1e3
iz_peak = idx[2]
Bxy_at_zpeak = Bmag3[:, :, iz_peak] * 1e3

print(f"\n|B| along beam axis (x=0,y=0):")
for iz in range(0, len(zs), max(1, len(zs)//20)):
    print(f"  z={zs_mm[iz]:8.1f} mm  |B|={Baxis[iz]:6.2f} mT   Bx={Bx3[ix0,iy0,iz]*1e3:7.2f}  By={By3[ix0,iy0,iz]*1e3:7.2f}  Bz={Bz3[ix0,iy0,iz]*1e3:7.2f}")

# --- plot ---
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# (0,0) |B| vs z on axis and at r=30mm
ax = axes[0,0]
ax.plot(zs_mm, Baxis, 'b-', lw=1.5, label='|B| on axis (x=y=0)')
ax.plot(zs_mm, Br30,  'r-', lw=1.5, label='|B| at x=30mm, y=0')
ax.axvline(0, color='k', lw=0.8, ls='--', label='Shield center z=0')
ax.axvline(43, color='g', lw=0.8, ls='--', label='Source z=+43mm')
ax.axvline(-72, color='m', lw=0.8, ls='--', label='Detector z=-72mm')
ax.set_xlabel('z (mm)'); ax.set_ylabel('|B| (mT)')
ax.set_title('|B| vs z (along axis and at r=30mm)')
ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

# (0,1) xz heatmap at y=0
ax = axes[0,1]
im = ax.pcolormesh(zs_mm, xs_mm, Bxz, cmap='hot', shading='auto')
plt.colorbar(im, ax=ax, label='|B| (mT)')
ax.axvline(0, color='cyan', lw=1, ls='--'); ax.axvline(43, color='lime', lw=1, ls='--')
ax.axvline(-72, color='magenta', lw=1, ls='--')
ax.set_xlabel('z (mm)'); ax.set_ylabel('x (mm)')
ax.set_title('|B| in xz-plane (y=0)')

# (1,0) xy heatmap at axis-field-max z
ax = axes[1,0]
im = ax.pcolormesh(ys_mm, xs_mm, Bxy_at_zmaxaxis, cmap='hot', shading='auto')
plt.colorbar(im, ax=ax, label='|B| (mT)')
ax.set_xlabel('y (mm)'); ax.set_ylabel('x (mm)')
ax.set_title(f'|B| in xy-plane at z={zs_mm[iz_max_axis]:.1f}mm (axis-field max)')
ax.set_aspect('equal')

# (1,1) xy heatmap at global peak z
ax = axes[1,1]
im = ax.pcolormesh(ys_mm, xs_mm, Bxy_at_zpeak, cmap='hot', shading='auto')
plt.colorbar(im, ax=ax, label='|B| (mT)')
ax.set_xlabel('y (mm)'); ax.set_ylabel('x (mm)')
ax.set_title(f'|B| in xy-plane at z={zs_mm[iz_peak]:.1f}mm (global peak)')
ax.set_aspect('equal')

plt.suptitle(f'Field Map Diagnostics: {os.path.basename(field_path)}', fontsize=11)
plt.tight_layout()
out = args.output if args.output else os.path.join(script_dir, "field_diagnostics.png")
plt.savefig(out, dpi=150)
print(f"\nSaved: {out}")
