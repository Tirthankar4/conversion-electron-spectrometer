#!/usr/bin/env python3
"""
magnet_geometry_report.py  —  Exact dimensional report of the CAD magnet assembly.

Reads the STEP file, tessellates it, and reports per-plate and whole-assembly
dimensions in cylindrical coordinates (r, phi, z) about the lens axis (z).
Produces:
  - a printed table of every plate's radial / axial / angular extent
  - an (r,z) cross-section plot  (what the lens looks like in the meridian plane)
  - an (x,y) end-on plot         (azimuthal cluster layout)

These are the hard numbers to put in front of the designer: assembly axial length,
inner/outer radii, plate thicknesses, angular coverage vs the 13 deg suppressor
shadow zone mentioned in the paper.

Usage:
    python3 scripts/magnet_geometry_report.py
    python3 scripts/magnet_geometry_report.py --step /path/to/file.step --mesh-size 2.0
"""

import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_STEP = r"C:\Users\tirth\Documents\Projects\Conversion electron spectrometer\spice_magnets_only_named_for_comsol_v4.step"

p = argparse.ArgumentParser()
p.add_argument("--step", default=DEFAULT_STEP)
p.add_argument("--mesh-size", type=float, default=2.5)
p.add_argument("--output", default=None)
args = p.parse_args()

if not os.path.isfile(args.step):
    print(f"ERROR: STEP not found: {args.step}"); sys.exit(1)

import gmsh
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.occ.importShapes(args.step)
gmsh.model.occ.synchronize()
bodies = gmsh.model.occ.getEntities(dim=3)

# Per-body bounding boxes (axis-aligned, exact from BREP)
print("="*92)
print(f"{'Plate name':40s} {'z_lo':>7} {'z_hi':>7} {'dz':>6} {'x_lo':>7} {'x_hi':>7} {'y_lo':>7} {'y_hi':>7}")
print("-"*92)
allz=[]; allbb=[]
for dim,tag in bodies:
    bb = gmsh.model.occ.getBoundingBox(dim,tag)
    nm = gmsh.model.getEntityName(dim,tag).split('/')[-1] or f"body_{tag}"
    allz += [bb[2],bb[5]]; allbb.append((nm,bb))
    print(f"{nm:40s} {bb[2]:7.1f} {bb[5]:7.1f} {bb[5]-bb[2]:6.1f} "
          f"{bb[0]:7.1f} {bb[3]:7.1f} {bb[1]:7.1f} {bb[4]:7.1f}")
print("-"*92)
zlo, zhi = min(allz), max(allz)
print(f"ASSEMBLY axial extent : z = [{zlo:.1f}, {zhi:.1f}] mm   ->  total length = {zhi-zlo:.1f} mm")
print(f"ASSEMBLY axial center : {(zlo+zhi)/2:.1f} mm")

# Mesh surfaces to get a point cloud for r,z cross-section
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", args.mesh_size)
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", args.mesh_size*0.3)
gmsh.model.mesh.generate(2)
_, coords, _ = gmsh.model.mesh.getNodes()
pts = coords.reshape(-1,3)
gmsh.finalize()

x,y,z = pts[:,0], pts[:,1], pts[:,2]
r = np.hypot(x,y)
phi = np.degrees(np.arctan2(y,x))

print()
print(f"ASSEMBLY radial extent: r = [{r.min():.1f}, {r.max():.1f}] mm")
print(f"  (inner-most magnet material reaches r = {r.min():.1f} mm from beam axis)")
# angular coverage per cluster: histogram of phi
print()
print("Azimuthal coverage (deg occupied by magnet material, 5-deg bins):")
hist,_ = np.histogram(phi%360, bins=72, range=(0,360))
occ = np.where(hist>0)[0]*5
# group into contiguous clusters
clusters=[]
if len(occ):
    start=occ[0]; prev=occ[0]
    for a in occ[1:]:
        if a-prev>5: clusters.append((start,prev+5)); start=a
        prev=a
    clusters.append((start,prev+5))
for c in clusters:
    print(f"    cluster spanning phi = [{c[0]:.0f}, {c[1]:.0f}] deg   width = {c[1]-c[0]:.0f} deg")
print(f"  Paper note: low-energy plates must fit within the 13-deg TIGRESS suppressor")
print(f"  shadow zone in the target plane (per Sec. 3). Compare widths above.")

# ── Cross-section plots ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13,6))

ax = axes[0]
ax.scatter(z, r, s=0.5, c='crimson', alpha=0.3, rasterized=True)
ax.scatter(z, -r, s=0.5, c='crimson', alpha=0.3, rasterized=True)
# overlay Geant4 reference positions (target frame: shift COMSOL z by +43? No -
# here we keep COMSOL frame. Mark magnet center and paper probe plane.)
ax.axvline((zlo+zhi)/2, color='k', ls='--', lw=0.8, label=f'magnet center z={(zlo+zhi)/2:.1f}')
ax.axvline(-45.7, color='magenta', ls='-.', lw=1.2, label='paper Fig.3 plane z=-45.7')
ax.axhline(0, color='gray', lw=0.5)
ax.axhspan(8,48, alpha=0.06, color='blue', label='detector r 8-48 mm')
ax.set_xlabel('z (mm, COMSOL frame — z=0 at source)')
ax.set_ylabel('r = sqrt(x^2+y^2) (mm)')
ax.set_title(f'Meridian (r,z) cross-section\nassembly length {zhi-zlo:.0f} mm, r in [{r.min():.0f},{r.max():.0f}] mm')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

ax = axes[1]
ax.scatter(x, y, s=0.5, c='crimson', alpha=0.3, rasterized=True)
th=np.linspace(0,2*np.pi,200)
for rr in (8,48):
    ax.plot(rr*np.cos(th), rr*np.sin(th), 'b--', lw=0.8, alpha=0.5)
ax.plot(24.2*np.cos(th), 24.2*np.sin(th), 'g-', lw=1.0, alpha=0.6, label='shield max r=24.2')
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.set_title('End-on (x,y) view\nblue dashed = detector annulus 8–48 mm')
ax.set_aspect('equal'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

fig.suptitle('SPICE v4 CAD magnet assembly — exact geometry report', fontsize=12, fontweight='bold')
plt.tight_layout()
out = args.output or os.path.join(os.path.dirname(os.path.abspath(__file__)), "magnet_geometry_report.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved cross-section: {out}")
print("="*92)
