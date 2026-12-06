#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
"""
spice_geometry_viewer.py
========================
Visualise the SPICE magnet STEP file alongside the Geant4 analytical geometry
(photon shield, X-ray shields, Si detector, source position).

Adjust Z_SHIFT at the top to test different COMSOL→Geant4 alignments.
The script prints the magnet bounding box so you can diagnose the shift.

Requires:  gmsh  matplotlib  numpy   (pip install gmsh matplotlib numpy)
Output  :  scripts/geometry_view.png  (4-panel figure)
"""

import sys, os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Polygon, FancyArrow

# ═══════════════════════════════════════════════════════════════════════════
#  ── CLI ARGUMENTS (override defaults here or pass on command line)
# ═══════════════════════════════════════════════════════════════════════════

_parser = argparse.ArgumentParser(description='SPICE geometry viewer')
_parser.add_argument('--z-shift', type=float, default=35.5,
    help='COMSOL→Geant4 z-shift in mm (default: 35.5)')
_parser.add_argument('--output', type=str, default=None,
    help='Output PNG path (default: geometry_view_<zshift>mm.png next to this script)')
_parser.add_argument('--mesh-size', type=float, default=3.0,
    help='Gmsh surface mesh size in mm (default: 3.0, smaller=finer/slower)')
_args = _parser.parse_args()

STEP_FILE  = r"C:\Users\tirth\Documents\Projects\Conversion electron spectrometer\spice_magnets_only_named_for_comsol_v4.step"
Z_SHIFT    = _args.z_shift
MESH_SIZE  = _args.mesh_size
OUTPUT     = _args.output or os.path.join(
    os.path.dirname(__file__),
    f"geometry_view_{Z_SHIFT:.1f}mm.png")

print(f"Z_SHIFT = {Z_SHIFT} mm  |  output = {OUTPUT}")

# ── Geant4 geometry (mm, Geant4 world frame) ─────────────────────────────
G4 = dict(
    source_z   = 43.0,

    shield_z   = 0.0,   shield_hh     = 15.0,
    shield_rbore = 3.0, shield_rbot   = 24.2, shield_rtop = 11.6,

    sn_z  = -14.5, cu_z  = -16.0,
    xray_rin = 3.0, xray_rout = 10.0, xray_hh = 0.5,

    det_z  = -72.0, det_rin = 8.0, det_rout = 48.0, det_hh = 3.05,
)

# ═══════════════════════════════════════════════════════════════════════════
#  ── LOAD STEP FILE ──────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def load_step(path, mesh_size, z_shift):
    """
    Tessellate the STEP file with gmsh and return vertex array (N,3) in
    Geant4 coordinates (z_shift applied), plus a dict of per-body vertices
    keyed by body tag for colour-coding individual magnets.
    """
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.occ.importShapes(path)
    gmsh.model.occ.synchronize()

    # List individual solid bodies
    bodies = gmsh.model.occ.getEntities(dim=3)
    print(f"  STEP contains {len(bodies)} solid body/bodies")

    # Try to read names from the file for colour-coding
    try:
        names = {}
        for dim, tag in bodies:
            name = gmsh.model.getEntityName(dim, tag)
            names[tag] = name if name else f"body_{tag}"
    except Exception:
        names = {tag: f"body_{tag}" for _, tag in bodies}

    # Set mesh parameters
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.2)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    gmsh.model.mesh.generate(2)

    # ── Global node array ───────────────────────────────────────────────
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    all_pts_comsol = node_coords.reshape(-1, 3)      # mm, COMSOL frame
    tag_to_idx = {t: i for i, t in enumerate(node_tags)}

    # ── Per-body point arrays for colour-coding ─────────────────────────
    body_pts = {}
    for dim, vol_tag in bodies:
        # Get surface tags belonging to this volume
        surfs = gmsh.model.getBoundary([(dim, vol_tag)], oriented=False)
        pts_list = []
        for sdim, stag in surfs:
            try:
                el_types, _, el_nodes = gmsh.model.mesh.getElements(dim=sdim, tag=stag)
                for etype, enodes in zip(el_types, el_nodes):
                    if etype == 2:   # triangle
                        for idx in enodes:
                            i = tag_to_idx.get(idx)
                            if i is not None:
                                pts_list.append(all_pts_comsol[i])
            except Exception:
                pass
        if pts_list:
            arr = np.array(pts_list)
            arr_g4 = arr.copy(); arr_g4[:, 2] += z_shift
            body_pts[names[vol_tag]] = arr_g4

    gmsh.finalize()

    # Global array in Geant4 frame
    all_pts_g4 = all_pts_comsol.copy()
    all_pts_g4[:, 2] += z_shift

    return all_pts_g4, body_pts


print(f"\nLoading STEP file …")
try:
    pts, body_pts = load_step(STEP_FILE, MESH_SIZE, Z_SHIFT)
    LOADED = True
    print(f"\nMagnet mesh summary (Geant4 frame, Z_SHIFT = {Z_SHIFT} mm)")
    print(f"  Total vertices : {len(pts)}")
    print(f"  X : {pts[:,0].min():.1f}  to  {pts[:,0].max():.1f} mm")
    print(f"  Y : {pts[:,1].min():.1f}  to  {pts[:,1].max():.1f} mm")
    print(f"  Z : {pts[:,2].min():.1f}  to  {pts[:,2].max():.1f} mm")
    print(f"  Magnet z-centre (Geant4): {(pts[:,2].min()+pts[:,2].max())/2:.2f} mm")
    print(f"  Magnet z-span   (Geant4): {pts[:,2].min():.1f} to {pts[:,2].max():.1f} mm")
    print(f"\n  Bodies found:")
    for name, bpts in body_pts.items():
        print(f"    '{name}': {len(bpts)} pts  |  "
              f"z = {bpts[:,2].min():.1f} to {bpts[:,2].max():.1f} mm")
except Exception as e:
    print(f"  WARNING: {e}")
    import traceback; traceback.print_exc()
    LOADED = False
    pts = np.zeros((0, 3))
    body_pts = {}


# ═══════════════════════════════════════════════════════════════════════════
#  ── DRAWING HELPERS ─────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

MAGNET_COLORS = plt.cm.Set2.colors      # distinct colour per magnet body


def draw_annular_rect(ax, r_in, r_out, z_lo, z_hi, color, alpha=0.75, label=None):
    """Draw a filled annular rectangle in an XZ-style 2-D axes (both ±X sides)."""
    for sign in (+1, -1):
        xs = [sign * r_in, sign * r_out, sign * r_out, sign * r_in]
        zs = [z_lo,        z_lo,         z_hi,          z_hi]
        ax.fill(xs, zs, color=color, alpha=alpha,
                label=label if sign == 1 else None)


def draw_frustum_xz(ax, z_lo, z_hi, r_bore, r_bot, r_top,
                    color='olive', alpha=0.65, label=None):
    """
    Draw a G4Cons (annular frustum) cross-section in the XZ plane.
    r_bot = outer radius at z_lo, r_top = outer radius at z_hi.
    The bore is solid (filled).
    """
    # Outer shell (trapezoid on each side)
    for sign in (+1, -1):
        xs = [sign * r_bore, sign * r_bot, sign * r_top, sign * r_bore]
        zs = [z_lo,          z_lo,         z_hi,          z_hi]
        ax.fill(xs, zs, color=color, alpha=alpha,
                label=label if sign == 1 else None)
    # Central bore (inner disk, solid material in Cons for non-zero r_bore)
    ax.fill([-r_bore, r_bore, r_bore, -r_bore],
            [z_lo, z_lo, z_hi, z_hi], color=color, alpha=alpha)


def draw_geant4_xz(ax):
    """Overlay all Geant4 analytical volumes on an XZ axes."""
    g = G4
    # Photon shield (G4Cons)
    draw_frustum_xz(ax,
                    z_lo=g['shield_z'] - g['shield_hh'],
                    z_hi=g['shield_z'] + g['shield_hh'],
                    r_bore=g['shield_rbore'],
                    r_bot=g['shield_rbot'],
                    r_top=g['shield_rtop'],
                    color='olive', label='Photon shield (Ta)')

    # Sn X-ray shield
    draw_annular_rect(ax,
                      r_in=g['xray_rin'], r_out=g['xray_rout'],
                      z_lo=g['sn_z'] - g['xray_hh'],
                      z_hi=g['sn_z'] + g['xray_hh'],
                      color='gray', label='Sn X-ray shield')

    # Cu X-ray shield
    draw_annular_rect(ax,
                      r_in=g['xray_rin'], r_out=g['xray_rout'],
                      z_lo=g['cu_z'] - g['xray_hh'],
                      z_hi=g['cu_z'] + g['xray_hh'],
                      color='sienna', label='Cu X-ray shield')

    # Si detector
    draw_annular_rect(ax,
                      r_in=g['det_rin'], r_out=g['det_rout'],
                      z_lo=g['det_z'] - g['det_hh'],
                      z_hi=g['det_z'] + g['det_hh'],
                      color='royalblue', alpha=0.55, label='Si(Li) detector')

    # Source line
    ax.axhline(g['source_z'], color='red', lw=1.5, ls='--', label=f"Source  z = +{g['source_z']} mm")
    ax.scatter([0], [g['source_z']], color='red', s=60, zorder=6)

    # Beam axis annotation
    ax.annotate('beam axis', xy=(0, g['source_z'] + 4), ha='center', fontsize=7, color='red')


def draw_geant4_xy(ax, z_query):
    """Overlay Geant4 cross-sections in an XY axes at a given z (mm)."""
    g = G4
    # Shield circle (if within z range)
    z_lo = g['shield_z'] - g['shield_hh']
    z_hi = g['shield_z'] + g['shield_hh']
    if z_lo <= z_query <= z_hi:
        frac = (z_query - z_lo) / (z_hi - z_lo)
        r_out = g['shield_rbot'] + frac * (g['shield_rtop'] - g['shield_rbot'])
        ax.add_patch(plt.Circle((0,0), r_out, fill=False, ec='olive', lw=2,
                                label=f'Shield outer r={r_out:.1f} mm'))
    ax.add_patch(plt.Circle((0,0), g['shield_rbore'], fill=True,
                             fc='olive', alpha=0.6, label='Shield bore'))
    # Detector ring
    if abs(z_query - g['det_z']) <= g['det_hh']:
        ax.add_patch(plt.Circle((0,0), g['det_rout'], fill=False, ec='royalblue', lw=2,
                                label=f"Detector outer r={g['det_rout']} mm"))
        ax.add_patch(plt.Circle((0,0), g['det_rin'],  fill=False, ec='royalblue', lw=1,
                                ls='--', label=f"Detector inner r={g['det_rin']} mm"))


# ═══════════════════════════════════════════════════════════════════════════
#  ── BUILD FIGURE ────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 13))
fig.patch.set_facecolor('white')

PANEL_FC = 'white'
TEXT_COL  = 'black'

plt.rcParams.update({'text.color': TEXT_COL, 'axes.labelcolor': TEXT_COL,
                     'xtick.color': TEXT_COL, 'ytick.color': TEXT_COL,
                     'axes.edgecolor': '#aaaaaa'})

# ── Panel layout: 2×2 ───────────────────────────────────────────────────
ax_xz_all = fig.add_subplot(221)    # XZ side-view (full extent)
ax_xz_zoom= fig.add_subplot(222)    # XZ side-view (zoom on magnet region)
ax_xy_mid = fig.add_subplot(223)    # XY top-view at z=0 (shield plane)
ax_3d     = fig.add_subplot(224, projection='3d')

for ax in [ax_xz_all, ax_xz_zoom, ax_xy_mid]:
    ax.set_facecolor(PANEL_FC)
    ax.grid(True, lw=0.4, color='#dddddd')
ax_3d.set_facecolor('white')

# ── COLOURS per magnet body ─────────────────────────────────────────────
body_names = list(body_pts.keys())
n_bodies   = len(body_names)
cmap       = plt.cm.Set2
body_color = {name: cmap(i % 8) for i, name in enumerate(body_names)}

MAX_SCATTER = 15_000   # cap scatter points per panel for speed

def subsample(arr, n):
    if len(arr) <= n: return arr
    return arr[np.random.choice(len(arr), n, replace=False)]


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  PANEL 1: XZ full extent                                            ║
# ╚══════════════════════════════════════════════════════════════════════╝
ax = ax_xz_all
ax.set_title('Side View — full extent', color=TEXT_COL)
ax.set_xlabel('X (mm)'); ax.set_ylabel('Z (mm)')
ax.set_aspect('equal')

if LOADED:
    for name, bpts in body_pts.items():
        sub = subsample(bpts, MAX_SCATTER // max(n_bodies, 1))
        ax.scatter(sub[:,0], sub[:,2], s=0.8, color=body_color[name],
                   alpha=0.35, label=name, rasterized=True)

draw_geant4_xz(ax)
ax.axhline(0, color='#88aaff', lw=0.6, ls=':', alpha=0.6)
ax.axvline(0, color='#88aaff', lw=0.6, ls=':', alpha=0.5)
ax.set_xlim(-80, 80)
ax.set_ylim(-85, 60)
ax.legend(loc='lower right', fontsize=6, markerscale=5,
          facecolor=PANEL_FC, labelcolor=TEXT_COL, framealpha=0.8)

# Annotation: shield + magnet alignment
ax.annotate('← shield', xy=(G4['shield_rbore']+1, G4['shield_z']), color='olive', fontsize=7)
ax.annotate('← detector', xy=(G4['det_rin']+1, G4['det_z']), color='royalblue', fontsize=7)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  PANEL 2: XZ zoom around shield / magnet region                     ║
# ╚══════════════════════════════════════════════════════════════════════╝
ax = ax_xz_zoom
ax.set_title('Side View — zoom (magnet + shield region)', color=TEXT_COL)
ax.set_xlabel('X (mm)'); ax.set_ylabel('Z (mm)')
ax.set_aspect('equal')

if LOADED:
    # Only points near the magnet z-span
    mag_z_lo = pts[:,2].min() - 5
    mag_z_hi = pts[:,2].max() + 5
    for name, bpts in body_pts.items():
        mask = (bpts[:,2] >= mag_z_lo) & (bpts[:,2] <= mag_z_hi)
        sub = subsample(bpts[mask], MAX_SCATTER // max(n_bodies, 1))
        ax.scatter(sub[:,0], sub[:,2], s=1.2, color=body_color[name],
                   alpha=0.5, label=name, rasterized=True)

draw_geant4_xz(ax)
ax.axhline(0, color='#88aaff', lw=0.6, ls=':', alpha=0.7, label='z = 0 (shield centre)')
ax.axvline(0, color='#88aaff', lw=0.6, ls=':', alpha=0.5)

shield_top = G4['shield_z'] + G4['shield_hh']
shield_bot = G4['shield_z'] - G4['shield_hh']
ax.axhline(shield_top, color='yellow', lw=0.8, ls='--', alpha=0.5, label=f'Shield top z={shield_top} mm')
ax.axhline(shield_bot, color='yellow', lw=0.8, ls='--', alpha=0.5, label=f'Shield bot z={shield_bot} mm')

# ── Paper measurement plane: cluster center 45.7 mm upstream of target ──────
# Paper (Fig.3): field measured at -45.7 mm in Z from target  →  G4 z = 43 - 45.7 = -2.7 mm
paper_cluster_z = G4['source_z'] - 45.7   # = -2.7 mm in G4 frame
ax.axhline(paper_cluster_z, color='magenta', lw=1.2, ls='-.',
           alpha=0.85, label=f'Paper cluster centre  z={paper_cluster_z:.1f} mm')
ax.annotate(f'Paper: cluster\ncenter {paper_cluster_z:.1f} mm',
            xy=(32, paper_cluster_z), fontsize=6, color='magenta', va='center')

# ── Three candidate z-shifts and where they put the magnet center ────────────
# STEP magnet center in COMSOL frame = -35.5 mm
step_center_comsol = -35.5
for shift, col, lbl in [(33.0, 'darkorange', 'z-shift=33 (paper-derived)'),
                         (35.5, 'lime',       'z-shift=35.5 (shield-aligned) ← current'),
                         (43.0, 'red',        'z-shift=43 (too far up)')]:
    mag_center_g4 = step_center_comsol + shift
    ax.axhline(mag_center_g4, color=col, lw=0.9, ls=':',
               alpha=0.7, label=f'{lbl}  → ctr={mag_center_g4:.1f} mm')

ax.set_xlim(-70, 70)
ax.set_ylim(-35, 55)   # shows magnets + shield + source
ax.legend(loc='lower right', fontsize=6, markerscale=4,
          facecolor=PANEL_FC, labelcolor=TEXT_COL, framealpha=0.8)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  PANEL 3: XY top-view at z = 0 (shield centre plane)               ║
# ╚══════════════════════════════════════════════════════════════════════╝
ax = ax_xy_mid
z_query = 0.0  # Geant4 shield centre
ax.set_title(f'Top View (XY) at z = {z_query} mm  (shield centre)', color=TEXT_COL)
ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)')
ax.set_aspect('equal')

if LOADED:
    window = 4.0  # ± mm around z_query
    mask = np.abs(pts[:,2] - z_query) < window
    sub = pts[mask]
    if len(sub) > 0:
        # Per-body colouring for XY
        for name, bpts in body_pts.items():
            bmask = np.abs(bpts[:,2] - z_query) < window
            bsub  = bpts[bmask]
            if len(bsub) > 0:
                bsub = subsample(bsub, 3000)
                ax.scatter(bsub[:,0], bsub[:,1], s=1.5, color=body_color[name],
                           alpha=0.6, label=name, rasterized=True)

draw_geant4_xy(ax, z_query)
ax.axhline(0, color='#88aaff', lw=0.4, ls=':')
ax.axvline(0, color='#88aaff', lw=0.4, ls=':')
ax.set_xlim(-70, 70); ax.set_ylim(-70, 70)
ax.legend(loc='upper right', fontsize=6, markerscale=4,
          facecolor=PANEL_FC, labelcolor=TEXT_COL, framealpha=0.8)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  PANEL 4: 3D scatter perspective                                    ║
# ╚══════════════════════════════════════════════════════════════════════╝
ax3 = ax_3d
ax3.set_title('3D perspective (scatter)', color=TEXT_COL, pad=4)
ax3.set_xlabel('X', labelpad=2, fontsize=8)
ax3.set_ylabel('Y', labelpad=2, fontsize=8)
ax3.set_zlabel('Z', labelpad=2, fontsize=8)
ax3.tick_params(labelsize=6)

if LOADED:
    for name, bpts in body_pts.items():
        sub = subsample(bpts, 4000 // max(n_bodies, 1))
        ax3.scatter(sub[:,0], sub[:,1], sub[:,2],
                    s=0.5, color=body_color[name], alpha=0.4,
                    label=name, rasterized=True)

# Draw Geant4 geometry in 3D as wireframe rings
theta = np.linspace(0, 2*np.pi, 64)

def ring_3d(ax, r, z, **kw):
    ax.plot(r*np.cos(theta), r*np.sin(theta), np.full_like(theta, z), **kw)

# Detector rings
ring_3d(ax3, G4['det_rout'], G4['det_z'] + G4['det_hh'], color='royalblue', lw=1.2, label='Detector')
ring_3d(ax3, G4['det_rout'], G4['det_z'] - G4['det_hh'], color='royalblue', lw=1.2)
ring_3d(ax3, G4['det_rin'],  G4['det_z'] + G4['det_hh'], color='royalblue', lw=0.7, ls='--')
ring_3d(ax3, G4['det_rin'],  G4['det_z'] - G4['det_hh'], color='royalblue', lw=0.7, ls='--')

# Shield outer outline
ring_3d(ax3, G4['shield_rtop'], G4['shield_z'] + G4['shield_hh'], color='olive', lw=1.2, label='Shield')
ring_3d(ax3, G4['shield_rbot'], G4['shield_z'] - G4['shield_hh'], color='olive', lw=1.2)
ring_3d(ax3, G4['shield_rbore'], G4['shield_z'] + G4['shield_hh'], color='olive', lw=0.8)
ring_3d(ax3, G4['shield_rbore'], G4['shield_z'] - G4['shield_hh'], color='olive', lw=0.8)

# Source point
ax3.scatter([0],[0],[G4['source_z']], color='red', s=50, zorder=5, label='Source')

# Beam axis line
z_ax = np.linspace(G4['det_z']-5, G4['source_z']+5, 2)
ax3.plot([0,0],[0,0],z_ax, color='gray', lw=0.7, ls=':', alpha=0.8)

ax3.set_xlim(-60,60); ax3.set_ylim(-60,60); ax3.set_zlim(-85,55)
ax3.view_init(elev=25, azim=-55)
ax3.set_facecolor('white')
ax3.xaxis.pane.fill = ax3.yaxis.pane.fill = ax3.zaxis.pane.fill = False
ax3.xaxis.pane.set_edgecolor('#dddddd')
ax3.yaxis.pane.set_edgecolor('#dddddd')
ax3.zaxis.pane.set_edgecolor('#dddddd')
ax3.legend(loc='upper left', fontsize=6, markerscale=5,
           facecolor='white', labelcolor=TEXT_COL, framealpha=0.8)


# ── Super-title ─────────────────────────────────────────────────────────────
fig.suptitle(
    f'SPICE Geometry Viewer  —  Z_SHIFT = {Z_SHIFT} mm  '
    f'(Geant4 origin = photon shield centre)\n'
    f'Blue = Si(Li) detector   Olive = Photon shield   '
    f'Coloured clouds = Magnets (STEP)',
    fontsize=10, color=TEXT_COL, fontweight='bold')

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUTPUT, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"\nSaved figure -> {OUTPUT}")
