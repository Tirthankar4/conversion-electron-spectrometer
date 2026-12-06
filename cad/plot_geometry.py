"""Plot the Low Energy Lens source - lens - detector geometry (simulation coordinates, mm).

Saves PNGs into ./plots: axial half-section, top view, detector array,
isometric, plus a combined overview.
Usage: python plot_geometry.py [--z-shift MM]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import geometry as g
from common import material
from lens_render import render, solid_faces

OUT_DIR = Path(__file__).resolve().parent / "plots"
EDGE = "#1b1b1b"


def legend_handles():
    items = [("N42 magnet", "N42"), ("N52 magnet", "N52"), ("Tantalum shield", "Ta"),
             ("Si detector", "Si"), ("Alumina mount", "Al2O3"), ("Source", "source")]
    return [Line2D([0], [0], marker="s", ls="", color=g.COLORS[k], markeredgecolor=EDGE,
                   markersize=10, label=l) for l, k in items]


def lens_zrange(parts):
    bbs = [s.BoundingBox() for _, s in parts]
    return min(b.zmin for b in bbs), max(b.zmax for b in bbs)


def dim(ax, p0, p1, text, off=(0, 0), rot=0):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", lw=1, color="#444"))
    ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, ha="center",
            va="center", fontsize=8.5, color="#444", rotation=rot, bbox=dict(fc="white", ec="none", pad=1.2))


def tidy(ax, xl, yl):
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.grid(True, color="#e3e3e3", lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- axial (x-z)
def draw_axial(ax, parts, annotate=True):
    """Side view along +Y. Lens: far-half magnets (y>=0) projected; shield and detectors as
    y=0 cross-sections; source as a marker."""
    far = [(n, s) for n, s in parts if s.Center().y >= -1e-6]
    render(ax, far, "side", {n: solid_faces(s) for n, s in far})
    for _, mat, z0, z1, rin, ra, rb in g.SHIELD:
        for sgn in (1, -1):
            ax.add_patch(Polygon([(sgn * rin, z0), (sgn * ra, z0), (sgn * rb, z1), (sgn * rin, z1)],
                                 fc=g.COLORS[mat], ec=EDGE, lw=0.8, zorder=5))
    for cid, x, y in g.DETECTORS:
        if abs(y) < 1e-6:
            for a, b in ((g.DET_R, g.DET_MOUNT_R), (-g.DET_MOUNT_R, -g.DET_R)):
                ax.add_patch(Rectangle((x + a, g.DET_Z - g.DET_MOUNT_HALF_T), b - a, 2 * g.DET_MOUNT_HALF_T,
                                       fc=g.COLORS["Al2O3"], ec=EDGE, lw=0.8, zorder=5))
            ax.add_patch(Rectangle((x - g.DET_R, g.DET_Z - g.DET_HALF_T), 2 * g.DET_R, 2 * g.DET_HALF_T,
                                   fc=g.COLORS["Si"], ec=EDGE, lw=0.8, zorder=5))
    ax.plot([0], [g.SOURCE_Z], marker="*", ms=14, color=g.COLORS["source"], mec=EDGE, zorder=6)
    ax.axvline(0, color="#888", lw=0.7, ls="-.", zorder=1)
    ax.set_xlim(-115, 115)
    ax.set_ylim(g.DET_Z - 14, g.SOURCE_Z + 12)
    ax.set_aspect("equal")
    tidy(ax, "X [mm]", "Z [mm]")
    if annotate:
        lz0, lz1 = lens_zrange(parts)
        xr = 105
        dim(ax, (xr, lz0), (xr, lz1), f"lens {lz1 - lz0:.0f} mm", (7, 0), 90)
        dim(ax, (-xr, g.SHIELD[0][2]), (-xr, g.SHIELD[-1][3]),
            f"shield {g.SHIELD[-1][3] - g.SHIELD[0][2]:.0f} mm", (-7, 0), 90)
        dim(ax, (-xr + 16, g.SHIELD[-1][3]), (-xr + 16, g.SOURCE_Z),
            f"{g.SOURCE_Z - g.SHIELD[-1][3]:.0f} mm", (7, 0), 90)
        dim(ax, (xr - 16, g.DET_Z), (xr - 16, lz0), f"{lz0 - g.DET_Z:.0f} mm", (7, 0), 90)
        ax.text(6, g.SOURCE_Z + 2.5, f"source z={g.SOURCE_Z:.0f}", fontsize=8.5)
        ax.text(g.DET_RING + g.DET_MOUNT_R + 2, g.DET_Z - 10, f"detector plane z={g.DET_Z:.0f}", fontsize=8.5)


# ---------------------------------------------------------------- top (x-y)
def draw_top(ax, parts):
    for cid, x, y in g.DETECTORS:
        ax.add_patch(Wedge((x, y), g.DET_MOUNT_R, 0, 360, width=g.DET_MOUNT_R - g.DET_R,
                           fc=g.COLORS["Al2O3"], ec=EDGE, lw=0.8, alpha=0.9, zorder=1))
        ax.add_patch(Circle((x, y), g.DET_R, fc=g.COLORS["Si"], ec=EDGE, lw=0.8, alpha=0.9, zorder=1))
    r_out = max(s[5] for s in g.SHIELD)
    r_bore = min(s[4] for s in g.SHIELD)
    ax.add_patch(Wedge((0, 0), r_out, 0, 360, width=r_out - r_bore, fc=g.COLORS["Ta"], ec=EDGE, lw=0.8, alpha=0.75, zorder=2))
    render(ax, parts, "top", {n: solid_faces(s) for n, s in parts})
    ax.plot([0], [0], marker="*", ms=12, color=g.COLORS["source"], mec=EDGE, zorder=10)
    ax.set_xlim(-105, 105); ax.set_ylim(-105, 105)
    ax.set_aspect("equal")
    tidy(ax, "X [mm]", "Y [mm]")


# ---------------------------------------------------------------- detector array
def draw_detectors(ax):
    for cid, x, y in g.DETECTORS:
        ax.add_patch(Wedge((x, y), g.DET_MOUNT_R, 0, 360, width=g.DET_MOUNT_R - g.DET_R,
                           fc=g.COLORS["Al2O3"], ec=EDGE, lw=1, alpha=0.9))
        ax.add_patch(Circle((x, y), g.DET_R, fc=g.COLORS["Si"], ec=EDGE, lw=1, alpha=0.9))
        ax.text(x, y, str(cid), ha="center", va="center", fontsize=13, color="white", fontweight="bold")
    ax.add_patch(Circle((0, 0), g.DET_RING, fc="none", ec="#888", ls="--", lw=0.8))
    ax.add_patch(Circle((0, 0), g.CENTRAL_R, fc="none", ec="#666", ls=":", lw=1))
    ax.text(0, 0, f"empty\ndiam {2 * g.CENTRAL_R:.0f}", ha="center", va="center", fontsize=10, color="#666")
    yb = -g.DET_RING - g.DET_MOUNT_R - 5
    dim(ax, (-g.DET_R, yb), (g.DET_R, yb), f"active diam {2 * g.DET_R:.1f}", (0, -3))
    dim(ax, (0, 0), (g.DET_RING * np.cos(np.pi / 8), g.DET_RING * np.sin(np.pi / 8)),
        f"ring R = {g.DET_RING:.2f}", (-6, 5), 22.5)
    lim = g.DET_RING + g.DET_MOUNT_R + 12
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim - 6, lim); ax.set_aspect("equal")
    tidy(ax, "X [mm]", "Y [mm]")
    ax.set_title(f"Low Energy Lens - detector array at z = {g.DET_Z:.0f} mm (copy numbers 1-8)", fontsize=11)


# ---------------------------------------------------------------- isometric
def cone_quads(z0, z1, rin, ra, rb, n=48, centre=(0.0, 0.0)):
    t = np.linspace(0, 2 * np.pi, n + 1)
    quads = []
    for r0, r1 in ((ra, rb), (rin, rin)):
        for a, b in zip(t[:-1], t[1:]):
            quads.append([(r0 * np.cos(a), r0 * np.sin(a), z0), (r0 * np.cos(b), r0 * np.sin(b), z0),
                          (r1 * np.cos(b), r1 * np.sin(b), z1), (r1 * np.cos(a), r1 * np.sin(a), z1)])
    for z, ro in ((z0, ra), (z1, rb)):
        for a, b in zip(t[:-1], t[1:]):
            quads.append([(rin * np.cos(a), rin * np.sin(a), z), (ro * np.cos(a), ro * np.sin(a), z),
                          (ro * np.cos(b), ro * np.sin(b), z), (rin * np.cos(b), rin * np.sin(b), z)])
    cx, cy = centre
    return [[(x + cx, y + cy, z) for x, y, z in q] for q in quads]


def disc_quads(cx, cy, zc, r, h, n=40):
    t = np.linspace(0, 2 * np.pi, n + 1)
    q = []
    for a, b in zip(t[:-1], t[1:]):
        p = [(cx + r * np.cos(a), cy + r * np.sin(a)), (cx + r * np.cos(b), cy + r * np.sin(b))]
        q.append([(*p[0], zc - h), (*p[1], zc - h), (*p[1], zc + h), (*p[0], zc + h)])
        q.append([(cx, cy, zc + h), (*p[0], zc + h), (*p[1], zc + h)])
        q.append([(cx, cy, zc - h), (*p[0], zc - h), (*p[1], zc - h)])
    return q


def draw_iso(ax, parts, elev=22, azim=-55):
    def add(polys, color, lw=0.3):
        ax.add_collection3d(Poly3DCollection(polys, facecolor=color, edgecolor=(0, 0, 0, 0.45), linewidths=lw))
    for name, s in parts:
        add([f[0] for f in solid_faces(s)], g.COLORS.get(material(name), "gray"), 0.7)
    for _, mat, z0, z1, rin, ra, rb in g.SHIELD:
        add(cone_quads(z0, z1, rin, ra, rb), g.COLORS[mat])
    for cid, x, y in g.DETECTORS:
        add(disc_quads(x, y, g.DET_Z, g.DET_R, g.DET_HALF_T), g.COLORS["Si"])
        add(cone_quads(g.DET_Z - g.DET_MOUNT_HALF_T, g.DET_Z + g.DET_MOUNT_HALF_T, g.DET_R,
                       g.DET_MOUNT_R, g.DET_MOUNT_R, 32, (x, y)), g.COLORS["Al2O3"])
    ax.plot([0], [0], [g.SOURCE_Z], marker="*", ms=14, color=g.COLORS["source"], mec=EDGE)
    ax.plot([0, 0], [0, 0], [g.DET_Z - 10, g.SOURCE_Z + 10], color="#888", lw=0.8, ls="-.")
    ax.set_xlim(-95, 95); ax.set_ylim(-95, 95); ax.set_zlim(g.DET_Z - 10, g.SOURCE_Z + 10)
    ax.set_box_aspect((190, 190, g.SOURCE_Z - g.DET_Z + 20))
    ax.view_init(elev, azim)
    ax.set_xlabel("X [mm]"); ax.set_ylabel("Y [mm]"); ax.set_zlabel("Z [mm]")
    ax.tick_params(labelsize=8)


def save(fig, name, dpi=300):
    out = OUT_DIR / name
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-shift", type=float, default=g.LENS_Z_SHIFT, help="STEP -> simulation z shift [mm]")
    parts = g.load_lens(ap.parse_args().z_shift)
    OUT_DIR.mkdir(exist_ok=True)
    leg = dict(handles=legend_handles(), loc="lower center", frameon=False, fontsize=9)

    fig, ax = plt.subplots(figsize=(12, 7))
    draw_axial(ax, parts); ax.set_title("Low Energy Lens - axial half-section (magnets with y >= 0)")
    fig.legend(ncol=7, bbox_to_anchor=(0.5, 0.0), **leg)
    save(fig, "geometry_axial.png")

    fig, ax = plt.subplots(figsize=(8, 8))
    draw_top(ax, parts); ax.set_title("Low Energy Lens - top view (looking down -Z)")
    fig.legend(ncol=4, bbox_to_anchor=(0.5, -0.02), **leg)
    save(fig, "geometry_top.png")

    fig, ax = plt.subplots(figsize=(7, 7))
    draw_detectors(ax)
    save(fig, "geometry_detectors.png")

    fig = plt.figure(figsize=(9, 9)); ax = fig.add_subplot(projection="3d")
    draw_iso(ax, parts); ax.set_title("Low Energy Lens - isometric")
    fig.legend(ncol=4, bbox_to_anchor=(0.5, 0.05), **leg)
    save(fig, "geometry_isometric.png")

    fig = plt.figure(figsize=(22, 8))
    ax1 = fig.add_subplot(1, 3, 1); draw_axial(ax1, parts); ax1.set_title("Low Energy Lens - axial half-section")
    ax2 = fig.add_subplot(1, 3, 2); draw_top(ax2, parts); ax2.set_title("Top view")
    ax3 = fig.add_subplot(1, 3, 3, projection="3d"); draw_iso(ax3, parts); ax3.set_title("Isometric")
    fig.legend(ncol=7, bbox_to_anchor=(0.5, -0.02), **{**leg, "fontsize": 10})
    save(fig, "geometry_overview.png", 200)


if __name__ == "__main__":
    main()
