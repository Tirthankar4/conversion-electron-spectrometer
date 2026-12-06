"""Render the Low Energy Lens STEP file from several angles.

Saves PNGs (300 dpi) into ./plots: isometric, top, side, plus a combined overview.
Faces are drawn as clean B-rep polygons (no mesh triangulation lines).
Usage: python plot_step.py [path/to/file.step]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from common import STEP_PATH, load_parts, material

OUT_DIR = Path(__file__).resolve().parent / "plots"
COLORS = {"N42": "#d1495b", "N52": "#2e86ab"}
EDGE_COLOR = "#1b1b1b"
LIGHT = np.array([0.35, -0.5, 0.8])
LIGHT /= np.linalg.norm(LIGHT)

# view name -> direction from the object towards the camera
VIEWS = {
    "isometric": np.array([0.78, -0.21, 0.58]),
    "top": np.array([0.0, 0.0, 1.0]),
    "side": np.array([0.0, -1.0, 0.0]),
}


def camera_basis(d):
    d = d / np.linalg.norm(d)
    if abs(d[2]) > 0.999:           # looking straight down
        right = np.array([1.0, 0, 0])
    elif abs(d[1]) > 0.999:         # looking along y
        right = np.array([1.0, 0, 0])
    else:
        right = np.cross([0, 0, 1.0], d); right /= np.linalg.norm(right)
    up = np.cross(d, right); up /= np.linalg.norm(up)
    return d, right, up


def face_polygon(face):
    """Ordered corner points of a planar face's outer boundary."""
    segs = [(np.array(e.startPoint().toTuple()), np.array(e.endPoint().toTuple()))
            for e in face.outerWire().Edges()]
    pts = [segs[0][0], segs[0][1]]
    rest = segs[1:]
    while rest:
        for i, (a, b) in enumerate(rest):
            if np.allclose(a, pts[-1], atol=1e-6):
                pts.append(b); rest.pop(i); break
            if np.allclose(b, pts[-1], atol=1e-6):
                pts.append(a); rest.pop(i); break
        else:
            break
    return np.array(pts[:-1])


def solid_faces(solid):
    """(polygon Nx3, outward normal) for each face of a convex planar solid."""
    c = np.array(solid.Center().toTuple())
    out = []
    for f in solid.Faces():
        poly = face_polygon(f)
        n = np.array(f.normalAt().toTuple())
        if np.dot(n, poly.mean(axis=0) - c) < 0:
            n = -n
        out.append((poly, n))
    return out


def draw_order(parts, cache, d, eps=1e-6):
    """Back-to-front order of disjoint convex solids via pairwise separating face planes."""
    names = [n for n, _ in parts]
    verts = {n: np.vstack([poly for poly, _ in cache[n]]) for n in names}
    centers = {n: np.array(sol.Center().toTuple()) for n, sol in parts}
    before = {n: set() for n in names}          # before[x] = solids that must be drawn before x

    def separated_by(a, b):
        """Return True if a face plane of a separates b (b outside); sets ordering."""
        for poly, n in cache[a]:
            if np.all((verts[b] - poly[0]) @ n >= -eps):
                if np.dot(n, d) > 0:   # b lies on the camera side of a
                    before[b].add(a)
                else:
                    before[a].add(b)
                return True
        return False

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if not separated_by(a, b):
                separated_by(b, a)
    # depth tie-break for unresolved pairs, then topological sort
    base = sorted(names, key=lambda n: np.dot(centers[n], d))
    done, out = set(), []

    def visit(n, stack=()):
        if n in done or n in stack:
            return
        for m in sorted(before[n], key=lambda m: np.dot(centers[m], d)):
            visit(m, stack + (n,))
        done.add(n); out.append(n)

    for n in base:
        visit(n)
    lookup = dict(parts)
    return [(n, lookup[n]) for n in out]


def render(ax, parts, view, cache=None):
    d, right, up = camera_basis(VIEWS[view])
    cache = cache if cache is not None else {n: solid_faces(s) for n, s in parts}
    order = draw_order(parts, cache, d)
    for name, _ in order:
        base = np.array(to_rgb(COLORS.get(material(name), "gray")))
        visible = [(poly, n) for poly, n in cache[name] if np.dot(n, d) > 1e-6]
        visible.sort(key=lambda pn: np.dot(pn[0].mean(axis=0), d))
        polys, cols = [], []
        for poly, n in visible:
            polys.append(np.c_[poly @ right, poly @ up])
            shade = 0.72 + 0.28 * max(0.0, float(np.dot(n, LIGHT)))
            cols.append(np.clip(base * shade, 0, 1))
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=EDGE_COLOR,
                                         linewidths=0.8, joinstyle="round", zorder=2))
    allpts = np.vstack([p for faces in cache.values() for p, _ in faces])
    u, v = allpts @ right, allpts @ up
    pad = 0.08 * max(np.ptp(u), np.ptp(v))
    ax.set_xlim(u.min() - pad, u.max() + pad)
    ax.set_ylim(v.min() - pad, v.max() + pad)
    ax.set_aspect("equal")
    return (u.min(), u.max(), v.min(), v.max()), (right, up)


def dim_arrow(ax, p0, p1, text, offset=(0, 0), rot=0):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", lw=1, color="#444"))
    mid = ((p0[0] + p1[0]) / 2 + offset[0], (p0[1] + p1[1]) / 2 + offset[1])
    ax.text(*mid, text, ha="center", va="center", fontsize=9, color="#444", rotation=rot,
            bbox=dict(fc="white", ec="none", pad=1.5))


def style_axes(ax, view, ext):
    umin, umax, vmin, vmax = ext
    if view == "isometric":
        ax.axis("off")
        # axis triad in the lower-left corner
        _, right, up = camera_basis(VIEWS[view])
        L = 0.12 * (umax - umin)
        x0, y0 = umin - 0.2 * L, vmin + 1.6 * L
        for vec, lab in ((np.array([1, 0, 0]), "X"), (np.array([0, 1, 0]), "Y"), (np.array([0, 0, 1]), "Z")):
            dx, dy = vec @ right * L, vec @ up * L
            ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#333"), annotation_clip=False)
            ax.text(x0 + dx * 1.2, y0 + dy * 1.2, lab, ha="center", va="center", fontsize=11, color="#333", fontweight="bold")
        return
    ax.set_xlabel("X [mm]", fontsize=11)
    ax.set_ylabel("Y [mm]" if view == "top" else "Z [mm]", fontsize=11)
    ax.grid(True, color="#d9d9d9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9)
    gap = 0.05 * (umax - umin)
    dim_arrow(ax, (umin, vmin - gap), (umax, vmin - gap), f"{umax - umin:.1f} mm", offset=(0, -gap * 0.9))
    if view == "side":
        dim_arrow(ax, (umax + gap, vmin), (umax + gap, vmax), f"{vmax - vmin:.0f} mm", offset=(gap * 0.9, 0), rot=90)
    ax.set_ylim(vmin - 3.6 * gap, vmax + gap)


def legend(fig, y=0.0):
    fig.legend(handles=[Line2D([0], [0], marker="s", ls="", color=c, markersize=10, label=f"{g} magnet")
                        for g, c in COLORS.items()], loc="lower center", ncol=2, frameon=False,
               fontsize=11, bbox_to_anchor=(0.5, y))


TITLES = {"isometric": "Isometric", "top": "Top view (looking down -Z)", "side": "Side view (looking along +Y)"}


def main():
    step = Path(sys.argv[1]) if len(sys.argv) > 1 else STEP_PATH
    parts = load_parts(step)
    cache = {n: solid_faces(s) for n, s in parts}
    OUT_DIR.mkdir(exist_ok=True)

    for view in VIEWS:
        fig, ax = plt.subplots(figsize=(8, 6.5))
        ext, _ = render(ax, parts, view, cache)
        style_axes(ax, view, ext)
        ax.set_title(f"Low Energy Lens - {TITLES[view]}", fontsize=13)
        legend(fig, -0.02)
        out = OUT_DIR / f"lens_{view}.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    for ax, view in zip(axes, VIEWS):
        ext, _ = render(ax, parts, view, cache)
        style_axes(ax, view, ext)
        ax.set_title(TITLES[view], fontsize=13)
    legend(fig, -0.02)
    out = OUT_DIR / "lens_overview.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
