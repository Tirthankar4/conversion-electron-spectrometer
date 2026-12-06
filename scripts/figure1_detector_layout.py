#!/usr/bin/env python3
"""Overview figure: SPICE magnet CAD, Geant4 shield/source, and detector arrays.

The large panel is an r-z projection of the STEP magnet assembly. Optional
Geant4 TABLE data can be shown as a magnetic-field magnitude background.
Requires numpy, matplotlib; gmsh is needed to read the STEP file.
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Patch
import numpy as np


def default_step_path(script_dir):
    root = script_dir.parent.parent
    candidates = [
        root / "server files" / "spice_magnets_only_named_for_comsol_v4.step",
        root / "spice_magnets_only_named_for_comsol_v4.step",
        script_dir / "spice_magnets_only_named_for_comsol_v4.step",
    ]
    return next((p for p in candidates if p.is_file()), candidates[0])


def read_step_cloud(step_path, mesh_size):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()
        bodies = gmsh.model.occ.getEntities(dim=3)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.3)
        gmsh.model.mesh.generate(2)
        clouds = []
        for _, tag in bodies:
            # Collect each volume's boundary surface nodes.
            coords_for_body = []
            for _, surface_tag in gmsh.model.getBoundary(
                [(3, tag)], oriented=False, recursive=False
            ):
                _, xyz, _ = gmsh.model.mesh.getNodes(2, surface_tag, includeBoundary=True)
                if len(xyz):
                    coords_for_body.append(xyz.reshape(-1, 3))
            if coords_for_body:
                pts = np.vstack(coords_for_body)
                name = gmsh.model.getEntityName(3, tag).split("/")[-1]
                clouds.append((name or f"Magnet component {tag}", pts))
        if not clouds:
            _, coords, _ = gmsh.model.mesh.getNodes()
            if len(coords):
                clouds.append(("Magnet assembly", coords.reshape(-1, 3)))
        return clouds
    finally:
        gmsh.finalize()


def read_field_slice(field_path):
    """Return signed-x, z coordinates and |B| at the grid row nearest y=0."""
    with field_path.open("r", encoding="utf-8", errors="replace") as stream:
        dims = tuple(map(int, stream.readline().split()[:3]))
    data = np.loadtxt(field_path, skiprows=1, usecols=(0, 1, 2, 3, 4, 5))
    expected = int(np.prod(dims))
    if len(data) != expected:
        raise ValueError(f"Field map has {len(data)} points; header declares {expected}.")
    nx, ny, nz = dims
    grid = data.reshape(nx, ny, nz, 6)
    xs = grid[:, 0, 0, 0] * 1e3
    ys = grid[0, :, 0, 1] * 1e3
    zs = grid[0, 0, :, 2] * 1e3
    iy = int(np.argmin(np.abs(ys)))
    bmag = np.linalg.norm(grid[:, iy, :, 3:6], axis=-1) * 1e3
    return zs, xs, bmag, float(ys[iy])


def draw_shield(ax):
    """Draw the conical photon shield as one subdued, continuous assembly."""
    z0, z1, r0, r1 = -15.0, 15.0, 26.031, 13.889
    for sign in (1, -1):
        inner0, inner1 = sign * 5.0, sign * 5.0
        outer0, outer1 = sign * r0, sign * r1
        ax.add_patch(Polygon([(z0, inner0), (z1, inner1),
                              (z1, outer1), (z0, outer0)],
                             closed=True, facecolor="#ffc857", edgecolor="#fff1b3",
                             linewidth=1.25, alpha=0.9, zorder=7))



def draw_detector_inset(ax, count, ring_radius, detector_diameter, color):
    r_det = detector_diameter / 2
    theta = np.arange(count) * (2 * np.pi / count)
    ax.add_patch(Circle((0, 0), ring_radius, fill=False, lw=0.9,
                        ls=(0, (3, 2)), ec="#64748b"))
    for i, angle in enumerate(theta):
        x, y = ring_radius * np.cos(angle), ring_radius * np.sin(angle)
        ax.add_patch(Circle((x, y), r_det, fc=color, ec="white", lw=0.7, alpha=0.95))
    ax.add_patch(Circle((0, 0), 1.5, fc="#374151", ec="white", lw=0.5))
    lim = ring_radius + r_det + 3
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
    ax.set_title(f"{count} detectors · {360/count:g}° spacing", fontsize=9, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("#d1d5db")


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=Path, default=default_step_path(script_dir),
                        help="Magnet STEP file (default: sibling server files folder)")
    parser.add_argument("--field", type=Path, default=None,
                        help="Optional Geant4 .TABLE field map; plotted as |B| at y≈0")
    parser.add_argument("--z-shift-mm", type=float, default=35.5,
                        help="COMSOL-to-Geant4 shift applied to STEP z values (default: 35.5)")
    parser.add_argument("--mesh-size-mm", type=float, default=2.5)
    parser.add_argument("--ring-radius-mm", type=float, default=28.0)
    parser.add_argument("--active-diameter-mm", type=float, default=19.5)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.step.is_file():
        parser.error(f"STEP file not found: {args.step}. Pass its path with --step.")
    output_dir = args.output_dir or script_dir.parent / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading magnet STEP: {args.step}")
    clouds = read_step_cloud(args.step, args.mesh_size_mm)
    if not clouds:
        sys.exit("No surface points were read from the STEP file.")

    # Main panel gets the visual emphasis; detector sketches are a compact
    # right-hand reference, as requested.
    fig = plt.figure(figsize=(12.0, 8.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(7, 3), height_ratios=(1, 1))
    ax = fig.add_subplot(grid[:, 0])
    ax_end = fig.add_subplot(grid[0, 1])
    ax7 = fig.add_subplot(grid[1, 1])

    if args.field:
        if not args.field.is_file():
            parser.error(f"Field map not found: {args.field}")
        zs, xs, bmag, y0 = read_field_slice(args.field)
        # Preserve zero-field regions as a dark backdrop to distinguish the
        # mapped magnetic-lens volume.
        mesh = ax.pcolormesh(zs, xs, bmag, shading="auto", cmap="magma",
                             alpha=0.88, rasterized=True, zorder=0)
        cb = fig.colorbar(mesh, ax=ax, pad=0.012, fraction=0.035)
        cb.set_label(r"$|B|$ (mT)", fontsize=8)
        print(f"Field map: plotted |B| at y={y0:.2f} mm")

    all_points = np.vstack([points for _, points in clouds])
    # End-on projection of the CAD magnet assembly, shown in the upper-right.
    ax_end.scatter(all_points[:, 0], all_points[:, 1], s=0.32,
                   color="#b4234d", alpha=0.42, rasterized=True, linewidths=0)
    # Shield radius at z=0 from the current W-Ta frustum; the source lies on
    # the central beam axis.
    ax_end.add_patch(Circle((0, 0), 19.96, fill=False, ec="#d49a16",
                            lw=1.4, label="Shield outer edge"))
    ax_end.add_patch(Circle((0, 0), 5.0, fill=False, ec="#d49a16",
                            lw=1.0, ls=(0, (3, 2)), label="Shield bore"))
    ax_end.scatter([0], [0], marker="+", s=48, color="#111827", linewidth=1.3,
                   zorder=4, label="Beam axis")
    ax_end.set_aspect("equal")
    ax_end.set(xlim=(-75, 75), ylim=(-75, 75), xlabel="x (mm)", ylabel="y (mm)")
    ax_end.set_title("End-on view · magnet CAD", fontsize=10, pad=5)
    ax_end.grid(True, color="#d7dde5", lw=0.45)
    ax_end.spines[["top", "right"]].set_visible(False)
    ax_end.legend(loc="lower center", fontsize=7, ncols=3, frameon=True,
                  framealpha=0.92, borderpad=0.4, handlelength=1.4)
    for name, points in [("Magnet assembly (STEP CAD)", all_points)]:
        # STEP geometry is in mm. Apply the same z shift used by the existing
        # spice_geometry_viewer.py to place it in the Geant4 world frame.
        z = points[:, 2] + args.z_shift_mm
        r = np.hypot(points[:, 0], points[:, 1])
        ax.scatter(z, r, s=0.32, color="#b4234d", alpha=0.4,
                   rasterized=True, linewidths=0, label=name)
        ax.scatter(z, -r, s=0.32, color="#b4234d", alpha=0.4,
                   rasterized=True, linewidths=0)

    draw_shield(ax)
    ax.axhline(0, color="#e5e7eb", lw=1.0, alpha=0.8, zorder=6)
    ax.scatter([43], [0], marker="*", s=180, color="#00f5d4", edgecolor="white",
               linewidth=1.4, zorder=8, label="Target / source")
    ax.annotate("Target / source  (z = +43 mm)", (43, 0), xytext=(35, 18),
                ha="center", fontsize=8.5, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc="#111827", ec="#00f5d4", lw=1.3, alpha=0.98),
                arrowprops=dict(arrowstyle="->", lw=1.8, color="#00f5d4"), zorder=10)
    # The reference detector plane; exact module pattern is in the small inset.
    ax.axvline(-72, color="#39a9ff", lw=2.5, ls=(0, (5, 2)), zorder=8)
    ax.text(-69, 43, "Detector plane\nz = −72 mm · D = 115 mm", ha="left", va="top",
            color="white", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc="#111827", ec="#39a9ff", lw=1.3, alpha=0.98),
            zorder=10)
    ax.axvline(0, color="#f8fafc", lw=1.0, ls=(0, (2, 3)), alpha=0.9, zorder=6)
    ax.text(0, 54, "shield centre", ha="center", va="bottom", fontsize=7.5,
            color="white", fontweight="bold",
            bbox=dict(fc="#111827", ec="none", alpha=0.85, pad=1), zorder=10)
    ax.set_xlabel("z (mm; Geant4 frame, shield centre at z = 0)")
    ax.set_ylabel("r (mm), mirrored about the beam axis")
    ax.set_title("Magnetic-lens assembly and spectrometer components",
                 fontsize=11, pad=8)
    ax.set_facecolor("#111318")
    # Axis labels and ticks sit on the white page margin outside the dark
    # field-map axes, so keep their ink dark for contrast.
    ax.tick_params(colors="#1f2937")
    ax.xaxis.label.set_color("#1f2937")
    ax.yaxis.label.set_color("#1f2937")
    ax.grid(True, color="#cbd5e1", lw=0.5, alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#374151")
    ax.spines["bottom"].set_color("#374151")
    ax.set_xlim(-80, 52)
    ax.set_ylim(-100, 100)
    legend_handles = [
        plt.Line2D([], [], marker="o", color="none", markerfacecolor="#b4234d",
                   markeredgewidth=0, markersize=5, label="Magnet assembly (STEP CAD)"),
        Patch(facecolor="#ffc857", edgecolor="#fff1b3", alpha=0.9,
              label="Photon shield (tantalum)"),
        plt.Line2D([], [], marker="*", color="none", markerfacecolor="#00f5d4",
                   markeredgecolor="white", markersize=9, label="Target / source"),
        plt.Line2D([], [], color="#39a9ff", lw=2.5, ls="--", label="Detector plane"),
    ]
    if args.field:
        legend_handles.insert(0, Patch(facecolor="#54278f", label="Field magnitude background"))
    ax.legend(handles=legend_handles, loc="upper left", fontsize=7.5,
              frameon=True, framealpha=0.9)

    draw_detector_inset(ax7, 7, args.ring_radius_mm,
                        args.active_diameter_mm, "#2f83bd")
    ax7.text(0.5, 0.02, f"R = {args.ring_radius_mm:g} mm", transform=ax7.transAxes,
             ha="center", va="bottom", fontsize=7, color="#4b5563")

    fig.suptitle("Conversion-electron spectrometer geometry", fontsize=14,
                 fontweight="bold")
    fig.text(0.5, -0.01,
             "Magnet points are projected from the STEP CAD model; detector modules show active-silicon positions only. "
             "Housing and mounting hardware are not included.",
             ha="center", fontsize=8, color="#4b5563")

    stem = output_dir / "figure1_detector_layout"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
