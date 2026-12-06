#!/usr/bin/env python3
"""Overview figure: SPICE magnet CAD, Geant4 shield/source, and detector arrays.

The large panel is an r-z projection of the STEP magnet assembly. Optional
Geant4 TABLE data can be shown as a magnetic-field magnitude background.
Requires numpy, matplotlib, and CadQuery to read the STEP file.
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Patch, Wedge
import numpy as np

from geant4_design import load_design


def default_step_path(script_dir):
    root = script_dir.parent.parent
    candidates = [
        root / "server files" / "spice_magnet_lens_GRIFFIN_LEL_magnets_only_named_for_comsol.step",
        root / "spice_magnet_lens_GRIFFIN_LEL_magnets_only_named_for_comsol.step",
        script_dir / "spice_magnet_lens_GRIFFIN_LEL_magnets_only_named_for_comsol.step",
    ]
    return next((p for p in candidates if p.is_file()), candidates[0])


def read_step_cloud(step_path, mesh_size):
    """Tessellate STEP solids through the same CadQuery import used by cad/."""
    import cadquery as cq

    solids = cq.importers.importStep(str(step_path)).solids().vals()
    clouds = []
    for index, solid in enumerate(solids, start=1):
        vertices, triangles = solid.tessellate(mesh_size, 0.2)
        if not vertices or not triangles:
            continue

        mesh_points = np.asarray([vertex.toTuple() for vertex in vertices], dtype=float)
        samples = []
        for triangle in triangles:
            tri = mesh_points[np.asarray(triangle, dtype=int)]
            # Sample triangle interiors as well as their vertices: plotting only
            # mesh vertices leaves the projected magnet surfaces nearly empty.
            longest_edge = max(np.linalg.norm(tri[0] - tri[1]),
                               np.linalg.norm(tri[1] - tri[2]),
                               np.linalg.norm(tri[2] - tri[0]))
            subdivisions = max(4, int(np.ceil(longest_edge / mesh_size)))
            for i in range(subdivisions + 1):
                for j in range(subdivisions + 1 - i):
                    samples.append(tri[0] + (i / subdivisions) * (tri[1] - tri[0])
                                   + (j / subdivisions) * (tri[2] - tri[0]))

        if samples:
            clouds.append((f"Magnet component {index}", np.asarray(samples)))
    return clouds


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


def draw_shield(ax, layers):
    """Draw every solid shield layer using its parsed Geant4 radii and z extent."""
    colors = {"shieldTa": "#ffc857"}
    for layer in layers:
        color = colors.get(layer["name"], "#ffc857")
        for sign in (1, -1):
            points = [(layer["z0"], sign * layer["rin0"]),
                      (layer["z1"], sign * layer["rin1"]),
                      (layer["z1"], sign * layer["rout1"]),
                      (layer["z0"], sign * layer["rout0"])]
            ax.add_patch(Polygon(points, closed=True, facecolor=color,
                                 edgecolor="#fff1b3", linewidth=0.8,
                                 alpha=0.92, zorder=7))


def shield_radius_at(layers, z):
    """Interpolate the shield's exterior radius at axial position z."""
    for layer in layers:
        if layer["z0"] <= z <= layer["z1"]:
            fraction = (z - layer["z0"]) / (layer["z1"] - layer["z0"])
            return layer["rout0"] + fraction * (layer["rout1"] - layer["rout0"])
    return max(max(layer["rout0"], layer["rout1"]) for layer in layers)


def draw_detector_inset(ax, count, ring_radius, detector_diameter, mount_diameter,
                        rotation_rad, color, central_radius=0.0):
    r_det = detector_diameter / 2
    r_mount = mount_diameter / 2 if mount_diameter is not None else r_det
    theta = rotation_rad + np.arange(count) * (2 * np.pi / count)
    ax.add_patch(Circle((0, 0), ring_radius, fill=False, lw=1.6,
                        ls=(0, (3, 2)), ec="#7c3aed", alpha=0.95, zorder=3))
    for i, angle in enumerate(theta):
        x, y = ring_radius * np.cos(angle), ring_radius * np.sin(angle)
        if r_mount > r_det:
            ax.add_patch(Wedge((x, y), r_mount, 0, 360, width=r_mount-r_det,
                               fc="#9ca3af", ec="white", lw=0.55, alpha=0.75))
        ax.add_patch(Circle((x, y), r_det, fc=color, ec="white", lw=0.7, alpha=0.95))
    # The central region is empty; outline it for reference.
    if central_radius:
        ax.add_patch(Circle((0, 0), central_radius, fill=False, lw=1.0,
                            ls=":", ec="#6b7280", zorder=3))
        ax.text(0, 0, f"empty\n{2*central_radius/10:g} cm dia.", ha="center",
                va="center", fontsize=8, color="#6b7280")
    lim = ring_radius + r_mount + 3
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
    ax.set_title(f"{count} detectors · {360/count:g}° spacing",
                 fontsize=9, pad=4)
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
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    design = load_design(script_dir.parent)
    ring_radius = design["detector_ring_radius"]
    active_diameter = 2 * design["detector_active_radius"]
    mount_diameter = (2 * design["detector_mount_outer_radius"]
                      if design["detector_mount_outer_radius"] is not None else active_diameter)

    if not args.step.is_file():
        parser.error(f"STEP file not found: {args.step}. Pass its path with --step.")
    output_dir = args.output_dir or script_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading magnet STEP: {args.step}")
    clouds = read_step_cloud(args.step, args.mesh_size_mm)
    if not clouds:
        sys.exit("No surface points were read from the STEP file.")

    # Main panel gets the visual emphasis; detector sketches are a compact
    # right-hand reference, as requested.
    fig = plt.figure(figsize=(12.0, 9.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(7, 3), height_ratios=(1, 1))
    left_grid = grid[:, 0].subgridspec(2, 1, height_ratios=(0.85, 9.0), hspace=0.01)
    ax_legend = fig.add_subplot(left_grid[0, 0])
    ax_legend.axis("off")
    ax = fig.add_subplot(left_grid[1, 0])
    ax_end = fig.add_subplot(grid[0, 1])
    detector_grid = grid[1, 1].subgridspec(2, 1, height_ratios=(10, 1.5), hspace=0.02)
    ax7 = fig.add_subplot(detector_grid[0, 0])
    ax7_legend = fig.add_subplot(detector_grid[1, 0])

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
    # End-on outline from the parsed shield geometry at the shield centre.
    ax_end.add_patch(Circle((0, 0), shield_radius_at(design["shields"], 0),
                            fill=False, ec="#d49a16",
                            lw=1.4, label="Shield outer edge"))
    bore = min(layer["rin0"] for layer in design["shields"])
    if bore > 0:
        ax_end.add_patch(Circle((0, 0), bore, fill=False, ec="#d49a16",
                                lw=1.0, ls="--", label="Shield bore"))
    ax_end.scatter([0], [0], marker="+", s=48, color="#111827", linewidth=1.3,
                   zorder=4, label="Beam axis")
    ax_end.set_aspect("equal")
    ax_end.set(xlim=(-75, 75), ylim=(-75, 75), xlabel="x (mm)", ylabel="y (mm)")
    ax_end.set_title("End-on view · magnet CAD", fontsize=10, pad=5)
    ax_end.grid(True, color="#d7dde5", lw=0.45)
    ax_end.spines[["top", "right"]].set_visible(False)
    ax_end.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98),
                  fontsize=8.5, ncols=1, frameon=True,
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

    draw_shield(ax, design["shields"])
    ax.axhline(0, color="#e5e7eb", lw=1.0, alpha=0.8, zorder=6)
    ax.scatter([design["source_z"]], [0], marker="*", s=180, color="#00f5d4", edgecolor="white",
               linewidth=1.4, zorder=8, label="Target / source")
    ax.annotate(f"Target / source  (z = {design['source_z']:+g} mm)",
                (design["source_z"], 0), xytext=(design["source_z"]-8, 18),
                ha="center", fontsize=8.5, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc="#111827", ec="#00f5d4", lw=1.3, alpha=0.98),
                arrowprops=dict(arrowstyle="->", lw=1.8, color="#00f5d4"), zorder=10)
    # The reference detector plane; exact module pattern is in the small inset.
    detector_z = design["detector_z"]
    source_detector_distance = abs(design["source_z"] - detector_z)
    ax.axvline(detector_z, color="#39a9ff", lw=2.5, ls=(0, (5, 2)), zorder=8)
    ax.text(detector_z + 3, 43,
            f"Detector plane\nz = {detector_z:g} mm · D = {source_detector_distance:g} mm",
            ha="left", va="top",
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
    axial_points = np.concatenate([points[:, 2] + args.z_shift_mm for _, points in clouds])
    z_low = min(axial_points.min(), design["detector_z"],
                min(layer["z0"] for layer in design["shields"]))
    z_high = max(axial_points.max(), design["source_z"],
                 max(layer["z1"] for layer in design["shields"]))
    ax.set_xlim(z_low - 8, z_high + 8)
    radial_extent = max(np.hypot(all_points[:, 0], all_points[:, 1]).max(),
                        max(max(layer["rout0"], layer["rout1"])
                            for layer in design["shields"])) + 10
    ax.set_ylim(-100, 100)
    ax.set_yticks(np.arange(-100, 101, 25))
    # Both axes are millimeters; equal scaling prevents the magnet and shield
    # from appearing stretched when the figure aspect ratio changes.
    ax.set_aspect("equal", adjustable="box")
    legend_handles = [
        plt.Line2D([], [], marker="o", color="none", markerfacecolor="#b4234d",
                   markeredgewidth=0, markersize=5, label="Magnet CAD assembly"),
        Patch(facecolor="#ffc857", edgecolor="#fff1b3", alpha=0.9,
              label="Photon shield (tantalum)"),
        plt.Line2D([], [], marker="*", color="none", markerfacecolor="#00f5d4",
                   markeredgecolor="white", markersize=9, label="Target / source"),
        plt.Line2D([], [], color="#39a9ff", lw=2.5, ls="--", label="Detector plane"),
    ]
    if mount_diameter > active_diameter:
        legend_handles.append(Patch(facecolor="#9ca3af", edgecolor="white",
                                    alpha=0.75, label="Detector support ring"))
    if args.field:
        legend_handles.insert(0, Patch(facecolor="#54278f", label="Field magnitude background"))
    ax_legend.legend(handles=legend_handles, loc="center", ncols=3,
                     fontsize=9.5, handlelength=1.8, columnspacing=1.2,
                     labelspacing=0.55, borderpad=0.55,
                     frameon=True, framealpha=0.94)

    draw_detector_inset(ax7, design["outer_detector_count"], ring_radius,
                        active_diameter, mount_diameter, design["rotation_rad"], "#2f83bd",
                        design["central_region_radius"])
    ax7_legend.axis("off")
    detector_legend = [
        Patch(facecolor="#2f83bd", edgecolor="white", label="Active silicon"),
        Patch(facecolor="#9ca3af", edgecolor="white", alpha=0.75,
              label="Alumina support casing"),
        plt.Line2D([], [], color="#7c3aed", lw=1.6, ls=(0, (3, 2)),
                   label=f"Detector-centre radius R = {ring_radius:g} mm"),
    ]
    ax7_legend.legend(handles=detector_legend, loc="center", ncols=1,
                      fontsize=8.5, frameon=False, handlelength=1.8,
                      labelspacing=0.35, borderpad=0.1)

    fig.suptitle("Conversion-electron spectrometer geometry", fontsize=14,
                 fontweight="bold")
    stem = output_dir / "figure1_detector_layout"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
