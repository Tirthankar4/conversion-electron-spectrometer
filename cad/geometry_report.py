"""Write geometry_report.pdf: dimensions of the Low Energy Lens source - lens - detector geometry.

Pages: summary and component tables (no plots; see plot_geometry.py).
Usage: python geometry_report.py [--z-shift MM]
All lengths in mm (simulation coordinates).
"""
import argparse
from pathlib import Path

import cadquery as cq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import geometry as g
from common import material, radial_info
from plot_geometry import lens_zrange

OUT_PDF = Path(__file__).resolve().parent / "geometry_report.pdf"
A4 = (11.7, 8.3)


def table_page(pdf, title, header, rows, colw=None, fontsize=10, vscale=2.0, note=None):
    fig, ax = plt.subplots(figsize=A4)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.06)
    ax.axis("off")
    ax.set_title("Low Energy Lens - " + title, fontsize=16, loc="left", fontweight="bold", pad=14)
    t = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center", colWidths=colw)
    t.auto_set_font_size(False); t.set_fontsize(fontsize); t.scale(1, vscale)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#b8c0cc")
        if r == 0:
            cell.set_facecolor("#dde3ea"); cell.set_text_props(fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f6f9")
    if note:
        fig.text(0.04, 0.03, note, fontsize=9, color="#444")
    pdf.savefig(fig); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-shift", type=float, default=g.LENS_Z_SHIFT, help="STEP -> simulation z shift [mm]")
    shift = ap.parse_args().z_shift
    parts = g.load_lens(shift)
    lz0, lz1 = lens_zrange(parts)
    bb = cq.Compound.makeCompound([s for _, s in parts]).BoundingBox()

    # ---- tables
    lens_rows = []
    for n, s in parts:
        b = s.BoundingBox(); rmin, rmax, az = radial_info(s)
        lens_rows.append([n, material(n), f"{s.Volume():.0f}", f"{b.zmin:.1f}", f"{b.zmax:.1f}",
                          f"{rmin:.1f}", f"{rmax:.1f}", f"{az:.1f}"])
    shield_rows = [[n, m, f"{z0:.1f}", f"{z1:.1f}", f"{z1 - z0:.1f}", f"{rin:.1f}", f"{ra:.3f}", f"{rb:.3f}"]
                   for n, m, z0, z1, rin, ra, rb in g.SHIELD]
    det_rows = [[c, f"{x:.2f}", f"{y:.2f}", f"{g.DET_Z:.1f}", f"{2 * g.DET_R:.1f}", f"{2 * g.DET_HALF_T:.1f}"]
                for c, x, y in g.DETECTORS]

    with PdfPages(OUT_PDF) as pdf:
        # page 1: summary + axial view
        fig = plt.figure(figsize=A4)
        fig.text(0.04, 0.95, "Low Energy Lens - source, lens and detector geometry", fontsize=20, fontweight="bold", va="top")
        summary = [
            f"Source: point-like, on axis at z = {g.SOURCE_Z:.0f} mm",
            f"Photon shield: z {g.SHIELD[0][2]:.0f} .. {g.SHIELD[-1][3]:.0f} mm, bore diam {2 * g.SHIELD[0][4]:.0f} mm,"
            f" outer R {g.SHIELD[0][5]:.1f} -> {g.SHIELD[-1][6]:.1f} mm",
            f"Lens: {len(parts)} magnets (N42 x{sum(material(n) == 'N42' for n, _ in parts)},"
            f" N52 x{sum(material(n) == 'N52' for n, _ in parts)}), z {lz0:.0f} .. {lz1:.0f} mm,",
            f"      X/Y extent +/-{bb.xmax:.1f} mm (STEP shifted by {shift:+.1f} mm in z)",
            f"Detectors: {g.N_DET} Si discs, {g.DET_AREA:.0f} mm^2 active (diam {2 * g.DET_R:.2f} x {2 * g.DET_HALF_T:.1f} mm)"
            f" at z = {g.DET_Z:.0f} mm,",
            f"      alumina ring mounts R {g.DET_R:.2f} -> {g.DET_MOUNT_R:.2f} mm, {2 * g.DET_MOUNT_HALF_T:.1f} mm thick;"
            f" ring R {g.DET_RING:.2f} mm,",
            f"      empty central region diam {2 * g.CENTRAL_R:.0f} mm",
            f"Source -> detector plane: {g.SOURCE_Z - g.DET_Z:.0f} mm",
        ]
        fig.text(0.04, 0.88, "\n".join(summary), fontsize=10.5, va="top", family="monospace", linespacing=1.5)
        pdf.savefig(fig); plt.close(fig)

        table_page(pdf, "Lens magnets (simulation frame)",
                   ["Magnet", "Grade", "Volume [mm³]", "Z min", "Z max", "R min", "R max", "Azimuth [deg]"],
                   lens_rows, colw=[.22, .08, .13, .1, .1, .1, .1, .13], vscale=1.75,
                   note=f"STEP z-shift applied: {shift:+.1f} mm. R = distance of vertices from the z axis.")
        table_page(pdf, "Photon shield and detectors", ["Layer", "Material", "Z low", "Z high", "Thickness",
                                                         "R bore", "R out (low z)", "R out (high z)"],
                   shield_rows, colw=[.16, .12, .11, .11, .12, .11, .14, .14], vscale=2.2,
                   note="Single tantalum cone from DetectorConstruction.cc.")
        table_page(pdf, f"Detector array (Si, {g.N_DET} discs)", ["Copy no.", "X", "Y", "Z", "Diameter", "Thickness"],
                   det_rows, colw=[.12, .16, .16, .16, .16, .16], vscale=2.2,
                   note=f"Copies 1-{g.N_DET} at {360 // g.N_DET} deg steps starting on +X; central region empty."
                        " Each disc sits in an alumina ring mount (see summary).")
    print("Saved", OUT_PDF)


if __name__ == "__main__":
    main()
