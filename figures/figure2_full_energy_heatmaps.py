#!/usr/bin/env python3
"""Plot the current seven-detector design's full-energy efficiency heatmap.

Pass --results-dir containing {detector_count}_detector_results_log_D{distance_tag}mm.txt
files, where the count is read from the Geant4 source. Results are saved as PNG and PDF in --output-dir (defaults to that
folder's figures subdirectory).
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from geant4_design import load_design


def read_result_folder(folder, detector_count):
    result = {}
    # Result files use the explicitly requested word-based prefix.
    prefix = "eight_detector_results_log_D"
    paths = sorted(folder.glob(f"{prefix}*mm.txt"))
    if not paths:
        raise FileNotFoundError(f"No {prefix}*mm.txt files in {folder}")
    for path in paths:
        match = re.search(r"_D([0-9]+(?:\.[0-9]+)?)mm", path.name)
        filename_distance = float(match.group(1)) if match else None
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        has_distance = any("Distance_mm" in line for line in lines[:3])
        for line in lines:
            fields = line.split()
            if not fields or not re.match(r"^\d{4}-\d{2}-\d{2}$", fields[0]):
                continue
            try:
                if has_distance:
                    distance, energy, fe = float(fields[2]), float(fields[3]), float(fields[9])
                else:
                    if filename_distance is None:
                        raise ValueError("distance column and filename distance are both missing")
                    distance, energy, fe = filename_distance, float(fields[2]), float(fields[8])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Could not parse result row in {path}: {line}") from exc
            result[(distance, energy)] = fe
    if not result:
        raise ValueError(f"No result rows found in {folder}")
    return result


def edges(values):
    values = np.asarray(sorted(set(values)), dtype=float)
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    mids = (values[:-1] + values[1:]) / 2
    return np.r_[values[0] - (mids[0] - values[0]), mids,
                 values[-1] + (values[-1] - mids[-1])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Folder with eight_detector_results_log_D*mm.txt files")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    design = load_design(Path(__file__).resolve().parent.parent)
    detector_count = design["total_detectors"]
    rows = read_result_folder(args.results_dir, detector_count)
    distances = np.array(sorted({key[0] for key in rows}))
    energies = np.array(sorted({key[1] for key in rows}))
    values = np.full((len(distances), len(energies)), np.nan)
    for i, distance in enumerate(distances):
        for j, energy in enumerate(energies):
            if (distance, energy) in rows:
                values[i, j] = rows[(distance, energy)]

    output = args.output_dir or Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    mesh = ax.pcolormesh(edges(energies), edges(distances), np.ma.masked_invalid(values),
                         shading="flat", cmap="viridis", vmin=0, rasterized=True)
    ax.set_xlabel("Electron kinetic energy (keV)")
    ax.set_ylabel("Source-to-detector-plane distance (mm)")
    ax.set_title("Low Energy Lens", fontweight="bold")
    ax.set_xticks(energies[::2] if len(energies) > 10 else energies)
    ax.tick_params(axis="x", rotation=35)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.025)
    colorbar.set_label("Full-energy efficiency (%)")
    stem = output / "figure2_full_energy_heatmaps"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
