#!/usr/bin/env python3
"""Plot the current Geant4 design's full-energy efficiency vs distance at a chosen energy."""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from geant4_design import load_design


def read_energy(folder, detector_count, target_energy):
    rows = {}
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
                    distance, energy = float(fields[2]), float(fields[3])
                    fe, err = float(fields[9]), float(fields[10])
                else:
                    if filename_distance is None:
                        raise ValueError("distance column and filename distance are both missing")
                    distance, energy = filename_distance, float(fields[2])
                    fe, err = float(fields[8]), float(fields[9])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Could not parse result row in {path}: {line}") from exc
            if np.isclose(energy, target_energy):
                rows[distance] = (fe, err)
    if not rows:
        raise ValueError(f"No {target_energy:g} keV rows found in {folder}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Folder with eight_detector_results_log_D*mm.txt files")
    parser.add_argument("--energy", type=float, default=300.0,
                        help="Electron energy in keV to plot (default: 300)")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    design = load_design(Path(__file__).resolve().parent.parent)
    detector_count = design["total_detectors"]
    rows = read_energy(args.results_dir, detector_count, args.energy)
    distances = np.array(sorted(rows))
    values = np.array([rows[d][0] for d in distances])
    errors = np.array([rows[d][1] for d in distances])
    output = args.output_dir or Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.0), constrained_layout=True)
    ax.errorbar(distances, values, yerr=errors, color="#2463A6", marker="o",
                markersize=5.5, linewidth=1.8, capsize=3, elinewidth=1.1)
    ax.set_xlabel("Source-to-detector-plane distance (mm)")
    ax.set_ylabel(f"Full-energy efficiency at {args.energy:g} keV (%)")
    ax.set_title(f"Low Energy Lens - {args.energy:g} keV", fontsize=13, fontweight="bold")
    # Keep the axis tight to the first scanned distance (normally 75 mm)
    # instead of showing an empty range down to zero.
    ax.set_xlim(distances.min() - 1, distances.max() + 5)
    ax.set_ylim(bottom=0)
    ax.set_xticks(distances)
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    stem = output / f"figure3_efficiency_vs_distance_{args.energy:g}keV"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
