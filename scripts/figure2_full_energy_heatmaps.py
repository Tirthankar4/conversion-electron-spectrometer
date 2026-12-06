#!/usr/bin/env python3
"""Plot full-energy efficiency versus electron energy and detector distance."""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_result_folder(folder):
    """Read new distance-column files and legacy files with distance in filename."""
    result = {}
    for path in sorted(folder.glob("*.txt")):
        if path.name.lower() == "summary.txt":
            continue
        match = re.search(r"_D([0-9]+(?:\.[0-9]+)?)mm", path.name)
        filename_distance = float(match.group(1)) if match else None
        lines = path.read_text(encoding="utf-8").splitlines()
        has_distance_column = any("Distance_mm" in line for line in lines[:3])
        for line in lines:
            fields = line.split()
            if not fields or not re.match(r"^\d{4}-\d{2}-\d{2}$", fields[0]):
                continue
            try:
                if has_distance_column:
                    distance, energy = float(fields[2]), float(fields[3])
                    events, fe, fe_err = int(fields[4]), float(fields[9]), float(fields[10])
                else:
                    if filename_distance is None:
                        raise ValueError(f"Cannot infer distance from {path.name}")
                    distance, energy = filename_distance, float(fields[2])
                    events, fe, fe_err = int(fields[3]), float(fields[8]), float(fields[9])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Could not parse result row in {path}: {line}") from exc
            result[(distance, energy)] = (fe, fe_err, events)
    if not result:
        raise FileNotFoundError(f"No result rows found in {folder}")
    return result


def centers_to_edges(values):
    values = np.asarray(sorted(set(values)), dtype=float)
    if values.size < 2:
        half = 0.5
        return np.array([values[0] - half, values[0] + half])
    mids = (values[:-1] + values[1:]) / 2.0
    return np.concatenate(([values[0] - (mids[0] - values[0])], mids,
                           [values[-1] + (values[-1] - mids[-1])]))


def make_grid(rows):
    distances = np.array(sorted({key[0] for key in rows}), dtype=float)
    energies = np.array(sorted({key[1] for key in rows}), dtype=float)
    values = np.full((len(distances), len(energies)), np.nan)
    for i, distance in enumerate(distances):
        for j, energy in enumerate(energies):
            if (distance, energy) in rows:
                values[i, j] = rows[(distance, energy)][0]
    return distances, energies, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--five-dir", type=Path, default=None)
    parser.add_argument("--six-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir.parent / "results"
    five_dir = args.five_dir or results_dir / "five_detector_results"
    six_dir = args.six_dir or results_dir / "six_detector_results"
    output_dir = args.output_dir or results_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    grids = [make_grid(read_result_folder(path)) for path in (five_dir, six_dir)]
    vmax = max(np.nanmax(grid[2]) for grid in grids)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True, constrained_layout=True)
    mesh = None
    for ax, (distances, energies, values), title in zip(
            axes, grids, ("Five detectors", "Six detectors")):
        mesh = ax.pcolormesh(centers_to_edges(energies), centers_to_edges(distances),
                             np.ma.masked_invalid(values), shading="flat",
                             cmap="viridis", vmin=0, vmax=vmax, rasterized=True)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Electron kinetic energy (keV)")
        ax.set_xticks(energies[::2] if len(energies) > 10 else energies)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(False)
    axes[0].set_ylabel("Source-to-detector-plane distance (mm)")
    colorbar = fig.colorbar(mesh, ax=axes, pad=0.025, fraction=0.05)
    colorbar.set_label("Full-energy efficiency (%)")
    fig.suptitle("Full-energy efficiency across energy and detector distance",
                 fontsize=14, fontweight="bold")
    fig.text(0.5, -0.015,
             "Color shows the fraction of source electrons depositing energy within the full-energy window. "
             "Each panel uses the energies present in its input files; blank regions indicate unscanned values.",
             ha="center", fontsize=8.5)

    stem = output_dir / "figure2_full_energy_heatmaps"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
