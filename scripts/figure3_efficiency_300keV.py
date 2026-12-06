#!/usr/bin/env python3
"""Compare full-energy efficiency versus detector distance at 300 keV."""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_300keV(folder):
    rows = {}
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
                    fe, fe_err = float(fields[9]), float(fields[10])
                else:
                    if filename_distance is None:
                        raise ValueError(f"Cannot infer distance from {path.name}")
                    distance, energy = filename_distance, float(fields[2])
                    fe, fe_err = float(fields[8]), float(fields[9])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Could not parse result row in {path}: {line}") from exc
            if np.isclose(energy, 300.0):
                rows[distance] = (fe, fe_err)
    if not rows:
        raise ValueError(f"No 300 keV rows found in {folder}")
    return rows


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

    datasets = [("Five detectors", read_300keV(five_dir), "#2463A6", "o"),
                ("Six detectors", read_300keV(six_dir), "#D97706", "s")]
    fig, ax = plt.subplots(figsize=(7.6, 5.0), constrained_layout=True)
    for label, rows, color, marker in datasets:
        distances = np.array(sorted(rows))
        values = np.array([rows[d][0] for d in distances])
        errors = np.array([rows[d][1] for d in distances])
        ax.errorbar(distances, values, yerr=errors, label=label,
                    color=color, marker=marker, markersize=5.5,
                    linewidth=1.8, capsize=3, elinewidth=1.1)

    ax.set_xlabel("Source-to-detector-plane distance (mm)")
    ax.set_ylabel("Full-energy efficiency at 300 keV (%)")
    ax.set_title("300 keV full-energy efficiency versus detector distance",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(70, 160)
    ax.set_ylim(bottom=0)
    ax.set_xticks(sorted(set().union(*(set(d[1].keys()) for d in datasets))))
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    stem = output_dir / "figure3_efficiency_300keV"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
