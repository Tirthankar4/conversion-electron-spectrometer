#!/usr/bin/env python3
"""Plot total and full-energy efficiency versus energy from one result log."""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_result_file(path):
    """Read the whitespace table format used by the Geant4 result logs."""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if not fields or len(fields) < 11 or not fields[0][:4].isdigit():
            continue
        try:
            # Timestamp is two tokens, followed by Distance, Energy, Events,
            # Hits, Eff, Err, FE_Hits, FE_Eff and FE_Err.
            rows.append((float(fields[3]), float(fields[6]), float(fields[7]),
                         float(fields[9]), float(fields[10])))
        except (ValueError, IndexError):
            continue
    if not rows:
        raise ValueError(f"No result table rows found in {path}")
    rows.sort(key=lambda row: row[0])
    return np.asarray(rows, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_file", type=Path,
                        help="Path to one *_results_log_D*mm.txt result file")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output image path (default: figures folder, PNG and PDF)")
    args = parser.parse_args()
    if not args.result_file.is_file():
        parser.error(f"Result file not found: {args.result_file}")
    rows = read_result_file(args.result_file)
    energy, eff, eff_err, fe, fe_err = rows.T
    distance_match = re.search(r"_D([0-9]+(?:\.[0-9]+)?)mm", args.result_file.name)
    if not distance_match:
        parser.error("Could not infer distance; expected filename containing _D{distance}mm")
    distance_mm = float(distance_match.group(1))
    output = args.output or (Path(__file__).resolve().parent /
                             (args.result_file.stem + "_efficiency.png"))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.0), constrained_layout=True)
    ax.errorbar(energy, eff, yerr=eff_err, marker="o", color="#2463A6",
                linewidth=1.7, markersize=4.5, capsize=2.5, label="Total efficiency")
    ax.errorbar(energy, fe, yerr=fe_err, marker="s", color="#D97706",
                linewidth=1.7, markersize=4.5, capsize=2.5,
                label="Full-energy efficiency")
    ax.set_xlabel("Electron kinetic energy (keV)")
    ax.set_ylabel("Efficiency (%)")
    ax.set_title(f"Low Energy Lens - {distance_mm:g} mm", fontsize=13,
                 fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    pdf_output = output.with_suffix(".pdf")
    fig.savefig(pdf_output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output} and {pdf_output}")


if __name__ == "__main__":
    main()
