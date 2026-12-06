#!/usr/bin/env python3
"""
efficiency_curve_plot.py  —  Plot the simulated efficiency-vs-energy curve and
overlay the SPICE paper's published low-energy lens values.

This is the headline figure for the design review: it shows what energy the v4
lens actually focuses, versus what the paper's low-energy lens is specified to do.

Paper (Ketelhut et al. 2014, Fig. 4 + text), LOW-ENERGY lens:
  - peak full-energy efficiency  : 20 % at 300 keV
  - peak-to-total at that energy  : 81 %
  - discontinuity (central hole)  : 250 keV
  - full-energy efficiency at 25 keV : 0.8 %

Reads results_log.txt (written by efficiency_scan.py). Handles both the old
6-column format and the new 9-column format (with full-energy columns).

Usage:
    # First run a scan on the server, e.g.:
    #   for E in 50 75 100 125 150 175 200 225 250 275 300 350 400 500 600 700 800; do
    #       ROCKY_FIELD_MAP=../data/jun13_43.TABLE python3 scripts/efficiency_scan.py -e $E -n 100000
    #   done
    python3 scripts/efficiency_curve_plot.py
    python3 scripts/efficiency_curve_plot.py --log scripts/results_log.txt --output scripts/efficiency_curve.png
"""

import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--log", default=None, help="results_log.txt path")
p.add_argument("--output", default=None)
args = p.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
log = args.log or os.path.join(script_dir, "results_log.txt")
if not os.path.isfile(log):
    print(f"ERROR: {log} not found. Run efficiency_scan.py first."); sys.exit(1)

# ── Parse, keeping the highest-statistics row per energy ───────────────────
rows = {}   # energy -> (events, geom_eff, fe_eff)
with open(log) as f:
    for line in f:
        s = line.split()
        if len(s) < 7: continue
        try:
            E      = float(s[2])
            events = int(s[3])
            geff   = float(s[5])
        except (ValueError, IndexError):
            continue
        feff = float(s[8]) if len(s) >= 10 else np.nan
        # keep the entry with the most events for each energy
        if E not in rows or events > rows[E][0]:
            rows[E] = (events, geff, feff)

if not rows:
    print("ERROR: no parseable data rows in log."); sys.exit(1)

E   = np.array(sorted(rows))
geo = np.array([rows[e][1] for e in E])
fe  = np.array([rows[e][2] for e in E])
ptot = np.where(geo > 0, 100.0*fe/geo, np.nan)   # peak-to-total = FE/reached (%)

print(f"Parsed {len(E)} energies from {os.path.basename(log)}")
have_fe = np.isfinite(fe).any()
peak_curve = fe if have_fe else geo
ipk = int(np.nanargmax(peak_curve))
print(f"  Simulation peak: {peak_curve[ipk]:.1f}% at {E[ipk]:.0f} keV "
      f"({'full-energy' if have_fe else 'geometric'} eff)")
print(f"  Paper low-energy lens spec: 20% at 300 keV")

# ── Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 7))

# -- Simulation curves (left axis)
h1, = ax.plot(E, geo, 'o-', color='tab:gray', lw=1.5, ms=5,
              label='Sim: geometric eff (reached detector)')
sim_handles = [h1]

if have_fe:
    m = np.isfinite(fe)
    h2, = ax.plot(E[m], fe[m], 'o-', color='tab:blue', lw=2, ms=6,
                  label='Sim: full-energy eff (event deposit within ±5% of E0)')
    sim_handles.append(h2)

# -- Paper reference points (left axis) — annotate directly, keep out of legend
h3, = ax.plot(300, 20, 'r*', ms=18, zorder=5,
              label='Paper: peak eff  20% @ 300 keV')
h4, = ax.plot(25, 0.8, 'rD', ms=8, zorder=5,
              label='Paper: eff  0.8% @ 25 keV')

# 250 keV discontinuity: line + direct label, no legend entry
ax.axvline(250, color='crimson', ls=':', lw=1.4, alpha=0.75)
ax.text(252, 0.4, '250 keV\n(central hole)', fontsize=7.5,
        color='crimson', va='bottom', alpha=0.9)

# -- Simulated peak: dashed line + annotation, no legend entry
ax.axvline(E[ipk], color='steelblue', ls='--', lw=1.1, alpha=0.5)
ax.annotate(f'Sim peak\n{E[ipk]:.0f} keV',
            xy=(E[ipk], peak_curve[ipk]),
            xytext=(E[ipk] + 50, peak_curve[ipk] - 2.0),
            fontsize=8.5, color='steelblue',
            arrowprops=dict(arrowstyle='->', color='steelblue', lw=1.0))

ax.set_xlabel('Electron kinetic energy (keV)', fontsize=12)
ax.set_ylabel('Efficiency (%)', fontsize=12)
ax.set_title('SPICE v4 lens — simulated efficiency vs energy\n'
             'compared to published LOW-ENERGY lens (20% @ 300 keV)',
             fontsize=12, fontweight='bold', pad=10)
ax.grid(True, alpha=0.25, linestyle='--')
ax.set_ylim(bottom=0)

# -- Secondary axis: peak-to-total (right axis)
ax2_handles = []
if have_fe:
    ax2 = ax.twinx()
    m = np.isfinite(ptot)
    h6, = ax2.plot(E[m], ptot[m], 's--', color='tab:green', lw=1.3, ms=4, alpha=0.8,
                   label='Sim: peak-to-total (FE/reached)')
    h7, = ax2.plot(300, 81, 'g*', ms=14, label='Paper: P/T  81% @ 300 keV')
    ax2.set_ylabel('Peak-to-total (%)', color='tab:green', fontsize=11)
    ax2.tick_params(axis='y', labelcolor='tab:green')
    ax2.set_ylim(0, 100)
    ax2_handles = [h6, h7]

# -- Single combined legend, all curves in one box
sim_legend_handles   = sim_handles + (ax2_handles[:1] if ax2_handles else [])
paper_legend_handles = [h3, h4] + (ax2_handles[1:] if len(ax2_handles) > 1 else [])
all_legend = sim_legend_handles + paper_legend_handles

ax.legend(all_legend,
          [h.get_label() for h in all_legend],
          fontsize=8.5, loc='upper left',
          framealpha=0.92, edgecolor='#bbbbbb',
          handlelength=1.8, labelspacing=0.55,
          title='Simulation / Paper (Ketelhut 2014)',
          title_fontsize=8)

plt.tight_layout()
out = args.output or os.path.join(script_dir, "efficiency_curve.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved: {out}")

# ── Numerical summary for the report ───────────────────────────────────────
print("\n" + "="*60)
print("SUMMARY FOR DESIGN REVIEW")
print("="*60)
print(f"{'E (keV)':>8} {'geom %':>8} {'full-E %':>9} {'P/T %':>7}")
for e in E:
    ev, g, fv = rows[e]
    pt = 100.0*fv/g if (g>0 and np.isfinite(fv)) else np.nan
    print(f"{e:>8.0f} {g:>8.2f} {fv:>9.2f} {pt:>7.1f}")
print("="*60)
print(f"Sim focuses at ~{E[ipk]:.0f} keV;  paper low-energy lens at 300 keV.")
print(f"Ratio of peak energies: {E[ipk]/300:.1f}x")
