#!/usr/bin/env python3
"""
efficiency_subplots.py  —  Two-panel plot of simulated efficiency and
peak-to-total ratio vs electron energy, styled after Fig. 4 of Ketelhut 2014.

Log format (10 columns):
  date time E events geo_reached geo_eff geo_stderr fe_reached fe_eff fe_stderr

Usage:
    python3 scripts/efficiency_subplots.py
    python3 scripts/efficiency_subplots.py --log scripts/results_log.txt --output scripts/efficiency_subplots.png
    python3 scripts/efficiency_subplots.py --title "SPICE v4 — High-Energy Lens"
"""

import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--log", default=None)
p.add_argument("--output", default=None)
p.add_argument("--title", default="SPICE v4 Lens — Simulated Performance", help="Plot title")
args = p.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
log = args.log or os.path.join(script_dir, "results_log.txt")
if not os.path.isfile(log):
    print(f"ERROR: {log} not found. Run efficiency_scan.py first."); sys.exit(1)

# ── Parse log, keeping highest-statistics row per energy ───────────────────
# Columns: date time E events geo_reached geo_eff geo_stderr fe_reached fe_eff fe_stderr
rows = {}
with open(log) as f:
    for line in f:
        s = line.split()
        if len(s) < 7:
            continue
        try:
            E_val       = float(s[2])
            events      = int(s[3])
            geo_reached = int(s[4])
            geo_eff     = float(s[5])
            geo_stderr  = float(s[6])
        except (ValueError, IndexError):
            continue
        if len(s) >= 10:
            try:
                fe_reached = int(s[7])
                fe_eff     = float(s[8])
                fe_stderr  = float(s[9])
            except (ValueError, IndexError):
                fe_reached, fe_eff, fe_stderr = 0, np.nan, np.nan
        else:
            fe_reached, fe_eff, fe_stderr = 0, np.nan, np.nan

        if E_val not in rows or events > rows[E_val][0]:
            rows[E_val] = (events, geo_eff, geo_stderr, geo_reached,
                           fe_eff, fe_stderr, fe_reached)

if not rows:
    print("ERROR: no parseable data rows in log."); sys.exit(1)

E           = np.array(sorted(rows))
geo         = np.array([rows[e][1] for e in E])
geo_err     = np.array([rows[e][2] for e in E])
geo_reached = np.array([rows[e][3] for e in E])
fe          = np.array([rows[e][4] for e in E])
fe_err      = np.array([rows[e][5] for e in E])
fe_reached  = np.array([rows[e][6] for e in E])
events      = np.array([rows[e][0] for e in E])
have_fe     = np.isfinite(fe).any()

# Peak-to-total = fe / geo (fraction 0–1), propagated uncertainty
if have_fe:
    ptot = np.where(geo > 0, fe / geo, np.nan)
    # relative errors add in quadrature; fe_err and geo_err are already % stderr
    with np.errstate(invalid="ignore"):
        ptot_err = ptot * np.sqrt((fe_err / fe) ** 2 + (geo_err / geo) ** 2)
else:
    ptot = ptot_err = np.full_like(geo, np.nan)

print(f"Parsed {len(E)} energies from {os.path.basename(log)}")

# Peak of full-energy (or geometric if no fe data) curve
peak_curve = fe if have_fe else geo
ipk = int(np.nanargmax(peak_curve))
print(f"  Peak (full energy): {peak_curve[ipk]:.2f}% at {E[ipk]:.0f} keV")
ipk_geo = int(np.nanargmax(geo))
print(f"  Peak (geometric):   {geo[ipk_geo]:.2f}% at {E[ipk_geo]:.0f} keV")

# ── Plot ───────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
fig.subplots_adjust(hspace=0.06)
fig.suptitle(args.title, fontsize=13, fontweight="bold", y=0.98)

geo_kw = dict(fmt="s--", color="tab:orange", lw=1.8, ms=4,
              elinewidth=1.2, capsize=3, capthick=1.2, ecolor="tab:orange", alpha=0.85,
              label="Geometric efficiency")
fe_kw  = dict(fmt="o-",  color="tab:blue",   lw=1.8, ms=4,
              elinewidth=1.2, capsize=3, capthick=1.2, ecolor="tab:blue",   alpha=0.85,
              label="Full-energy efficiency")

# — Top panel: absolute efficiency —
ax1.errorbar(E, geo, yerr=geo_err, **geo_kw)
if have_fe:
    ax1.errorbar(E, fe, yerr=fe_err, **fe_kw)
ax1.set_ylabel("Absolute Efficiency (%)", fontsize=11)
ax1.set_ylim(bottom=0)
ax1.grid(True, alpha=0.25, linestyle="--")
ax1.tick_params(labelbottom=False)
ax1.legend(fontsize=9, loc="upper right")
ax1.axvline(E[ipk], color="gray", ls="--", lw=1.0, alpha=0.6)

# Peak annotation box
peak_curve = fe if have_fe else geo
box_lines = [f"FE peak:  {peak_curve[ipk]:.1f}% @ {E[ipk]:.0f} keV"]
if have_fe:
    box_lines.append(f"Geo peak: {geo[ipk_geo]:.1f}% @ {E[ipk_geo]:.0f} keV")
ax1.text(0.02, 0.97, "\n".join(box_lines),
         transform=ax1.transAxes, ha="left", va="top",
         fontsize=8.5, color="black",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.85))

# — Bottom panel: peak-to-total ratio —
m = np.isfinite(ptot)
ax2.errorbar(E[m], ptot[m], yerr=ptot_err[m],
             fmt="o-", color="tab:blue", lw=1.8, ms=4,
             elinewidth=1.2, capsize=3, capthick=1.2, ecolor="tab:blue", alpha=0.85)
ax2.set_ylabel("Peak-To-Total Ratio", fontsize=11)
ax2.set_xlabel("Electron Energy (keV)", fontsize=11)
ax2.set_ylim(0, 1)
ax2.grid(True, alpha=0.25, linestyle="--")

# Mark peak energy on bottom panel too
ax2.axvline(E[ipk], color="gray", ls="--", lw=1.0, alpha=0.6)

# Stats note in corner (events per point)
n_events = int(np.median(events))
ax2.text(0.02, 0.04, f"{n_events:,} primaries / point",
         transform=ax2.transAxes, ha="left", va="bottom",
         fontsize=8.5, color="gray")

plt.tight_layout(rect=[0, 0, 1, 0.97])
out = args.output or os.path.join(script_dir, "efficiency_subplots.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
