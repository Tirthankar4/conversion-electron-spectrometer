#!/usr/bin/env python3
"""
efficiency_scan.py  —  Measure electron-detection efficiency at a single energy.

Runs the Rocky SPICE Geant4 simulation in batch mode and reports two
absolute efficiencies:

    geometric eff   = (electrons reaching Si detector) / (electrons emitted into 4π)
    full-energy eff = (events with total Si deposit within the full-energy
                       window of the source energy) / (electrons emitted into 4π)

The full-energy efficiency matches the SPICE papers' "absolute full-energy
efficiency" (e.g. Ketelhut et al., Fig. 4): isotropic 4π emission from the
    target, full-energy counted when the event's total deposit in the five Si
    modules falls within the source-energy window. The modules share one
    sensitive detector, so their per-event total is the required total-array
    add-back energy; no individual spectra are produced.

Usage:
    python3 efficiency_scan.py --energy 350 --distance-mm 115
    python3 efficiency_scan.py -e 350 -n 50000 --distance-mm 150

Run from the Rocky/build directory, or pass --build-dir.
"""

import argparse
import datetime
import math
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Measure SPICE electron-detection efficiency at a single energy.")
    parser.add_argument("-e", "--energy", type=float, required=True,
                        help="Electron kinetic energy in keV")
    parser.add_argument("-n", "--nevents", type=int, default=10000,
                        help="Number of events to fire (default: 10000)")
    parser.add_argument("--distance-mm", type=float, required=True,
                        help="Source-to-detector-plane separation in mm; used to label the results file")
    parser.add_argument("--build-dir", type=str, default=None,
                        help="Path to build directory (default: ../build relative to this script)")
    parser.add_argument("--field-map", type=str, default=None,
                        help="Path to .TABLE field map file (overrides the simulation default)")
    parser.add_argument("--results-log", type=str, default=None,
                        help="Output results-log path (default: distance-specific file beside this script)")
    args = parser.parse_args()

    # Locate the build directory and binary
    if args.build_dir:
        build_dir = os.path.abspath(args.build_dir)
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        build_dir = os.path.join(script_dir, "..", "build")
        build_dir = os.path.abspath(build_dir)

    binary  = os.path.join(build_dir, "sim")
    logfile = os.path.join(build_dir, "outputlog.txt")

    if not os.path.isfile(binary):
        print(f"ERROR: binary not found at {binary}")
        print("Build first:  cd build && cmake .. && make")
        sys.exit(1)

    # Write a one-shot macro
    mac_path = os.path.join(build_dir, "_single_run.mac")
    with open(mac_path, "w") as f:
        f.write(f"/gun/energy {args.energy} keV\n")
        f.write(f"/run/beamOn {args.nevents}\n")

    # Clear previous log
    if os.path.exists(logfile):
        os.remove(logfile)

    # Build environment, optionally injecting a custom field map
    env = os.environ.copy()
    if args.field_map:
        field_map_abs = os.path.abspath(args.field_map)
        if not os.path.isfile(field_map_abs):
            print(f"ERROR: field map not found at {field_map_abs}")
            sys.exit(1)
        env["ROCKY_FIELD_MAP"] = field_map_abs

    # Run
    print(f"Energy  : {args.energy} keV")
    print(f"Events  : {args.nevents}")
    print(f"Distance: {args.distance_mm:g} mm (source to detector plane)")
    print(f"Binary  : {binary}")
    if args.field_map:
        print(f"Field   : {env['ROCKY_FIELD_MAP']}")
    else:
        print("Field   : simulation default (set --field-map to record an explicit map)")
    print("Running ...", flush=True)

    result = subprocess.run(
        [binary, mac_path],
        cwd=build_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    if result.returncode != 0:
        print("Simulation failed — stderr (last 500 chars):")
        print(result.stderr[-500:])
        sys.exit(1)

    # Read hits from outputlog.txt
    # Line 1: electrons that reached the detector (geometric efficiency)
    # Line 2: events whose total per-event Si deposit fell within the
    #         full-energy window of the gun energy (full-energy efficiency,
    #         matches the SPICE papers' absolute full-energy efficiency)
    hits    = 0
    hits_fe = 0
    if os.path.isfile(logfile):
        with open(logfile) as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        try:
            hits = int(lines[0])
        except (IndexError, ValueError):
            print(f"WARNING: could not parse line 1 of outputlog.txt")
        try:
            hits_fe = int(lines[1])
        except (IndexError, ValueError):
            pass  # old binary without full-energy count — silently skip

    eff    = hits    / args.nevents
    eff_fe = hits_fe / args.nevents if hits_fe > 0 else 0.0
    err    = math.sqrt(eff    * (1 - eff)    / args.nevents)
    err_fe = math.sqrt(eff_fe * (1 - eff_fe) / args.nevents) if eff_fe > 0 else 0.0

    print()
    print("──────────────────────────────────────────────")
    print(f"  Kinetic energy     : {args.energy} keV")
    print(f"  Source-detector D  : {args.distance_mm:g} mm")
    print(f"  Events fired       : {args.nevents}")
    print(f"  Reached detector   : {hits}")
    print(f"  Geometric eff      : {eff*100:.3f} % ± {err*100:.3f} %")
    if hits_fe > 0:
        print(f"  Full-energy hits   : {hits_fe}")
        print(f"  Full-energy eff    : {eff_fe*100:.3f} % ± {err_fe*100:.3f} %  (paper comparison)")
    else:
        print(f"  Full-energy eff    : n/a (recompile with updated SensitiveDetector)")
    print("──────────────────────────────────────────────")

    # Append to persistent results log
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    distance_tag = f"{args.distance_mm:g}".replace("-", "m").replace(".", "p")
    results_log = (os.path.abspath(args.results_log) if args.results_log
                   else os.path.join(script_dir,
                                     f"five_detector_results_log_D{distance_tag}mm.txt"))
    timestamp   = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    write_header = not os.path.isfile(results_log)
    with open(results_log, "a") as f:
        if write_header:
            f.write(f"{'Timestamp':<22}  {'Distance_mm':>11}  {'Energy_keV':>10}  {'Events':>8}  {'Hits':>6}  {'Eff_%':>8}  {'Err_%':>8}  {'FE_Hits':>8}  {'FE_Eff_%':>9}  {'FE_Err_%':>9}\n")
            f.write("-" * 100 + "\n")
        f.write(f"{timestamp:<22}  {args.distance_mm:>11.3f}  {args.energy:>10.1f}  {args.nevents:>8}  {hits:>6}  {eff*100:>8.3f}  {err*100:>8.3f}  {hits_fe:>8}  {eff_fe*100:>9.3f}  {err_fe*100:>9.3f}\n")

    print(f"  Logged to      : {results_log}")

    # Clean up temp macro
    os.remove(mac_path)


if __name__ == "__main__":
    main()
