"""Move each magnet cluster radially outward and write a new STEP with part names kept.

usage: python make_shifted_step.py <in.step> <out.step> [shift_mm=10]

The azimuth of a cluster is taken from the centroid of its three magnets (C1..C4), so this
works for both the '+' (clusters on the axes) and 'X' (clusters on the diagonals) lenses.
"""
import math
import sys
from pathlib import Path

import cadquery as cq

from common import load_parts


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    shift = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    parts = load_parts(src)
    asm = cq.Assembly(name="SPICE_named")
    for cl in ("C1", "C2", "C3", "C4"):
        members = [(n, s) for n, s in parts if n.startswith(cl)]
        c = sum((s.Center() for _, s in members), cq.Vector()) * (1 / len(members))
        az = math.atan2(c.y, c.x)
        dx, dy = shift * math.cos(az), shift * math.sin(az)
        print(f"{cl}: azimuth {math.degrees(az) % 360:6.1f} deg  shift ({dx:+.4f}, {dy:+.4f}, 0) mm")
        for n, s in members:
            asm.add(s.translate(cq.Vector(dx, dy, 0)), name=n)
    asm.save(str(dst), "STEP")
    print("wrote", dst)


if __name__ == "__main__":
    main()
