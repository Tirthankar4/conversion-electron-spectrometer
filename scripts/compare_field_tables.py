#!/usr/bin/env python3
"""Compare two Geant4 magnetic-field TABLE grids by trilinearly interpolating A onto B."""
import argparse
import numpy as np


def load_table(path):
    with open(path, "r", encoding="utf-8") as f:
        dims = tuple(map(int, f.readline().split()))
    a = np.loadtxt(path, skiprows=1).reshape(*dims, 6)
    axes = tuple(a[(slice(None), 0, 0, 0), 0] if False else [] for _ in ())
    axes = (a[:, 0, 0, 0], a[0, :, 0, 1], a[0, 0, :, 2])
    return dims, axes, a[..., 3:6]


def sample_trilinear(axes, field, points):
    """Sample regular x/y/z grid at points (N,3), returning field (N,3)."""
    inds = []
    fracs = []
    for axis, values in zip(axes, points.T):
        t = (values - axis[0]) / (axis[-1] - axis[0]) * (len(axis) - 1)
        i = np.clip(np.floor(t).astype(int), 0, len(axis) - 2)
        inds.append(i)
        fracs.append(np.clip(t - i, 0.0, 1.0))
    ix, iy, iz = inds
    fx, fy, fz = fracs
    out = np.zeros((len(points), 3), dtype=np.float64)
    for dx in (0, 1):
        wx = fx if dx else 1 - fx
        for dy in (0, 1):
            wy = fy if dy else 1 - fy
            for dz in (0, 1):
                wz = fz if dz else 1 - fz
                out += field[ix + dx, iy + dy, iz + dz] * (wx * wy * wz)[:, None]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", help="Reference TABLE, e.g. jun16_10mm.TABLE")
    p.add_argument("candidate", help="New TABLE to compare")
    p.add_argument("--chunk", type=int, default=200000, help="Points per interpolation chunk")
    args = p.parse_args()
    da, aa, fa = load_table(args.reference)
    db, ab, fb = load_table(args.candidate)
    print(f"Reference grid: {da}; {[(round(x[0]*1000,3), round(x[-1]*1000,3)) for x in aa]} mm")
    print(f"Candidate grid: {db}; {[(round(x[0]*1000,3), round(x[-1]*1000,3)) for x in ab]} mm")
    lo = np.array([max(x[0], y[0]) for x, y in zip(aa, ab)])
    hi = np.array([min(x[-1], y[-1]) for x, y in zip(aa, ab)])
    mask_axes = [axis[(axis >= l) & (axis <= h)] for axis, l, h in zip(ab, lo, hi)]
    if any(len(v) == 0 for v in mask_axes):
        raise SystemExit("The grids do not overlap.")
    print(f"Overlap: {[(round(x[0]*1000,3), round(x[-1]*1000,3)) for x in mask_axes]} mm")
    # Compare on every candidate grid point in the common volume.
    ix = np.flatnonzero((ab[0] >= lo[0]) & (ab[0] <= hi[0]))
    iy = np.flatnonzero((ab[1] >= lo[1]) & (ab[1] <= hi[1]))
    iz = np.flatnonzero((ab[2] >= lo[2]) & (ab[2] <= hi[2]))
    xyz = np.stack(np.meshgrid(ab[0][ix], ab[1][iy], ab[2][iz], indexing="ij"), axis=-1).reshape(-1, 3)
    new = fb[np.ix_(ix, iy, iz)].reshape(-1, 3)
    old_sample = np.empty_like(new, dtype=np.float64)
    for start in range(0, len(xyz), args.chunk):
        end = min(start + args.chunk, len(xyz))
        old_sample[start:end] = sample_trilinear(aa, fa, xyz[start:end])
    mag_a = np.linalg.norm(old_sample, axis=1)
    mag_b = np.linalg.norm(new, axis=1)
    diff = new - old_sample
    mag_diff = np.linalg.norm(diff, axis=1)
    valid = (mag_a > 1e-8) & (mag_b > 1e-8)
    cos = np.sum(old_sample[valid] * new[valid], axis=1) / (mag_a[valid] * mag_b[valid])
    print(f"Compared points: {len(xyz):,}; non-negligible in both: {valid.sum():,}")
    print(f"|B| mean (ref/new): {mag_a.mean()*1e3:.3f} / {mag_b.mean()*1e3:.3f} mT")
    print(f"|B| max  (ref/new): {mag_a.max()*1e3:.3f} / {mag_b.max()*1e3:.3f} mT")
    print(f"New/reference |B| median, p10–p90: {np.median(mag_b[valid]/mag_a[valid]):.4f}, "
          f"{np.percentile(mag_b[valid]/mag_a[valid],10):.4f}–{np.percentile(mag_b[valid]/mag_a[valid],90):.4f}")
    print(f"Vector cosine median, p10–p90: {np.median(cos):.5f}, {np.percentile(cos,10):.5f}–{np.percentile(cos,90):.5f}")
    print(f"RMS vector difference: {np.sqrt(np.mean(mag_diff**2))*1e3:.3f} mT")
    for c, name in enumerate("Bx By Bz".split()):
        print(f"{name} mean (ref/new): {old_sample[:,c].mean()*1e3:.4f} / {new[:,c].mean()*1e3:.4f} mT; "
              f"RMS difference {np.sqrt(np.mean(diff[:,c]**2))*1e3:.3f} mT")


if __name__ == "__main__":
    main()
