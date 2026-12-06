import numpy as np
import sys
sys.path.append('scripts')
from plot_field_slice import read_table

xs, ys, zs, Bx, By, Bz = read_table('data/fieldmap_2mm_new.TABLE')
from scipy.interpolate import RegularGridInterpolator

kw = dict(bounds_error=False, fill_value=0.0)
ifx = RegularGridInterpolator((xs, ys, zs), Bx, **kw)
ify = RegularGridInterpolator((xs, ys, zs), By, **kw)
ifz = RegularGridInterpolator((xs, ys, zs), Bz, **kw)

# Find magnetic center near z=-2.7
z_m = -2.7e-3
iz = np.argmin(np.abs(zs - z_m))
X, Y = np.meshgrid(xs, ys, indexing='ij')
R = np.sqrt(X**2 + Y**2)
mask = R < 0.080
b_mag = np.sqrt(Bx[:,:,iz]**2 + By[:,:,iz]**2 + Bz[:,:,iz]**2)
b_mag[~mask] = np.inf
min_idx = np.unravel_index(np.argmin(b_mag), b_mag.shape)
cx, cy = xs[min_idx[0]], ys[min_idx[1]]
print(f"Magnetic center at z={zs[iz]*1000:.1f} is roughly x={cx*1000:.1f}, y={cy*1000:.1f}")

phi = np.deg2rad(22.5)
r_mm = np.linspace(0, 110.0, 600)
r_m  = r_mm * 1e-3
pts  = np.column_stack([cx + r_m * np.cos(phi),
                        cy + r_m * np.sin(phi),
                        np.full_like(r_m, zs[iz])])

bx_mT = ifx(pts) * 1e3
by_mT = ify(pts) * 1e3
bz_mT = ifz(pts) * 1e3

print(f"r=0: Bx={bx_mT[0]:.2f}, By={by_mT[0]:.2f}, Bz={bz_mT[0]:.2f}")
print(f"r=30: Bx={bx_mT[163]:.2f}, By={by_mT[163]:.2f}, Bz={bz_mT[163]:.2f}")
print(f"r=48: Bx={bx_mT[261]:.2f}, By={by_mT[261]:.2f}, Bz={bz_mT[261]:.2f}")
print(f"r=70: Bx={bx_mT[381]:.2f}, By={by_mT[381]:.2f}, Bz={bz_mT[381]:.2f}")

