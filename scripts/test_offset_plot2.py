import numpy as np
import sys
sys.path.append('scripts')
from plot_field_slice import read_table
from scipy.interpolate import RegularGridInterpolator

xs, ys, zs, Bx, By, Bz = read_table('data/fieldmap_2mm_new.TABLE')
kw = dict(bounds_error=False, fill_value=0.0)
ifx = RegularGridInterpolator((xs, ys, zs), Bx, **kw)
ify = RegularGridInterpolator((xs, ys, zs), By, **kw)
ifz = RegularGridInterpolator((xs, ys, zs), Bz, **kw)

# We know the center of the lens in Geant4 is roughly at:
# X = 0 mm
# Y = 0 mm
# Z = -10.0 mm
# Wait, let's verify if the magnetic center is at Y=0.
# If COMSOL was Y=10 and shifted by -10, then Y=0 is the center.
cx = 0.0
cy = -10.0e-3
# The paper's plot is supposed to be at the center of a magnet, or Z=-45.7 from target.
# If target is at 43, and lens is at -10, then -45.7 from target is -2.7. 
# BUT what if the target in COMSOL/Geant4 should actually be such that lens is centered at z= -45.7?
# Let's check Z = -10 mm (the true lens center).
z_m = -2.7e-3
phi = np.deg2rad(22.5)
r_mm = np.linspace(0, 110.0, 600)
r_m  = r_mm * 1e-3
pts  = np.column_stack([cx + r_m * np.cos(phi),
                        cy + r_m * np.sin(phi),
                        np.full_like(r_m, z_m)])

bx_mT = ifx(pts) * 1e3
by_mT = ify(pts) * 1e3
bz_mT = ifz(pts) * 1e3

print("At true lens center z = -10 mm:")
print(f"r=0: Bx={bx_mT[0]:.2f}, By={by_mT[0]:.2f}, Bz={bz_mT[0]:.2f}")
print(f"r=30: Bx={bx_mT[163]:.2f}, By={by_mT[163]:.2f}, Bz={bz_mT[163]:.2f}")
print(f"r=50: Bx={bx_mT[272]:.2f}, By={by_mT[272]:.2f}, Bz={bz_mT[272]:.2f}")
print(f"r=70: Bx={bx_mT[381]:.2f}, By={by_mT[381]:.2f}, Bz={bz_mT[381]:.2f}")

