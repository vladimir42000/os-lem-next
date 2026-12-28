"""Free-standing round horn, 20 Hz to 30 kHz: throat impedance and polar map.

Usage: python examples/round_horn.py [picture.png]
"""

import sys

import numpy as np

from os_lem.constants import C0
from os_lem.round_horn import horn_body, solve_round_body

# Inner wall: 25.4 mm throat, 7 degree entry, opening smoothly to a 260 mm mouth.
z = np.linspace(0, 0.080, 41)
r = 0.0127 + z * np.tan(np.deg2rad(7)) + 0.0825 * (z / z[-1]) ** 2.2
# Rolled-back lip, then a cone back to the driver.
t = np.linspace(0, np.pi, 17)[1:]
lip = [(z[-1] + 0.012 * np.sin(s), r[-1] + 0.012 * (1 - np.cos(s))) for s in t]
back = [(0.02, 0.055), (-0.06, 0.05), (-0.06, 0.0)]
horn = horn_body(list(zip(z, r)), lip + back)

frequencies = np.geomspace(20, 30000, 120)
angles = np.arange(0, 181, 2)
solutions = [solve_round_body(horn, f) for f in frequencies]
impedance = np.array([s.source_impedance_normalized for s in solutions])
# Constant throat velocity, so only impedance and directivity are meaningful here.
spl = np.array([s.polar_spl_db(angles, distance_m=1.0, origin_z_m=z[-1]) for s in solutions])

print("mouth diameter %.0f mm, C0 %.1f m/s" % (2e3 * max(p[1] for p in horn.points), C0))
for f, zt, row in list(zip(frequencies, impedance, spl))[::12]:
    print(f"{f:8.0f} Hz  Z = {zt.real:6.3f} {zt.imag:+.3f}j rho*c/S   30 deg {row[15] - row[0]:6.1f} dB   60 deg {row[30] - row[0]:6.1f} dB")

if len(sys.argv) > 1:
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), width_ratios=(1, 1.5), layout="constrained")
    left.semilogx(frequencies, impedance.real, label="resistance")
    left.semilogx(frequencies, impedance.imag, label="reactance")
    left.set(title="Throat impedance", xlabel="Frequency (Hz)", ylabel="Z / (ρc/S)", xlim=(100, 30000))
    left.grid(alpha=0.3)
    left.legend()
    levels = np.arange(-30, 4, 3)
    image = right.contourf(frequencies, angles, (spl - spl[:, :1]).T, levels, cmap="viridis", extend="both")
    right.contour(frequencies, angles, (spl - spl[:, :1]).T, [-6], colors="white", linewidths=1.5)
    right.set(title="Level relative to on-axis (white line: -6 dB)", xlabel="Frequency (Hz)", ylabel="Angle (deg)", xscale="log", xlim=(200, 30000))
    fig.colorbar(image, label="dB")
    fig.savefig(sys.argv[1], dpi=130)
