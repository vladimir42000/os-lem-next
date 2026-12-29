"""A measured horn against the round-horn solver: directivity at 10 to 90 degrees.

The horn is the ST260W of M. Batik: free-standing, 260 mm wide, 1 inch throat.
Its R-OSSE values are his (diyaudio.com, "Acoustic Horn Design - The Easy Way",
page 557). The measurement and its source are described in the CSV file.
Nothing is fitted. Takes about a minute.

Usage: python examples/measured_horn.py [picture.png]
"""

import sys
from pathlib import Path

import numpy as np

from os_lem import profiles
from os_lem.round_horn import horn_body, solve_round_body

DATA = Path(__file__).parents[1] / "tests/reference/st260w/horizontal_re_on_axis_db.csv"
ST260W = dict(
    mouth_radius_m=0.130, throat_radius_m=0.0127, coverage_angle_deg=48.35, throat_angle_deg=15,
    k=1.174, r=0.241, m=0.738, b=0.383, q=3.328,
)
# Above 14 kHz the driver's phase plug shapes the beam, which the model does not contain.
LIMIT_HZ = 14000
BANDS_HZ = (500, 1000, 2000, 4000, 8000, LIMIT_HZ)

table = np.loadtxt(DATA, delimiter=",")
frequencies, measured = table[:, 0], table[:, 1:]
angles = np.arange(0, 91, 10)

wall = profiles.r_osse(**ST260W).wall
horn = horn_body(wall, profiles.closed_back(wall, 0.005))
mouth_z = max(z for z, _ in wall)  # the horn is turned around the centre of its mouth
spl = np.array([solve_round_body(horn, f).polar_spl_db(angles, 1.0, mouth_z) for f in frequencies])
simulated = spl[:, 1:] - spl[:, :1]

used = frequencies <= LIMIT_HZ
error = simulated - measured
print(f"Simulated minus measured, dB, {frequencies[0]:.0f} Hz to {LIMIT_HZ / 1000:.0f} kHz")
print("angle   rms   mean  worst at Hz   |  rms in bands from " + ", ".join(str(b) for b in BANDS_HZ[:-1]))
for angle, e in zip(angles[1:], error.T):
    worst = np.argmax(np.abs(e[used]))
    bands = [e[(frequencies >= a) & (frequencies < b)] for a, b in zip(BANDS_HZ, BANDS_HZ[1:])]
    print(
        f"{angle:4d}  {np.sqrt(np.mean(e[used] ** 2)):5.2f}  {np.mean(e[used]):+5.2f}  {e[used][worst]:+5.1f} {frequencies[worst]:6.0f}   | "
        + " ".join(f"{np.sqrt(np.mean(b**2)):5.2f}" for b in bands)
    )
print(f" all  {np.sqrt(np.mean(error[used] ** 2)):5.2f}  {np.mean(error[used]):+5.2f}")

if len(sys.argv) > 1:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, 9))
    for i, color in enumerate(colors):
        ax.semilogx(frequencies, measured[:, i], color=color, lw=1.2, ls="--")
        ax.semilogx(frequencies, simulated[:, i], color=color, lw=1.8)
        ax.text(2100, np.interp(2100, frequencies, simulated[:, i]), f"{angles[i + 1]}°", color=color, fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.8))
    ax.axvspan(LIMIT_HZ, 20000, color="0.9", zorder=0)
    ticks = [500, 1000, 2000, 5000, 10000, 20000]
    ax.set_xticks(ticks, [f"{t / 1000:g}k" if t >= 1000 else str(t) for t in ticks])
    ax.minorticks_off()
    ax.set(xlim=(500, 20000), ylim=(-32, 2), xlabel="Frequency (Hz)", ylabel="Level relative to on-axis (dB)", title="ST260W horn: simulated (solid) and measured (dashed); grey band not compared")
    ax.grid(alpha=0.3)
    fig.savefig(sys.argv[1], dpi=130)
