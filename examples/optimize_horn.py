"""Search for a free-standing R-OSSE horn: 1 inch throat, 260 mm wide, 45 degrees to either side.

Smooth directivity and throat impedance from 1 to 16 kHz, whole body at most 100 mm deep.
Change the weights in RoundHornGoal to say what matters to you. Takes about ten minutes on two cores.

Usage: python examples/optimize_horn.py
"""

from os_lem.optimize import RoundHornGoal, optimize_round_horn, shape_builder

goal = RoundHornGoal(low_hz=1000, high_hz=16000, coverage_angle_deg=45, widest_angle_deg=60)
fixed = dict(mouth_radius_m=0.130, throat_radius_m=0.0127, throat_angle_deg=7.0, m=0.8, b=0.3)
build = shape_builder("r_osse", back_thickness_m=0.005, **fixed)
bounds = dict(coverage_angle_deg=(30, 60), k=(0.8, 3.0), r=(0.1, 0.6), q=(2.5, 6.0))
start = dict(coverage_angle_deg=45, k=1.0, r=0.4, q=4.0)

result = optimize_round_horn(
    build, bounds, start, goal, max_depth_m=0.100,
    progress=lambda count, best: print(f"\r{count} designs, best score {best:.2f} dB", end="", flush=True),
)

print(f"\n{'':24s}{'start':>8s}{'best':>8s}")
for name, value in result.start.terms_db.items():
    print(f"{name:24s}{value:8.2f}{result.best.terms_db[name]:8.2f}")
print(f"{'score':24s}{result.start.score_db:8.2f}{result.best.score_db:8.2f}")
if result.at_bounds:
    print("On a bound, a wider one may help:", ", ".join(result.at_bounds))
print("\nFor a round_horn element:\nprofile:\n  shape: r_osse")
for name, value in {**fixed, **result.best.values}.items():
    print(f"  {name.removesuffix('_m')}: {value:.5g}")
print("outside: {thickness: 5 mm}")
