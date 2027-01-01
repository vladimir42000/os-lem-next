"""Tutorial: a closed box, a vented box, files out and a horn. Read it from the top and run it:

    python examples/tutorial.py [folder]

It prints what it finds, each time next to a textbook formula, and writes the curves of the
closed box to the folder (default: tutorial_out). Every model is a YAML file beside this one:
copy one, change the numbers, run it the same way. The horn at the end needs NGSolve.
"""

import sys
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from os_lem import read_response, run_simulation, write_bundle
from os_lem.parser import load_model

HERE = Path(__file__).resolve().parent


def load(name):
    return load_model(HERE / name)  # like yaml.safe_load, but refuses a key given twice


def main(folder="tutorial_out"):
    found = {}

    # 1. A model is a dictionary: driver, elements joined at named nodes, and what to observe.
    #    Ask for any frequencies. SPL and excursion follow the drive voltage (2.83 V RMS if left out).
    model = load("closed_box.yaml")
    f = np.geomspace(10, 1000, 4000)
    model["observations"].append({"id": "excursion", "type": "cone_displacement", "target": "drv1"})
    closed = run_simulation(model, f)

    # Take Re and Le off the input impedance: what is left peaks at the resonance.
    motional = closed.zin_complex_ohm - (5.8 + 2j * np.pi * f * 0.35e-3)
    found["closed_fc_hz"] = f[np.argmax(np.abs(motional))]
    # Small: fc = Fs * sqrt(1 + Vas / Vb)
    found["closed_fc_formula_hz"] = 34 * np.sqrt(1 + 55 / 18)
    print(f"closed box: resonance {found['closed_fc_hz']:.1f} Hz, Small {found['closed_fc_formula_hz']:.1f} Hz")
    print(f"            largest excursion {closed.cone_excursion_peak_mm.max():.2f} mm peak (one way)")

    # 2. A vented box. The impedance has a minimum between two peaks, near the box tuning.
    vented = load("vented_box.yaml")
    f = np.geomspace(20, 80, 4000)
    z = run_simulation(vented, f).zin_mag_ohm
    low, high = f < 36, f > 36
    first, second = np.argmax(z[low]), np.argmax(z[high]) + np.count_nonzero(low)
    found["vented_fb_hz"] = f[first + np.argmin(z[first:second])]
    # Helmholtz: fb = c / 2 pi * sqrt(A / (V * L)). The radiator at the port's mouth adds the
    # outer end correction, 0.61 radii. A `duct` has none inside the box: to allow for the
    # flange there, add about 0.85 radii to its length yourself.
    area, volume, length = 24e-4, 28e-3, 0.18
    radius = np.sqrt(area / np.pi)
    found["vented_fb_formula_hz"] = 343.2 / (2 * np.pi) * np.sqrt(area / (volume * (length + 0.61 * radius)))
    print(f"vented box: tuning {found['vented_fb_hz']:.1f} Hz, Helmholtz {found['vented_fb_formula_hz']:.1f} Hz")

    longer = deepcopy(vented)
    next(e for e in longer["elements"] if e["id"] == "port")["length"] = f"{length + 0.85 * radius} m"
    z = run_simulation(longer, f).zin_mag_ohm
    first, second = np.argmax(z[low]), np.argmax(z[high]) + np.count_nonzero(low)
    found["vented_flanged_fb_hz"] = f[first + np.argmin(z[first:second])]
    print(f"            with the inner end added to the port: {found['vented_flanged_fb_hz']:.1f} Hz")

    # 3. Curves out, for a crossover program: FRD (SPL), ZMA (impedance), CSV and summary.json.
    write_bundle(closed, folder)
    for path in sorted(Path(folder).iterdir()):
        print(f"wrote {path}")
    back = read_response(next(Path(folder).glob("*.zma")))
    found["zma_points"] = len(back.frequency_hz)

    # 4. A horn: the element `round_horn` is solved in the round, not as a plane wave.
    if find_spec("ngsolve") is None:
        print('horn: skipped, it needs NGSolve: pip install -e ".[fem]"')
        return found
    horn = run_simulation(load("driven_round_horn.yaml"), [500, 1000, 2000, 4000])
    angles = [0, 30, 60]
    spl = horn.polar_spl_db("horn", angles)
    print("horn: SPL in dB at 1 m")
    print("      Hz " + "".join(f"{a:>8} deg" for a in angles))
    for hz, row in zip(horn.frequencies_hz, spl):
        print(f"  {hz:6.0f} " + "".join(f"{v:12.1f}" for v in row))
    found["horn_spl_db"] = spl
    for warning in (*closed.warnings, *horn.warnings):
        print("warning:", warning)
    return found


if __name__ == "__main__":
    main(*sys.argv[1:2])
