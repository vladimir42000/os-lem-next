"""How far the POC2 and POC3 results move when their lines are cut finer. No other program in it.

    python tools/convergence_report.py

For each case: the largest change of impedance, SPL and excursion, 10 Hz to 20 kHz, from the stored
segments to 16 times as many, and from 16 to 32 times. The second is held against the provisional
convergence limits in docs/PLAN.md.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from os_lem import run_simulation

ROOT = Path(__file__).resolve().parents[1] / "tests" / "reference"
# Dense: SPL changes most beside a null, and a coarse grid steps over it.
FREQUENCIES = np.geomspace(10, 20000, 20000)
QUANTITIES = ("ohm", "dB", "mm")
LIMITS = (0.005, 0.005, 0.001)  # doubling a 16x refinement changes less than this
PAIRS = ((1, 16), (16, 32))


def curves(case, refinement, f=FREQUENCIES):
    """Impedance magnitude (ohm), total SPL (dB), peak excursion (mm), each line cut ``refinement`` times finer."""
    model = yaml.safe_load((ROOT / case / "model.yaml").read_text())
    for element in model["elements"]:
        if "segments" in element:
            element["segments"] *= refinement
    result = run_simulation(model, f)
    return result.zin_mag_ohm, result.series["spl_total"], result.cone_excursion_peak_mm


@lru_cache
def on_grid(case, refinement):
    """``curves`` at ``FREQUENCIES``, each solved once."""
    return curves(case, refinement)


def largest_changes(case, coarse, fine):
    """Per quantity: the largest change and the frequency (Hz) it is at."""
    changes = (np.abs(a - b) for a, b in zip(on_grid(case, coarse), on_grid(case, fine)))
    return [(float(change.max()), float(FREQUENCIES[change.argmax()])) for change in changes]


if __name__ == "__main__":
    print("case  segments   " + "".join(f"{q:>10} {'at Hz':>6}" for q in QUANTITIES))
    for case in ("poc2", "poc3"):
        for coarse, fine in PAIRS:
            changes = largest_changes(case, coarse, fine)
            print(f"{case}  {coarse:>2}x -> {fine}x  " + "".join(f"{v:10.5f} {f:6.0f}" for v, f in changes))
    print("limit 16x -> 32x" + "".join(f"{v:10.5f}" + " " * 7 for v in LIMITS))
