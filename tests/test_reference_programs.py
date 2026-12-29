"""Compare with original AKABAK and Hornresp exports.

Limits are mean absolute errors per frequency band. Loosening one is a project
decision (see CLAUDE.md), never a way to make a test pass.

Hornresp SPL is only compared below 200 Hz: it is not an on-axis pressure, so
it departs from ours once the sources become directional.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from os_lem.api import run_simulation

ROOT = Path(__file__).parent / "reference"

CASES = [
    # case, file, column, scale to our unit, quantity, f_lo, f_hi, limit
    ("poc2", "POC2.FRD", 1, 1, "spl_db", 20, 200, 0.22),
    ("poc2", "POC2.FRD", 1, 1, "spl_db", 200, 1000, 0.40),
    ("poc2", "POC2IMP.TXT", 1, 1, "z_ohm", 20, 200, 0.18),
    ("poc2", "POC2IMP.TXT", 1, 1, "z_ohm", 200, 20000, 0.010),
    ("poc2", "POC2XC.TXT", 1, 1e3, "peak_mm", 20, 1000, 0.005),
    ("poc2", "poc2.txt", 4, 1, "spl_db", 10, 200, 0.12),
    ("poc2", "poc2.txt", 5, 1, "z_ohm", 10, 200, 0.06),
    ("poc2", "poc2.txt", 5, 1, "z_ohm", 200, 20000, 0.003),
    ("poc2", "poc2.txt", 6, 1, "peak_mm", 10, 1000, 0.005),
    ("poc3", "POC3SP.FRD", 1, 1, "spl_db", 20, 200, 0.16),
    ("poc3", "POC3SP.FRD", 1, 1, "spl_db", 200, 1000, 0.13),
    ("poc3", "POC3IMP.ZMA", 1, 1, "z_ohm", 20, 200, 0.045),
    ("poc3", "POC3IMP.ZMA", 1, 1, "z_ohm", 200, 1000, 0.011),
    ("poc3", "POC3IMP.ZMA", 1, 1, "z_ohm", 1000, 20000, 0.0012),
    ("poc3", "POC3XCR.TXT", 1, 1e3, "peak_mm", 20, 1000, 0.004),
    ("poc3", "poc3_hr_all.txt", 4, 1, "spl_db", 10, 200, 0.20),
    ("poc3", "poc3_hr_all.txt", 5, 1, "z_ohm", 10, 200, 0.18),
    ("poc3", "poc3_hr_all.txt", 5, 1, "z_ohm", 200, 1000, 0.085),
    ("poc3", "poc3_hr_all.txt", 6, 1, "peak_mm", 10, 1000, 0.017),
]


def read_table(path, column):
    rows = []
    for line in path.read_text(encoding="latin1").splitlines():
        try:
            values = [float(v) for v in line.split()]
        except ValueError:
            continue
        if len(values) > column:
            rows.append((values[0], values[column]))
    return np.array(rows).T


@pytest.mark.parametrize("case,file,column,scale,quantity,f_lo,f_hi,limit", CASES)
def test_reference(case, file, column, scale, quantity, f_lo, f_hi, limit):
    f, reference = read_table(ROOT / case / file, column)
    band = (f >= f_lo) & (f <= f_hi)
    assert band.sum() > 20
    f, reference = f[band], reference[band] * scale

    result = run_simulation(yaml.safe_load((ROOT / case / "model.yaml").read_text()), f)
    ours = {
        "spl_db": lambda: result.series["spl_total"],
        "z_ohm": lambda: result.zin_mag_ohm,
        "peak_mm": lambda: result.cone_excursion_peak_mm,
    }[quantity]()
    error = np.mean(np.abs(ours - reference))
    print(f"{case} {file} {quantity} {f_lo}-{f_hi} Hz: {error:.4f} (limit {limit})")
    assert error < limit
