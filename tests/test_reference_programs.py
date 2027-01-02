"""Compare with original AKABAK and Hornresp exports.

Compatibility evidence only, kept as it was: a pass says nothing about physical accuracy. The POC3
limits are historical and belong to the segments stored in its ``model.yaml``: with finer lines,
and in the exact solution, the largest POC3 impedance error from 200 to 1000 Hz is 0.1013 ohm
against AKABAK, above the 0.071 allowed here (``test_convergence.py``). Do not refine that model to
"improve" it, and do not choose a formulation to meet these numbers.

Limits are the mean and the largest absolute error per frequency band, and the relative
error of the frequency of each impedance peak. SPL is steep beside a null, which is where
POC2 has its largest errors. Loosening one is a project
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
    # case, file, column, scale to our unit, quantity, f_lo, f_hi, limit on the mean, on the largest
    ("poc2", "POC2.FRD", 1, 1, "spl_db", 20, 200, 0.22, 5),
    ("poc2", "POC2.FRD", 1, 1, "spl_db", 200, 1000, 0.40, 6.2),
    ("poc2", "POC2IMP.TXT", 1, 1, "z_ohm", 20, 200, 0.18, 2.1),
    ("poc2", "POC2IMP.TXT", 1, 1, "z_ohm", 200, 20000, 0.010, 0.11),
    ("poc2", "POC2XC.TXT", 1, 1e3, "peak_mm", 20, 1000, 0.005, 0.022),
    ("poc2", "poc2.txt", 4, 1, "spl_db", 10, 200, 0.12, 2.4),
    ("poc2", "poc2.txt", 5, 1, "z_ohm", 10, 200, 0.06, 0.65),
    ("poc2", "poc2.txt", 5, 1, "z_ohm", 200, 20000, 0.003, 0.031),
    ("poc2", "poc2.txt", 6, 1, "peak_mm", 10, 1000, 0.005, 0.028),
    # POC3: historical compatibility limits, valid only with the stored segments.
    ("poc3", "POC3SP.FRD", 1, 1, "spl_db", 20, 200, 0.16, 0.23),
    ("poc3", "POC3SP.FRD", 1, 1, "spl_db", 200, 1000, 0.13, 0.34),
    ("poc3", "POC3IMP.ZMA", 1, 1, "z_ohm", 20, 200, 0.045, 0.54),
    ("poc3", "POC3IMP.ZMA", 1, 1, "z_ohm", 200, 1000, 0.011, 0.071),
    ("poc3", "POC3IMP.ZMA", 1, 1, "z_ohm", 1000, 20000, 0.0012, 0.0029),
    ("poc3", "POC3XCR.TXT", 1, 1e3, "peak_mm", 20, 1000, 0.004, 0.037),
    ("poc3", "poc3_hr_all.txt", 4, 1, "spl_db", 10, 200, 0.20, 0.48),
    ("poc3", "poc3_hr_all.txt", 5, 1, "z_ohm", 10, 200, 0.18, 1.7),
    ("poc3", "poc3_hr_all.txt", 5, 1, "z_ohm", 200, 1000, 0.085, 0.63),
    ("poc3", "poc3_hr_all.txt", 6, 1, "peak_mm", 10, 1000, 0.017, 0.11),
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


@pytest.mark.parametrize("case,file,column,scale,quantity,f_lo,f_hi,limit,largest", CASES)
def test_reference(case, file, column, scale, quantity, f_lo, f_hi, limit, largest):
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
    error = np.abs(ours - reference)
    print(f"{case} {file} {quantity} {f_lo}-{f_hi} Hz: mean {error.mean():.4f} (limit {limit}), "
          f"largest {error.max():.4f} (limit {largest})")
    assert error.mean() < limit
    assert error.max() < largest


def peak_frequencies(f, y):
    """Local maxima, by a parabola through three points over log frequency."""
    x, peaks = np.log(f), []
    for i in range(1, len(y) - 1):
        if y[i - 1] < y[i] >= y[i + 1]:
            a, b, _ = np.polyfit(x[i - 1:i + 2] - x[i], y[i - 1:i + 2], 2)
            peaks.append(np.exp(x[i] - b / (2 * a)))
    return np.array(peaks)


@pytest.mark.parametrize("case,file,column,count,limit", [
    ("poc2", "POC2IMP.TXT", 1, 3, 0.005),
    ("poc2", "poc2.txt", 5, 3, 0.002),
    ("poc3", "POC3IMP.ZMA", 1, 2, 0.003),
    ("poc3", "poc3_hr_all.txt", 5, 2, 0.011),
])
def test_impedance_peaks_are_at_the_reference_frequencies(case, file, column, count, limit):
    f, reference = read_table(ROOT / case / file, column)
    band = (f >= 20) & (f <= 200)
    f, reference = f[band], reference[band]
    result = run_simulation(yaml.safe_load((ROOT / case / "model.yaml").read_text()), f)
    expected, ours = peak_frequencies(f, reference), peak_frequencies(f, result.zin_mag_ohm)
    assert len(expected) == len(ours) == count
    print(case, file, expected, ours, ours / expected - 1)
    np.testing.assert_allclose(ours, expected, rtol=limit)
