"""Against AKABAK 2.1 in the air it was set to, with lines too fine to matter.

The setting, 343.3 m/s and 1.1871 kg/m3 (``reference/akabak_air.png``), is AKABAK's own default and
not in its script files, which only ask for 344 and 1.205 in a comment. It was read after a fit to
the POC3 exports had given 343.3 to 343.4 and 1.187. ``test_reference_programs.py`` keeps the older
comparison in our default air.

An export does not hold what AKABAK computed. It solves each diagram at frequencies of its own and
exports a straight line between two of them, so a narrow peak or dip loses its tip, and a phase that
jumps from -180 to +180 degrees gets values in between. Its number of steps is not in the files. It
was found by trying 40 to 2500 on the levels, on each file alone: 200 and 300 for POC2, 600 for POC3.
``test_akabak_at_its_own_frequencies`` does the same to our curves, and the phase, which was not used
to find the number, fits as well. In ``test_akabak_in_its_own_air`` that is not done: its largest errors are
at tips.

Limits are about a tenth above the errors of 2026-12-30, or the older test's where that is lower.
"""

from functools import lru_cache

import numpy as np
import pytest
import yaml

from os_lem import run_simulation
from test_reference_programs import ROOT, read_table

AKABAK = {"sound_speed": 343.3, "density": 1.1871}
OTHERS = {"our default": {}, "asked for in the files": {"sound_speed": 344, "density": 1.205}}

CASES = [
    # case, file, factor to our unit, quantity, f_lo, f_hi, limit on the mean, on the largest
    ("poc3", "POC3SP.FRD", 1, "spl_db", 20, 200, 0.0035, 0.02),
    ("poc3", "POC3SP.FRD", 1, "spl_db", 200, 1000, 0.07, 0.43),
    ("poc3", "POC3IMP.ZMA", 1, "z_ohm", 20, 200, 0.012, 0.3),
    ("poc3", "POC3IMP.ZMA", 1, "z_ohm", 200, 20000, 0.0024, 0.093),
    ("poc3", "POC3XCR.TXT", 1e3, "peak_mm", 20, 1000, 0.0007, 0.01),
    ("poc2", "POC2.FRD", 1, "spl_db", 20, 200, 0.09, 5),
    ("poc2", "POC2.FRD", 1, "spl_db", 200, 1000, 0.32, 6.2),
    ("poc2", "POC2IMP.TXT", 1, "z_ohm", 20, 200, 0.1, 2.1),
    ("poc2", "POC2IMP.TXT", 1, "z_ohm", 200, 20000, 0.0062, 0.107),
    ("poc2", "POC2XC.TXT", 1e3, "peak_mm", 20, 1000, 0.0008, 0.023),
]


def simulate(case, air, f):
    model = yaml.safe_load((ROOT / case / "model.yaml").read_text())
    model["air"] = air
    for element in model["elements"]:
        if "segments" in element:
            element["segments"] *= 16
    return run_simulation(model, f)


def errors(case, file, factor, quantity, f_lo, f_hi, air):
    f, reference = read_table(ROOT / case / file, 1)
    band = (f >= f_lo) & (f <= f_hi)
    result = simulate(case, air, f[band])
    ours = {"spl_db": lambda: result.series["spl_total"], "z_ohm": lambda: result.zin_mag_ohm,
            "peak_mm": lambda: result.cone_excursion_peak_mm}[quantity]()
    return np.abs(ours - factor * reference[band])


@pytest.mark.parametrize("case, file, factor, quantity, f_lo, f_hi, limit, largest", CASES)
def test_akabak_in_its_own_air(case, file, factor, quantity, f_lo, f_hi, limit, largest):
    error = errors(case, file, factor, quantity, f_lo, f_hi, AKABAK)
    print(f"{case} {quantity} {f_lo}-{f_hi} Hz: mean {error.mean():.5f} (limit {limit}), largest {error.max():.4f} ({largest})")
    assert error.mean() < limit
    assert error.max() < largest


@pytest.mark.parametrize("name", OTHERS)
@pytest.mark.parametrize("case, file", [("poc2", "POC2IMP.TXT"), ("poc3", "POC3IMP.ZMA")])
def test_no_other_air_fits_akabak_as_well(case, file, name):
    own, other = (errors(case, file, 1, "z_ohm", 20, 1000, air).mean() for air in (AKABAK, OTHERS[name]))
    print(f"{case}: mean {own:.4f} ohm in AKABAK's air, {other:.4f} in the air {name}")
    assert own < 0.7 * other


BANDS = [(20, 200), (200, 1000), (1000, 5000), (5000, 20000)]
DIAGRAMS = [
    # case, file, column, factor to our unit, quantity, steps, per band: limit on the mean, on the largest
    ("poc2", "POC2.FRD", 1, 1, "spl_db", 300, [(0.0046, 0.012), (0.0121, 0.076), (0.07, 0.34), (0.022, 0.1)]),
    ("poc2", "POC2IMP.TXT", 1, 1, "z_ohm", 200, [(0.012, 0.069), (0.00022, 0.0006), (0.0019, 0.0046), (0.0024, 0.0044)]),
    ("poc2", "POC2XC.TXT", 1, 1e3, "peak_mm", 300, [(0.00032, 0.0005), (0.00005, 0.00015)]),
    ("poc3", "POC3SP.FRD", 1, 1, "spl_db", 600, [(0.0027, 0.0105), (0.068, 0.44), (0.1, 0.5), (0.025, 0.122)]),
    ("poc3", "POC3IMP.ZMA", 1, 1, "z_ohm", 600, [(0.0046, 0.04), (0.0032, 0.026), (0.00075, 0.0019), (0.0011, 0.0021)]),
    ("poc3", "POC3XCR.TXT", 1, 1e3, "peak_mm", 600, [(0.00045, 0.0015), (0.00027, 0.0009)]),
    ("poc3", "POC3SP.FRD", 2, 1, "spl_deg", 600, [(0.022, 0.11), (0.56, 3.8), (0.92, 4.5), (0.37, 2.2)]),
    ("poc3", "POC3XCR.TXT", 2, 1, "excursion_deg", 600, [(0.022, 0.11), (0.069, 0.16), (0.053, 0.165), (0.029, 0.14)]),
]


@lru_cache
def at_akabaks_frequencies(case, steps):
    f = np.geomspace(20, 20000, steps + 1)
    result = simulate(case, AKABAK, f)
    # AKABAK's phase holds no flight over the 1 m, and its excursion has the opposite sign.
    pressure = result.pressure_rms_pa("spl_total") * np.exp(2j * np.pi * f / AKABAK["sound_speed"])
    return np.log(f), {
        "spl_db": result.series["spl_total"], "z_ohm": result.zin_mag_ohm, "peak_mm": result.cone_excursion_peak_mm,
        "spl_deg": np.angle(pressure, deg=True), "excursion_deg": np.angle(-result.cone_displacement_m, deg=True),
    }


def errors_as_exported(case, file, column, factor, quantity, steps):
    f, reference = read_table(ROOT / case / file, column)
    own, curves = at_akabaks_frequencies(case, steps)
    return f, np.abs(np.interp(np.log(f), own, curves[quantity]) - factor * reference)


@pytest.mark.parametrize("case, file, column, factor, quantity, steps, limits", DIAGRAMS)
def test_akabak_at_its_own_frequencies(case, file, column, factor, quantity, steps, limits):
    f, error = errors_as_exported(case, file, column, factor, quantity, steps)
    for (f_lo, f_hi), (mean, largest) in zip(BANDS, limits):
        here = error[(f >= f_lo) & (f <= f_hi)]
        print(f"{case} {quantity} {f_lo}-{f_hi} Hz: mean {here.mean():.5f} (limit {mean}), largest {here.max():.5f} ({largest})")
        assert here.mean() < mean
        assert here.max() < largest


@pytest.mark.parametrize("case, file, column, factor, quantity, steps, limits", DIAGRAMS)
def test_one_step_more_or_less_does_not_fit(case, file, column, factor, quantity, steps, limits):
    """So the number of steps is a fact about the export, not a way to make errors small."""
    f, error = errors_as_exported(case, file, column, factor, quantity, steps)
    for other in (steps - 1, steps + 1):
        off = errors_as_exported(case, file, column, factor, quantity, other)[1]
        print(f"{case} {quantity}: RMS {np.sqrt(np.mean(error**2)):.5f} with {steps} steps, {np.sqrt(np.mean(off**2)):.5f} with {other}")
        assert np.mean(error**2) < 0.75 * np.mean(off**2)
