"""Against AKABAK 2.1 in the air it was set to, with lines too fine to matter.

The setting, 343.3 m/s and 1.1871 kg/m3 (``reference/akabak_air.png``), is AKABAK's own default and
not in its script files, which only ask for 344 and 1.205 in a comment. It was read after a fit to
the POC3 exports had given 343.3 to 343.4 and 1.187. ``test_reference_programs.py`` keeps the older
comparison in our default air.

Limits are about a tenth above the errors of 2026-12-30, or the older test's where that is lower. The
largest errors are at SPL dips, where ours are deeper, and at impedance peaks, where ours are higher:
unexplained. In our default air 0.12 dB too much everywhere hid part of the dips of POC3.
"""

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


def errors(case, file, factor, quantity, f_lo, f_hi, air):
    f, reference = read_table(ROOT / case / file, 1)
    band = (f >= f_lo) & (f <= f_hi)
    model = yaml.safe_load((ROOT / case / "model.yaml").read_text())
    model["air"] = air
    for element in model["elements"]:
        if "segments" in element:
            element["segments"] *= 16
    result = run_simulation(model, f[band])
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
