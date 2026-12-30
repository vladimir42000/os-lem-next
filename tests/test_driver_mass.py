"""The moving mass of the driver, and a closed box in absolute values.

Expected values: Small's closed-box formulas, the exact circuit with the baffled piston's
integral written out here, and the bare masses and resonances printed by Hornresp.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from os_lem import run_simulation
from os_lem.constants import C0, RHO0
from os_lem.driver import normalize_driver
from os_lem.errors import ValidationError

RE, LE, FS, QES, QMS, VAS, SD, VOLTAGE = 5.8, 0.35e-3, 34.0, 0.42, 4.1, 0.055, 0.0132, 2.83
BOX, DISTANCE = 0.018, 1.0
AIR = 8 / 3 * RHO0 * (SD / np.pi) ** 1.5  # free air, both sides
CMS = VAS / (RHO0 * C0**2 * SD**2)
MASS = 1 / ((2 * np.pi * FS) ** 2 * CMS)  # with the air
RMS = 2 * np.pi * FS * MASS / QMS
BL = np.sqrt(2 * np.pi * FS * MASS * RE / QES)

COMMON = {"id": "d", "Re": RE, "Le": LE, "Sd": SD, "source_voltage_rms": VOLTAGE,
          "node_front": "front", "node_rear": "rear"}
CLASSIC = {**COMMON, "model": "ts_classic", "Fs": FS, "Qes": QES, "Qms": QMS, "Vas": VAS}
EXPLICIT = {**COMMON, "model": "em_explicit", "Bl": BL, "Cms": CMS, "Rms": RMS}


def closed_box(driver, f):
    return run_simulation({
        "driver": driver,
        "elements": [
            {"id": "cone", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": SD},
            {"id": "box", "type": "volume", "node": "rear", "value": BOX},
        ],
        "observations": [
            {"id": "z", "type": "input_impedance", "target": "d"},
            {"id": "x", "type": "cone_displacement", "target": "d"},
            {"id": "spl", "type": "spl", "target": "cone", "distance": DISTANCE},
        ],
    }, f)


def baffled_piston(f):
    """Mechanical impedance of the air in front, N s/m, from Rayleigh's integral."""
    x = 4 * np.pi * f[:, None] / C0 * np.sqrt(SD / np.pi)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    t = np.pi / 4 * (nodes + 1)
    integral = np.pi / 4 * (np.cos(t) ** 2 * np.exp(1j * x * np.sin(t))) @ weights
    return RHO0 * C0 * SD * (1 - 4 / np.pi * np.conj(integral))


def exact_closed_box(f, bare_mass):
    s = 2j * np.pi * f
    mechanical = RMS + s * bare_mass + 1 / (s * CMS) + SD**2 * RHO0 * C0**2 / (s * BOX) + baffled_piston(f)
    impedance = RE + s * LE + BL**2 / mechanical
    velocity = BL * VOLTAGE / impedance / mechanical
    pressure = s * RHO0 * SD * velocity * np.exp(-s / C0 * DISTANCE) / (2 * np.pi * DISTANCE)
    return impedance, velocity / s, pressure


@pytest.mark.parametrize("driver, bare_mass", [
    (CLASSIC, MASS - AIR),
    ({**CLASSIC, "Mmd": 9.0e-3}, 9.0e-3),
    ({**EXPLICIT, "Mms": MASS}, MASS - AIR),
    ({**EXPLICIT, "Mmd": 9.0e-3}, 9.0e-3),
], ids=["Fs and Vas", "Fs, Vas and Mmd", "Mms", "Mmd"])
def test_closed_box_equals_the_exact_circuit(driver, bare_mass):
    """Impedance, excursion and SPL in absolute value and phase, up to ka = 6."""
    f = np.geomspace(5, 5000, 200)
    result = closed_box(driver, f)
    impedance, displacement, pressure = exact_closed_box(f, bare_mass)
    np.testing.assert_allclose(result.zin_complex_ohm, impedance, rtol=1e-9)
    np.testing.assert_allclose(result.cone_excursion_peak_mm, np.sqrt(2) * 1e3 * abs(displacement), rtol=1e-9)
    np.testing.assert_allclose(result.series["x"], displacement, rtol=1e-9)
    np.testing.assert_allclose(result.pressure_rms_pa("spl"), pressure, rtol=1e-9)
    np.testing.assert_allclose(result.series["spl"], 20 * np.log10(abs(pressure) / 20e-6), atol=1e-8)


def test_closed_box_resonance_and_q_follow_small():
    """fc = Fs sqrt(1 + Vas/Vb), likewise Q. Exact here but for the radiation resistance: the air
    in front of a baffled cone weighs what the air on both sides of a free one weighs."""
    f = np.arange(40.0, 110.0, 0.02)
    motional = abs(closed_box(CLASSIC, f).zin_complex_ohm - RE - 2j * np.pi * f * LE)
    peak = motional.max()
    top = motional.argmax()
    f_c = f[top]
    lower = np.interp(peak / np.sqrt(2), motional[:top], f[:top])
    upper = np.interp(-peak / np.sqrt(2), -motional[top:], f[top:])
    q_mc = f_c / (upper - lower)
    q_tc = q_mc * RE / (RE + peak)
    rise = np.sqrt(1 + VAS / BOX)
    print(f_c, FS * rise, q_mc, QMS * rise, q_tc, QES * QMS / (QES + QMS) * rise)
    assert f_c == pytest.approx(FS * rise, rel=1e-3)  # 68.5 Hz
    assert q_tc == pytest.approx(QES * QMS / (QES + QMS) * rise, rel=5e-3)  # 0.77
    k_a = 2 * np.pi * f_c / C0 * np.sqrt(SD / np.pi)
    radiation = RHO0 * C0 * SD * k_a**2 / 2
    assert q_mc == pytest.approx(2 * np.pi * f_c * MASS / (RMS + radiation), rel=2e-3)


@pytest.mark.parametrize("case, fs_hz", [("poc2", 50.31), ("poc3", 149.70)])
def test_bare_mass_agrees_with_hornresp(case, fs_hz):
    """Hornresp prints Mmd, and in its AKABAK export the fs that it computed from it."""
    folder = Path(__file__).parent / "reference" / case
    assert f"fs={fs_hz:.2f}Hz" in (folder / f"{case}.aks").read_text(encoding="latin1")
    raw = yaml.safe_load((folder / "model.yaml").read_text())["driver"]
    printed = raw.pop("Mmd")
    total = 1 / ((2 * np.pi * fs_hz) ** 2 * raw["Cms"])
    driver, _ = normalize_driver({**raw, "Mms": total})
    assert driver.Mmd == pytest.approx(printed, rel=5e-4)


def test_mass_that_is_all_air_is_refused():
    with pytest.raises(ValidationError, match="Fs and Vas.*air"):
        normalize_driver({**CLASSIC, "Vas": 10.0})
    with pytest.raises(ValidationError, match="Mms.*air"):
        normalize_driver({**EXPLICIT, "Mms": 0.99 * AIR})
    assert normalize_driver({**EXPLICIT, "Mms": 1.01 * AIR})[0].Mmd == pytest.approx(0.01 * AIR)


@pytest.mark.parametrize("mass", [{}, {"Mms": 0.01, "Mmd": 0.009}])
def test_mass_is_given_once(mass):
    with pytest.raises(ValidationError, match="Mmd .bare. or Mms"):
        normalize_driver({**EXPLICIT, **mass})


@pytest.mark.parametrize("bad", [0.0, -0.01, float("nan"), float("inf")])
@pytest.mark.parametrize("driver", [CLASSIC, EXPLICIT])
def test_bare_mass_must_be_a_positive_number(driver, bad):
    with pytest.raises(ValidationError, match="Mmd"):
        normalize_driver({**driver, "Mmd": bad})


def test_mixed_data_compares_the_mass_with_its_air():
    mixed = {**CLASSIC, "Bl": BL, "Cms": CMS, "Rms": RMS}
    driver, warnings = normalize_driver({**mixed, "Mms": MASS})
    assert driver.Mmd == pytest.approx(MASS - AIR)
    assert len(warnings) == 1
    with pytest.raises(ValidationError, match="Mms"):
        normalize_driver({**mixed, "Mms": MASS - AIR})


def test_bare_mass_far_from_fs_is_reported():
    assert normalize_driver({**CLASSIC, "Mmd": MASS - AIR})[1] == []
    driver, warnings = normalize_driver({**CLASSIC, "Mmd": 0.7 * MASS})
    assert driver.Mmd == 0.7 * MASS
    assert "Mmd is used" in warnings[0]
