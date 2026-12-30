"""The moving mass of the driver, and a closed box in absolute values.

Expected values: Small's closed-box formulas, the exact circuit with the baffled piston's
integral written out here, and the bare masses and resonances printed by Hornresp.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import special

from os_lem import run_simulation, write_bundle
from os_lem.constants import C0, RHO0
from os_lem.driver import normalize_driver
from os_lem.errors import SchemaError, ValidationError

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
    ({**EXPLICIT, "Mms_with_air": MASS}, MASS - AIR),
    ({**EXPLICIT, "Mmd": 9.0e-3}, 9.0e-3),
], ids=["Fs and Vas", "Fs, Vas and Mmd", "Mms_with_air", "Mmd"])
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
    driver, _ = normalize_driver({**raw, "Mms_with_air": total})
    assert driver.Mmd == pytest.approx(printed, rel=5e-4)


def test_mass_that_is_all_air_is_refused():
    with pytest.raises(ValidationError, match="Fs and Vas.*air"):
        normalize_driver({**CLASSIC, "Vas": 10.0})
    with pytest.raises(ValidationError, match="Mms_with_air.*air"):
        normalize_driver({**EXPLICIT, "Mms_with_air": 0.99 * AIR})
    assert normalize_driver({**EXPLICIT, "Mms_with_air": 1.01 * AIR})[0].Mmd == pytest.approx(0.01 * AIR)


@pytest.mark.parametrize("mass", [{}, {"Mms_with_air": 0.01, "Mmd": 0.009}])
def test_mass_is_given_once(mass):
    with pytest.raises(ValidationError, match="Mmd .bare.*Mms_with_air"):
        normalize_driver({**EXPLICIT, **mass})


@pytest.mark.parametrize("bad", [0.0, -0.01, float("nan"), float("inf")])
@pytest.mark.parametrize("driver", [CLASSIC, EXPLICIT])
def test_bare_mass_must_be_a_positive_number(driver, bad):
    with pytest.raises(ValidationError, match="Mmd"):
        normalize_driver({**driver, "Mmd": bad})


def test_mixed_data_compares_the_mass_with_its_air():
    mixed = {**CLASSIC, "Bl": BL, "Cms": CMS, "Rms": RMS}
    driver, warnings = normalize_driver({**mixed, "Mms_with_air": MASS})
    assert driver.Mmd == pytest.approx(MASS - AIR)
    assert len(warnings) == 1
    with pytest.raises(ValidationError, match="Mms_with_air"):
        normalize_driver({**mixed, "Mms_with_air": MASS - AIR})


def test_bare_mass_far_from_fs_is_reported():
    assert normalize_driver({**CLASSIC, "Mmd": MASS - AIR})[1] == []
    driver, warnings = normalize_driver({**CLASSIC, "Mmd": 0.7 * MASS})
    assert driver.Mmd == 0.7 * MASS
    assert "Mmd is used" in warnings[0]


# A light 15 inch cone, where the air counts: bare mass, compliance, losses and motor known.
BIG = {"Mmd": 0.060, "Cms": 1.5e-4, "Rms": 1.5, "Bl": 18.0, "Re": 5.5, "Sd": 0.085}


def _measured_in_a_baffle(big):
    """Fs, Qes, Qms as Small reads them off the impedance curve, here of the exact circuit of a
    driver in a large baffle: both sides radiate like a baffled piston. Le is 0."""
    f = np.arange(20.0, 90.0, 0.001)
    s = 2j * np.pi * f
    x = 4 * np.pi * f / C0 * np.sqrt(big["Sd"] / np.pi)
    resistance, reactance = 1 - 2 * special.j1(x) / x, 2 * special.struve(1, x) / x
    air = 2 * RHO0 * C0 * big["Sd"] * (resistance + 1j * reactance)
    z = abs(big["Re"] + big["Bl"] ** 2 / (big["Rms"] + s * big["Mmd"] + 1 / (s * big["Cms"]) + air))
    top = z.argmax()
    ratio = z[top] / big["Re"]
    level = big["Re"] * np.sqrt(ratio)
    width = np.interp(-level, -z[top:], f[top:]) - np.interp(level, z[:top], f[:top])
    q_ms = f[top] * np.sqrt(ratio) / width
    return {"Fs": f[top], "Qms": q_ms, "Qes": q_ms / (ratio - 1)}


def test_driver_measured_in_a_baffle():
    """Mmd and Rms beside Fs, Q and Vas give back the driver; without them the air is wrong twice."""
    raw = {**COMMON, "model": "ts_classic", "Re": BIG["Re"], "Sd": BIG["Sd"], **_measured_in_a_baffle(BIG),
           "Vas": BIG["Cms"] * RHO0 * C0**2 * BIG["Sd"] ** 2}
    driver, warnings = normalize_driver({**raw, "Mmd": "60 g", "Rms": "1.5 kg/s"})
    assert warnings == []
    assert (driver.Mmd, driver.Rms) == (pytest.approx(0.060), 1.5)
    assert driver.Cms == pytest.approx(BIG["Cms"], rel=1e-12)
    assert driver.Bl == pytest.approx(BIG["Bl"], rel=2e-3)

    alone, _ = normalize_driver(raw)
    air = 8 / 3 * RHO0 * (BIG["Sd"] / np.pi) ** 1.5
    print(alone.Mmd, alone.Rms, driver.Bl)
    assert alone.Mmd == pytest.approx(0.060 + air, rel=0.01)  # 24 % too heavy
    assert alone.Rms > 1.3 * BIG["Rms"]


def test_rms_beside_ts_values_needs_mmd_and_is_compared_with_qms():
    with pytest.raises(ValidationError, match="Rms in ts_classic needs Mmd"):
        normalize_driver({**CLASSIC, "Rms": RMS})
    bare = {**CLASSIC, "Mmd": MASS - AIR}
    assert normalize_driver({**bare, "Rms": RMS})[1] == []
    driver, warnings = normalize_driver({**bare, "Rms": 2 * RMS})
    assert driver.Rms == 2 * RMS
    assert len(warnings) == 1 and "Rms is used" in warnings[0]


def test_file_from_before_the_meaning_of_mms_changed():
    """The real POC2 model as it stood until 2026-12-30, with Hornresp's bare mass under Mms."""
    tests = Path(__file__).parent
    old = yaml.safe_load((tests / "old_files/poc2_before_2026_12_30.yaml").read_text())
    with pytest.raises(ValidationError, match="'Mms' is not accepted.*Mmd .*Mms_with_air"):
        run_simulation(old, [100.0])
    old["driver"]["Mmd"] = old["driver"].pop("Mms")
    assert old == yaml.safe_load((tests / "reference/poc2/model.yaml").read_text())
    with pytest.raises(ValidationError, match="'Mms' is not accepted"):
        normalize_driver({**CLASSIC, "Bl": BL, "Cms": CMS, "Rms": RMS, "Mms": MASS})


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), "1 kg s"])
@pytest.mark.parametrize("model, key", [
    (model, key) for model, own in ((CLASSIC, ["Fs", "Qes", "Qms", "Vas"]), ({**EXPLICIT, "Mmd": 0.009}, ["Bl", "Cms", "Rms"]))
    for key in ["Re", "Le", "Sd", "source_voltage_rms", *own]
])
def test_every_driver_value_is_checked_alike(model, key, bad):
    with pytest.raises((ValidationError, SchemaError), match=f"driver.{key}"):
        normalize_driver({**model, key: bad})


@pytest.mark.parametrize("model", [CLASSIC, {**EXPLICIT, "Mmd": 0.009}])
def test_series_resistance_and_voltage(model):
    for bad in (-1.0, float("nan"), "1 H"):
        with pytest.raises((ValidationError, SchemaError), match="series_resistance_ohm"):
            normalize_driver({**model, "series_resistance_ohm": bad})
    with pytest.raises(ValidationError, match="not both"):
        normalize_driver({**model, "source_voltage": 1.0})


def test_summary_holds_the_bare_mass_used_and_the_commit(tmp_path):
    write_bundle(closed_box(CLASSIC, np.array([50.0, 60.0])), tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["driver_used"]["Mmd_bare_kg"] == pytest.approx(MASS - AIR)
    assert summary["driver_used"]["Bl_N_per_A"] == pytest.approx(BL)
    assert summary["os_lem_version"]
    head = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0:
        assert summary["os_lem_source"]["commit"] == head.stdout.strip()
        assert isinstance(summary["os_lem_source"]["changed_since"], bool)
