"""Against Hornresp in its own air (344 m/s, 1.205 kg/m3), with lines too fine to matter.

Nothing is left to differ then, so the limits are far below those of ``test_reference_programs.py``.
Three things are needed for it:

- Hornresp has a chamber as a lumped volume (resonances masked).
- Its SPL is no pressure at a point. Each source counts with the pressure that spreads its power
  evenly over the half space, and with the phase of its flow; ``hornresp_spl_db`` does the same.
- Its lines have no steps: 16 times the segments of the POC models.

``reference/hornresp`` holds six more cases, defined before Hornresp was run on them: ``inputs.csv``
is what to enter there, ``model.yaml`` the same for us. ``export.txt`` and ``record.txt`` must come
from Hornresp. For the two blind cases the numbers in ``predictions`` are compared, not a new run.
Files in ``predictions`` are ours, no reference, and stay as committed.
"""

import csv
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.special import j1, struve

from os_lem import run_simulation
from test_reference_programs import read_table

ROOT = Path(__file__).parent
CASES = ROOT / "reference" / "hornresp"
C, RHO = 344.0, 1.205
AIR = {"sound_speed": C, "density": RHO}
SPL, IMPEDANCE, EXCURSION = 4, 5, 6  # columns of a Hornresp export
# Hornresp's own frequencies: 161 per decade from 10 Hz, and 20 kHz.
FREQUENCIES = np.append(10 * 10 ** (np.arange(532) / 161), 20000.0)

NOT_BLIND = ["closed_box", "bass_reflex", "transmission_line", "exponential_horn"]
BLIND = ["back_loaded_horn", "tapped_horn"]


def piston(f, area):
    """Radiation impedance in an infinite baffle, Pa s/m3."""
    x = 4 * np.pi * f / C * np.sqrt(area / np.pi)
    return RHO * C / area * (1 - 2 * j1(x) / x + 2j * struve(1, x) / x)


def hornresp_spl_db(f, sources):
    """``sources``: area (m2) and flow (m3/s) of each radiator, at 1 m in half space."""
    total = sum(flow * np.sqrt(piston(f, area).real * RHO * C / (2 * np.pi)) for area, flow in sources)
    return 20 * np.log10(np.abs(total) / 20e-6)


def simulate(model, f):
    """Impedance (ohm), peak excursion (mm), Hornresp's SPL and ours on the axis (dB)."""
    cones = {e["id"]: float(e["area"].split()[0]) * 1e-4 for e in model["elements"] if e["type"] == "radiator"}
    model = {**model, "observations": [o for o in model["observations"] if o["type"] != "element_volume_velocity"] + [
        {"id": f"flow_{name}", "type": "element_volume_velocity", "target": name} for name in cones]}
    result = run_simulation(model, f)
    spl = hornresp_spl_db(f, [(area, result.series[f"flow_{name}"]) for name, area in cones.items()])
    return result.zin_complex_ohm, result.cone_excursion_peak_mm, spl, result.series["spl_total"]


def poc_in_hornresp_air(case):
    model = yaml.safe_load((ROOT / "reference" / case / "model.yaml").read_text())
    model["air"] = AIR
    for element in model["elements"]:
        if "segments" in element:
            element["segments"] *= 16
    if case == "poc3":  # 600 cm3 at the throat: a tube in the model, a volume in Hornresp
        model["elements"] = [e for e in model["elements"] if e["id"] != "throat_chamber"]
        next(e for e in model["elements"] if e["id"] == "horn_seg1")["node_a"] = "rear"
        model["elements"].append({"id": "throat_chamber", "type": "volume", "node": "rear", "value": "600 cm3"})
    return model


@pytest.mark.parametrize("case, file", [("poc2", "poc2.txt"), ("poc3", "poc3_hr_all.txt")])
def test_poc_equals_hornresp_from_10_hz_to_20_khz(case, file):
    f, impedance = read_table(ROOT / "reference" / case / file, IMPEDANCE)
    excursion, spl = (read_table(ROOT / "reference" / case / file, column)[1] for column in (EXCURSION, SPL))
    np.testing.assert_allclose(f, FREQUENCIES, atol=1e-6)
    ours_z, ours_x, ours_spl, on_axis = simulate(poc_in_hornresp_air(case), f)
    bass = f < 200
    print(case, "largest: %.6f ohm, %.6f mm, %.5f dB; on axis, mean below 200 Hz: %.3f dB" % (
        np.abs(np.abs(ours_z) - impedance).max(), np.abs(ours_x - excursion).max(), np.abs(ours_spl - spl).max(),
        np.abs(on_axis - spl)[bass].mean()))
    np.testing.assert_allclose(np.abs(ours_z), impedance, rtol=0, atol=0.005)
    np.testing.assert_allclose(ours_x, excursion, rtol=0, atol=0.001)
    np.testing.assert_allclose(ours_spl, spl, rtol=0, atol=0.005)
    assert np.abs(on_axis - spl)[bass].mean() < 0.1


def hornresp_inputs(case):
    with (CASES / "inputs.csv").open(newline="") as file:
        return {row["Hornresp field"]: row[case] for row in csv.DictReader(file)}


def line_matrix(f, kind, area_a, area_b, length):
    """Pressure and flow at a from those at b, exact solution of Webster's equation; shape (2, 2, frequencies)."""
    k = 2 * np.pi * f / C

    def waves(x):
        """Pressure and its slope for a wave in either direction."""
        if kind == "Exp":
            half = np.log(area_b / area_a) / length / 2
            exponents = [-half - 1j * s * np.sqrt(k**2 - half**2 + 0j) for s in (1, -1)]
            return [(np.exp(e * x), e * np.exp(e * x)) for e in exponents]
        spread = (np.sqrt(area_b / area_a) - 1) / length  # radius over that at a: 1 + spread x
        radius = 1 + spread * x
        return [(np.exp(-1j * s * k * x) / radius, (-1j * s * k - spread / radius) * np.exp(-1j * s * k * x) / radius)
                for s in (1, -1)]

    def state(x, area):
        (p1, d1), (p2, d2) = waves(x)
        flow = -area / (2j * np.pi * f * RHO)
        return np.moveaxis(np.array([[p1, p2], [flow * d1, flow * d2]]), -1, 0)

    return np.moveaxis(state(0.0, area_a) @ np.linalg.inv(state(length, area_b)), 0, -1)


def exact(case, f):
    """The circuit that Hornresp's inputs stand for, without our solver: impedance, excursion, SPL."""
    raw = hornresp_inputs(case)
    si = {"cm2": 1e-4, "cm3": 1e-6, "cm": 1e-2, "l": 1e-3, "g": 1e-3, "mH": 1e-3}
    with (CASES / "inputs.csv").open(newline="") as file:
        units = {row["Hornresp field"]: row["Unit"] for row in csv.DictReader(file)}
    v = {name: float(raw[name]) * si.get(unit, 1.0) for name, unit in units.items() if unit}
    s, sd = 2j * np.pi * f, v["Sd"]
    stiffness = RHO * C**2
    lines = [line_matrix(f, raw[f"L{i}{i + 1} type"], v[f"S{i}"], v[f"S{i + 1}"], v[f"L{i}{i + 1}"])
             for i in (1, 2, 3) if v[f"L{i}{i + 1}"] > 0]
    areas = [v[f"S{i}"] for i in (1, 2, 3, 4) if v[f"S{i}"] > 0]

    def into(line, load):
        """Impedance at a, and flow at b per flow at a."""
        (a, b), (c, d) = line
        return (a * load + b) / (c * load + d), 1 / (c * load + d)

    if raw["Nd"] == "1 TH":
        (a, _), (c, _) = line_matrix(f, raw["L12 type"], v["S2"], v["S1"], v["L12"])
        (a2, b2), (_, d2) = lines[1]
        mouth, passed = into(lines[2], piston(f, v["S4"]))
        # Flow balance at both taps, for a cone flow of 1 into the first and out of the second.
        balance = np.moveaxis(np.array([[c / a + d2 / b2, -1 / b2], [-1 / b2, a2 / b2 + 1 / mouth]]), -1, 0)
        p = np.linalg.solve(balance, np.array([1.0, -1.0])[:, None])[..., 0]
        load, flows = p[:, 0] - p[:, 1], [(v["S4"], p[:, 1] / mouth * passed)]
    else:
        flows, one_side = [], piston(f, sd)
        if lines:
            impedance, passed = piston(f, areas[-1]), 1.0
            for line in reversed(lines):
                impedance, through = into(line, impedance)
                passed = passed * through
            one_side = 1 / (s * v["Vtc"] / stiffness + 1 / impedance)
            flows.append((areas[-1], passed * one_side / impedance))
        if v["Vrc"] > 0:
            other_side = stiffness / (s * v["Vrc"])
            flows = flows or [(sd, 1.0)]
        else:
            other_side = piston(f, sd)
            flows.append((sd, -1.0))
        load = one_side + other_side
    mechanical = v["Rms"] + s * v["Mmd"] + 1 / (s * v["Cms"]) + sd**2 * load
    z = v["Re"] + v["Rg"] + s * v["Le"] + v["Bl"] ** 2 / mechanical
    velocity = v["Eg"] / z * v["Bl"] / mechanical
    spl = hornresp_spl_db(f, [(area, flow * sd * velocity) for area, flow in flows])
    return z, np.sqrt(2) * 1e3 * np.abs(velocity / s), spl


def case_model(case):
    return yaml.safe_load((CASES / case / "model.yaml").read_text())


def read_prediction(case):
    """Frequency, impedance magnitude, peak excursion, Hornresp's SPL."""
    rows = np.loadtxt(ROOT / "predictions" / f"{case}.csv", delimiter=",", skiprows=3)
    return rows[:, [0, 1, 3, 4]].T


@pytest.mark.parametrize("case", NOT_BLIND + BLIND)
def test_model_equals_the_exact_solution_of_the_hornresp_inputs(case):
    """The two files of a case say the same, and our steps in the lines do not matter."""
    result = simulate(case_model(case), FREQUENCIES)
    z, excursion, spl = exact(case, FREQUENCIES)
    np.testing.assert_allclose(result[0], z, rtol=0, atol=0.0005)
    np.testing.assert_allclose(result[1], excursion, rtol=0, atol=1e-5)
    assert np.abs(result[2] - spl).mean() < 0.0005
    assert run_simulation(case_model(case), FREQUENCIES).warnings == ()


@pytest.mark.parametrize("case", BLIND)
def test_prediction_equals_the_exact_solution(case):
    f, impedance, excursion, spl = read_prediction(case)
    np.testing.assert_allclose(f, FREQUENCIES, atol=1e-6)
    z, exact_excursion, exact_spl = exact(case, FREQUENCIES)
    np.testing.assert_allclose(impedance, np.abs(z), rtol=0, atol=0.0005)
    np.testing.assert_allclose(excursion, exact_excursion, rtol=0, atol=1e-5)
    assert np.abs(spl - exact_spl).mean() < 0.0005


def waiting_for(file, cases):
    return [pytest.param(case, marks=pytest.mark.skipif(
        not (CASES / case / file).exists(), reason=f"waiting for {case}/{file} from Hornresp")) for case in cases]


@pytest.mark.parametrize("case", waiting_for("export.txt", NOT_BLIND + BLIND))
def test_hornresp_case(case):
    """Limits set on 2026-12-30, before Hornresp was run on any of the six."""
    f, impedance = read_table(CASES / case / "export.txt", IMPEDANCE)
    excursion, spl = (read_table(CASES / case / "export.txt", column)[1] for column in (EXCURSION, SPL))
    np.testing.assert_allclose(f, FREQUENCIES, atol=1e-6)
    if case in BLIND:
        _, ours_z, ours_x, ours_spl = read_prediction(case)
    else:
        ours_z, ours_x, ours_spl, _ = simulate(case_model(case), f)
    print(case, "largest: %.6f ohm, %.6f mm; SPL mean %.5f dB" % (
        np.abs(np.abs(ours_z) - impedance).max(), np.abs(ours_x - excursion).max(), np.abs(ours_spl - spl).mean()))
    np.testing.assert_allclose(np.abs(ours_z), impedance, rtol=0, atol=0.005)
    np.testing.assert_allclose(ours_x, excursion, rtol=0, atol=0.001)
    assert np.abs(ours_spl - spl).mean() < 0.01


def read_record(path):
    """A Hornresp record as {field: text}. The line of a segment's length is named after its type."""
    record, length = {}, None
    for line in path.read_text(encoding="latin1").splitlines():
        name, equals, value = (part.strip() for part in line.partition("="))
        if not equals:
            continue
        if name in ("Con", "Exp", "Par"):
            length = name, value
        elif name in ("F12", "F23", "F34", "F45") and length:
            record[f"L{name[1:]} type"], record[f"L{name[1:]}"] = length
            length = None
        record.setdefault(name, value)
    return record


def differences_from(record, inputs):
    """Fields of ``inputs`` that ``record`` has otherwise. The type of a segment without length does not matter."""
    wrong = []
    for name, wanted in inputs.items():
        if name == "Nd":
            same = ("TH" in record) == (wanted == "1 TH") and "OD" not in record
        elif name.endswith("type"):
            same = float(inputs[name[:3]]) == 0 or record.get(name) == wanted
        elif name == "Ang":
            same = record.get(name) == wanted
        else:
            same = name in record and float(record[name]) == float(wanted)
        if not same:
            wrong.append((name, record.get(name), wanted))
    return wrong


def test_a_record_is_read_as_hornresp_writes_it():
    record = read_record(ROOT / "reference" / "poc2" / "poc2_hornresp.txt")
    as_entered = {"Ang": "2.0 x Pi", "S1": "455", "L12 type": "Con", "L12": "33.1", "S2": "393.71", "L23 type": "Con",
                  "L23": "129.9", "S3": "196", "L34 type": "Exp", "L34": "0", "Cms": "6.22E-04", "Vtc": "0"}
    assert differences_from(record, as_entered) == []
    assert [d[0] for d in differences_from(record, {**as_entered, "L23": "129.8", "L12 type": "Exp", "Nd": "1 TH"})] == [
        "L12 type", "L23", "Nd"]


@pytest.mark.parametrize("case", waiting_for("record.txt", NOT_BLIND + BLIND))
def test_hornresp_was_given_the_inputs_of_the_case(case):
    assert differences_from(read_record(CASES / case / "record.txt"), hornresp_inputs(case)) == []
