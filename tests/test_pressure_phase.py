"""Every pressure carries its time of flight. Expected values come from closed
forms, from geometry or from Hornresp, not from the code under test."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.special import j1, struve

from os_lem import read_response, run_simulation, write_bundle
from os_lem.constants import C0, RHO0

REFERENCE = Path(__file__).parent / "reference"
PISTON_RADIUS = 0.03
PISTON = {"id": "a", "type": "radiator", "node": "front", "model": "infinite_baffle_piston",
          "area": np.pi * PISTON_RADIUS**2}
# A horn of no length in a baffle is the same piston, with a computed field.
HORN = {"id": "h", "type": "round_horn", "node": "front", "profile": [(0.0, PISTON_RADIUS)]}
SILENT = {"id": "silent", "type": "radiator", "node": "front", "model": "unflanged_piston", "area": 1e-20}


def _run(frequencies, elements, *observations):
    return run_simulation({
        "driver": {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 1e-3,
                   "Cms": 5e-5, "Rms": 0.5, "Sd": 15e-4, "node_front": "front", "node_rear": "rear"},
        "elements": [*elements, {"id": "v", "type": "volume", "node": "rear", "value": 1e-3}],
        "observations": list(observations),
    }, frequencies)


def _spl(id_, target, distance, **more):
    return {"id": id_, "type": "spl", "target": target, "distance": distance, **more}


def _sum(id_, **distances):
    return {"id": id_, "type": "spl_sum", "terms": [{"target": t, "distance": d} for t, d in distances.items()]}


def _delay(id_, target):
    return {"id": id_, "type": "group_delay", "target": target}


def _wrapped_deg(difference):
    return (difference + 180) % 360 - 180


@pytest.mark.parametrize("element, distance, tolerance", [(PISTON, 100.0, 3e-4), (HORN, 1.0, 2e-3)],
                         ids=["radiator", "round_horn"])
def test_level_and_phase_of_a_baffled_piston_are_exact(element, distance, tolerance):
    """On its axis p = rho c u (exp(-jkr) - exp(-jk sqrt(r^2 + a^2))). The radiator is a far field."""
    f = np.array([50, 200, 1000, 3000, 6000.0])
    target = element["id"]
    result = _run(f, [element], _spl("p", target, distance),
                  {"id": "u", "type": "element_particle_velocity", "target": target})
    k = 2 * np.pi * f / C0
    exact = np.exp(-1j * k * distance) - np.exp(-1j * k * np.hypot(distance, PISTON_RADIUS))
    np.testing.assert_allclose(result.pressure_rms_pa("p") / (RHO0 * C0 * result.series["u"] * exact), 1, atol=tolerance)


@pytest.mark.parametrize("reference_m", [0.0, 1.3])
def test_adding_exported_curves_gives_the_sum(tmp_path, reference_m):
    f = np.array([40, 343.2, 1000, 5000.0])
    result = _run(f, [PISTON, HORN], _spl("near", "a", 1.0), _spl("far", "h", 1.5), _sum("both", a=1.0, h=1.5))
    write_bundle(result, tmp_path, phase_reference_distance_m=reference_m)
    near, far, both = (read_response(tmp_path / f"{n}.frd").pressure_rms_pa for n in ("near", "far", "both"))
    np.testing.assert_allclose(near + far, both, rtol=1e-9)


@pytest.mark.parametrize("target", ["a", "h"])
def test_a_silent_source_changes_nothing(target):
    """Wherever it is, nearer than the others too."""
    f = np.array([100, 1000, 5000.0])
    result = _run(f, [PISTON, HORN, SILENT], _spl("alone", target, 2.0),
                  _sum("with_near", **{target: 2.0, "silent": 0.5}), _sum("with_far", **{target: 2.0, "silent": 9.0}))
    for name in ("with_near", "with_far"):
        np.testing.assert_allclose(result.pressure_rms_pa(name), result.pressure_rms_pa("alone"), rtol=1e-6)


@pytest.mark.parametrize("target", ["a", "h"])
def test_moving_the_microphone_is_a_pure_delay(target):
    """3 m further away: phase -k 3 m, group delay + 3 m / c, also where the flight turns the
    phase by hundreds of turns between two frequencies."""
    f = np.arange(1000.0, 6001, 1000)
    near, far = 100.0, 103.0
    result = _run(f, [PISTON, HORN], _spl("near", target, near), _spl("far", target, far),
                  {"id": "gd_near", "type": "group_delay", "target": "near"},
                  {"id": "gd_far", "type": "group_delay", "target": "far"})
    ratio = result.pressure_rms_pa("far") / result.pressure_rms_pa("near")
    np.testing.assert_allclose(ratio, near / far * np.exp(-2j * np.pi * f / C0 * (far - near)), rtol=1e-4)
    np.testing.assert_allclose(result.series["gd_far"] - result.series["gd_near"], (far - near) / C0, atol=1e-8)
    # The driver of _run on two baffled pistons of the same size, as a closed-form circuit.
    def exact(w):
        k, sd = w / C0, 15e-4
        x = 2 * k * PISTON_RADIUS
        load = RHO0 * C0 / PISTON["area"] * (1 - 2 * j1(x) / x + 2j * struve(1, x) / x) / 2
        rear = RHO0 * C0**2 / (1j * w * 1e-3)
        mechanical = 0.5 + 1j * w * 1e-3 + 1 / (1j * w * 5e-5) + sd**2 * (load + rear)
        velocity = 8 / ((6 + 1j * w * 1e-4) * mechanical + 64)
        return velocity * load / (load * 2) * (1 - np.exp(-1j * k * (np.hypot(near, PISTON_RADIUS) - near)))

    w, step = 2 * np.pi * f, 1e-5
    expected = near / C0 - np.angle(exact(w * (1 + step)) / exact(w * (1 - step))) / (2 * step * w)
    np.testing.assert_allclose(result.series["gd_near"], expected, atol=2e-7)


@pytest.mark.parametrize("target", ["a", "h"])
def test_a_silent_source_does_not_change_the_group_delay(target):
    """2.5 m nearer, it once changed the delay by 7 ms with these steps."""
    f = np.arange(1000.0, 6001, 1000)
    result = _run(f, [PISTON, HORN, SILENT], _spl("alone", target, 3.0), _delay("gd_alone", "alone"),
                  _sum("both", **{target: 3.0, "silent": 0.5}), _delay("gd_both", "both"))
    np.testing.assert_allclose(result.series["gd_both"], result.series["gd_alone"], atol=1e-9)


@pytest.mark.parametrize("frequencies", [np.arange(1000.0, 6001, 1000), np.arange(1000.0, 1021, 1), np.array([1000.0])],
                         ids=["coarse", "dense", "single"])
def test_group_delay_of_two_paths(frequencies):
    """One source over r1 and r2: X = S (e1 + e2), e = exp(-jwt) / r. The paths add
    Re((t1 e1 + t2 e2) / (e1 + e2)) to the source's own delay."""
    result = _run(frequencies, [PISTON], _spl("one", "a", 1.0), _sum("near", a=1.0),
                  {"id": "both", "type": "spl_sum",
                   "terms": [{"target": "a", "distance": 1.0}, {"target": "a", "distance": 4.0}]},
                  _delay("gd_one", "one"), _delay("gd_both", "both"))
    t = np.array([1.0, 4.0]) / C0
    e = np.exp(-2j * np.pi * frequencies[:, None] * t) / [1.0, 4.0]
    paths = np.real(np.sum(t * e, axis=1) / np.sum(e, axis=1))
    np.testing.assert_allclose(result.series["gd_both"] - result.series["gd_one"], paths - 1 / C0, atol=1e-9)


def test_no_group_delay_where_the_pressure_is_zero(tmp_path):
    """1 m into 2pi and 2 m into pi have equal levels, so they cancel where 1 m is half a wave. Beside
    the zeros the delay is the mean of the two, 1.5 m, plus the source's own."""
    f = C0 / 2 * np.array([0.5, 1, 1 + 1e-6, 1.001, 2.2, 3])
    result = _run(f, [PISTON], _spl("one", "a", 1.0), _delay("gd_one", "one"), _delay("gd", "dips"),
                  {"id": "dips", "type": "spl_sum",
                   "terms": [{"target": "a", "distance": 1.0, "radiation_space": "2pi"},
                             {"target": "a", "distance": 2.0, "radiation_space": "pi"}]})
    null = np.array([False, True, False, False, False, True])
    np.testing.assert_array_equal(np.isnan(result.series["gd"]), null)
    np.testing.assert_allclose((result.series["gd"] - result.series["gd_one"])[~null], 0.5 / C0, atol=1e-8)
    assert any(w.startswith("gd: no group delay") and "171.6, 514.8 Hz" in w for w in result.warnings)
    write_bundle(result, tmp_path, phase_reference_distance_m=1)
    written = np.loadtxt(tmp_path / "gd.csv", delimiter=",", skiprows=1)[:, 1]
    np.testing.assert_allclose(written, result.series["gd"] - 1 / C0, rtol=1e-12)


def test_a_bundle_takes_one_distance_off_all_its_pressures_and_says_so(tmp_path):
    f = np.geomspace(100, 5000, 40)
    result = _run(f, [PISTON, HORN], _spl("a_1m", "a", 1.0), _spl("h_30", "h", 1.5, angle_deg=30),
                  _sum("both", a=1.0, h=1.5), {"id": "z", "type": "input_impedance", "target": "d"},
                  {"id": "gd_both", "type": "group_delay", "target": "both"},
                  {"id": "gd_z", "type": "group_delay", "target": "z"})
    write_bundle(result, tmp_path / "whole")
    write_bundle(result, tmp_path / "less", phase_reference_distance_m=1)
    for name in ("a_1m", "h_30", "both"):
        whole, less = (read_response(tmp_path / folder / f"{name}.frd") for folder in ("whole", "less"))
        np.testing.assert_array_equal(whole.magnitude, less.magnitude)
        np.testing.assert_allclose(whole.pressure_rms_pa, result.pressure_rms_pa(name), rtol=1e-9)
        np.testing.assert_allclose(_wrapped_deg(less.phase_deg - whole.phase_deg - 360 * f / C0), 0, atol=1e-8)
    for name, removed in (("gd_both", 1 / C0), ("gd_z", 0.0)):
        whole, less = (np.loadtxt(tmp_path / folder / f"{name}.csv", delimiter=",", skiprows=1)[:, 1]
                       for folder in ("whole", "less"))
        np.testing.assert_allclose(whole, result.series[name], rtol=1e-12)
        np.testing.assert_allclose(whole - less, removed, atol=1e-12)
    assert "phase: 1.0 m" in (tmp_path / "less/both.frd").read_text().splitlines()[0]

    summary = json.loads((tmp_path / "less/summary.json").read_text())
    assert summary["phase_reference_distance_m"] == 1.0 and summary["amplitudes"].startswith("RMS")
    assert summary["observations"]["h_30"]["sources"] == [
        {"target": "h", "distance_m": 1.5, "distance_from": "centre of the mouth", "angle_deg": 30.0,
         "mounting": "infinite baffle"}]
    assert [s["distance_m"] for s in summary["observations"]["both"]["sources"]] == [1.0, 1.5]
    assert "sources" not in summary["observations"]["z"]


@pytest.mark.parametrize("distance", [-1.0, np.nan, np.inf])
def test_a_reference_distance_that_is_no_distance_is_refused(tmp_path, distance):
    result = _run([100.0], [PISTON], _spl("p", "a", 1.0))
    with pytest.raises(ValueError, match="phase_reference_distance_m"):
        write_bundle(result, tmp_path / "out", phase_reference_distance_m=distance)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("case, file", [("poc2", "poc2.txt"), ("poc3", "poc3_hr_all.txt")])
def test_phase_agrees_with_hornresp(case, file):
    """Hornresp's combined phase (CPhase) holds no flight over 1 m and has the opposite polarity.
    Below 200 Hz, as for its SPL. Limit on the mean absolute difference."""
    rows = []
    for line in (REFERENCE / case / file).read_text(encoding="latin1").splitlines()[1:]:
        if line.strip():
            rows.append([float(word) for word in line.split()])
    f, phase = np.array(rows)[:, [0, 9]].T
    f, phase = f[f < 200], phase[f < 200]
    assert len(f) > 100
    result = run_simulation(yaml.safe_load((REFERENCE / case / "model.yaml").read_text()), f)
    ours = np.angle(-result.pressure_rms_pa("spl_total") * np.exp(2j * np.pi * f / C0), deg=True)
    assert np.mean(np.abs(_wrapped_deg(ours - phase))) < 1.0
