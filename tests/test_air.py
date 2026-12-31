"""Sound speed and density as inputs of a model.

Similarity: with c' = a c and rho' c' = b rho c, the same geometry gives the same waves at the
frequency a f, every acoustic impedance times b. If the driver's mechanical impedance grows by b
too, all results follow from those in the default air, exactly. One place that still used the
default air would break this, whatever the element. Absolute values: ``test_hornresp.py``.
"""

import copy
import json

import numpy as np
import pytest

from os_lem import run_simulation, write_bundle
from os_lem.constants import C0, RHO0, Air
from os_lem.driver import free_air_load_kg, normalize_driver
from os_lem.elements.radiator import radiator_impedance
from os_lem.elements.waveguide_1d import uniform_segment_admittance, uniform_segment_transfer
from os_lem.errors import SchemaError, ValidationError
from os_lem.parser import normalize_model
from os_lem.round_horn import RoundBody, solve_round_body

A, B = 1.07, 0.83
OTHER_AIR = {"sound_speed": A * C0, "density": B / A * RHO0}
F = np.array([60.0, 210.0, 700.0, 2300.0])

DRIVER = {"id": "drv", "model": "ts_classic", "Re": 6, "Le": 1e-4, "Fs": 50.0, "Qes": 0.4, "Qms": 4.0, "Vas": 0.03,
          "Sd": 0.013, "node_front": "front", "node_rear": "rear"}
ELEMENTS = [
    {"id": "chamber", "type": "volume", "node": "front", "value": 2e-4},
    {"id": "horn", "type": "round_horn", "node": "front", "outside": {"thickness": 0.005},
     "profile": {"shape": "le_cleach", "throat_radius": 0.02, "cutoff": 900.0, "t": 0.8}},
    {"id": "cone", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": 0.004},
    {"id": "port", "type": "duct", "node_a": "rear", "node_b": "end", "length": 0.05, "area": 0.002},
    {"id": "flanged", "type": "radiator", "node": "end", "model": "flanged_piston", "area": 0.002},
    {"id": "stuffed", "type": "waveguide_1d", "node_a": "rear", "node_b": "far", "length": 0.6, "area_start": 0.01,
     "area_end": 0.004, "profile": "exponential", "flow_resistivity": 3000.0, "loss": 0.02},
    {"id": "shaped", "type": "waveguide_1d", "node_a": "far", "node_b": "open",
     "profile": {"shape": "hyperbolic", "throat_radius": 0.03, "cutoff": 200.0, "t": 0.6, "length": 0.4}},
    {"id": "pipe_end", "type": "radiator", "node": "open", "model": "unflanged_piston", "area": 0.01},
]
OBSERVATIONS = [
    {"id": "z", "type": "input_impedance", "target": "drv"},
    {"id": "v", "type": "cone_velocity", "target": "drv"},
    {"id": "p", "type": "node_pressure", "target": "far"},
    {"id": "q_port", "type": "element_volume_velocity", "target": "port"},
    {"id": "q_end", "type": "element_volume_velocity", "target": "pipe_end"},
    {"id": "q_line", "type": "element_volume_velocity", "target": "stuffed", "location": "a"},
    {"id": "q_horn", "type": "element_volume_velocity", "target": "horn"},
    {"id": "off_axis", "type": "spl", "target": "horn", "distance": 1.5, "angle_deg": 40},
    {"id": "sum", "type": "spl_sum", "terms": [{"target": t} for t in ("cone", "flanged", "pipe_end", "horn")]},
    {"id": "delay", "type": "group_delay", "target": "sum"},
    {"id": "along", "type": "line_profile", "target": "stuffed", "quantity": "pressure", "frequency": 210.0, "points": 9},
]
MODEL = {"driver": DRIVER, "elements": ELEMENTS, "observations": OBSERVATIONS}


def similar_model():
    """The same waves in the other air. Vas, Qes and Qms stay: with Fs they carry the mechanical scale."""
    model = copy.deepcopy(MODEL)
    model["air"] = OTHER_AIR
    model["driver"]["Fs"] *= A
    model["driver"]["Le"] /= A
    for element in model["elements"]:
        if "cutoff" in element.get("profile", {}):
            element["profile"]["cutoff"] *= A
        if "flow_resistivity" in element:
            element["flow_resistivity"] *= A
    model["observations"][-1]["frequency"] *= A
    return model


@pytest.fixture(scope="module")
def pair():
    return run_simulation(MODEL, F), run_simulation(similar_model(), A * F)


def test_every_element_and_result_uses_the_given_air(pair):
    old, new = pair
    pressure, flow = np.sqrt(B), 1 / np.sqrt(B)
    for name, factor in {"z": 1, "v": flow, "p": pressure, "q_port": flow, "q_end": flow, "q_line": flow,
                         "q_horn": flow, "delay": 1 / A}.items():
        np.testing.assert_allclose(new.series[name], factor * old.series[name], rtol=1e-9, err_msg=name)
    for name in ("off_axis", "sum"):
        np.testing.assert_allclose(new.pressure_rms_pa(name), pressure * old.pressure_rms_pa(name), rtol=1e-9)
        np.testing.assert_allclose(new.series[name], old.series[name] + 20 * np.log10(pressure), atol=1e-8)
    np.testing.assert_allclose(new.series["along"].values, pressure * old.series["along"].values, rtol=1e-9)
    np.testing.assert_allclose(new.polar_spl_db("horn", [0, 70]), old.polar_spl_db("horn", [0, 70]) + 20 * np.log10(pressure), atol=1e-8)
    assert [line.segments for line in new.model.waveguides] == [line.segments for line in old.model.waveguides]


def test_limits_in_warnings_move_with_the_air(pair):
    old, new = pair
    limit = [next(w for w in r.warnings if w.startswith("port:")).split("above ")[1].split(" Hz")[0] for r in pair]
    assert float(limit[1]) == pytest.approx(A * float(limit[0]), abs=1)
    assert len(old.warnings) == len(new.warnings)


def test_export_takes_off_the_flight_in_the_given_air_and_states_it(pair, tmp_path):
    for result, folder in zip(pair, ("old", "new")):
        write_bundle(result, tmp_path / folder, phase_reference_distance_m=1.5)
    phases = [np.loadtxt(tmp_path / folder / "off_axis.frd", comments="*")[:, 2] for folder in ("old", "new")]
    turn = np.exp(1j * np.deg2rad(phases[1] - phases[0]))
    np.testing.assert_allclose(turn, 1, atol=1e-6)
    summary = json.loads((tmp_path / "new/summary.json").read_text())
    assert summary["speed_of_sound_m_per_s"] == A * C0
    assert summary["air_density_kg_per_m3"] == B / A * RHO0


def test_air_of_a_data_sheet_mass():
    raw = {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mms_with_air": 0.02, "Cms": 5e-4, "Rms": 1,
           "Sd": 0.013, "node_front": "front", "node_rear": "rear"}
    box = [{"id": "a", "type": "volume", "node": "front", "value": 1}, {"id": "b", "type": "volume", "node": "rear", "value": 1}]
    driver = normalize_model({"driver": raw, "elements": box, "observations": [], "air": OTHER_AIR})[0].driver
    assert 0.02 - driver.Mmd == pytest.approx(B / A * free_air_load_kg(0.013), rel=1e-12)


def test_checks_of_driver_values_use_the_given_air():
    """Measured in a baffle in air of three times the density, whose load is a large part of mass and resistance."""
    air = Air(density_kg_per_m3=3 * RHO0)
    fs, qms, mass, sd = 50.0, 15.0, 0.08, 0.05
    w = 2 * np.pi * fs
    radiated = 2 * sd**2 * radiator_impedance("infinite_baffle_piston", w, sd, air).real
    raw = {**DRIVER, "Fs": fs, "Qms": qms, "Sd": sd, "Vas": 3 * RHO0 * C0**2 * sd**2 / (w**2 * mass)}
    baffled = {**raw, "Mmd": mass - 6 * free_air_load_kg(sd), "Rms": w * mass / qms - radiated}
    assert normalize_driver(baffled, air)[1] == []
    [warning] = normalize_driver({**baffled, "Rms": 0.93 * baffled["Rms"]}, air)[1]
    assert "Rms is used" in warning

    mixed = {**raw, "Mms_with_air": mass, "Cms": 1 / (w**2 * mass), "Rms": w * mass / qms, "Bl": np.sqrt(w * mass * 6 / 0.4)}
    assert "consistent" in normalize_driver(mixed, air)[1][0]
    with pytest.raises(ValidationError, match="inconsistent"):
        normalize_driver(mixed)


def test_helpers_beside_the_solver_take_an_air():
    air = Air(A * C0, B / A * RHO0)
    transfer = uniform_segment_transfer(300.0, 0.4, 0.01, air=air)
    k, z = 300.0 / (A * C0), B * RHO0 * C0 / 0.01
    exact = [[np.cos(0.4 * k), 1j * z * np.sin(0.4 * k)], [1j * np.sin(0.4 * k) / z, np.cos(0.4 * k)]]
    np.testing.assert_allclose(transfer, exact, rtol=1e-12)
    np.testing.assert_allclose(uniform_segment_admittance(300.0, 0.4, 0.01, air=air)[0, 0], transfer[1, 1] / transfer[0, 1])
    piston = RoundBody(((0.0, 0.0), (0.0, 0.05)), baffled=True)
    old, new = solve_round_body(piston, 1000.0), solve_round_body(piston, A * 1000.0, air=air)
    assert new.source_impedance_normalized == pytest.approx(old.source_impedance_normalized, rel=1e-9)


@pytest.mark.parametrize("air, expected", [
    (None, (343.2, 1.2041)),
    ({}, (343.2, 1.2041)),
    ({"sound_speed": "344 m/s"}, (344.0, 1.2041)),
    ({"density": "1.205 kg/m³"}, (343.2, 1.205)),
    ({"sound_speed": 344, "density": 1.205}, (344.0, 1.205)),
])
def test_what_is_left_out_keeps_its_default(air, expected):
    model = normalize_model(MODEL if air is None else {**MODEL, "air": air})[0]
    assert (model.air.sound_speed_m_per_s, model.air.density_kg_per_m3) == expected


@pytest.mark.parametrize("air, message", [
    ({"sound_speed": 0}, "air.sound_speed must be finite and must be > 0"),
    ({"density": -1.2}, "air.density must be finite and must be > 0"),
    ({"sound_speed": float("nan")}, "air.sound_speed must be finite"),
    ({"sound_speed": "344 m"}, "not a unit of speed"),
    ({"density": "1.2 kg"}, "not a unit of density"),
    ({"c": 344}, "air: unknown fields"),
    (344, "'air' must be a mapping"),
    (None, "'air' must be a mapping"),
])
def test_unclear_air_is_refused(air, message):
    with pytest.raises((SchemaError, ValidationError), match=message):
        normalize_model({**MODEL, "air": air})


def test_a_shape_does_not_take_a_sound_speed_of_its_own():
    model = copy.deepcopy(MODEL)
    model["elements"][1]["profile"]["sound_speed_m_per_s"] = 344
    with pytest.raises(ValidationError, match="Unknown .*sound_speed_m_per_s"):
        normalize_model(model)
