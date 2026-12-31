"""Driver, chambers and round horn together, against independent solutions."""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import j1, struve

from os_lem import run_simulation
from os_lem.constants import C0, P_REF, RHO0
from os_lem.errors import ValidationError
from os_lem.parser import load_model

RE, LE, BL, MMD, CMS, RMS, SD, VOLTAGE = 6.0, 1e-4, 4.0, 0.002, 3e-4, 1.0, 1.5e-3, 2.83
REAR, FRONT = 2e-4, 2e-6
CONE = [[0, 0.0127], [0.12, 0.06]]
OUTSIDE = [[0.12, 0.066], [-0.03, 0.04], [-0.03, 0]]


def model(*elements, spl_target="horn", **driver):
    values = dict(Re=RE, Le=LE, Bl=BL, Mmd=MMD, Cms=CMS, Rms=RMS, Sd=SD, source_voltage_rms=VOLTAGE)
    return {
        "driver": {"id": "drv", "model": "em_explicit", "node_front": "front", "node_rear": "rear", **values, **driver},
        "elements": [
            {"id": "rear_box", "type": "volume", "node": "rear", "value": REAR},
            {"id": "chamber", "type": "volume", "node": "front", "value": FRONT},
            *elements,
        ],
        "observations": [
            {"id": "z", "type": "input_impedance", "target": "drv"},
            {"id": "v", "type": "cone_velocity", "target": "drv"},
            {"id": "x", "type": "cone_displacement", "target": "drv"},
            {"id": "spl", "type": "spl", "target": spl_target, "distance": "1 m"},
        ],
    }


def horn(profile=CONE, **extra):
    return {"id": "horn", "type": "round_horn", "node": "front", "profile": profile, **extra}


def baffled_piston_closed_form(f, a, front_volume):
    """Impedance, cone velocity and complex pressure at 1 m on the axis: a chamber feeding a piston of radius a."""
    s, k, area = 2j * np.pi * f, 2 * np.pi * f / C0, np.pi * a**2
    x = 2 * k * a
    load = RHO0 * C0 / area * (1 - 2 * j1(x) / x + 2j * struve(1, x) / x)
    bulk = RHO0 * C0**2
    front = 1 / (s * front_volume / bulk + 1 / load)
    mechanical = RMS + s * MMD + 1 / (s * CMS) + SD**2 * (front + bulk / (s * REAR))
    z = RE + s * LE + BL**2 / mechanical
    velocity = VOLTAGE / z * BL / mechanical
    mouth_velocity = velocity * SD * front / load / area
    axis = RHO0 * C0 * mouth_velocity * (np.exp(-1j * k) - np.exp(-1j * k * np.hypot(1, a)))
    return z, velocity, axis


def level_db(pressure):
    return 20 * np.log10(np.abs(pressure) / P_REF)


def test_flat_piston_matches_closed_form_circuit_and_field():
    """A horn of zero length is a baffled piston: every quantity has a formula."""
    a = 0.03
    f = np.array([20, 100, 300, 1000, 3000, 10000, 30000.0])
    r = run_simulation(model(horn([[0, a]])), f)
    z, velocity, pressure = baffled_piston_closed_form(f, a, FRONT)
    np.testing.assert_allclose(r.series["z"], z, rtol=1e-3)
    np.testing.assert_allclose(r.series["v"], velocity, rtol=3e-3)
    np.testing.assert_allclose(r.series["spl"], level_db(pressure), atol=0.05)


def test_radiator_behind_a_chamber_matches_a_horn_of_zero_length():
    """Same piston as a radiator: its area is not Sd, and the chamber resonates near ka = 0.5."""
    a, large = 0.03, 5e-4
    f = np.geomspace(20, C0 / (2 * np.pi * a), 25)  # up to ka = 1
    chamber = {"id": "large_chamber", "type": "volume", "node": "front", "value": large}
    end = {"id": "end", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": np.pi * a**2}
    lumped = run_simulation(model(chamber, end, spl_target="end"), f)
    field = run_simulation(model(chamber, horn([[0, a]])), f)
    np.testing.assert_allclose(lumped.series["spl"], level_db(baffled_piston_closed_form(f, a, FRONT + large)[2]), atol=0.005)
    np.testing.assert_allclose(lumped.series["spl"], field.series["spl"], atol=0.05)


@pytest.mark.parametrize("mount", [{}, {"outside": OUTSIDE}], ids=["baffled", "free"])
def test_electrical_power_equals_losses_plus_far_field_power(mount):
    f = np.array([100, 700, 3000, 12000, 25000.0])
    rg = 1.5
    r = run_simulation(model(horn(**mount), series_resistance_ohm=rg), f)
    current = r.sweep.coil_current
    power_in = (VOLTAGE * current.conj()).real
    losses = (RE + rg) * np.abs(current) ** 2 + RMS * np.abs(r.series["v"]) ** 2

    x, w = np.polynomial.legendre.leggauss(400)
    if not mount:
        x, w = x[x > 0], w[x > 0]
    distance = 1000.0
    p = P_REF * 10 ** (r.polar_spl_db("horn", np.rad2deg(np.arccos(x)), distance) / 20)
    radiated = 2 * np.pi * distance**2 * (p**2 @ w) / (RHO0 * C0)
    np.testing.assert_allclose(power_in - losses, radiated, rtol=5e-3)


def test_slender_cone_matches_1d_where_plane_waves_are_valid():
    """The 1D mouth is a rigid piston, so sharp resonances shift slightly: compare means."""
    mouth, length = 0.03, 0.3
    f = np.geomspace(50, C0 / (2 * np.pi * mouth), 80)  # up to ka = 1 at the mouth
    line = {
        "id": "line", "type": "waveguide_1d", "node_a": "front", "node_b": "mouth", "length": length,
        "area_start": np.pi * 0.0127**2, "area_end": np.pi * mouth**2, "profile": "conical", "segments": 200,
    }
    end = {"id": "end", "type": "radiator", "node": "mouth", "model": "infinite_baffle_piston", "area": np.pi * mouth**2}
    ours = run_simulation(model(horn([[0, 0.0127], [length, mouth]])), f)
    plane = run_simulation(model(line, end, spl_target="end"), f)
    assert np.mean(np.abs(ours.series["spl"] - plane.series["spl"])) < 0.12
    assert np.mean(np.abs(ours.series["z"] / plane.series["z"] - 1)) < 0.01


def test_source_resistance_is_a_voltage_divider():
    """Rg scales every response by Z/(Z + Rg); the impedance is the one the source sees."""
    f, rg = np.array([50, 200, 1000, 5000.0]), 2.5
    plain = run_simulation(model(horn()), f)
    loaded = run_simulation(model(horn(), series_resistance_ohm=rg), f)
    divider = plain.series["z"] / (plain.series["z"] + rg)
    np.testing.assert_allclose(loaded.series["z"], plain.series["z"] + rg)
    np.testing.assert_allclose(loaded.series["x"], plain.series["x"] * divider)
    np.testing.assert_allclose(loaded.series["spl"], plain.series["spl"] + 20 * np.log10(np.abs(divider)))


def test_distance_starts_at_the_mouth_wherever_the_outline_sits():
    f, angles = [500, 8000.0], [0, 40, 180]
    here = run_simulation(model(horn(outside=OUTSIDE)), f)
    moved = run_simulation(
        model(horn([[z + 0.3, r] for z, r in CONE], outside=[[z + 0.3, r] for z, r in OUTSIDE])), f
    )
    np.testing.assert_allclose(moved.polar_spl_db("horn", angles), here.polar_spl_db("horn", angles), atol=0.01)


def test_observations_agree_with_each_other():
    m = model(horn())
    m["observations"] += [
        {"id": "off", "type": "spl", "target": "horn", "angle_deg": 40},
        {"id": "sum", "type": "spl_sum", "terms": [{"target": "horn"}]},
        {"id": "q", "type": "element_volume_velocity", "target": "horn"},
        {"id": "p", "type": "node_pressure", "target": "front"},
        {"id": "delay", "type": "group_delay", "target": "off"},
    ]
    f = np.linspace(1000, 1100, 5)
    r = run_simulation(m, f)
    np.testing.assert_allclose(r.series["off"], r.polar_spl_db("horn", [0, 40])[:, 1])
    np.testing.assert_allclose(r.series["sum"], r.series["spl"])
    for name in ("spl", "off", "sum"):  # the pressure behind a level, also where the distance is left out
        np.testing.assert_allclose(level_db(r.pressure_rms_pa(name)), r.series[name], atol=1e-9)
    # Volume flow is conserved in the front chamber.
    chamber = 2j * np.pi * f * FRONT / (RHO0 * C0**2) * r.series["p"]
    np.testing.assert_allclose(r.series["q"] + chamber, SD * r.series["v"])
    assert np.all(r.series["delay"] > 1.0 / C0)  # at least the time of flight over 1 m


def test_bad_input_is_rejected():
    for bad in (
        horn([]),
        horn([[0, 0]]),
        horn([[0, 0.01, 0.02]]),
        horn(outside=[[0.12, 0.07]]),
        horn(colour="red"),
    ):
        with pytest.raises(ValidationError):
            run_simulation(model(bad), [100])
    for key, value in (("radiation_space", "2pi"), ("observable_contract", "raw")):
        m = model(horn())
        m["observations"][-1][key] = value
        with pytest.raises(ValidationError, match=key):
            run_simulation(m, [100])
    with pytest.raises(ValueError, match="90 degrees"):
        run_simulation(model(horn()), [100]).polar_spl_db("horn", 120)


def test_example_runs():
    path = Path(__file__).parents[1] / "examples" / "driven_round_horn.yaml"
    r = run_simulation(load_model(path), [500, 2000, 10000])
    assert r.polar_spl_db("horn", np.arange(0, 181, 30)).shape == (3, 7)
