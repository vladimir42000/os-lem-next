import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import i1e, j1, k1e, y1

from os_lem import run_simulation
from os_lem.constants import C0, PI, RHO0, Z0
from os_lem.elements.radiator import (
    piston_radius_from_area,
    radiator_impedance,
    radiator_observation_transfer,
)
from os_lem.round_horn import horn_body, solve_round_body


def _area_for_ka_target(ka: float, omega: float) -> float:
    a = ka * C0 / omega
    return PI * a * a


def test_radiator_observation_transfer_default_half_vs_full_space():
    f = 100.0
    w = 2 * math.pi * f
    r = 1.0
    h_half = radiator_observation_transfer("flanged_piston", w, r)
    h_full = radiator_observation_transfer("unflanged_piston", w, r)
    assert abs(h_half / h_full - 2.0) < 1e-12


def test_radiator_observation_transfer_explicit_radiation_space_ratios():
    f = 100.0
    w = 2 * math.pi * f
    r = 1.0
    h_4pi = radiator_observation_transfer("unflanged_piston", w, r, radiation_space="4pi")
    h_2pi = radiator_observation_transfer("unflanged_piston", w, r, radiation_space="2pi")
    h_pi = radiator_observation_transfer("unflanged_piston", w, r, radiation_space="pi")
    h_half_pi = radiator_observation_transfer("unflanged_piston", w, r, radiation_space="half_pi")
    assert abs(h_2pi / h_4pi - 2.0) < 1e-12
    assert abs(h_pi / h_2pi - 2.0) < 1e-12
    assert abs(h_half_pi / h_pi - 2.0) < 1e-12


def test_flanged_and_unflanged_passivity_and_inertive_low_frequency():
    f = 100.0
    w = 2 * math.pi * f
    for ka in [0.05, 0.2, 0.5, 1.0, 2.0]:
        area = _area_for_ka_target(ka, w)
        for model in ["flanged_piston", "unflanged_piston"]:
            z = radiator_impedance(model, w, area)
            assert z.real >= -1e-12
    area = _area_for_ka_target(0.05, w)
    assert radiator_impedance("flanged_piston", w, area).imag > 0.0
    assert radiator_impedance("unflanged_piston", w, area).imag > 0.0


def test_pipe_end_low_frequency_reactance_slopes_match_frozen_end_corrections():
    f = 100.0
    w = 2 * math.pi * f
    for eta, model in [(0.8216, "flanged_piston"), (0.6133, "unflanged_piston")]:
        area = _area_for_ka_target(0.05, w)
        a = piston_radius_from_area(area)
        z = radiator_impedance(model, w, area)
        expected_slope = Z0 * eta / area * (a / C0)
        measured_slope = z.imag / w
        assert math.isclose(measured_slope, expected_slope, rel_tol=0.06, abs_tol=0.0)


def test_baffled_piston_low_frequency_behavior_is_inertive():
    f = 50.0
    w = 2 * math.pi * f
    area = 132e-4
    z = radiator_impedance("infinite_baffle_piston", w, area)
    assert z.imag > 0.0
    assert z.real >= -1e-12



def test_baffled_piston_low_frequency_reactance_matches_small_ka_slope():
    f = 20.0
    w = 2 * math.pi * f
    area = 132e-4
    a = piston_radius_from_area(area)
    ka = (w / C0) * a
    z = radiator_impedance("infinite_baffle_piston", w, area)

    normalized_reactance = z.imag * area / Z0
    expected = 8.0 * ka / (3.0 * PI)

    assert normalized_reactance > 0.0
    assert math.isclose(normalized_reactance, expected, rel_tol=0.05, abs_tol=0.0)

def test_baffled_piston_formula_is_stable_at_small_ka():
    f = 20.0
    w = 2 * math.pi * f
    area = 1e-4
    z = radiator_impedance("infinite_baffle_piston", w, area)
    assert np.isfinite(z.real)
    assert np.isfinite(z.imag)


def _pipe_end(model: str, ka: float) -> complex:
    """Our impedance divided by rho*c/area."""
    area = 1e-3
    return radiator_impedance(model, ka * C0 / piston_radius_from_area(area), area) * area / Z0


def _levine_schwinger(ka: float) -> tuple[float, float]:
    """Exact |R| and end correction / radius of a thin unflanged pipe, ka < 3.83.

    Levine and Schwinger 1948, with x = ka*sin(t) and x = ka*sinh(t).
    """
    def phase(t):
        x = ka * np.sin(t)
        return np.arctan2(j1(x), -y1(x)) / np.sin(t)

    def near(t):
        x = ka * np.sin(t)
        return np.log(np.pi * j1(x) * np.hypot(j1(x), y1(x))) / np.sin(t)

    def far(t):
        x = ka * np.sinh(t)
        return -np.log(2 * i1e(x) * k1e(x)) / np.sinh(t)

    modulus = np.exp(-2 / np.pi * quad(phase, 0, np.pi / 2)[0])
    return modulus, (quad(near, 0, np.pi / 2)[0] + quad(far, 0, 40, limit=400)[0]) / (np.pi * ka)


def _flanged_pipe_from_field_solver(ka: float) -> tuple[float, float]:
    """|R| and end correction / radius of a baffled pipe, seen from its far end."""
    radius, length = 0.03, 0.09
    k = ka / radius
    body = horn_body([(0, radius), (length, radius)])
    z = solve_round_body(body, k * C0 / (2 * np.pi)).source_impedance_normalized
    t = 1j * np.tan(k * length)
    return _reflection((z - t) / (1 - z * t), ka)


def _reflection(z: complex, ka: float) -> tuple[float, float]:
    r = (z - 1) / (z + 1)
    return abs(r), -np.angle(-r) / (2 * ka)


@pytest.mark.parametrize("ka", [0.1, 0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize(
    "model,reference",
    [("unflanged_piston", _levine_schwinger), ("flanged_piston", _flanged_pipe_from_field_solver)],
)
def test_pipe_end_is_as_accurate_as_published(model, reference, ka):
    """Silva et al. 2009 state less than 8 % error in |R| and end correction up to ka = 2."""
    np.testing.assert_allclose(_reflection(_pipe_end(model, ka), ka), reference(ka), rtol=0.08)


@pytest.mark.parametrize("model,divisor", [("flanged_piston", 2), ("unflanged_piston", 4)])
def test_pipe_end_resistance_has_the_exact_limit_and_stays_positive(model, divisor):
    assert _pipe_end(model, 0.01).real == pytest.approx(0.01**2 / divisor, rel=2e-3)
    resistance = [_pipe_end(model, ka).real for ka in np.geomspace(1e-3, 30, 500)]
    assert min(resistance) > 0


def _on_axis_gain(ka: float, **observation) -> tuple[float, complex]:
    """On-axis gain over a point source of the same power, and pressure times distance per mouth flow."""
    area, distance = 1e-3, 10.0
    f = ka * C0 / piston_radius_from_area(area) / (2 * np.pi)
    result = run_simulation({
        "driver": {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 1e-2, "Cms": 5e-4,
                   "Rms": 0.5, "Sd": 0.012, "node_front": "mouth", "node_rear": "rear"},
        "elements": [{"id": "end", "type": "radiator", "node": "mouth", "model": "unflanged_piston", "area": area},
                     {"id": "box", "type": "volume", "node": "rear", "value": 0.01}],
        "observations": [{"id": "p", "type": "spl", "target": "end", "distance": distance, **observation},
                         {"id": "q", "type": "element_volume_velocity", "target": "end"},
                         {"id": "node", "type": "node_pressure", "target": "mouth"}],
    }, [f])  # fmt: skip
    pressure, flow = result.pressure_rms_pa("p")[0], result.series["q"][0]
    power = (result.series["node"][0] * np.conj(flow)).real
    no_flight = pressure * distance * np.exp(1j * ka / piston_radius_from_area(area) * distance)
    return 4 * np.pi * abs(no_flight) ** 2 / (RHO0 * C0 * power), no_flight / flow


@pytest.mark.parametrize("ka", [0.1, 0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("space", [{}, {"radiation_space": "4pi"}])
def test_open_pipe_end_has_the_exact_gain_on_its_axis(ka, space):
    """Levine and Schwinger 1948: gain on the axis = (ka)^2 / (1 - |R|^2); 2.9 dB at ka = 1.

    The limit is what the 8 % that the impedance fit may be off can do to it.
    """
    modulus, _ = _levine_schwinger(ka)
    exact_db = 10 * np.log10(ka**2 / (1 - modulus**2))
    gain_db = 10 * np.log10(_on_axis_gain(ka, **space)[0])
    print(ka, exact_db, gain_db)
    assert gain_db == pytest.approx(exact_db, abs=0.25)


@pytest.mark.parametrize("ka", [0.5, 1.0, 2.0])
def test_open_pipe_end_level_and_phase_on_axis_agree_with_the_field_solver(ka):
    """A thin pipe with a piston at its far end, against the pressure per flow through the mouth."""
    radius, length, distance = 0.05, 0.6, 100.0
    k = ka / radius
    body = horn_body([(-length, radius), (0, radius)],
                     [(0, radius + 5e-4), (-length - 0.01, radius + 5e-4), (-length - 0.01, 0)])  # fmt: skip
    field = solve_round_body(body, k * C0 / (2 * np.pi))
    # Plane waves in the pipe: the piston's velocity and pressure give the wave sent to the mouth, whose far
    # pressure on the axis is j k a^2 / 2 times it, and the flow through the mouth.
    z = field.source_impedance_normalized
    velocity = np.cos(k * length) - 1j * z * np.sin(k * length)
    per_flow = field.pressure_rms_pa(distance, 0.0) * distance * np.exp(1j * k * distance)
    per_flow /= velocity * np.pi * radius**2
    ours = _on_axis_gain(ka)[1] * piston_radius_from_area(1e-3) / radius  # same ka: scales as 1 / size
    ratio = ours / per_flow
    print(ka, 20 * np.log10(abs(ratio)), np.angle(ratio, deg=True))
    assert abs(20 * np.log10(abs(ratio))) < 0.6
    assert abs(np.angle(ratio, deg=True)) < 5
