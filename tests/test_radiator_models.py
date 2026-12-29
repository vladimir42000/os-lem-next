import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import i1e, j1, k1e, y1

from os_lem.constants import C0, PI, RHO0, Z0
from os_lem.elements.radiator import (
    on_axis_circular_piston_directivity,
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


def test_on_axis_circular_piston_directivity_has_small_ka_limit_of_unity():
    directivity = on_axis_circular_piston_directivity(0.0, 132e-4)
    assert directivity == 1.0 + 0.0j


def test_on_axis_circular_piston_directivity_is_finite_and_not_greater_than_unity_on_axis():
    directivity = on_axis_circular_piston_directivity(2.0 * math.pi * 2000.0, 132e-4)
    assert np.isfinite(directivity.real)
    assert np.isfinite(directivity.imag)
    assert abs(directivity.imag) < 1e-12
    assert abs(directivity) <= 1.0 + 1e-12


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
