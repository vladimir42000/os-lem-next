"""Round-body solver against closed-form solutions."""

import numpy as np
import pytest
from scipy.special import eval_legendre, j1, spherical_jn, spherical_yn, struve

from os_lem.constants import C0, RHO0
from os_lem.round_horn import RoundBody, horn_body, solve_round_body


def hankel(n, x, derivative=False):
    return spherical_jn(n, x, derivative) - 1j * spherical_yn(n, x, derivative)


def cap_on_sphere_pressure(f, a, cap, distance, angles):
    """Sphere of radius a; the cap (half angle `cap`) moves radially at 1 m/s."""
    k = 2 * np.pi * f / C0
    c0, total = np.cos(cap), 0
    for n in range(int(k * a + 6 * (k * a) ** (1 / 3)) + 12):
        v = (1 - c0) / 2 if n == 0 else (eval_legendre(n - 1, c0) - eval_legendre(n + 1, c0)) / 2
        total = total - 1j * RHO0 * C0 * v * hankel(n, k * distance) / hankel(n, k * a, True) * eval_legendre(n, np.cos(angles))
    return total


@pytest.mark.parametrize("f", [20, 200, 2000, 10000, 30000])
def test_vibrating_cap_on_sphere(f):
    a, cap, segments, moving = 0.05, np.pi / 6, 240, 40
    t = np.linspace(0, np.pi, segments + 1)
    points = [(a * np.cos(s), a * np.sin(s)) for s in t]
    points[0], points[-1] = (a, 0.0), (-a, 0.0)
    s = solve_round_body(RoundBody(tuple(points), tuple(range(moving))), f)
    angles = np.deg2rad(np.arange(0, 181, 3))
    ours = s.pressure_rms_pa(np.cos(angles), np.abs(np.sin(angles)))
    exact = cap_on_sphere_pressure(f, a, cap, 1.0, angles)
    assert np.linalg.norm(ours - exact) / np.linalg.norm(exact) < 2e-3
    audible = np.abs(exact) > np.abs(exact).max() * 10 ** (-30 / 20)
    assert np.max(np.abs(20 * np.log10(np.abs(ours / exact))[audible])) < 0.05


@pytest.mark.parametrize("ka", [0.05, 0.5, 2.0, 10.0, 30.0])
def test_baffled_piston(ka):
    a = 0.05
    s = solve_round_body(RoundBody(((0.0, 0.0), (0.0, a)), baffled=True), ka * C0 / (2 * np.pi * a))
    exact = 1 - j1(2 * ka) / ka + 1j * struve(1, 2 * ka) / ka
    assert abs(s.source_impedance_normalized - exact) < 2e-3 * abs(exact)
    # On-axis pressure of a baffled piston has a closed form at any distance.
    k, z = ka / a, 1.0
    axis = RHO0 * C0 * (np.exp(-1j * k * z) - np.exp(-1j * k * np.hypot(z, a)))
    assert abs(s.pressure_rms_pa(z, 0.0) - axis) < 5e-3 * abs(axis)


@pytest.mark.parametrize("f", [200, 2000, 10000, 30000])
def test_group_delay_of_a_cap_on_a_sphere(f):
    """The solver's own frequency derivative, 0 to 150 degrees off axis."""
    a, step = 0.05, 1e-5
    t = np.linspace(0, np.pi, 241)
    points = [(a * np.cos(s), a * np.sin(s)) for s in t]
    points[0], points[-1] = (a, 0.0), (-a, 0.0)
    solution = solve_round_body(RoundBody(tuple(points), tuple(range(40))), f)
    angles = np.deg2rad([0, 30, 60, 90, 150])

    def delay(pressure):
        turn = np.angle(pressure(f * (1 + step)) / pressure(f * (1 - step)))
        return -turn / (4 * np.pi * f * step)

    ours = delay(lambda x: solution.beside(x).pressure_rms_pa(np.cos(angles), np.sin(angles)))
    exact = delay(lambda x: cap_on_sphere_pressure(x, a, np.pi / 6, 1.0, angles))
    np.testing.assert_allclose(ours, exact, atol=5e-7)


def test_impedance_slope_of_a_baffled_piston():
    a = 0.05
    for ka in (0.05, 0.5, 2.0, 10.0):
        s = solve_round_body(RoundBody(((0.0, 0.0), (0.0, a)), baffled=True), ka * C0 / (2 * np.pi * a))
        low, high = (1 - j1(2 * x) / x + 1j * struve(1, 2 * x) / x for x in (ka * (1 - 1e-5), ka * (1 + 1e-5)))
        beside = s.beside(s.frequency_hz * 1.001)
        slope = (beside.source_impedance_normalized - s.source_impedance_normalized) / (0.001 * ka)
        exact = (high - low) / (2e-5 * ka)
        assert abs(slope - exact) < 0.015 * abs(exact)


def test_field_and_its_slope_follow_the_velocity():
    body = RoundBody(((0.0, 0.0), (0.0, 0.05)), baffled=True)
    unit, other = (solve_round_body(body, 2000.0, velocity) for velocity in (1.0, 3j))
    for at in (2000.0, 2001.0):
        expected = 3j * unit.beside(at).pressure_rms_pa(1.0, 0.2)
        np.testing.assert_allclose(other.beside(at).pressure_rms_pa(1.0, 0.2), expected, rtol=1e-9)
        # Not bit by bit: the solver's threads add up in another order each time.
        assert other.beside(at).source_impedance_pa_s_m3 == pytest.approx(unit.beside(at).source_impedance_pa_s_m3, rel=1e-9)


def test_invalid_outlines_are_rejected():
    for points, baffled in (
        (((0, 0.01), (0, 0.02)), True),
        (((0, 0), (0, 0.02)), False),
        (((0.1, 0), (0.1, 0.02), (0, 0.03)), True),
    ):
        with pytest.raises(ValueError):
            RoundBody(points, baffled=baffled)
    assert horn_body([(0, 0.01), (0.1, 0.05)]).points[-1] == (0.0, 0.05)


HORNS = {
    # Deeper than its mouth radius, so the cavity reaches past the mesh sphere.
    "baffled": horn_body([(0, 0.0127), (0.12, 0.06)]),
    "free": horn_body([(0, 0.0127), (0.12, 0.06)], [(0.12, 0.066), (-0.03, 0.04), (-0.03, 0)]),
}


@pytest.mark.parametrize("mount", HORNS)
@pytest.mark.parametrize("f", [300, 3000, 25000])
def test_all_power_leaves_through_the_far_field(mount, f):
    s = solve_round_body(HORNS[mount], f)
    power_in = s.source_impedance_pa_s_m3.real * s.source_area_m2**2
    x, w = np.polynomial.legendre.leggauss(400)
    if mount == "baffled":
        x, w = x[x > 0], w[x > 0]
    distance = 1000.0
    p = s.pressure_rms_pa(distance * x, distance * np.sqrt(1 - x * x))
    power_out = 2 * np.pi * distance**2 * np.sum(w * np.abs(p) ** 2) / (RHO0 * C0)
    assert power_out == pytest.approx(power_in, rel=5e-3)
