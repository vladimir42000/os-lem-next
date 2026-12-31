"""Lines cut into enough segments, and ducts short enough to be a lumped mass.

The references are closed forms written here: spherical waves in a cone, the exponential
horn, a baffled piston from Bessel and Struve functions, and a uniform pipe."""

import numpy as np
import pytest
import yaml
from scipy.special import j1, struve

from os_lem import run_simulation
from os_lem.constants import C0, RHO0
from os_lem.elements.waveguide_1d import _line_scattering, segment_error
from test_stuffing import miki

DRIVER = {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 1e-2, "Cms": 5e-4,
          "Rms": 0.5, "Sd": 0.012, "node_front": "front", "node_rear": "a"}
FRONT = {"id": "front_rad", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": 0.012}
SWEEP = np.geomspace(20, 20000, 200)

# length, throat radius, mouth radius (m)
CONES = {
    "long line": (1.45, 0.0618, 0.1009),
    "bass horn": (0.877, 0.0276, 0.1182),
    "wide horn": (0.5, 0.0125, 0.13),
    "short horn": (0.1, 0.0127, 0.05),
    "narrowing": (0.8, 0.0977, 0.0309),
}


def run_line(f, cone, profile="conical", observations=(), **line):
    length, r1, r2 = cone
    return run_simulation({
        "driver": DRIVER,
        "elements": [
            FRONT,
            {"id": "line", "type": "waveguide_1d", "node_a": "a", "node_b": "b", "length": length,
             "area_start": np.pi * r1**2, "area_end": np.pi * r2**2, "profile": profile, **line},
            {"id": "mouth", "type": "radiator", "node": "b", "model": "infinite_baffle_piston",
             "area": np.pi * r2**2},
        ],
        "observations": [
            {"id": "p", "type": "node_pressure", "target": "a"},
            {"id": "q", "type": "element_volume_velocity", "target": "line", "location": "a"},
            {"id": "q_mouth", "type": "element_volume_velocity", "target": "mouth"},
            *observations,
        ],
    }, f)


def piston(f, area):
    x = 4 * np.pi * f / C0 * np.sqrt(area / np.pi)
    return RHO0 * C0 / area * (1 - 2 * j1(x) / x + 2j * struve(1, x) / x)


def exact_line(f, cone, profile="conical", gamma=None, zc=RHO0 * C0, load=None):
    """Throat impedance, and mouth flow per throat flow, from the two waves of Webster's equation."""
    length, r1, r2 = cone
    s1, s2 = np.pi * r1**2, np.pi * r2**2
    gamma = 2j * np.pi * f / C0 if gamma is None else gamma
    load = piston(f, s2) if load is None else load

    def waves(x):  # pressure and flow towards the mouth, for each wave
        for sign in (-1, 1):
            if profile == "conical":
                apex = r1 * length / (r2 - r1)
                p = np.exp(sign * gamma * x) / (apex + x)
                slope = p * (sign * gamma - 1 / (apex + x))
                area = np.pi * (r1 + (r2 - r1) * x / length) ** 2
            else:
                m = np.log(r2 / r1) / length
                rate = -m + sign * np.sqrt(m**2 + gamma**2 + 0j)
                p, area = np.exp(rate * x), s1 * np.exp(2 * m * x)
                slope = rate * p
            yield p, -area * slope / (gamma * zc)

    (p, q), (p_back, q_back) = waves(length)
    back = -(p - load * q) / (p_back - load * q_back)
    q_mouth = q + back * q_back
    (p, q), (p_back, q_back) = waves(0.0)
    return (p + back * p_back) / (q + back * q_back), q_mouth / (q + back * q_back)


def throat_reflection(z, cone):
    """Bounded, so a resonance does not decide the comparison."""
    z0 = RHO0 * C0 / (np.pi * cone[1] ** 2)
    return (z - z0) / (z + z0)


@pytest.mark.parametrize("profile", ["conical", "exponential"])
@pytest.mark.parametrize("name", CONES)
def test_an_open_horn_is_right_without_naming_segments(name, profile):
    cone = CONES[name]
    result = run_line(SWEEP, cone, profile)
    z, passed = exact_line(SWEEP, cone, profile)
    ours = result.series["p"] / result.series["q"]
    assert np.max(np.abs(throat_reflection(ours, cone) - throat_reflection(z, cone))) < 2e-3
    level = 20 * np.log10(np.abs(result.series["q_mouth"] / result.series["q"] / passed))
    assert np.max(np.abs(level)) < 0.1  # dB
    assert result.warnings == ()


def test_a_stuffed_open_cone_is_right_without_naming_segments():
    f, cone = np.geomspace(60, 5000, 100), CONES["bass horn"]
    result = run_line(f, cone, flow_resistivity=5000)
    gamma, zc = miki(f, 5000)
    z, _ = exact_line(f, cone, gamma=gamma, zc=zc)
    ours = result.series["p"] / result.series["q"]
    assert np.max(np.abs(throat_reflection(ours, cone) - throat_reflection(z, cone))) < 2e-3


@pytest.mark.parametrize("half_waves_per_step", [1, 2, 16])
def test_one_frequency_alone_does_not_hide_steps_that_reflect_in_phase(half_waves_per_step):
    """Steps a half wave long are transparent. At 16 half waves in each of 8 segments (25 kHz), 64 and
    128 segments are both so and agree with each other, equally wrong, with the right acoustic mass."""
    cone = CONES["bass horn"]
    f = np.array([half_waves_per_step * 8 * C0 / (2 * cone[0])])
    result = run_line(f, cone)
    z, _ = exact_line(f, cone)
    ours = result.series["p"] / result.series["q"]
    assert np.abs(throat_reflection(ours, cone) - throat_reflection(z, cone))[0] < 2e-3


@pytest.mark.parametrize("name", CONES)
def test_any_frequency_alone_gets_enough_segments(name):
    """Without other frequencies beside it, nothing but the first guess keeps the steps from reflecting in phase."""
    cone, f = CONES[name], np.geomspace(1000, 30000, 60)
    ours = [(r.series["p"] / r.series["q"])[0] for r in (run_line([x], cone) for x in f)]
    z, _ = exact_line(f, cone)
    assert np.max(np.abs(throat_reflection(np.array(ours), cone) - throat_reflection(z, cone))) < 2e-3


def test_low_frequencies_alone_still_get_the_right_acoustic_mass():
    """At 5 Hz the line reflects as it should with any number of segments, but 8 miss its mass by 9 %."""
    cone = CONES["wide horn"]
    ratio = [
        np.abs(r.series["p"] / r.series["q"] / exact_line(np.array([5.0]), cone)[0] - 1)[0]
        for r in (run_line([5.0], cone), run_line([5.0], cone, segments=8))
    ]
    assert ratio[0] < 2e-3 < 0.05 < ratio[1]
    [warning] = run_line([5.0], cone, segments=8).warnings
    assert "too coarse from 5 Hz up; the line's acoustic mass" in warning and "off by up to 9.3 %" in warning


def test_the_waves_that_decide_the_number_equal_a_chain_of_pipes():
    """Reflected at either end and passed through, with loss, from the transfer matrices of the pipes."""
    areas = np.array([3.0, 2.0, 5.0, 4.0, 9.0, 7.0])  # the first and last are what the line is connected to
    travel = np.array([0.1 + 2j, 0.7 + 11j])
    chain, z1, z2 = np.array([np.eye(2)] * 2, dtype=complex), 1 / areas[0], 1 / areas[-1]
    for area in areas[1:-1]:
        c, s = np.cosh(travel / 4), np.sinh(travel / 4)
        chain = chain @ np.moveaxis(np.array([[c, s / area], [s * area, c]]), -1, 0)
    (a, b), (c, d) = np.moveaxis(chain, 0, -1)
    total = a * z2 + b + c * z1 * z2 + d * z1
    exact = [a * z2 + b - c * z1 * z2 - d * z1, -a * z2 + b - c * z1 * z2 + d * z1, 2 * np.sqrt(z1 * z2)]
    np.testing.assert_allclose(_line_scattering(travel, areas), [x / total for x in exact], rtol=1e-12)


def test_too_few_segments_are_reported_with_their_error():
    cone = CONES["bass horn"]
    matched = RHO0 * C0 / (np.pi * cone[2] ** 2)
    exact = throat_reflection(exact_line(SWEEP, cone, load=matched)[0], cone)
    s1, s2 = np.pi * cone[1] ** 2, np.pi * cone[2] ** 2
    travel = 2j * np.pi * SWEEP / C0 * cone[0]
    stated = segment_error(travel, cone[0], s1, s2, "conical", 36, 1024)
    # The same reflection with 36 steps, chained by hand.
    k_dx = 2 * np.pi * SWEEP / C0 * cone[0] / 36
    z = np.full(SWEEP.shape, matched, dtype=complex)
    for i in reversed(range(36)):
        zc = RHO0 * C0 / (np.pi * (cone[1] + (cone[2] - cone[1]) * (i + 0.5) / 36) ** 2)
        z = zc * (z * np.cos(k_dx) + 1j * zc * np.sin(k_dx)) / (zc * np.cos(k_dx) + 1j * z * np.sin(k_dx))
    true = np.abs(throat_reflection(z, cone) - exact)
    assert np.all(true < stated + 2e-4)
    assert np.max(true) > 0.8 * np.max(stated)  # and not a wild overstatement

    [warning] = run_line(SWEEP, cone, segments=36).warnings
    first = SWEEP[stated > 0.005][0]
    assert f"line: segments: 36 is too coarse from {first:.0f} Hz up" in warning
    needed = int(warning.rsplit(" ", 1)[1].rstrip("."))
    assert run_line(SWEEP, cone, segments=needed).warnings == ()
    assert run_line(SWEEP[SWEEP < 0.9 * first], cone, segments=36).warnings == ()


def test_a_line_that_no_number_of_segments_resolves_is_reported():
    """0.1 mm opening to 1 m: the radius doubles within the first two of 16384 steps."""
    result = run_line([100.0], (1.0, 1e-4, 1.0))
    assert result.model.waveguides[0].segments == 16384
    assert result.warnings == ("line: even 16384 segments are too coarse for this area change and these frequencies.",)


def test_a_line_profile_counts_with_its_own_frequency():
    cone = CONES["bass horn"]
    profile = {"id": "x", "type": "line_profile", "target": "line", "quantity": "pressure", "points": 3,
               "frequency": 8000}
    assert run_line([100.0], cone, segments=36).warnings == ()
    assert "too coarse from 8000 Hz" in run_line([100.0], cone, segments=36, observations=[profile]).warnings[0]
    few, many = (run_line([100.0], cone, observations=o).model.waveguides[0].segments for o in ([], [profile]))
    assert many > few


def test_a_uniform_line_needs_no_more_segments():
    result = run_line(SWEEP, (1.45, 0.06, 0.06))
    assert result.model.waveguides[0].segments == 8 and result.warnings == ()
    assert run_line(SWEEP, (1.45, 0.06, 0.06), segments=1).warnings == ()


def test_the_conical_line_example_has_enough_segments():
    with open("examples/conical_line.yaml") as file:
        result = run_simulation(yaml.safe_load(file), SWEEP)
    assert result.warnings == ()


def test_stuffing_is_checked_where_another_line_asks_for_a_profile():
    """That profile solves the whole network, the stuffed line included."""
    def warnings(frequency):
        return run_simulation({
            "driver": DRIVER,
            "elements": [
                FRONT,
                {"id": "stuffed", "type": "waveguide_1d", "node_a": "a", "node_b": "b", "length": 0.5,
                 "area_start": 0.01, "area_end": 0.01, "profile": "conical", "flow_resistivity": 50000},
                {"id": "empty", "type": "waveguide_1d", "node_a": "b", "node_b": "c", "length": 0.5,
                 "area_start": 0.01, "area_end": 0.01, "profile": "conical"},
            ],
            "observations": [{"id": "x", "type": "line_profile", "target": "empty", "quantity": "pressure",
                              "points": 3, "frequency": frequency}],
        }, [1000.0]).warnings

    assert any("extrapolation" in w for w in warnings(100.0))
    assert not any("extrapolation" in w for w in warnings(900.0))


LENGTH, AREA, BOX = 0.18, 24e-4, 0.028


def vented_box(f, port):
    return run_simulation({
        "driver": DRIVER,
        "elements": [
            FRONT,
            {"id": "box", "type": "volume", "node": "a", "value": BOX},
            {"id": "port", "node_a": "a", "node_b": "b", "length": LENGTH, **port},
            {"id": "mouth", "type": "radiator", "node": "b", "model": "infinite_baffle_piston", "area": AREA},
        ],
        "observations": [
            {"id": "q", "type": "element_volume_velocity", "target": "mouth"},
            {"id": "u", "type": "cone_velocity", "target": "d"},
        ],
    }, f)


def port_level_error_db(f, port):
    """Port flow per cone flow, against a box and a pipe in closed form."""
    result = vented_box(f, port)
    k, zc, load = 2 * np.pi * f / C0, RHO0 * C0 / AREA, piston(f, AREA)
    # Into the pipe: flow at a = q (cos kL + j load/zc sin kL), pressure at a = q (load cos kL + j zc sin kL).
    c, s = np.cos(k * LENGTH), np.sin(k * LENGTH)
    box = 2j * np.pi * f * BOX / (RHO0 * C0**2)
    passed = 1 / (c + 1j * load / zc * s + box * (load * c + 1j * zc * s))
    ours = result.series["q"] / (result.series["u"] * DRIVER["Sd"])
    return np.abs(20 * np.log10(np.abs(ours) / np.abs(passed))), result.warnings


def test_a_port_as_a_line_is_exact_and_as_a_duct_says_where_it_stops():
    line = {"type": "waveguide_1d", "area_start": AREA, "area_end": AREA, "profile": "conical"}
    duct = {"type": "duct", "area": AREA}
    limit = 0.5 * C0 / (2 * np.pi * LENGTH)
    error, warnings = port_level_error_db(np.geomspace(80, 5000, 100), line)
    assert np.max(error) < 1e-6 and warnings == ()
    below, above = np.geomspace(80, 0.999 * limit, 50), np.geomspace(80, 1.001 * limit, 50)
    error, warnings = port_level_error_db(below, duct)
    assert np.max(error) < 0.6 and warnings == ()
    [warning] = port_level_error_db(above, duct)[1]
    assert f"port: a duct is a lumped mass, too long for it above {limit:.0f} Hz" in warning
    assert port_level_error_db(np.array([500.0]), duct)[0][0] > 4
