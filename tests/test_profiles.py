"""Horn shapes against their published definitions and published dimensions."""

import math

import numpy as np
import pytest

from os_lem import profiles
from os_lem.constants import C0, RHO0
from os_lem.elements.waveguide_1d import segment_midpoint_areas, uniform_segment_transfer
from os_lem.errors import ValidationError
from os_lem.parser import normalize_model

INCH_THROAT = 0.0127
# The sample of M. Batik, "R-OSSE Acoustic Waveguide", at-horns.eu.
R_OSSE_SAMPLE = dict(
    mouth_radius_m=0.130, throat_radius_m=INCH_THROAT, coverage_angle_deg=39, throat_angle_deg=7.5,
    k=1.8, r=0.3, m=0.8, b=0.3, q=3.7,
)


def _wall(profile):
    return np.array(profile.wall).T


def test_r_osse_sample_has_the_size_the_paper_states():
    z, r = _wall(profiles.r_osse(**R_OSSE_SAMPLE))
    assert 2 * r.max() == pytest.approx(0.260, abs=0.0005)
    assert 0.075 < z.max() < 0.080  # "slightly less than 80 mm"
    assert (z[0], r[0]) == pytest.approx((0.0, INCH_THROAT))
    assert z[-1] < z.max()  # the lip turns back


def test_r_osse_has_no_plane_wave_model_once_the_lip_turns_back():
    assert profiles.r_osse(**R_OSSE_SAMPLE).area_law is None


def test_os_se_without_termination_is_the_oblate_spheroidal_waveguide():
    z, r = _wall(profiles.os_se(INCH_THROAT, 0.12, coverage_angle_deg=40))
    assert r == pytest.approx(np.hypot(INCH_THROAT, z * math.tan(math.radians(40))))


def test_os_se_throat_angle_and_termination():
    args = dict(throat_radius_m=INCH_THROAT, length_m=0.12, coverage_angle_deg=40, throat_angle_deg=7, k=1.5, n=4, q=0.995)
    z, plain = _wall(profiles.os_se(**args))
    _, ended = _wall(profiles.os_se(**args, s=0.7))
    assert np.polyfit(z[:5], plain[:5], 3)[-2] == pytest.approx(math.tan(math.radians(7)), rel=0.01)
    assert plain[0] == pytest.approx(INCH_THROAT)
    assert ended[-1] - plain[-1] == pytest.approx(0.7 * 0.12 / 0.995 * (1 - (1 - 0.995**4) ** 0.25))


@pytest.mark.parametrize("t", [0.0, 0.6, 1.0, 3.0])
def test_hyperbolic_1d_throat_impedance_matches_the_exact_solution(t):
    """Salmon: an infinite horn has Z = (rho c / S) jk / (j beta + h'/h). Load a finite one with it."""
    cutoff, length, segments = 400.0, 0.3, 400
    horn = profiles.hyperbolic(INCH_THROAT, cutoff, t, length)
    radius = horn.area_law[-1][1]
    areas = segment_midpoint_areas(
        length, math.pi * INCH_THROAT**2, math.pi * radius**2, segments, horn.area_law
    )
    m = 2 * math.pi * cutoff / C0

    for frequency in (500.0, 1000.0, 4000.0):
        k = 2 * math.pi * frequency / C0

        def exact(x):
            h = math.cosh(m * x) + t * math.sinh(m * x)
            slope = m * (math.sinh(m * x) + t * math.cosh(m * x)) / h
            return RHO0 * C0 / (math.pi * INCH_THROAT**2 * h**2) * 1j * k / (1j * math.sqrt(k**2 - m**2) + slope)

        chain = np.eye(2)
        for area in areas:
            chain = chain @ uniform_segment_transfer(2 * math.pi * frequency, length / segments, area)
        (a, b), (c, d) = chain
        z_in = (a * exact(length) + b) / (c * exact(length) + d)
        assert abs(z_in - exact(0.0)) / abs(exact(0.0)) < 2e-3


def test_hyperbolic_with_t_one_is_exponential():
    z, r = _wall(profiles.hyperbolic(INCH_THROAT, 500, 1.0, 0.2))
    assert r == pytest.approx(INCH_THROAT * np.exp(2 * math.pi * 500 / C0 * z))


@pytest.mark.parametrize("t", [0.0, 0.707, 1.0])
def test_le_cleach_wavefronts_carry_the_salmon_area(t):
    """Rebuild each equidistant wavefront from the wall angles and measure its area."""
    cutoff = 500.0
    horn = profiles.le_cleach(INCH_THROAT, cutoff, t, 180)
    z, r = _wall(horn)
    length = horn.area_law[-1][0]
    s = np.linspace(0, length, len(z))
    theta = np.unwrap(np.arctan2(np.gradient(r, s, edge_order=2), np.gradient(z, s, edge_order=2)))
    m = 2 * math.pi * cutoff / C0
    theta[0] = t * m * INCH_THROAT  # the wall leaves a flat wavefront at this angle
    for index in (20, 40, 60, 80):
        # A wavefront: flat centre, then arcs, its normal turning from 0 to theta.
        phi = np.linspace(0, theta[index], 4000)
        arc = (s[index] - np.interp(phi, theta[: index + 1], s[: index + 1])) * np.diff(phi, prepend=0)
        front_r = INCH_THROAT + np.cumsum(arc * np.cos(phi))
        front_z = s[index] - np.cumsum(arc * np.sin(phi))  # the flat centre is at z = s
        ring = np.hypot(np.diff(front_r), np.diff(front_z)) * np.pi * (front_r[1:] + front_r[:-1])
        area = math.pi * INCH_THROAT**2 + ring.sum()
        salmon = math.pi * INCH_THROAT**2 * (math.cosh(m * s[index]) + t * math.sinh(m * s[index])) ** 2
        assert area == pytest.approx(salmon, rel=2e-3)
        assert (front_z[-1], front_r[-1]) == pytest.approx((z[index], r[index]), abs=3e-4)  # it ends on the wall


@pytest.mark.parametrize(
    "throat_mm, cutoff, t, length_mm, tolerance",
    [
        # Axial lengths published by azurahorn.com for its Le Cleac'h horns.
        (25.4, 340, 0.8, 405, 0.02),
        (35.56, 425, 0.707, 260, 0.02),
        (25.4, 550, 0.8, 205, 0.02),
        (25.4, 1100, 1.0, 64, 0.04),
        (25.4, 1200, 1.0, 54, 0.04),
        # J.-M. Le Cleac'h on diyAudio (thread 187190): 120 Hz, 1.4 inch, 1.5 m.
        (35.56, 120, 0.707, 1500, 0.02),
    ],
)
def test_le_cleach_length_matches_published_horns(throat_mm, cutoff, t, length_mm, tolerance):
    z, _ = _wall(profiles.le_cleach(throat_mm / 2000, cutoff, t, 180))
    assert z.max() == pytest.approx(length_mm / 1000, rel=tolerance)


def test_le_cleach_mouth_size_matches_le_cleachs_own_figures():
    # Same post: 1.20 m at his "180 degrees" (included angle), 1.6 m fully rolled back.
    _, at_90 = _wall(profiles.le_cleach(0.01778, 120, 0.707, 90))
    assert profiles.le_cleach(0.01778, 120, 0.707) == profiles.le_cleach(0.01778, 120, 0.707, 90)
    _, at_180 = _wall(profiles.le_cleach(0.01778, 120, 0.707, 180))
    assert 2 * at_90.max() == pytest.approx(1.20, rel=0.02)
    assert 2 * at_180.max() == pytest.approx(1.6, rel=0.04)
    # His empirical rule for the largest radius: 96216 / cutoff, in mm.
    for cutoff in (320, 800):
        _, r = _wall(profiles.le_cleach(INCH_THROAT, cutoff, 0.8, 180))
        assert r.max() == pytest.approx(96.216 / cutoff, rel=0.04)


def test_closed_back_refuses_to_cross_the_wall():
    wall = ((0.0, 0.01), (0.02, 0.10), (0.10, 0.11))
    with pytest.raises(ValueError, match="crosses"):
        profiles.closed_back(wall, 0.005)


def _model(element):
    return {
        "driver": {
            "id": "drv1", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 0.001,
            "Cms": 5e-5, "Rms": 0.5, "Sd": 0.0015, "source_voltage_rms": 2.83,
            "node_front": "front", "node_rear": "rear",
        },
        "elements": [{"id": "rear_volume", "type": "volume", "node": "rear", "value": "0.1 l"}, element],
        "observations": [{"id": "zin", "type": "input_impedance", "target": "drv1"}],
    }


def test_a_shape_sets_length_and_areas_of_a_1d_waveguide():
    shape = {"shape": "hyperbolic", "throat_radius": "12.7 mm", "cutoff": "400 Hz", "t": 0.7, "length": "30 cm"}
    element = {"id": "horn", "type": "waveguide_1d", "node_a": "front", "node_b": "mouth", "profile": shape}
    mouth = {"id": "mouth", "type": "radiator", "node": "mouth", "model": "flanged_piston", "area": "300 cm2"}
    data = _model(element)
    data["elements"].append(mouth)
    model, _ = normalize_model(data)
    horn = model.waveguides[0]
    assert horn.length_m == pytest.approx(0.3)
    assert horn.area_start_m2 == pytest.approx(math.pi * INCH_THROAT**2)
    data["elements"][1] = {**element, "length": "30 cm"}
    with pytest.raises(ValidationError, match="already sets"):
        normalize_model(data)


@pytest.mark.parametrize(
    "profile",
    [{"shape": "parabolic"}, {"shape": "le_cleach", "throat_radius": 0.0127, "cutoff": 500, "t": 1, "length": 1}],
)
def test_wrong_shapes_are_refused(profile):
    with pytest.raises(ValidationError):
        normalize_model(_model({"id": "horn", "type": "round_horn", "node": "front", "profile": profile}))
