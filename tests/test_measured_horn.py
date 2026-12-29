"""Directivity against a measured horn. Nothing is fitted; the data file names its source."""

from pathlib import Path

import numpy as np
import pytest

from os_lem import profiles
from os_lem.round_horn import horn_body, solve_round_body

DATA = Path(__file__).parent / "reference/st260w/horizontal_re_on_axis_db.csv"
ANGLES = np.arange(0, 91, 10)
# R-OSSE values published by the horn's designer, M. Batik (diyaudio.com, Ath4 thread, page 557).
ST260W = dict(
    mouth_radius_m=0.130, throat_radius_m=0.0127, coverage_angle_deg=48.35, throat_angle_deg=15,
    k=1.174, r=0.241, m=0.738, b=0.383, q=3.328,
)
# His narrower horn of the same diameter and throat.
NARROW = dict(
    mouth_radius_m=0.130, throat_radius_m=0.0127, coverage_angle_deg=39, throat_angle_deg=7.5,
    k=1.8, r=0.3, m=0.8, b=0.3, q=3.7,
)


def _errors_db(shape, lowest_hz, highest_hz):
    """Simulated minus measured, third-octave steps x 10..90 degrees, 1 m from the mouth centre."""
    table = np.loadtxt(DATA, delimiter=",")[::4]
    table = table[(table[:, 0] >= lowest_hz) & (table[:, 0] <= highest_hz)]
    wall = profiles.r_osse(**shape).wall
    horn = horn_body(wall, profiles.closed_back(wall, 0.005))
    mouth_z = max(z for z, _ in wall)
    spl = np.array([solve_round_body(horn, f).polar_spl_db(ANGLES, 1.0, mouth_z) for f in table[:, 0]])
    return spl[:, 1:] - spl[:, :1] - table[:, 1:]


def _rms(e, axis=None):
    return np.sqrt(np.mean(e**2, axis=axis))


def test_directivity_matches_the_measured_st260w():
    e = _errors_db(ST260W, 500, 14000)
    assert e.shape == (15, 9)
    assert _rms(e) < 0.65
    assert np.all(_rms(e, axis=0)[:5] < 0.5)  # up to 50 degrees
    assert np.all(_rms(e, axis=0) < 1.1)
    assert np.all(np.abs(e.mean(axis=0)) < 0.25)  # no angle is wrong on the whole


def test_the_measurement_tells_similar_horns_apart():
    """The same comparison must fail for a horn that differs only in its curve."""
    e = _errors_db(NARROW, 2000, 8000)
    assert _rms(e) > 4 * _rms(_errors_db(ST260W, 2000, 8000))
    assert np.all(e[:, 3:].mean(axis=0) < -1.5)  # it beams more than the measured horn


def test_reference_file_is_complete():
    table = np.loadtxt(DATA, delimiter=",")
    assert table.shape == (64, 10) and np.isfinite(table).all()
    assert table[0, 0] == pytest.approx(500) and table[-1, 0] == pytest.approx(19027, abs=1)
