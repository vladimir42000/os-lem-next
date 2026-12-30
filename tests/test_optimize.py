"""The optimiser's goal and search against closed forms and a measured horn."""

from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import j1, struve

from os_lem import optimize, profiles
from os_lem.constants import C0
from os_lem.optimize import RoundHornGoal, evaluate_round_body, optimize_round_horn, shape_builder
from os_lem.round_horn import RoundBody, horn_body

DATA = Path(__file__).parent / "reference/st260w/horizontal_re_on_axis_db.csv"


def piston(radius_m):
    """A flat piston in a baffle: a horn without length."""
    return RoundBody(((0.0, 0.0), (0.0, radius_m)), baffled=True)


def exact_piston_terms(goal, radius_m, density=1):
    """The same terms from the textbook formulas, with our own goal's arithmetic only."""
    f = goal.frequencies_hz(density)
    ka = 2 * np.pi * f / C0 * radius_m
    x = ka[:, None] * np.sin(np.deg2rad(goal.angles_deg))
    level = 20 * np.log10(np.abs(2 * j1(x) / x))
    return goal.terms_db(f, level, 1 - j1(2 * ka) / ka + 1j * struve(1, 2 * ka) / ka)


def test_terms_of_a_piston_match_the_closed_form():
    goal = RoundHornGoal(500, 8000, coverage_angle_deg=45, distance_m=100)
    ours, exact = evaluate_round_body(piston(0.05), goal, order=4), exact_piston_terms(goal, 0.05)
    assert set(ours) == set(goal.weights)
    for name in ours:
        assert ours[name] == pytest.approx(exact[name], abs=0.02), name


def test_search_finds_the_piston_size_the_closed_form_gives():
    """-6 dB at 45 degrees over one octave. The answer is known without any field solution."""
    goal = RoundHornGoal(
        2000, 4000, coverage_angle_deg=45, distance_m=100,
        weight_directivity_ripple=0, weight_directivity_spread=0, weight_impedance_ripple=0,
    )
    exact = minimize_scalar(
        lambda a: exact_piston_terms(goal, a)["coverage_error_db"], bounds=(0.01, 0.1), method="bounded", options={"xatol": 1e-7}
    )
    result = optimize_round_horn(
        piston, {"radius_m": (0.01, 0.1)}, {"radius_m": 0.02}, goal, global_evaluations=24, local_evaluations=20
    )
    assert result.improved and not result.at_bounds and not result.stopped
    assert result.best.values["radius_m"] == pytest.approx(exact.x, rel=0.01)
    again = exact_piston_terms(goal, result.best.values["radius_m"], density=2)["coverage_error_db"]
    assert result.best.terms_db["coverage_error_db"] == pytest.approx(again, abs=0.02)


def test_directivity_terms_agree_with_the_measured_st260w():
    """The measurement and the simulation of the same horn must get nearly the same marks."""
    table = np.loadtxt(DATA, delimiter=",")
    table = table[(table[:, 0] >= 2000) & (table[:, 0] <= 14000)]
    goal = RoundHornGoal(table[0, 0], table[-1, 0], points_per_octave=12, distance_m=1.0)
    measured = goal.terms_db(table[:, 0], table[:, 1:7], np.ones(len(table)))
    wall = profiles.r_osse(
        mouth_radius_m=0.130, throat_radius_m=0.0127, coverage_angle_deg=48.35, throat_angle_deg=15,
        k=1.174, r=0.241, m=0.738, b=0.383, q=3.328,
    ).wall
    ours = evaluate_round_body(horn_body(wall, profiles.closed_back(wall, 0.005)), goal, order=4)
    assert ours["directivity_spread_db"] == pytest.approx(measured["directivity_spread_db"], abs=0.3)
    assert ours["directivity_ripple_db"] == pytest.approx(measured["directivity_ripple_db"], abs=0.15)


def test_what_the_terms_ignore_and_what_they_see():
    goal = RoundHornGoal(500, 8000, coverage_angle_deg=30, widest_angle_deg=40)
    f = goal.frequencies_hz()
    octaves = np.log2(f / f[0])
    flat = np.tile([-1.0, -3.0, -6.0, -9.0, -6.0], (len(f), 1))
    assert goal.terms_db(f, flat, np.ones(len(f))) == pytest.approx(dict.fromkeys(goal.weights, 0.0), abs=1e-9)
    # A steady slope is no ripple, but it is spread: slope * RMS of the octaves around their mean.
    sloped = goal.terms_db(f, flat - octaves[:, None], 10 ** (octaves / 20))
    assert sloped["directivity_ripple_db"] == pytest.approx(0, abs=1e-9)
    assert sloped["impedance_ripple_db"] == pytest.approx(0, abs=1e-9)
    assert sloped["directivity_spread_db"] == pytest.approx(np.std(octaves))
    # 1 dB peak, three cycles per octave: almost all of it is ripple, 0.707 dB RMS.
    wave = np.sin(2 * np.pi * 3 * octaves)
    wavy = goal.terms_db(f, flat + wave[:, None], 10 ** (wave / 20))
    assert wavy["directivity_ripple_db"] == pytest.approx(0.707, abs=0.1)
    assert wavy["impedance_ripple_db"] == pytest.approx(0.707, abs=0.1)
    # The depth of a null does not count.
    deep, deeper = flat.copy(), flat.copy()
    deep[5, 3], deeper[5, 3] = -40, -90
    assert goal.terms_db(f, deep, np.ones(len(f))) == goal.terms_db(f, deeper, np.ones(len(f)))


@pytest.fixture
def fake_field(monkeypatch):
    """Score a body by its outline alone: lowest for a mouth radius of 80 mm."""
    def evaluate(body, goal, *, order=6, density=1):
        return {"directivity_ripple_db": 100 * abs(body.points[2][1] - 0.08)}

    monkeypatch.setattr(optimize, "evaluate_round_body", evaluate)


def cone(length_m, mouth_radius_m):
    if length_m < 0.02:
        raise ValueError("too short to build")
    return RoundBody(((-length_m, 0.0), (-length_m, 0.0127), (0.0, mouth_radius_m)), baffled=True)


BOUNDS = {"length_m": (0.01, 0.2), "mouth_radius_m": (0.02, 0.15)}
START = {"length_m": 0.05, "mouth_radius_m": 0.04}


def search(**changes):
    options = dict(max_depth_m=0.1, max_diameter_m=0.14, global_evaluations=40, local_evaluations=20)
    return optimize_round_horn(cone, BOUNDS, START, RoundHornGoal(500, 8000), **(options | changes))


def test_limits_budget_and_repeatability(fake_field):
    result = search()
    # 80 mm is not allowed by the diameter: the best is at the limit of 70 mm.
    assert result.best.values["mouth_radius_m"] == pytest.approx(0.07, abs=5e-4)
    assert result.rejected > 0 and len(result.history) <= 40 + 2 * 20
    for design in result.history:
        assert 0.02 <= design.values["length_m"] <= 0.1 and design.values["mouth_radius_m"] <= 0.07 + 1e-12
    assert search() == result


def test_best_on_a_bound_is_reported(fake_field):
    result = optimize_round_horn(
        cone, {**BOUNDS, "mouth_radius_m": (0.02, 0.06)}, START, RoundHornGoal(500, 8000), global_evaluations=60
    )
    assert "mouth_radius_m" in result.at_bounds


def test_progress_can_stop_the_search(fake_field):
    seen = []
    result = search(progress=lambda count, best: seen.append((count, best)) or count == 5)
    assert result.stopped and len(result.history) == 5
    assert [count for count, _ in seen] == [1, 2, 3, 4, 5]
    assert all(b <= a for (_, a), (_, b) in zip(seen, seen[1:]))


def test_a_gain_that_the_finer_check_denies_is_not_reported(monkeypatch):
    def evaluate(body, goal, *, order=6, density=1):
        radius = body.points[2][1]
        return {"directivity_ripple_db": radius if density == 2 else 1 - radius}

    monkeypatch.setattr(optimize, "evaluate_round_body", evaluate)
    result = search()
    assert not result.improved and result.best == result.start and result.best.values == pytest.approx(START)


def test_shape_builder():
    build = shape_builder("os_se", back_thickness_m=0.005, throat_radius_m=0.0127, length_m=0.08)
    wall = profiles.os_se(0.0127, 0.08, 40).wall
    assert build(coverage_angle_deg=40) == horn_body(wall, profiles.closed_back(wall, 0.005))
    assert shape_builder("os_se", throat_radius_m=0.0127, length_m=0.08)(coverage_angle_deg=40).baffled
    with pytest.raises(ValueError, match="unknown shape"):
        shape_builder("horn")


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"low_hz": 0}, "octave"),
        ({"high_hz": 900}, "octave"),
        ({"high_hz": float("nan")}, "finite"),
        ({"coverage_angle_deg": 0}, "coverage_angle_deg"),
        ({"weight_impedance_ripple": -1}, "weights"),
        ({"points_per_octave": 2}, "points_per_octave"),
    ],
)
def test_goal_refuses(changes, message):
    with pytest.raises(ValueError, match=message):
        RoundHornGoal(**({"low_hz": 500, "high_hz": 8000} | changes))


def test_search_refuses(fake_field):
    goal = RoundHornGoal(500, 8000)
    with pytest.raises(ValueError, match="exactly the names"):
        optimize_round_horn(cone, BOUNDS, {"length_m": 0.05}, goal)
    with pytest.raises(ValueError, match="within the bounds"):
        optimize_round_horn(cone, BOUNDS, {**START, "length_m": 0.5}, goal)
    with pytest.raises(ValueError, match="start exceeds"):
        search(max_depth_m=0.04)
    with pytest.raises(ValueError, match="too short"):
        optimize_round_horn(cone, BOUNDS, {**START, "length_m": 0.015}, goal)


def test_no_field_behind_a_baffle():
    with pytest.raises(ValueError, match="baffle"):
        evaluate_round_body(piston(0.05), RoundHornGoal(500, 8000, widest_angle_deg=120))
