"""Search for a round horn with smooth directivity and smooth throat impedance.

``RoundHornGoal`` says what "good" means, in dB and with weights that can be changed.
``optimize_round_horn`` searches between bounds: differential evolution first, then
Powell's method from the best few different designs. It promises a better design than
the start, not the best one there is.

Needs NGSolve: pip install "os-lem[fem]"
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .profiles import SHAPES, closed_back
from .round_horn import RoundBody, horn_body, solve_round_body

BuildBody = Callable[..., RoundBody]

# Levels this far below the axis count as equal: a null has no useful depth.
FLOOR_DB = -30.0
# Scores of designs that are never solved; real scores are far below.
TOO_LARGE, IMPOSSIBLE = 1e6, 1e9


@dataclass(frozen=True)
class RoundHornGoal:
    """What the search makes small: the weighted sum of four numbers in dB.

    Levels are relative to on-axis, every 10 degrees up to ``widest_angle_deg``, on an arc
    around the foremost point of the body.

    - directivity_ripple_db: RMS departure of each angle's curve from its own trend over one octave.
    - directivity_spread_db: RMS departure of each angle's curve from its own mean over the band
      (zero for constant directivity).
    - coverage_error_db: RMS departure from -6 dB at ``coverage_angle_deg`` (half angle). Without
      an angle this term is absent, and a small, omnidirectional horn is as good as any other.
    - impedance_ripple_db: RMS departure of the throat impedance magnitude from its trend over one octave.
    """

    low_hz: float
    high_hz: float
    coverage_angle_deg: float | None = None
    widest_angle_deg: float = 60.0
    weight_directivity_ripple: float = 1.0
    weight_directivity_spread: float = 1.0
    weight_coverage: float = 1.0
    weight_impedance_ripple: float = 1.0
    points_per_octave: int = 8
    distance_m: float = 10.0

    def __post_init__(self) -> None:
        numbers = (self.low_hz, self.high_hz, self.widest_angle_deg, self.distance_m, *self.weights.values())
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError("all values of a goal must be finite")
        if not 0 < self.low_hz or self.high_hz < 2 * self.low_hz * (1 - 1e-9):
            raise ValueError("the band must span at least one octave above 0 Hz")
        if not 10 <= self.widest_angle_deg <= 180:
            raise ValueError("widest_angle_deg must be from 10 to 180")
        if self.coverage_angle_deg is not None and not 0 < self.coverage_angle_deg <= 180:
            raise ValueError("coverage_angle_deg must be above 0 and at most 180")
        if min(self.weights.values()) < 0 or max(self.weights.values()) == 0:
            raise ValueError("weights must be >= 0, and one of them > 0")
        if self.weight_coverage > 0 and self.coverage_angle_deg is None and sum(self.weights.values()) == self.weight_coverage:
            raise ValueError("weight_coverage alone needs coverage_angle_deg")
        if self.points_per_octave < 4 or self.distance_m <= 0:
            raise ValueError("points_per_octave must be >= 4 and distance_m > 0")

    @property
    def weights(self) -> dict[str, float]:
        return {
            "directivity_ripple_db": self.weight_directivity_ripple,
            "directivity_spread_db": self.weight_directivity_spread,
            "coverage_error_db": self.weight_coverage,
            "impedance_ripple_db": self.weight_impedance_ripple,
        }

    def frequencies_hz(self, density: int = 1) -> np.ndarray:
        steps = math.ceil(math.log2(self.high_hz / self.low_hz) * self.points_per_octave * density - 1e-9)
        return np.geomspace(self.low_hz, self.high_hz, steps + 1)

    @property
    def angles_deg(self) -> np.ndarray:
        """10 degrees up to the widest angle, then the coverage angle if there is one."""
        angles = np.arange(10.0, self.widest_angle_deg + 1e-9, 10.0)
        return angles if self.coverage_angle_deg is None else np.append(angles, self.coverage_angle_deg)

    def terms_db(self, frequencies_hz, relative_spl_db, impedance_normalized) -> dict[str, float]:
        """The unweighted terms, for curves from any source.

        ``relative_spl_db[i, j]`` is the level re on-axis at frequency i and ``angles_deg[j]``.
        Frequencies must be spaced evenly on a logarithmic axis.
        """
        f = np.asarray(frequencies_hz, dtype=float)
        level = np.maximum(np.asarray(relative_spl_db, dtype=float), FLOOR_DB)
        z_db = 20 * np.log10(np.abs(np.asarray(impedance_normalized)))
        if level.shape != (len(f), len(self.angles_deg)) or z_db.shape != f.shape:
            raise ValueError("levels must be frequencies x angles_deg, and impedance one value per frequency")
        steps = np.diff(np.log(f))
        if not np.allclose(steps, steps[0], rtol=1e-3):
            raise ValueError("frequencies must be spaced evenly on a logarithmic axis")
        if not (np.isfinite(level).all() and np.isfinite(z_db).all()):
            raise ValueError("levels and impedance must be finite")
        terms = {}
        if self.coverage_angle_deg is not None:
            terms["coverage_error_db"] = _rms(level[:, -1] + 6.0)
            level = level[:, :-1]
        ripple = _off_trend(f)
        terms["directivity_ripple_db"] = _rms(ripple @ level)
        terms["directivity_spread_db"] = _rms(level - level.mean(axis=0))
        terms["impedance_ripple_db"] = _rms(ripple @ z_db)
        return terms

    def score_db(self, terms: Mapping[str, float]) -> float:
        return float(sum(self.weights[name] * value for name, value in terms.items()))


def _rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _off_trend(frequencies_hz: np.ndarray) -> np.ndarray:
    """Matrix that takes from a curve its trend: at each frequency, the straight line fitted
    over the half octave to either side (as far as the band goes)."""
    x = np.log2(frequencies_hz)
    matrix = np.eye(len(x))
    for i, centre in enumerate(x):
        near = np.flatnonzero(np.abs(x - centre) <= 0.5 + 1e-9)
        columns = np.column_stack([np.ones(len(near)), x[near] - centre])
        matrix[i, near] -= np.linalg.pinv(columns)[0]
    return matrix


def evaluate_round_body(body: RoundBody, goal: RoundHornGoal, *, order: int = 6, density: int = 1) -> dict[str, float]:
    """The goal's terms in dB for one body. ``density`` multiplies the frequencies per octave."""
    if body.baffled and max(goal.angles_deg) > 90:
        raise ValueError("a horn in a baffle has no field beyond 90 degrees")
    front = max(z for z, _ in body.points)
    angles = np.append(0.0, goal.angles_deg)
    f = goal.frequencies_hz(density)
    solutions = [solve_round_body(body, float(x), order=order) for x in f]
    spl = np.array([s.polar_spl_db(angles, goal.distance_m, front) for s in solutions])
    return goal.terms_db(f, spl[:, 1:] - spl[:, :1], [s.source_impedance_normalized for s in solutions])


def shape_builder(shape: str, *, back_thickness_m: float | None = None, **fixed: float) -> BuildBody:
    """Builder for a shape of ``os_lem.profiles``; the values not fixed here are left to the search.

    ``back_thickness_m`` closes the back as ``profiles.closed_back`` does; without it
    the mouth is flush in an infinite baffle.
    """
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; known: {', '.join(SHAPES)}")

    def build(**values: float) -> RoundBody:
        wall = SHAPES[shape](**fixed, **values).wall
        return horn_body(wall, None if back_thickness_m is None else closed_back(wall, back_thickness_m))

    return build


@dataclass(frozen=True)
class Design:
    values: dict[str, float]
    terms_db: dict[str, float]
    score_db: float


@dataclass(frozen=True)
class OptimizationResult:
    """``start`` and ``best`` are scored again after the search, with twice the frequencies and a
    finer field solution, so they differ a little from the search's own ``history``."""

    start: Design
    best: Design
    improved: bool  # False: the search found nothing better, and best is the start
    at_bounds: tuple[str, ...]  # values of best that lie on a bound: a wider one may help
    history: tuple[Design, ...]  # every design solved, in order
    rejected: int  # designs refused without a field solution: impossible or too large
    stopped: bool  # by ``progress``


class _Finished(Exception):
    """The evaluations of this stage are used up."""


class _Stopped(Exception):
    """The caller asked to stop."""


def optimize_round_horn(
    build: BuildBody,
    bounds: Mapping[str, tuple[float, float]],
    start: Mapping[str, float],
    goal: RoundHornGoal,
    *,
    max_depth_m: float = math.inf,
    max_diameter_m: float = math.inf,
    global_evaluations: int = 96,
    local_evaluations: int = 32,
    local_starts: int = 2,
    seed: int = 17,
    progress: Callable[[int, float], object] | None = None,
) -> OptimizationResult:
    """Search the values between ``bounds`` for the lowest score of ``goal``, from ``start``.

    ``build(**values)`` returns the body; a ValueError from it marks an impossible design.
    ``max_depth_m`` and ``max_diameter_m`` limit the whole body, back included. An evaluation is
    one design at all frequencies of the goal. ``progress(designs solved, best score so far)`` is
    called after each one; if it returns True the search ends with the best design so far.
    The same input and seed give the same search, but for rounding: the field solver's threads add up in
    another order each time (1e-15), which can move the last steps a little.
    """
    names = tuple(bounds)
    low, high = (np.array([bounds[n][i] for n in names], dtype=float) for i in (0, 1))
    if not names or not np.all(np.isfinite([low, high])) or np.any(low >= high):
        raise ValueError("bounds must give at least one value a finite (low, high) with low < high")
    if set(start) != set(names):
        raise ValueError("start must give a value for exactly the names in bounds")
    x0 = (np.array([start[n] for n in names], dtype=float) - low) / (high - low)
    if not np.all((x0 >= 0) & (x0 <= 1)):
        raise ValueError("start must lie within the bounds")
    population = max(8, 4 * len(names))
    if global_evaluations < population or local_evaluations < 1 or local_starts < 0:
        raise ValueError(f"global_evaluations must be >= {population} here, local_evaluations >= 1, local_starts >= 0")
    if not (max_depth_m > 0 and max_diameter_m > 0):
        raise ValueError("max_depth_m and max_diameter_m must be > 0")

    def body_of(values: dict[str, float]) -> tuple[RoundBody, float]:
        """The body and by what fraction it exceeds the limits."""
        body = build(**values)
        points = np.array(body.points)
        depth, diameter = np.ptp(points[:, 0]), 2 * points[:, 1].max()
        return body, max(depth / max_depth_m - 1, 0) + max(diameter / max_diameter_m - 1, 0)

    if body_of({n: float(start[n]) for n in names})[1] > 0:
        raise ValueError("start exceeds max_depth_m or max_diameter_m")

    solved: list[tuple[np.ndarray, Design]] = []
    seen: dict[tuple[float, ...], float] = {}
    rejected = budget = 0

    def score(x: np.ndarray) -> float:
        nonlocal rejected, budget
        key = tuple(np.round(x, 9))
        if key in seen:
            return seen[key]
        values = {n: float(a + u * (b - a)) for n, a, b, u in zip(names, low, high, x)}
        try:
            body, excess = body_of(values)
        except ValueError:
            body, excess = None, 0.0
        if body is None or excess > 0:
            rejected += 1
            seen[key] = IMPOSSIBLE if body is None else TOO_LARGE * (1 + excess)
            return seen[key]
        if budget == 0:
            raise _Finished
        budget -= 1
        terms = evaluate_round_body(body, goal, order=4)
        design = Design(values, terms, goal.score_db(terms))
        solved.append((np.array(x), design))
        seen[key] = design.score_db
        if progress is not None and progress(len(solved), min(d.score_db for _, d in solved)) is True:
            raise _Stopped
        return design.score_db

    stopped = False
    try:
        budget = 1
        score(x0)
        budget = global_evaluations - 1
        first = np.random.default_rng(seed).uniform(size=(population, len(names)))
        first[0] = x0
        try:
            differential_evolution(
                score, [(0, 1)] * len(names), init=first, seed=seed, polish=False, tol=0, atol=0,
                maxiter=math.ceil(global_evaluations / population),
            )
        except _Finished:
            pass
        origins: list[np.ndarray] = []
        for x, _ in sorted(solved, key=lambda pair: pair[1].score_db):
            if len(origins) < local_starts and all(np.linalg.norm(x - y) >= 0.15 for y in origins):
                origins.append(x)
        for x in origins:
            budget = local_evaluations
            near = list(zip(np.maximum(0, x - 0.15), np.minimum(1, x + 0.15)))
            try:
                # maxiter ends it where rejected designs, which cost no budget, are all around.
                minimize(score, x, method="Powell", bounds=near, options={"maxiter": 20, "xtol": 1e-3, "ftol": 1e-4})
            except _Finished:
                pass
    except _Stopped:
        stopped = True

    def check(design: Design) -> Design:
        terms = evaluate_round_body(body_of(design.values)[0], goal, order=6, density=2)
        return Design(design.values, terms, goal.score_db(terms))

    first_design = solved[0][1]
    x_best, found = min(solved, key=lambda pair: pair[1].score_db)
    checked_start = check(first_design)
    checked_best = checked_start if found is first_design else check(found)
    improved = checked_best.score_db < checked_start.score_db
    if not improved:
        checked_best, x_best = checked_start, x0
    return OptimizationResult(
        start=checked_start,
        best=checked_best,
        improved=improved,
        at_bounds=tuple(n for n, u in zip(names, x_best) if min(u, 1 - u) < 0.005),
        history=tuple(d for _, d in solved),
        rejected=rejected,
        stopped=stopped,
    )
