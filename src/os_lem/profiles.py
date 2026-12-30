"""Horn wall shapes, one definition for both solvers.

Every generator returns a ``HornProfile`` with the throat at z = 0:

- ``wall``: (z, r) points in metres, for the round-horn field solver;
- ``area_law``: (x, radius) points for the 1D solver, where pi*radius**2 is the
  wavefront area at distance x from the throat. It is None if a plane-wave
  model has no meaning (the wall turns back).

Angles are half angles (wall to axis) in degrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .constants import C0

Points = tuple[tuple[float, float], ...]

WALL_POINTS = 81
AREA_POINTS = 401


@dataclass(frozen=True)
class HornProfile:
    wall: Points
    area_law: Points | None

    @property
    def throat_radius_m(self) -> float:
        return self.wall[0][1]


def _points(z, r) -> Points:
    return tuple((float(a), float(b)) for a, b in zip(z, r))


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be > 0")


def _not_negative(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be >= 0")


def _acute(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or not 0 <= value < 90:
            raise ValueError(f"{name} must be at least 0 and below 90")


def hyperbolic(
    throat_radius_m: float, cutoff_hz: float, t: float, length_m: float, sound_speed_m_per_s: float = C0
) -> HornProfile:
    """Salmon family with plane wavefronts.

    S(x) = St * (cosh(x/x0) + t*sinh(x/x0))**2 with x0 = c / (2 pi cutoff).
    t = 1 is the exponential horn, t = 0 the catenoid.
    """
    _positive(throat_radius_m=throat_radius_m, cutoff_hz=cutoff_hz, length_m=length_m)
    _not_negative(t=t)
    x0 = sound_speed_m_per_s / (2 * math.pi * cutoff_hz)

    def radius(x):
        return throat_radius_m * (np.cosh(x / x0) + t * np.sinh(x / x0))

    z = np.linspace(0.0, length_m, WALL_POINTS)
    x = np.linspace(0.0, length_m, AREA_POINTS)
    return HornProfile(_points(z, radius(z)), _points(x, radius(x)))


def le_cleach(
    throat_radius_m: float,
    cutoff_hz: float,
    t: float,
    mouth_angle_deg: float = 90.0,
    sound_speed_m_per_s: float = C0,
) -> HornProfile:
    """Le Cleac'h horn: Salmon area law on equidistant, curved wavefronts.

    The wavefront starts flat at the throat, meets the wall at right angles and
    stays at the same distance from the one before it. With wall angle theta and
    distance x along the wall, the area S of such parallel surfaces obeys

        d2S/dx2 = 4 pi (1 - cos theta) + 2 pi r dtheta/dx,
        dS/dx = 2 pi r theta at the throat,

    and dr/dx = sin theta, dz/dx = cos theta. The horn ends where the wall
    reaches ``mouth_angle_deg``; above 90 degrees it rolls back.
    """
    _positive(throat_radius_m=throat_radius_m, cutoff_hz=cutoff_hz, mouth_angle_deg=mouth_angle_deg)
    _not_negative(t=t)
    if mouth_angle_deg > 180:
        raise ValueError("mouth_angle_deg must be <= 180")
    m = 2 * math.pi * cutoff_hz / sound_speed_m_per_s
    st = math.pi * throat_radius_m**2
    theta0 = t * m * throat_radius_m
    end = math.radians(mouth_angle_deg)
    if theta0 >= end:
        raise ValueError("the wall angle at the throat already exceeds mouth_angle_deg")

    def h(x):
        return np.cosh(m * x) + t * np.sinh(m * x)

    def rhs(x, state):
        _, r, theta = state
        dh = m * (np.sinh(m * x) + t * np.cosh(m * x))
        curvature = 2 * st * (dh * dh + (m * h(x)) ** 2)  # d2S/dx2
        return [math.cos(theta), math.sin(theta), (curvature / (2 * math.pi) - 2 * (1 - math.cos(theta))) / r]

    def mouth(x, state):
        return state[2] - end

    def turns_in(x, state):
        return rhs(x, state)[2]

    mouth.terminal = turns_in.terminal = True
    turns_in.direction = -1
    solution = solve_ivp(
        rhs, (0.0, 30 / m), [0.0, throat_radius_m, theta0], events=(mouth, turns_in),
        dense_output=True, rtol=1e-10, atol=1e-12,
    )
    if not solution.t_events[0].size:
        raise ValueError("no Le Cleac'h horn with these values reaches mouth_angle_deg")
    length = float(solution.t_events[0][0])
    z, r, _ = solution.sol(np.linspace(0.0, length, WALL_POINTS))
    x = np.linspace(0.0, length, AREA_POINTS)
    return HornProfile(_points(z, r), _points(x, throat_radius_m * h(x)))


def os_se(
    throat_radius_m: float,
    length_m: float,
    coverage_angle_deg: float,
    throat_angle_deg: float = 0.0,
    k: float = 1.0,
    s: float = 0.0,
    n: float = 4.0,
    q: float = 0.995,
) -> HornProfile:
    """OS-SE waveguide (M. Batik, at-horns.eu): oblate spheroidal plus termination.

    r(z) = sqrt((k r0)^2 + 2 k r0 z tan(a0) + z^2 tan(a)^2) + r0 (1 - k)
           + s L / q * (1 - (1 - (q z / L)^n)^(1/n))

    s = 0, k = 1, a0 = 0 is the plain oblate spheroidal waveguide.
    """
    _positive(throat_radius_m=throat_radius_m, length_m=length_m, n=n, q=q)
    _not_negative(k=k, s=s)
    _acute(coverage_angle_deg=coverage_angle_deg, throat_angle_deg=throat_angle_deg)
    if q > 1:
        raise ValueError("q must be <= 1")
    r0, a, a0 = throat_radius_m, math.radians(coverage_angle_deg), math.radians(throat_angle_deg)

    def radius(z):
        base = np.sqrt((k * r0) ** 2 + 2 * k * r0 * z * math.tan(a0) + (z * math.tan(a)) ** 2) + r0 * (1 - k)
        return base + s * length_m / q * (1 - (1 - (q * z / length_m) ** n) ** (1 / n))

    # Cluster points at the mouth, where the termination turns fast.
    def stations(count):
        return length_m * np.sin(np.linspace(0.0, math.pi / 2, count))

    z, x = stations(WALL_POINTS), stations(AREA_POINTS)
    return HornProfile(_points(z, radius(z)), _points(x, radius(x)))


def r_osse(
    mouth_radius_m: float,
    throat_radius_m: float,
    coverage_angle_deg: float,
    throat_angle_deg: float,
    k: float,
    r: float,
    m: float,
    b: float,
    q: float,
) -> HornProfile:
    """R-OSSE free-standing waveguide (M. Batik, at-horns.eu), parameter t from 0 to 1.

    x(t) = L (sqrt(r^2 + m^2) - sqrt(r^2 + (t - m)^2))
           + b L (sqrt(r^2 + (1 - m)^2) - sqrt(r^2 + m^2)) t^2
    y(t) = (1 - t^q) (sqrt(c1 + c2 L t + c3 (L t)^2) + r0 (1 - k))
           + t^q (R + L (1 - sqrt(1 + c3 (t - 1)^2)))
    c1 = (k r0)^2, c2 = 2 k r0 tan(a0), c3 = tan(a)^2,
    L  = (sqrt(c2^2 - 4 c3 (c1 - (R + r0 (k - 1))^2)) - c2) / (2 c3)
    """
    _positive(mouth_radius_m=mouth_radius_m, throat_radius_m=throat_radius_m, coverage_angle_deg=coverage_angle_deg, k=k, q=q)
    _not_negative(r=r, m=m, b=b)
    _acute(coverage_angle_deg=coverage_angle_deg, throat_angle_deg=throat_angle_deg)
    if mouth_radius_m <= throat_radius_m:
        raise ValueError("mouth_radius_m must exceed throat_radius_m")
    r0 = throat_radius_m
    c1 = (k * r0) ** 2
    c2 = 2 * k * r0 * math.tan(math.radians(throat_angle_deg))
    c3 = math.tan(math.radians(coverage_angle_deg)) ** 2
    length = (math.sqrt(c2**2 - 4 * c3 * (c1 - (mouth_radius_m + r0 * (k - 1)) ** 2)) - c2) / (2 * c3)

    def wall(t):
        x = length * (math.hypot(r, m) - np.hypot(r, t - m)) + b * length * (math.hypot(r, 1 - m) - math.hypot(r, m)) * t**2
        near = np.sqrt(c1 + c2 * length * t + c3 * (length * t) ** 2) + r0 * (1 - k)
        far = mouth_radius_m + length * (1 - np.sqrt(1 + c3 * (t - 1) ** 2))
        return x, (1 - t**q) * near + t**q * far

    z, radius = wall(np.linspace(0.0, 1.0, WALL_POINTS))
    if z[1] <= z[0]:
        raise ValueError("these r, m and b values start the wall backwards from the throat")
    zf, rf = wall(np.linspace(0.0, 1.0, AREA_POINTS))
    area_law = _points(zf, rf) if np.all(np.diff(zf) > 0) else None
    return HornProfile(_points(z, radius), area_law)


SHAPES = {"hyperbolic": hyperbolic, "le_cleach": le_cleach, "os_se": os_se, "r_osse": r_osse}


def closed_back(wall: Points, thickness_m: float) -> Points:
    """Outline from the mouth edge around the back to the axis, for a free-standing horn.

    A straight back from the mouth edge to behind the throat. It is a simple
    closing shape of our own, not part of any horn definition.
    """
    _positive(thickness_m=thickness_m)
    (z0, r0), (ze, re) = wall[0], wall[-1]
    back = ((ze - thickness_m, re), (z0 - thickness_m, r0 + thickness_m), (z0 - thickness_m, 0.0))
    path = np.array([wall[-1], *back])
    inner = np.array(wall)
    for a, b in zip(path, path[1:]):
        for c, d in zip(inner, inner[1:]):
            if _cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0:
                raise ValueError("the back crosses the horn wall; give the outside points instead")
    return back


def _cross(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
