"""Segmented 1D waveguide (plane-wave transfer matrices) and flare geometry.

Area profiles, with x running from node_a (0) to node_b (length):

- conical:     radius is linear in x
- exponential: log(area) is linear in x
- stretched_tractrix: the tractrix through the given end radii, stretched in x to the given
  length. It is a tractrix only if that length is the tractrix's own.

A profile may also be a table of (x, radius) points from ``os_lem.profiles``;
the radius is linear between them.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..constants import AIR, Air


def _propagation_constant(omega: float, loss_np_per_m: float, air: Air) -> complex:
    return complex(loss_np_per_m, omega / air.sound_speed_m_per_s)


def _characteristic_impedance_acoustic(area_m2: float, air: Air) -> float:
    return air.impedance_pa_s_per_m / area_m2


def propagation_and_impedance(omega, area_m2, loss_np_per_m=0.0, flow_resistivity=0.0, air: Air = AIR):
    """Miki (1990), Eqs 30–34, SI units, exp(+j omega t).

    DOI 10.1250/ast.11.19. Density is not a universal substitute for resistivity.
    sigma=0 preserves the unfilled air model exactly.
    """
    gamma = _propagation_constant(omega, loss_np_per_m, air)
    zc = _characteristic_impedance_acoustic(area_m2, air)
    if flow_resistivity > 0:
        ratio = (omega / (2 * math.pi)) / flow_resistivity
        zc = zc * (1 + (0.070 - 0.107j) * ratio**-0.632)
        gamma += (omega / air.sound_speed_m_per_s) * (0.160 + 0.109j) * ratio**-0.618
    return gamma, zc


PROFILES = ("conical", "exponential", "stretched_tractrix")


def check_profile_name(profile: str) -> None:
    if profile == "tractrix":
        raise ValueError(
            "profile 'tractrix' is now called 'stretched_tractrix': it is a tractrix stretched to the given "
            "length, not a true one. Same shape and results under the new name"
        )
    if profile not in PROFILES:
        raise ValueError(f"profile {profile!r} is not supported; expected one of {', '.join(PROFILES)}")


def _stretched_tractrix_radius(radius_start_m: float, radius_end_m: float, fraction: float) -> float:
    if radius_end_m < radius_start_m:
        raise ValueError("stretched_tractrix requires area_end_m2 >= area_start_m2")
    if radius_start_m == radius_end_m:
        return radius_start_m

    # Tractrix: r = a / cosh(u), x = a * (u - tanh(u)) measured back from the mouth.
    u_start = math.acosh(radius_end_m / radius_start_m)
    target = (1.0 - fraction) * (u_start - math.tanh(u_start))
    lo, hi = 0.0, u_start
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if mid - math.tanh(mid) < target:
            lo = mid
        else:
            hi = mid
    return radius_end_m / math.cosh(0.5 * (lo + hi))


def area_at_position(
    length_m: float,
    area_start_m2: float,
    area_end_m2: float,
    x_m: float,
    profile: str | tuple[tuple[float, float], ...] = "conical",
) -> float:
    """Cross-section area at x_m; positions outside the line are clamped to its ends."""
    if isinstance(profile, str):
        check_profile_name(profile)
    if length_m <= 0.0:
        raise ValueError("length_m must be > 0")
    if area_start_m2 <= 0.0 or area_end_m2 <= 0.0:
        raise ValueError("areas must be > 0")

    fraction = min(max(float(x_m) / length_m, 0.0), 1.0)
    if fraction == 0.0:
        return float(area_start_m2)
    if fraction == 1.0:
        return float(area_end_m2)
    if not isinstance(profile, str):
        x, r = np.asarray(profile, dtype=float).T
        return float(math.pi * np.interp(x_m, x, r) ** 2)
    if profile == "exponential":
        return float(area_start_m2 * (area_end_m2 / area_start_m2) ** fraction)

    r_start = math.sqrt(area_start_m2 / math.pi)
    r_end = math.sqrt(area_end_m2 / math.pi)
    if profile == "conical":
        radius = r_start + (r_end - r_start) * fraction
    else:
        radius = _stretched_tractrix_radius(r_start, r_end, fraction)
    return float(math.pi * radius * radius)


@lru_cache(maxsize=256)  # asked for again at every frequency
def segment_midpoint_areas(
    length_m: float,
    area_start_m2: float,
    area_end_m2: float,
    segments: int,
    profile: str | tuple[tuple[float, float], ...] = "conical",
) -> np.ndarray:
    if segments <= 0:
        raise ValueError("segments must be > 0")
    dx = length_m / segments
    areas = np.array(
        [area_at_position(length_m, area_start_m2, area_end_m2, (i + 0.5) * dx, profile) for i in range(segments)],
        dtype=float,
    )
    areas.setflags(write=False)
    return areas


MIN_SEGMENTS, MAX_SEGMENTS = 8, 16384
SEGMENT_ERROR_CHOSEN = 0.001  # allowed where we choose the number of segments
SEGMENT_ERROR_WARNING = 0.005  # above this, a given number is called too coarse


def _line_scattering(travel_np: np.ndarray, areas_m2: np.ndarray) -> np.ndarray:
    """Waves that leave a stepped line for a wave of 1 sent in, shape (3, frequencies).

    Reflected at node_a, reflected at node_b, and passed through; normalized to power and to
    the end areas (first and last entry), with one segment for each area between. ``travel_np``
    is gamma * length of the whole line. Every value is bounded, whatever the line is connected to.
    """
    step = np.exp(-travel_np / (len(areas_m2) - 2))
    reflections = (areas_m2[:-1] - areas_m2[1:]) / (areas_m2[:-1] + areas_m2[1:])
    at_a, at_b, through = np.zeros_like(step), np.zeros_like(step), np.ones_like(step)
    for i, r in enumerate(reflections):
        if i:
            at_b, through = at_b * step**2, through * step
        between = 1.0 / (1.0 - at_b * r)
        at_a = at_a + through**2 * r * between
        at_b = (1.0 - r * r) * at_b * between - r
        through = through * math.sqrt(1.0 - r * r) * between
    return np.array([at_a, at_b, through])


def segment_error(travel_np, length_m, area_start_m2, area_end_m2, profile, segments: int, finer: int) -> np.ndarray:
    """How far a line of ``segments`` steps is from one of ``finer`` steps, per frequency.

    The larger of two things: the change of the waves it reflects and passes on, relative to the
    wave sent in; and the relative change of its total acoustic mass or compliance, which
    decides at low frequencies, where the first is small for any line.
    """
    scattering, mass_and_compliance = [], []
    for n in (segments, finer):
        areas = segment_midpoint_areas(length_m, area_start_m2, area_end_m2, n, profile)
        scattering.append(_line_scattering(travel_np, np.array([area_start_m2, *areas, area_end_m2])))
        mass_and_compliance.append(np.array([np.mean(1.0 / areas), np.mean(areas)]))
    static = np.max(np.abs(mass_and_compliance[0] / mass_and_compliance[1] - 1.0))
    return np.maximum(np.max(np.abs(scattering[0] - scattering[1]), axis=0), static)


def segments_needed(travel_np, length_m, area_start_m2, area_end_m2, profile) -> tuple[int, float]:
    """Number of segments for which doubling it changes the line by less than SEGMENT_ERROR_CHOSEN,
    and the change that is left."""
    def change(n):
        return float(np.max(segment_error(travel_np, length_m, area_start_m2, area_end_m2, profile, n, 2 * n)))

    # The steps of a line reflect in phase where a segment is half a wave long; there, doubling the
    # number may change nothing. So start well below. A line of constant area has no steps.
    areas = segment_midpoint_areas(length_m, area_start_m2, area_end_m2, MIN_SEGMENTS, profile)
    if np.allclose([*areas, area_end_m2], area_start_m2, rtol=1e-12, atol=0.0):
        return MIN_SEGMENTS, 0.0
    n = min(max(MIN_SEGMENTS, math.ceil(np.max(np.abs(np.imag(travel_np))) / 1.5)), MAX_SEGMENTS)
    while (left := change(n)) > SEGMENT_ERROR_CHOSEN and 2 * n <= MAX_SEGMENTS:
        n *= 2
    return n, left


def uniform_segment_transfer(
    omega: float,
    length_m: float,
    area_m2: float,
    loss_np_per_m: float = 0.0,
    flow_resistivity: float = 0.0,
    air: Air = AIR,
) -> np.ndarray:
    gamma, zc_a = propagation_and_impedance(omega, area_m2, loss_np_per_m, flow_resistivity, air)
    gl = gamma * length_m
    c = np.cosh(gl)
    s = np.sinh(gl)
    return np.array(
        [
            [c, zc_a * s],
            [s / zc_a, c],
        ],
        dtype=complex,
    )


def uniform_segment_admittance(
    omega: float,
    length_m: float,
    area_m2: float,
    loss_np_per_m: float = 0.0,
    flow_resistivity: float = 0.0,
    air: Air = AIR,
) -> np.ndarray:
    gamma, zc_a = propagation_and_impedance(omega, area_m2, loss_np_per_m, flow_resistivity, air)
    gl = gamma * length_m
    s = np.sinh(gl)
    c = np.cosh(gl)
    if abs(s) < 1e-15:
        raise ZeroDivisionError("sinh(gamma*L) too small for stable csch/coth evaluation at this frequency")
    coth = c / s
    csch = 1.0 / s
    return np.array(
        [
            [(1.0 / zc_a) * coth, -(1.0 / zc_a) * csch],
            [-(1.0 / zc_a) * csch, (1.0 / zc_a) * coth],
        ],
        dtype=complex,
    )
