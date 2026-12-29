"""Segmented 1D waveguide (plane-wave transfer matrices) and flare geometry.

Area profiles, with x running from node_a (0) to node_b (length):

- conical:     radius is linear in x
- exponential: log(area) is linear in x
- tractrix:    tractrix contour stretched to the given end radii and length

A profile may also be a table of (x, radius) points from ``os_lem.profiles``;
the radius is linear between them.
"""

from __future__ import annotations

import math

import numpy as np

from ..constants import C0, RHO0


def _propagation_constant(omega: float, loss_np_per_m: float = 0.0) -> complex:
    return complex(loss_np_per_m, omega / C0)


def _characteristic_impedance_acoustic(area_m2: float) -> float:
    return RHO0 * C0 / area_m2


def propagation_and_impedance(omega, area_m2, loss_np_per_m=0.0, flow_resistivity=0.0):
    """Miki (1990), Eqs 30–34, SI units, exp(+j omega t).

    DOI 10.1250/ast.11.19. Density is not a universal substitute for resistivity.
    sigma=0 preserves the unfilled air model exactly.
    """
    gamma = _propagation_constant(omega, loss_np_per_m)
    zc = _characteristic_impedance_acoustic(area_m2)
    if flow_resistivity > 0:
        ratio = (omega / (2 * math.pi)) / flow_resistivity
        zc = zc * (1 + (0.070 - 0.107j) * ratio**-0.632)
        gamma += (omega / C0) * (0.160 + 0.109j) * ratio**-0.618
    return gamma, zc


PROFILES = ("conical", "exponential", "tractrix")


def _tractrix_radius(radius_start_m: float, radius_end_m: float, fraction: float) -> float:
    if radius_end_m < radius_start_m:
        raise ValueError("tractrix profile requires area_end_m2 >= area_start_m2")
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
    if isinstance(profile, str) and profile not in PROFILES:
        raise ValueError(f"unsupported waveguide_1d profile {profile!r}; expected one of {PROFILES}")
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
        radius = _tractrix_radius(r_start, r_end, fraction)
    return float(math.pi * radius * radius)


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
    return np.array(
        [area_at_position(length_m, area_start_m2, area_end_m2, (i + 0.5) * dx, profile) for i in range(segments)],
        dtype=float,
    )


def segment_endpoint_positions(length_m: float, segments: int) -> np.ndarray:
    if segments <= 0:
        raise ValueError("segments must be > 0")
    return np.linspace(0.0, length_m, segments + 1, dtype=float)


def uniform_segment_transfer(
    omega: float,
    length_m: float,
    area_m2: float,
    loss_np_per_m: float = 0.0,
    flow_resistivity: float = 0.0,
) -> np.ndarray:
    gamma, zc_a = propagation_and_impedance(omega, area_m2, loss_np_per_m, flow_resistivity)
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
) -> np.ndarray:
    gamma, zc_a = propagation_and_impedance(omega, area_m2, loss_np_per_m, flow_resistivity)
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


def segment_sample_state(
    omega: float,
    x_m: float,
    area_m2: float,
    pressure_left: complex,
    flow_left: complex,
    loss_np_per_m: float = 0.0,
    flow_resistivity: float = 0.0,
) -> np.ndarray:
    if x_m < 0.0:
        raise ValueError("x_m must be >= 0")
    transfer = uniform_segment_transfer(omega, x_m, area_m2, loss_np_per_m=loss_np_per_m, flow_resistivity=flow_resistivity)
    return transfer @ np.array([pressure_left, flow_left], dtype=complex)
