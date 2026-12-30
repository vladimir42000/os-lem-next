"""Frozen v1 radiator formulas."""

from __future__ import annotations

import cmath
import math

from scipy.special import j1, struve

from ..constants import AIR, PI, Air

_FLANGED = {"n1": 0.182, "d1": 1.825, "d2": 0.649}
_UNFLANGED = {"n1": 0.167, "d1": 1.393, "d2": 0.457}


def piston_radius_from_area(area_m2: float) -> float:
    return math.sqrt(area_m2 / PI)


def _struve_h1_aarts_janssen(z: float) -> float:
    return float(struve(1, z))


def _z_baffled(ka: float) -> complex:
    x = 2.0 * ka
    if abs(x) < 1e-10:
        return 0.0j
    r1 = 1.0 - 2.0 * j1(x) / x
    x1 = 2.0 * _struve_h1_aarts_janssen(x) / x
    return complex(r1, x1)


def _z_pade(ka: float, *, n1: float, d1: float, d2: float) -> complex:
    """Open pipe end, normalized by rho*c/area: Z = (1 + R) / (1 - R) with
    R = -(1 + n1*s) / (1 + d1*s + d2*s^2), s = j*ka.

    Silva et al. 2009, arXiv 0811.3625, fitted up to ka = 3.83, where the first
    higher mode of the pipe starts to propagate. Beyond that it is extrapolated.
    """
    s = 1j * ka
    return ((d1 - n1) * s + d2 * s * s) / (2.0 + (d1 + n1) * s + d2 * s * s)


def radiator_impedance(model: str, omega: float, area_m2: float, air: Air = AIR) -> complex:
    a = piston_radius_from_area(area_m2)
    ka = (omega / air.sound_speed_m_per_s) * a

    if model == "infinite_baffle_piston":
        z = _z_baffled(ka)
    elif model == "flanged_piston":
        z = _z_pade(ka, **_FLANGED)
    elif model == "unflanged_piston":
        z = _z_pade(ka, **_UNFLANGED)
    else:
        raise ValueError(f"Unsupported radiator model: {model!r}")

    return (air.impedance_pa_s_per_m / area_m2) * z


_ALLOWED_RADIATION_SPACES = {"4pi", "2pi", "pi", "half_pi"}


def default_radiation_space_for_model(model: str) -> str:
    if model in {"infinite_baffle_piston", "flanged_piston"}:
        return "2pi"
    if model == "unflanged_piston":
        return "4pi"
    raise ValueError(f"Unsupported radiator model: {model!r}")


def normalize_radiation_space(space: str) -> str:
    token = str(space).strip()
    if token not in _ALLOWED_RADIATION_SPACES:
        raise ValueError(
            f"Unsupported radiation_space {space!r}; expected one of {sorted(_ALLOWED_RADIATION_SPACES)!r}"
        )
    return token


def solid_angle_for_radiation_space(space: str) -> float:
    token = normalize_radiation_space(space)
    if token == "4pi":
        return 4.0 * PI
    if token == "2pi":
        return 2.0 * PI
    if token == "pi":
        return PI
    return 0.5 * PI


def on_axis_gain(
    model: str, omega: float, area_m2: float, radiation_space: str | None = None, air: Air = AIR
) -> complex:
    """On-axis far-field pressure over that of a point source of the same flow.

    A piston in a baffle has 1, exactly. A thin open pipe end in free space has 2 / (1 - R) = 1 + Z,
    Z in units of rho*c/area: 1 at low ka, 2 (+6 dB) at high ka. Its axis pressure follows the wave that
    arrives at the mouth, p = j k a^2 / (2 r) p_in, which gives Levine and Schwinger's gain (ka)^2 / (1 - |R|^2).
    In a smaller space than 4pi the walls are not described, so nothing is known and 1 is kept.
    """
    if model != "unflanged_piston" or normalize_radiation_space(radiation_space or "4pi") != "4pi":
        return 1.0
    return 1.0 + radiator_impedance(model, omega, area_m2, air) * area_m2 / air.impedance_pa_s_per_m


def radiator_observation_transfer(
    model: str,
    omega: float,
    distance_m: float,
    *,
    radiation_space: str | None = None,
    air: Air = AIR,
) -> complex:
    """Far-field pressure of a point source per volume velocity, time of flight included."""
    if distance_m <= 0.0:
        raise ValueError("distance_m must be > 0")
    token = default_radiation_space_for_model(model) if radiation_space is None else normalize_radiation_space(radiation_space)
    coeff = 1j * omega * air.density_kg_per_m3 / (solid_angle_for_radiation_space(token) * distance_m)
    return coeff * cmath.exp(-1j * omega / air.sound_speed_m_per_s * distance_m)
