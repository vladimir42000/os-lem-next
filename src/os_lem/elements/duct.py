"""Duct element formulas."""

from __future__ import annotations

from ..constants import AIR, Air


def duct_mass(length_m: float, area_m2: float, air: Air = AIR) -> float:
    return air.density_kg_per_m3 * length_m / area_m2


def duct_impedance(omega: float, length_m: float, area_m2: float, air: Air = AIR) -> complex:
    return 1j * omega * duct_mass(length_m, area_m2, air)


def duct_admittance(omega: float, length_m: float, area_m2: float, air: Air = AIR) -> complex:
    return 1.0 / duct_impedance(omega, length_m, area_m2, air)
