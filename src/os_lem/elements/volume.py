"""Volume element formulas."""

from __future__ import annotations

from ..constants import AIR, Air


def volume_compliance(volume_m3: float, air: Air = AIR) -> float:
    return volume_m3 / air.stiffness_pa


def volume_admittance(omega: float, volume_m3: float, air: Air = AIR) -> complex:
    return 1j * omega * volume_compliance(volume_m3, air)
