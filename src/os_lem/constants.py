"""Frozen v1 numerical constants."""

from __future__ import annotations

import math
from dataclasses import dataclass

RHO0: float = 1.2041
C0: float = 343.2
Z0: float = RHO0 * C0
P_REF: float = 20e-6
DEFAULT_DRIVE_V_RMS: float = 2.83
PI: float = math.pi

VALIDATION_REL_TOL: float = 1e-6
VALIDATION_ABS_TOL: float = 1e-12

PARSER_REL_TOL: float = 5e-3
PARSER_ABS_TOL: float = 1e-12


@dataclass(frozen=True, slots=True)
class Air:
    """The air of a model. Without values it is the air every model had before they could be given."""

    sound_speed_m_per_s: float = C0
    density_kg_per_m3: float = RHO0

    @property
    def impedance_pa_s_per_m(self) -> float:
        """rho*c, of a plane wave."""
        return self.density_kg_per_m3 * self.sound_speed_m_per_s

    @property
    def stiffness_pa(self) -> float:
        """rho*c^2: pressure per relative change of volume."""
        return self.density_kg_per_m3 * self.sound_speed_m_per_s * self.sound_speed_m_per_s


AIR = Air()
