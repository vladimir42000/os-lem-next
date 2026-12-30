"""A cone has a closed-form Webster solution, so check geometry and solver against it."""

import numpy as np
import pytest

from os_lem.api import run_simulation
from os_lem.constants import C0, RHO0
from os_lem.elements.waveguide_1d import area_at_position


def test_cone_radius_is_linear():
    # Half way between radius 1 and radius 3 (in arbitrary units) is radius 2.
    assert area_at_position(1.0, 1.0, 9.0, 0.5, "conical") == pytest.approx(4.0)


def closed_cone_throat_impedance(f, s1, s2, length):
    """Acoustic impedance p/U at the throat of a cone closed by a rigid wall at its mouth."""
    k = 2 * np.pi * f / C0
    a1, a2 = np.sqrt(s1 / np.pi), np.sqrt(s2 / np.pi)
    x1 = a1 * length / (a2 - a1)
    x2 = x1 + length
    # p = (A cos kx + B sin kx) / x with dp/dx = 0 at x2, and U = -S/(j w rho) dp/dx
    A, B = k * x2 * np.cos(k * x2) - np.sin(k * x2), k * x2 * np.sin(k * x2) + np.cos(k * x2)
    p = (A * np.cos(k * x1) + B * np.sin(k * x1)) / x1
    dp = (k * (B * np.cos(k * x1) - A * np.sin(k * x1)) - p) / x1
    return -1j * 2 * np.pi * f * RHO0 / s1 * p / dp


def test_closed_cone_matches_exact_solution():
    s1, s2, length = 24e-4, 439e-4, 0.877
    model = {
        "driver": {
            "id": "drv", "model": "em_explicit", "Re": 7.2, "Le": "0.6 mH", "Bl": 1.71, "Mmd": 0.00087,
            "Cms": 1.3e-3, "Rms": 0.15, "Sd": "22 cm2", "node_front": "front", "node_rear": "throat",
        },
        "elements": [
            {"id": "rad", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": "22 cm2"},
            {"id": "cone", "type": "waveguide_1d", "node_a": "throat", "node_b": "end", "length": "87.7 cm",
             "area_start": "24 cm2", "area_end": "439 cm2", "profile": "conical", "segments": 400},
        ],
        "observations": [
            {"id": "p", "type": "node_pressure", "target": "throat"},
            {"id": "u", "type": "element_volume_velocity", "target": "cone", "location": "a"},
        ],
    }
    f = np.geomspace(20, 2000, 60)
    r = run_simulation(model, f)
    z = r.series["p"] / r.series["u"]
    exact = closed_cone_throat_impedance(f, s1, s2, length)
    # Compare as a bounded reflection-like quantity so that resonance poles do not dominate.
    z0 = RHO0 * C0 / s1
    gamma, gamma_exact = (z - z0) / (z + z0), (exact - z0) / (exact + z0)
    assert np.max(np.abs(gamma - gamma_exact)) < 2e-3
