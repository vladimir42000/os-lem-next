"""Stuffed waveguides: the Miki model (J. Acoust. Soc. Jpn. (E) 11, 1990, 19-24) on a uniform
line closed by a small box, against the closed form.

Where the model starts to give out power depends on the last digit of its printed constants:
at f / resistivity = 0.00081 with those used here, 0.00085 with 0.0699 for 0.070, 0.00105 with
the constants for 1000 f / resistivity. So no such number is written into the solver."""

import numpy as np
import pytest
from scipy.optimize import brentq

from os_lem import run_simulation
from os_lem.constants import C0, RHO0
from os_lem.errors import ValidationError

LENGTH, AREA, BOX = 0.8, 0.01, 1e-3


def miki(f, resistivity):
    """Propagation constant (1/m) and characteristic impedance (Pa s/m)."""
    x, k = f / resistivity, 2 * np.pi * f / C0
    alpha, beta = k * 0.160 * x**-0.618, k * (1 + 0.109 * x**-0.618)
    resistance, reactance = 1 + 0.070 * x**-0.632, -0.107 * x**-0.632
    return alpha + 1j * beta, RHO0 * C0 * (resistance + 1j * reactance)


def _simulate(frequencies, resistivity, segments=4, profile_hz=None, **line):
    observations = [
        {"id": "p", "type": "node_pressure", "target": "a"},
        {"id": "q", "type": "element_volume_velocity", "target": "line", "location": "a"},
    ]
    if profile_hz is not None:
        observations.append({"id": "profile", "type": "line_profile", "target": "line", "quantity": "pressure",
                             "frequency": profile_hz, "points": 5})
    return run_simulation({
        "driver": {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 1e-2, "Cms": 5e-4,
                   "Rms": 0.5, "Sd": 0.012, "node_front": "front", "node_rear": "a"},
        "elements": [
            {"id": "cone", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": 0.012},
            {"id": "line", "type": "waveguide_1d", "node_a": "a", "node_b": "b", "length": LENGTH, "area_start": AREA,
             "area_end": AREA, "profile": "conical", "segments": segments, "flow_resistivity": resistivity, **line},
            {"id": "box", "type": "volume", "node": "b", "value": BOX},
        ],
        "observations": observations,
    }, frequencies)


def lowest_passive_hz(resistivity):
    """Where Re(gamma / Zc), the loss per metre and Pa^2, changes sign."""
    def loss(f):
        gamma, zc = miki(f, resistivity)
        return (gamma / zc).real
    return brentq(loss, 1e-4 * resistivity, 1e-2 * resistivity, xtol=1e-12)


@pytest.mark.parametrize("segments", [1, 8])
@pytest.mark.parametrize("resistivity", [1000.0, 20000.0])
def test_stuffed_line_matches_the_closed_form(resistivity, segments):
    f = np.geomspace(20, 5000, 40)
    result = _simulate(f, resistivity, segments)
    gamma, zc = miki(f, resistivity)
    load, t = RHO0 * C0**2 / (2j * np.pi * f * BOX), np.tanh(gamma * LENGTH)
    exact = zc / AREA * (load + zc / AREA * t) / (zc / AREA + load * t)
    np.testing.assert_allclose(result.series["p"] / result.series["q"], exact, rtol=1e-9)


@pytest.mark.parametrize("loss, np_per_m", [(0.3, 0.3), ("2 dB/m", 2 / 8.685889638065037)])
def test_line_with_loss_matches_the_closed_form(loss, np_per_m):
    """No stuffing: the pressure wave falls by exp(-loss x), the impedance stays rho c / S."""
    f = np.geomspace(20, 5000, 40)
    result = _simulate(f, 0.0, loss=loss)
    load, zc = RHO0 * C0**2 / (2j * np.pi * f * BOX), RHO0 * C0 / AREA
    t = np.tanh((np_per_m + 2j * np.pi * f / C0) * LENGTH)
    np.testing.assert_allclose(result.series["p"] / result.series["q"], zc * (load + zc * t) / (zc + load * t), rtol=1e-9)


@pytest.mark.parametrize("resistivity", [1000.0, 5000.0, 50000.0])
def test_stuffing_that_gives_out_power_is_refused(resistivity):
    """Below the limit the model is active, above it extrapolated, absorbing and marked as such."""
    limit = lowest_passive_hz(resistivity)
    with pytest.raises(ValidationError, match="'line'.*gives out power"):
        _simulate([0.9999 * limit, 1000.0], resistivity)
    result = _simulate([1.0001 * limit, 1000.0], resistivity)
    assert any("extrapolation" in warning for warning in result.warnings)
    power = (result.series["p"] * result.series["q"].conj()).real  # into a line that ends in a lossless box
    assert np.all(power > 0)


def test_the_refusal_follows_the_material_and_not_a_fixed_number():
    """Other losses in the line can outweigh what the stuffing model gives out."""
    f = 0.9999 * lowest_passive_hz(5000.0)
    with pytest.raises(ValidationError):
        _simulate([f], 5000.0)
    assert (lambda s: (s["p"] * s["q"].conj()).real)(_simulate([f], 5000.0, loss=0.05).series) > 0


def test_a_line_profile_has_its_own_frequency():
    with pytest.raises(ValidationError, match="gives out power"):
        _simulate([1000.0], 50000.0, profile_hz=30.0)
    assert not any("extrapolation" in w for w in _simulate([1000.0], 50000.0, profile_hz=900.0).warnings)
    assert any("extrapolation" in w for w in _simulate([1000.0], 50000.0, profile_hz=100.0).warnings)
