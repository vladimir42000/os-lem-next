"""Numerical convergence of the POC models, apart from any other program's curves.

A pass here says that the lines are cut finely enough and, for POC3, that the fine result is the
exact one of the circuit. It says nothing about how well either agrees with a measurement.
Default air; limits on a doubling are the provisional ones of docs/PLAN.md.
"""

import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.special import j1, struve

from test_reference_programs import ROOT, read_table

_spec = importlib.util.spec_from_file_location(
    "convergence_report", Path(__file__).resolve().parents[1] / "tools" / "convergence_report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

C, RHO = 343.2, 1.2041


def piston(f, area):
    """Radiation impedance in an infinite baffle, Pa s/m3."""
    x = 4 * np.pi * f / C * np.sqrt(area / np.pi)
    return RHO * C / area * (1 - 2 * j1(x) / x + 2j * struve(1, x) / x)


def line_input(f, length, area_a, area_b, load):
    """Impedance at a of a tube or cone with ``load`` at b: plane or spherical waves, no steps."""
    k, w = 2 * np.pi * f / C, 2 * np.pi * f
    if area_a == area_b:
        z0, t = RHO * C / area_a, np.tan(k * length)
        return z0 * (load + 1j * z0 * t) / (z0 + 1j * load * t)
    x_a = length * np.sqrt(area_a) / (np.sqrt(area_b) - np.sqrt(area_a))  # from the apex
    x_b = x_a + length

    def wave(x, area, sign):
        """Pressure and flow of a wave exp(-j sign k x) / x."""
        p = np.exp(-1j * sign * k * x) / x
        return p, -area * (-1j * sign * k - 1 / x) * p / (1j * w * RHO)

    (p1, u1), (p2, u2) = wave(x_b, area_b, 1), wave(x_b, area_b, -1)
    second = -(p1 - load * u1) / (p2 - load * u2)
    (p1, u1), (p2, u2) = wave(x_a, area_a, 1), wave(x_a, area_a, -1)
    return (p1 + second * p2) / (u1 + second * u2)


def exact_poc3(f):
    """Impedance magnitude (ohm) and peak excursion (mm) of reference/poc3/model.yaml, written out here."""
    s, sd = 2j * np.pi * f, 22e-4
    load = piston(f, 736e-4)
    load = line_input(f, 0.309, 439e-4, 736e-4, load)
    load = line_input(f, 0.877, 24e-4, 439e-4, load)
    load = line_input(f, 0.060, 100e-4, 100e-4, load)
    mechanical = 0.15 + s * 0.81e-3 + 1 / (s * 1.30e-3) + sd**2 * (load + piston(f, sd))
    z = 7.20 + s * 0.60e-3 + 1.71**2 / mechanical
    velocity = 2.83 / z * 1.71 / mechanical
    return np.abs(z), np.sqrt(2) * 1e3 * np.abs(velocity / s)


@lru_cache
def doubled(case):
    return dict(zip(report.QUANTITIES, (change for change, _ in report.largest_changes(case, 16, 32))))


OVER = pytest.mark.xfail(strict=True, reason="0.0053 dB at POC3 with 20000 frequencies, limit 0.005: open, see STATUS.md")


@pytest.mark.parametrize("case, quantity", [
    ("poc2", "ohm"), ("poc2", "dB"), ("poc2", "mm"),
    ("poc3", "ohm"), pytest.param("poc3", "dB", marks=OVER), ("poc3", "mm"),
])
def test_doubling_a_16x_refinement(case, quantity):
    change, limit = doubled(case)[quantity], report.LIMITS[report.QUANTITIES.index(quantity)]
    print(f"{case}: {change:.5f} {quantity} (limit {limit})")
    assert change < limit


def test_fine_poc3_is_the_exact_solution():
    f = report.FREQUENCIES
    impedance, _, excursion = report.on_grid("poc3", 32)
    exact_impedance, exact_excursion = exact_poc3(f)
    np.testing.assert_allclose(impedance, exact_impedance, rtol=0, atol=0.0005)
    np.testing.assert_allclose(excursion, exact_excursion, rtol=0, atol=1e-4)


def test_the_historical_poc3_limit_holds_only_as_stored():
    """200 to 1000 Hz against AKABAK's export, in default air. The limit of 0.071 ohm in
    ``test_reference_programs.py`` is met by the stored, coarse segments and not by the exact solution,
    so meeting it is no sign of accuracy."""
    f, reference = read_table(ROOT / "poc3" / "POC3IMP.ZMA", 1)
    band = (f >= 200) & (f <= 1000)
    f, reference = f[band], reference[band]
    stored, fine, exact = (np.abs(z - reference).max() for z in
                           (report.curves("poc3", 1, f)[0], report.curves("poc3", 32, f)[0], exact_poc3(f)[0]))
    print(f"largest from AKABAK: stored {stored:.4f}, 32x {fine:.4f}, exact {exact:.4f} ohm")
    assert stored == pytest.approx(0.0645, abs=0.0001)
    assert fine == pytest.approx(exact, abs=0.0001)
    assert exact == pytest.approx(0.1013, abs=0.0001)
