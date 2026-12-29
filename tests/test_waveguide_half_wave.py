"""Waveguides at and around exact half waves, against closed-form solutions.

An admittance description of a line is infinite where the line is a whole number of
half waves long. The line itself is harmless there: it repeats its load, with the
sign changed for an odd number.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from os_lem import run_simulation
from os_lem.constants import C0, RHO0
from os_lem.elements.radiator import radiator_impedance
from os_lem.elements.waveguide_1d import segment_midpoint_areas, uniform_segment_transfer

LENGTH, AREA = 0.5, 0.01
Z0 = RHO0 * C0 / AREA
VOLTAGE, RE, LE, BL, MMS, CMS, RMS, SD = 2.83, 6.0, 1e-4, 8.0, 1e-2, 5e-4, 0.5, 0.012


def _volume(f, volume):
    return RHO0 * C0**2 / (2j * np.pi * f * volume)


def _pipe_end(f, area):
    return radiator_impedance("unflanged_piston", 2 * np.pi * f, area)


# name: (elements at node b, their impedance in Pa s/m3)
PIPE_END = {"id": "end", "type": "radiator", "node": "b", "model": "unflanged_piston", "area": AREA}
LOADS = {
    "open end": ([PIPE_END], lambda f: _pipe_end(f, AREA)),
    "2 l box": ([{"id": "box", "type": "volume", "node": "b", "value": 2e-3}], lambda f: _volume(f, 2e-3)),
    "almost closed": ([{"id": "box", "type": "volume", "node": "b", "value": 1e-6}], lambda f: _volume(f, 1e-6)),
    "open end and box": (
        [PIPE_END, {"id": "box", "type": "volume", "node": "b", "value": 2e-3}],
        lambda f: 1 / (1 / _pipe_end(f, AREA) + 1 / _volume(f, 2e-3)),
    ),
    "port": (
        [{"id": "port", "type": "duct", "node_a": "b", "node_b": "c", "length": 0.03, "area": 2e-4},
         {"id": "end", "type": "radiator", "node": "c", "model": "unflanged_piston", "area": 2e-4}],
        lambda f: 2j * np.pi * f * RHO0 * 0.03 / 2e-4 + _pipe_end(f, 2e-4),
    ),
}


def _simulate(f, load_elements, segments, points=33, **line):
    line = {"length": LENGTH, "area_start": AREA, "area_end": AREA, "profile": "conical", **line}
    model = {
        "driver": {"id": "d", "model": "em_explicit", "source_voltage_rms": VOLTAGE, "Re": RE, "Le": LE, "Bl": BL,
                   "Mms": MMS, "Cms": CMS, "Rms": RMS, "Sd": SD, "node_front": "front", "node_rear": "a"},
        "elements": [
            {"id": "cone", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": SD},
            {"id": "line", "type": "waveguide_1d", "node_a": "a", "node_b": "b", "segments": segments, **line},
            *load_elements,
        ],
        "observations": [
            {"id": "zin", "type": "input_impedance", "target": "d"},
            {"id": "pa", "type": "node_pressure", "target": "a"},
            {"id": "pb", "type": "node_pressure", "target": "b"},
            {"id": "qa", "type": "element_volume_velocity", "target": "line", "location": "a"},
            {"id": "qb", "type": "element_volume_velocity", "target": "line", "location": "b"},
            *({"id": q, "type": "line_profile", "target": "line", "quantity": q, "frequency": f, "points": points}
              for q in ("pressure", "volume_velocity", "particle_velocity")),
        ],
    }
    return run_simulation(model, [f])


def _exact(f, load, x):
    """Electrical impedance, and pressure and flow at x, of the driver on a uniform lossless line."""
    w, k = 2 * np.pi * f, 2 * np.pi * f / C0
    c, s = np.cos(k * LENGTH), np.sin(k * LENGTH)
    # for 1 m3/s into the load
    pa, qa = load * c + 1j * Z0 * s, c + 1j * load / Z0 * s
    front = radiator_impedance("infinite_baffle_piston", w, SD)
    mechanical = RMS + 1j * w * MMS + 1 / (1j * w * CMS) + SD**2 * (pa / qa + front)
    electrical = RE + 1j * w * LE + BL**2 / mechanical
    velocity = BL * (VOLTAGE / electrical) / mechanical
    qb = -SD * velocity / qa  # the cone's rear takes in what its front gives out
    c, s = np.cos(k * (LENGTH - x)), np.sin(k * (LENGTH - x))
    return electrical, qb * (load * c + 1j * Z0 * s), qb * (c + 1j * load / Z0 * s)


@pytest.mark.parametrize("segments", [1, 2, 8, 64])
@pytest.mark.parametrize("name", LOADS)
def test_uniform_line_at_and_near_half_waves(name, segments):
    elements, load = LOADS[name]
    for half_waves in (1, 2, 3, 8, 64, 65):
        for offset in (0.0, 1e-15, -1e-14, 1e-12, -1e-9, 1e-6, -1e-3, 0.3):
            f = half_waves * C0 / (2 * LENGTH) * (1 + offset)
            result = _simulate(f, elements, segments)
            series = result.series
            x = series["pressure"].x_m
            zin, pressure, flow = _exact(f, load(f), x)
            where = f"{half_waves} half waves, offset {offset}"

            np.testing.assert_allclose(series["zin"], zin, rtol=1e-9, err_msg=where)
            for quantity, exact in (("pressure", pressure), ("volume_velocity", flow)):
                limit = 1e-9 * np.max(np.abs(exact))
                np.testing.assert_allclose(series[quantity].values, exact, rtol=0, atol=limit, err_msg=where)
            np.testing.assert_allclose(series["particle_velocity"].values, series["volume_velocity"].values / AREA)
            for end, index in (("a", 0), ("b", -1)):
                np.testing.assert_allclose(series[f"p{end}"], pressure[index], rtol=1e-9, err_msg=where)
                np.testing.assert_allclose(series[f"q{end}"], flow[index], rtol=1e-9, err_msg=where)

            if offset == 0.0:
                sign = (-1) ** half_waves
                np.testing.assert_allclose(series["pa"], sign * series["pb"], rtol=1e-9, err_msg=where)
                np.testing.assert_allclose(series["qa"], sign * series["qb"], rtol=1e-9, err_msg=where)
                np.testing.assert_allclose(series["pa"] / series["qa"], load(f), rtol=1e-9, err_msg=where)


def test_flared_line_where_both_ends_can_be_pressure_nodes():
    """The same singularity in a horn: B = 0 in its transfer matrix [[A, B], [C, D]]."""
    segments, s1, s2 = 8, 24e-4, 200e-4
    areas = segment_midpoint_areas(LENGTH, s1, s2, segments)

    def chain(f):
        return np.linalg.multi_dot(
            [uniform_segment_transfer(2 * np.pi * f, LENGTH / segments, float(area)) for area in areas]
        )

    elements, load = LOADS["open end and box"]
    grid = np.arange(100.0, 6000.0, 20.0)
    b = np.array([chain(f)[0, 1].imag for f in grid])
    crossings = np.nonzero(b[1:] * b[:-1] < 0)[0]
    roots = [brentq(lambda f: chain(f)[0, 1].imag, *grid[i : i + 2], xtol=1e-12) for i in crossings]
    assert len(roots) == int(6000 * 2 * LENGTH / C0)  # one per half wave, beyond that of a segment (8)
    for f in roots:
        series = _simulate(f, elements, segments, area_start=s1, area_end=s2).series
        pa, qa = chain(f) @ [load(f), 1.0]
        np.testing.assert_allclose(series["pa"] / series["qa"], pa / qa, rtol=1e-8)
        np.testing.assert_allclose(series["pb"] / series["pa"], load(f) / pa, rtol=1e-8)


@pytest.mark.parametrize("segments", [1, 8])
def test_line_that_absorbs_everything_is_endless(segments):
    """1000 Np of loss: cosh and sinh overflow, the line does not."""
    series = _simulate(500.0, [PIPE_END], segments, loss=2000.0).series
    np.testing.assert_allclose(series["pa"] / series["qa"], Z0, rtol=1e-12)
    assert abs(series["pb"][0]) == 0.0
    assert np.all(np.isfinite(series["pressure"].values))
