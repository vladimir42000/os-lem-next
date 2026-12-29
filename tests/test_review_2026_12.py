"""Regressions from the December 2026 review. Expected values come from textbook
formulas or geometry, not from the code under test."""

import numpy as np
import pytest

from os_lem import profiles, read_outline_stl, read_response, run_simulation, write_bundle, write_frd
from os_lem.constants import C0

from test_outlines import WALL, _netgen_stl


def _model(observations):
    return {
        "driver": {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mms": 1e-3,
                   "Cms": 5e-5, "Rms": 0.5, "Sd": 15e-4, "node_front": "front", "node_rear": "rear"},
        "elements": [
            {"id": "a", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": "15 cm2"},
            {"id": "v", "type": "volume", "node": "rear", "value": 1e-3},
        ],
        "observations": observations,
    }


def _sum(id_, *distances):
    return {"id": id_, "type": "spl_sum", "terms": [{"target": "a", "distance": d} for d in distances]}


def test_sum_over_unequal_distances_keeps_the_path_phase():
    """Two equal point sources at r1 and r2: p2/p1 = (r1/r2) exp(-jk(r2-r1))."""
    observations = [_sum("near_far", 1.0, 1.5), _sum("far_near", 1.5, 1.0),
                    {"id": "one", "type": "spl", "target": "a", "distance": 1.0}]
    f = np.array([C0, 500.0, 2000.0])
    result = run_simulation(_model(observations), f)
    one = result.pressure_rms_pa("one")
    expected = one * (1 + (1 / 1.5) * np.exp(-2j * np.pi * f / C0 * 0.5))
    np.testing.assert_allclose(result.pressure_rms_pa("near_far"), expected, rtol=1e-12)
    np.testing.assert_allclose(result.pressure_rms_pa("far_near"), expected, rtol=1e-12)


def test_radiator_and_round_horn_are_summed_on_one_time_axis():
    """A short baffled tube at low frequency is a source like any other: at equal
    distance its phase must not differ from a piston's by the time of flight."""
    model = _model([
        {"id": "piston", "type": "spl", "target": "a", "distance": 3.0},
        {"id": "horn", "type": "spl", "target": "h", "distance": 3.0},
        {"id": "both", "type": "spl_sum",
         "terms": [{"target": "a", "distance": 3.0}, {"target": "h", "distance": 3.0}]},
    ])
    model["elements"].append(
        {"id": "h", "type": "round_horn", "node": "front", "profile": [(0.0, 0.02), (0.005, 0.02)]})
    f = 100.0
    result = run_simulation(model, [f])
    delay = np.exp(2j * np.pi * f / C0 * 3.0)  # the horn's field carries it, the piston's does not
    piston, horn, both = (result.pressure_rms_pa(n)[0] for n in ("piston", "horn", "both"))
    assert abs(np.angle(horn * delay / piston, deg=True)) < 3  # 315 degrees of flight removed
    np.testing.assert_allclose(both, piston + horn * delay, rtol=1e-9)


@pytest.mark.parametrize("frequencies", [[100.0, 100.0, 200.0], [300.0, 200.0, 100.0], [100.0, np.nan, 200.0]])
def test_group_delay_needs_an_increasing_frequency_axis(frequencies):
    model = _model([{"id": "z", "type": "input_impedance", "target": "d"},
                    {"id": "gd", "type": "group_delay", "target": "z"}])
    with pytest.raises(ValueError, match="frequencies"):
        run_simulation(model, frequencies)


@pytest.mark.parametrize("line", ["20,5 68,25 1.5", "20,5 68.25 1", "20,5\t68,25\t1.5"])
def test_mixed_decimal_marks_are_refused(tmp_path, line):
    path = tmp_path / "a.frd"
    path.write_text(line + "\n")
    with pytest.raises(ValueError, match="decimal"):
        read_response(path)


@pytest.mark.parametrize("phase", ["nan", "inf"])
def test_phase_must_be_a_number(tmp_path, phase):
    path = tmp_path / "a.frd"
    path.write_text(f"20 80 {phase}\n")
    with pytest.raises(ValueError, match="finite"):
        read_response(path)


@pytest.mark.parametrize("f, spl", [([20, 20], [80, 80]), ([30, 20], [80, 80]), ([20, 30], [80, np.nan])])
def test_no_file_is_written_that_cannot_be_read(tmp_path, f, spl):
    with pytest.raises(ValueError):
        write_frd(tmp_path / "a.frd", f, spl, [0, 0])
    assert not (tmp_path / "a.frd").exists()


def test_bundle_with_unordered_frequencies_leaves_nothing_behind(tmp_path):
    result = run_simulation(_model([{"id": "s", "type": "spl", "target": "a"}]), [200.0, 100.0])
    with pytest.raises(ValueError, match="increas"):
        write_bundle(result, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_stl_that_is_round_on_the_two_sections_only_is_refused(tmp_path):
    """r(phi) = r0 (1 + 0.2 sin^2(phi-a) sin^2(phi-b)) is r0 at phi = a and b."""
    round_stl = _netgen_stl(tmp_path / "round.stl", WALL, h=6.0)
    a, b = np.deg2rad([7.3, 114.3])
    lines = []
    for line in round_stl.read_text().splitlines():
        words = line.split()
        if words and words[0] == "vertex":
            x, y, z = map(float, words[1:])
            phi = np.arctan2(y, x)
            s = 1 + 0.2 * (np.sin(phi - a) * np.sin(phi - b)) ** 2
            line = f"vertex {x * s:.9f} {y * s:.9f} {z:.9f}"
        lines.append(line)
    path = tmp_path / "lumpy.stl"
    path.write_text("\n".join(lines))
    read_outline_stl(round_stl, unit="mm")
    with pytest.raises(ValueError, match="not round"):
        read_outline_stl(path, unit="mm")


def test_r_osse_that_starts_backwards_is_refused():
    with pytest.raises(ValueError, match="backwards"):
        profiles.r_osse(0.13, 0.0127, 39, 7.5, k=1.8, r=0.0, m=0.0, b=0.0, q=3.7)
