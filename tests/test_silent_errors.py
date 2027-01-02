"""Mistakes that used to give a plausible, wrong result without a word (audit of 2027-01-01)."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from os_lem import run_simulation
from os_lem.errors import ValidationError
from os_lem.parser import load_model
from os_lem.round_horn import horn_body, solve_round_body

EXAMPLES = Path(__file__).parent.parent / "examples"
F = [20.0, 100.0]


def vented():
    return load_model(EXAMPLES / "vented_box.yaml")


@pytest.mark.parametrize("face", ["node_front", "node_rear"])
def test_driver_face_without_an_element_is_refused(face):
    model = vented()
    model["driver"][face] = "misspelled"
    with pytest.raises(ValidationError, match=f"{face} 'misspelled' has no element"):
        run_simulation(model, F)


def test_examples_have_no_dead_end_duct():
    assert not any("no air flows" in w for w in run_simulation(vented(), F).warnings)


@pytest.mark.parametrize("end", ["node_a", "node_b"])
def test_misspelled_port_node_is_warned(end):
    model = vented()
    port = next(e for e in model["elements"] if e["type"] == "duct")
    port[end] = "misspelled"
    warnings = run_simulation(model, F).warnings
    assert any(w.startswith(f"{port['id']}: nothing else is at node 'misspelled'") for w in warnings)


def test_dead_end_duct_carries_no_flow():
    """What the warning says, against the same box without the duct."""
    model = vented()
    with_duct = deepcopy(model)
    with_duct["elements"].append(
        {"id": "stub", "type": "duct", "node_a": model["driver"]["node_rear"], "node_b": "end",
         "length": "10 cm", "area": "20 cm2"})
    result = run_simulation(with_duct, F)
    assert any(w.startswith("stub:") for w in result.warnings)
    np.testing.assert_allclose(result.zin_complex_ohm, run_simulation(model, F).zin_complex_ohm, rtol=1e-9)


def test_baffled_solution_has_no_field_behind_the_baffle():
    pytest.importorskip("ngsolve")
    body = horn_body([(0.0, 0.02), (0.1, 0.06)])
    solution = solve_round_body(body, 1000.0)
    assert np.all(np.isfinite(solution.pressure_rms_pa([1.0, 0.0], [0.0, 1.0])))  # on axis and in the baffle
    with pytest.raises(ValueError, match="behind"):
        solution.pressure_rms_pa(-1.0, 0.0)
    with pytest.raises(ValueError, match="behind"):
        solution.polar_spl_db([0, 180])
    with pytest.raises(ValueError, match="behind"):
        solution.beside(1000.1).pressure_rms_pa(-0.5, 0.5)
