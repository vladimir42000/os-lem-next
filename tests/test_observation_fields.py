"""What an observation says is either used or refused, never passed over."""

import copy

import pytest

from os_lem import run_simulation
from os_lem.errors import SchemaError, ValidationError

MODEL = {
    "driver": {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 1e-2, "Cms": 5e-4,
               "Rms": 0.5, "Sd": 0.012, "node_front": "front", "node_rear": "rear"},
    "elements": [
        {"id": "cone", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": 0.012},
        {"id": "port", "type": "duct", "node_a": "rear", "node_b": "out", "length": 0.1, "area": 2e-3},
        {"id": "line", "type": "waveguide_1d", "node_a": "rear", "node_b": "out", "length": 0.5, "area_start": 0.01,
         "area_end": 0.02, "profile": "conical", "segments": 4},
        {"id": "mouth", "type": "radiator", "node": "out", "model": "unflanged_piston", "area": 0.02},
    ],
    "observations": [],
}
SPL = {"id": "x", "type": "spl", "target": "cone"}
PROFILE = {"id": "x", "type": "line_profile", "target": "line", "frequency": 100, "quantity": "pressure", "points": 5}


def _run(observation, **line):
    model = copy.deepcopy(MODEL)
    model["observations"] = [observation]
    model["elements"][2].update(line)
    return run_simulation(model, [100.0, 200.0])


@pytest.mark.parametrize("observation, field", [
    ({**SPL, "distanse": "2 m"}, "distanse"),
    ({**SPL, "angle": 30}, "angle"),
    ({**SPL, "location": "a"}, "location"),
    ({"id": "x", "type": "spl_sum", "distance": "2 m", "terms": [{"target": "cone"}]}, "distance"),
    ({"id": "x", "type": "spl_sum", "terms": [{"target": "cone", "dist": "2 m"}]}, "dist"),
    ({"id": "x", "type": "node_pressure", "target": "rear", "distance": 1}, "distance"),
    ({**PROFILE, "location": "a"}, "location"),
])
def test_a_field_that_would_do_nothing_is_refused(observation, field):
    with pytest.raises(ValidationError, match=f"'x'.*{field}"):
        _run(observation)


@pytest.mark.parametrize("change", [
    {"points": None}, {"points": 5.9}, {"points": 1}, {"points": True}, {"quantity": "presure"}, {"frequency": None},
    {"target": "cone"},
])
def test_a_line_profile_is_checked_before_it_is_solved(change):
    observation = {key: value for key, value in {**PROFILE, **change}.items() if value is not None}
    with pytest.raises((ValidationError, SchemaError), match="'x'"):
        _run(observation)
    assert len(_run(PROFILE).series["x"].values) == 5


@pytest.mark.parametrize("segments", [8.9, True, 0, "many", None, float("nan"), float("inf")])
def test_segments_is_a_whole_number(segments):
    with pytest.raises((ValidationError, SchemaError), match="segments"):
        _run(SPL, segments=segments)


def test_whole_numbers_may_be_written_as_text_or_float():
    results = [_run(SPL, segments=segments).series["x"] for segments in (4, 4.0, "4")]
    assert results[0].tolist() == results[1].tolist() == results[2].tolist()


def test_flow_and_velocity_point_from_a_to_b_everywhere():
    """In at end a is positive, out at end b is positive, and a duct runs from node_a to node_b.

    What comes out of the line and the duct goes through the mouth."""
    model = copy.deepcopy(MODEL)
    model["observations"] = [
        *({"id": f"{kind}_{target}_{end}", "type": f"element_{name}", "target": target, "location": end}
          for kind, name in (("q", "volume_velocity"), ("v", "particle_velocity"))
          for target, end in (("line", "a"), ("line", "b"))),
        *({"id": f"q_{target}", "type": "element_volume_velocity", "target": target} for target in ("port", "mouth")),
        {"id": "u", "type": "cone_velocity", "target": "d"},
    ]  # fmt: skip
    s = run_simulation(model, [50.0, 400.0]).series
    assert s["q_line_b"] + s["q_port"] == pytest.approx(s["q_mouth"], rel=1e-9)
    assert s["q_line_a"] + s["q_port"] == pytest.approx(-0.012 * s["u"], rel=1e-9)
    assert s["v_line_a"] * 0.01 == pytest.approx(s["q_line_a"], rel=1e-12)
    assert s["v_line_b"] * 0.02 == pytest.approx(s["q_line_b"], rel=1e-12)


def test_each_term_of_a_sum_keeps_its_own_space():
    """The same source once into 4 pi and once into 2 pi: 1 + 2 times the pressure in 4 pi."""
    def spl(space):
        return abs(_run({**SPL, "radiation_space": space}).pressure_rms_pa("x"))

    both = {"id": "x", "type": "spl_sum", "radiation_space": "pi", "terms": [
        {"target": "cone", "radiation_space": "4pi"}, {"target": "cone", "radiation_space": "2pi"}]}
    assert abs(_run(both).pressure_rms_pa("x")) == pytest.approx(3 * spl("4pi"), rel=1e-12)
