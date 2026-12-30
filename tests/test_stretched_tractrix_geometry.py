from __future__ import annotations

import math

import numpy as np
import pytest

from os_lem.elements.waveguide_1d import (
    PROFILES,
    area_at_position,
    segment_midpoint_areas,
)
from os_lem.errors import ValidationError
from os_lem.parser import normalize_model


def test_stretched_tractrix_area_progression_is_monotone_and_endpoint_preserving() -> None:
    length_m = 0.4
    a0 = 10e-4
    a1 = 50e-4
    xs = np.linspace(0.0, length_m, 11)
    areas = np.array([area_at_position(length_m, a0, a1, float(x), profile="stretched_tractrix") for x in xs])
    np.testing.assert_allclose(areas[0], a0)
    np.testing.assert_allclose(areas[-1], a1)
    assert np.all(np.diff(areas) > 0.0)


def test_stretched_tractrix_midpoint_areas_differ_from_conical_and_exponential_for_nonuniform_flare() -> None:
    length_m = 0.4
    a0 = 10e-4
    a1 = 50e-4
    stretched_mid = segment_midpoint_areas(length_m, a0, a1, 8, profile="stretched_tractrix")
    conical_mid = segment_midpoint_areas(length_m, a0, a1, 8, profile="conical")
    exponential_mid = segment_midpoint_areas(length_m, a0, a1, 8, profile="exponential")
    assert np.max(np.abs(stretched_mid - conical_mid)) > 0.0
    assert np.max(np.abs(stretched_mid - exponential_mid)) > 0.0


def _distance_from_mouth(r: np.ndarray, a: float) -> np.ndarray:
    """The tractrix in closed form, x(r), with mouth radius a."""
    root = np.sqrt(a * a - r * r)
    return a * np.log((a + root) / r) - root


@pytest.mark.parametrize("stretch", [0.5, 1.0, 2.0])
def test_it_is_the_closed_form_tractrix_stretched_in_x_only(stretch: float) -> None:
    throat, mouth = 0.0127, 0.15
    own_length = float(_distance_from_mouth(np.array(throat), mouth))
    length = stretch * own_length

    def radius(x: float) -> float:
        area = area_at_position(length, math.pi * throat**2, math.pi * mouth**2, x, "stretched_tractrix")
        return math.sqrt(area / math.pi)

    x = np.linspace(0.0, length, 41)[:-1]
    r = np.array([radius(v) for v in x])
    np.testing.assert_allclose(_distance_from_mouth(r, mouth) * stretch, length - x, rtol=1e-9)

    # What makes a tractrix: the tangent from the wall to the axis is as long as the mouth radius.
    h = 1e-6 * length
    r_plus, r_minus = radius(0.5 * length + h), radius(0.5 * length - h)
    slope = (r_plus - r_minus) / (2 * h)
    tangent = 0.5 * (r_plus + r_minus) * math.sqrt(1 + 1 / slope**2)
    assert (abs(tangent / mouth - 1) < 1e-6) == (stretch == 1.0)


def test_old_name_is_refused_with_the_new_one() -> None:
    assert "tractrix" not in PROFILES
    with pytest.raises(ValueError, match="stretched_tractrix"):
        area_at_position(0.4, 10e-4, 50e-4, 0.2, profile="tractrix")
    model = {
        "driver": {
            "id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 0.01, "Cms": 5e-4,
            "Rms": 0.5, "Sd": 0.0132, "node_front": "front", "node_rear": "rear",
        },
        "elements": [
            {"id": "f", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": 0.0132},
            {
                "id": "horn", "type": "waveguide_1d", "node_a": "rear", "node_b": "mouth", "length": 0.4,
                "area_start": 10e-4, "area_end": 50e-4, "profile": "tractrix",
            },
            {"id": "m", "type": "radiator", "node": "mouth", "model": "infinite_baffle_piston", "area": 50e-4},
        ],
        "observations": [{"id": "z", "type": "input_impedance", "target": "d"}],
    }  # fmt: skip
    with pytest.raises(ValidationError, match=r"waveguide_1d\[horn\].*stretched_tractrix"):
        normalize_model(model)
    model["elements"][1]["profile"] = "stretched_tractrix"
    assert normalize_model(model)[0].waveguides[0].profile == "stretched_tractrix"
