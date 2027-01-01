"""Round horn outlines from CSV and STL. The STL files come from Netgen, not from our code."""

from pathlib import Path

import numpy as np
import pytest

from os_lem import read_outline_csv, read_outline_stl, run_simulation
from os_lem.round_horn import horn_body, solve_round_body

# A conical horn, 12.7 mm throat, 100 mm mouth, 110 mm long, with a wall; (z, r) in mm.
WALL = [(0, 12.7), (110, 100), (110, 105), (0, 17.7)]
PROFILE = np.array([(0, 12.7), (110, 100)]) * 1e-3
# The wall's outer side, then our closing shape 5 mm behind the throat face.
OUTSIDE = np.array([(110, 105), (0, 17.7), (-5, 17.7), (-5, 0)]) * 1e-3


def _netgen_stl(path, wall, axis="z", h=2.0, degrees=360):
    occ = pytest.importorskip("netgen.occ")
    along = {"x": (1, 0, 0), "z": (0, 0, 1), "-x": (-1, 0, 0)}[axis]
    across = (0, 0, 1) if axis.endswith("x") else (1, 0, 0)
    corners = [occ.Pnt(*(z * a + r * b for a, b in zip(along, across))) for z, r in wall]
    edges = [occ.Segment(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
    solid = occ.Revolve(occ.Face(occ.Wire(edges)), occ.Axis((0, 0, 0), along), degrees)
    occ.OCCGeometry(solid).GenerateMesh(maxh=h, grading=0.3).Export(str(path), "STL Format")
    return path


@pytest.fixture(scope="module")
def cone_stl(tmp_path_factory):
    return _netgen_stl(tmp_path_factory.mktemp("stl") / "cone.stl", WALL)


def test_csv(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("# horn\nz,r\n0, 12.7\n110, 100  # mouth\n")
    np.testing.assert_allclose(read_outline_csv(path, unit="mm"), PROFILE)
    path.write_text("z1 r1\n0 12,7\n110 100\n")
    np.testing.assert_allclose(read_outline_csv(path, unit="mm"), PROFILE)
    path.write_text("z 0\n0 12.7\n110 100\n")
    with pytest.raises(ValueError, match="expected z and r"):
        read_outline_csv(path, unit="mm")
    path.write_text("0;1,27\n11;10\n")
    np.testing.assert_allclose(read_outline_csv(path, unit="cm"), PROFILE)
    path.write_text("0 12.7\n110\n")
    with pytest.raises(ValueError, match="expected z and r"):
        read_outline_csv(path, unit="mm")
    with pytest.raises(ValueError, match="unit"):
        read_outline_csv(path, unit="inch")


def test_stl_section_recovers_the_cone(cone_stl):
    profile, outside = read_outline_stl(cone_stl, unit="mm")
    np.testing.assert_allclose(profile, PROFILE, atol=0.1e-3)
    np.testing.assert_allclose(outside, OUTSIDE, atol=0.15e-3)


@pytest.mark.parametrize("axis", ["x", "-x"])
def test_stl_along_another_axis(tmp_path, axis):
    path = _netgen_stl(tmp_path / "cone.stl", WALL, axis=axis, h=4.0)
    profile, outside = read_outline_stl(path, unit="mm", axis=axis)
    np.testing.assert_allclose(profile[0], PROFILE[0], atol=0.3e-3)
    np.testing.assert_allclose(profile[-1], PROFILE[-1], atol=0.3e-3)


def test_binary_stl_gives_the_same_outline(cone_stl, tmp_path):
    words = cone_stl.read_text().split()
    corners = np.array([words[n + 1 : n + 4] for n, w in enumerate(words) if w == "vertex"], dtype="<f4")
    record = np.zeros(len(corners) // 3, dtype=[("n", "<f4", 3), ("c", "<f4", (3, 3)), ("e", "<u2")])
    record["c"] = corners.reshape(-1, 3, 3)
    path = tmp_path / "binary.stl"
    path.write_bytes(b"solid but binary".ljust(80) + len(record).to_bytes(4, "little") + record.tobytes())
    for a, b in zip(read_outline_stl(path, unit="mm"), read_outline_stl(cone_stl, unit="mm")):
        np.testing.assert_allclose(a, b, atol=2e-6)


def test_stl_outline_has_the_field_of_the_true_outline(cone_stl):
    profile, outside = read_outline_stl(cone_stl, unit="mm")
    ours, true = horn_body(profile, outside), horn_body(PROFILE, OUTSIDE)
    for f in (1000.0, 8000.0):
        a, b = solve_round_body(ours, f), solve_round_body(true, f)
        assert a.source_impedance_pa_s_m3 == pytest.approx(b.source_impedance_pa_s_m3, rel=0.01)
        angles = [0, 30, 60, 90]
        np.testing.assert_allclose(a.polar_spl_db(angles), b.polar_spl_db(angles), atol=0.1)


def test_stl_outline_drives_a_model(cone_stl):
    profile, outside = read_outline_stl(cone_stl, unit="mm")
    model = {
        "driver": {"id": "d", "model": "em_explicit", "Re": 6, "Le": 1e-4, "Bl": 8, "Mmd": 1e-3,
                   "Cms": 5e-5, "Rms": 0.5, "Sd": 15e-4, "node_front": "front", "node_rear": "rear"},
        "elements": [
            {"id": "back", "type": "volume", "node": "rear", "value": 1e-4},
            {"id": "horn", "type": "round_horn", "node": "front", "profile": profile, "outside": outside},
        ],
        "observations": [{"id": "spl", "type": "spl", "target": "horn"}],
    }
    assert np.isfinite(run_simulation(model, [2000.0]).series["spl"]).all()


def test_stl_that_cannot_be_used_is_refused(cone_stl, tmp_path):
    with pytest.raises(ValueError, match="check the axis direction"):
        read_outline_stl(cone_stl, unit="mm", axis="-z")
    with pytest.raises(ValueError):
        read_outline_stl(cone_stl, unit="mm", axis="y")
    half = _netgen_stl(tmp_path / "half.stl", WALL, h=8.0, degrees=90)
    with pytest.raises(ValueError):
        read_outline_stl(half, unit="mm")
    solid = _netgen_stl(tmp_path / "solid.stl", [(0, 0), (110, 0), (110, 105), (0, 17.7)], h=8.0)
    with pytest.raises(ValueError, match="not a closed curve"):
        read_outline_stl(solid, unit="mm")
    text = cone_stl.read_text().split("endfacet")
    holed = tmp_path / "holed.stl"
    holed.write_text("endfacet".join(text[::2]))
    with pytest.raises(ValueError):
        read_outline_stl(holed, unit="mm")
    junk = tmp_path / "junk.stl"
    junk.write_text("not a mesh")
    with pytest.raises(ValueError, match="not an STL"):
        read_outline_stl(junk, unit="mm")


def test_stl_from_freecad():
    """A CAD program's own export (see test_surfaces.py): 10 to 30 mm radius, 80 mm long, wall 3 mm."""
    path = Path(__file__).parent / "reference" / "freecad" / "printable-wall.stl"
    profile, outside = read_outline_stl(path, unit="mm")
    np.testing.assert_allclose(profile, [(0, 0.010), (0.080, 0.030)], atol=5e-5)
    assert max(r for _, r in outside) == pytest.approx(0.045, abs=5e-5)  # the flange
