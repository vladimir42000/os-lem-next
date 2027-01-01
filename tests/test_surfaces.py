"""3D surface meshes from STEP and STL.

The STL files in reference/freecad come from FreeCAD (ausolveris c0b1fad,
examples/freecad/conical-fixture, made by make_conical_fixture.py). Expected
sizes are those of the drawn shapes, not numbers from our code.
"""

from pathlib import Path

import numpy as np
import pytest

from os_lem import SourcePlane, read_surface

occ = pytest.importorskip("netgen.occ")

FREECAD = Path(__file__).parent / "reference" / "freecad"
THROAT_M, MOUTH_M, LENGTH_M, WALL_M = 0.010, 0.030, 0.080, 0.003


def _frustum(r1, r2, length):
    return np.pi * length / 3 * (r1 * r1 + r1 * r2 + r2 * r2)


def _outward(mesh):
    """Normals and centres of the source triangles."""
    c = mesh.points_m[mesh.triangles[mesh.source]]
    return np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c.mean(axis=1)


@pytest.mark.parametrize("element_m", [0.003, 0.002])
def test_freecad_stl_cone(element_m):
    mesh = read_surface(FREECAD / "air-volume.stl", unit="mm", element_m=element_m, source=SourcePlane())
    assert mesh.volume_m3 == pytest.approx(_frustum(THROAT_M, MOUTH_M, LENGTH_M), rel=0.01)
    assert mesh.source_area_m2 == pytest.approx(np.pi * THROAT_M**2, rel=0.02)
    assert mesh.max_edge_m < 2.2 * element_m
    normals, centres = _outward(mesh)
    assert np.all(normals[:, 2] < 0)  # the throat face of this solid looks to -z
    np.testing.assert_allclose(centres[:, 2], 0, atol=1e-8)
    lengths = np.linalg.norm(mesh.points_m[:, :2], axis=1)
    assert lengths.max() == pytest.approx(MOUTH_M, rel=0.001)


def test_freecad_stl_wall_with_flange_and_holes():
    """An open throat: a body to mesh, its source the flat rear face."""
    mesh = read_surface(FREECAD / "printable-wall.stl", unit="mm", element_m=0.003, source=SourcePlane())
    # Cone shell, plus the flange outside it, minus four holes of 3.4 mm, all 3 mm thick.
    wall = _frustum(THROAT_M + WALL_M, MOUTH_M + WALL_M, LENGTH_M) - _frustum(THROAT_M, MOUTH_M, LENGTH_M)
    at_flange = MOUTH_M - (MOUTH_M - THROAT_M) * WALL_M / LENGTH_M + WALL_M
    ring = np.pi * WALL_M * (MOUTH_M + WALL_M + 0.012) ** 2 - _frustum(at_flange, MOUTH_M + WALL_M, WALL_M)
    holes = 4 * np.pi * 0.0017**2 * WALL_M
    assert mesh.volume_m3 == pytest.approx(wall + ring - holes, rel=0.01)
    assert mesh.source_area_m2 == pytest.approx(np.pi * ((THROAT_M + WALL_M) ** 2 - THROAT_M**2), rel=0.02)


# A 110 mm cone from 12.7 to 100 mm radius with a plug behind the throat: (r, z) in mm.
# The diaphragm is the bottom of the bore, at z = 0.
PLUGGED = [(0, 0), (12.7, 0), (100, 110), (105, 110), (17.7, 0), (17.7, -5), (0, -5)]
DIAPHRAGM = SourcePlane(half_width_m=0.013)


def _plugged_horn():
    corners = [occ.Pnt(r, 0, z) for r, z in PLUGGED]
    edges = [occ.Segment(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
    return occ.Revolve(occ.Face(occ.Wire(edges)), occ.Axis((0, 0, 0), occ.Z), 360)


def _plugged_volume_m3():
    """Pappus: area of the section times the way of its centre of area around the axis."""
    r, z = np.array(PLUGGED, dtype=float).T * 1e-3
    cross = r * np.roll(z, -1) - np.roll(r, -1) * z
    return abs(np.sum((r + np.roll(r, -1)) * cross)) * np.pi / 3


def test_step_horn(tmp_path):
    path = tmp_path / "horn.step"
    _plugged_horn().WriteStep(str(path))
    mesh = read_surface(path, element_m=0.004, source=DIAPHRAGM)
    assert mesh.volume_m3 == pytest.approx(_plugged_volume_m3(), rel=0.01)
    assert mesh.source_area_m2 == pytest.approx(np.pi * 0.0127**2, rel=0.02)
    normals, _ = _outward(mesh)
    assert np.all(normals[:, 2] > 0)  # the diaphragm looks into the horn


def test_step_states_its_own_unit(tmp_path):
    path = tmp_path / "box.step"
    occ.Box(occ.Pnt(0, 0, 0), occ.Pnt(10, 20, 30)).WriteStep(str(path))
    size = lambda p: np.ptp(read_surface(p, element_m=5.0 if p != path else 0.005, source=SourcePlane()).points_m, axis=0)
    np.testing.assert_allclose(size(path), [0.01, 0.02, 0.03], rtol=1e-9)
    text = path.read_text()
    assert "SI_UNIT(.MILLI.,.METRE.)" in text
    metres = tmp_path / "metres.stp"
    metres.write_text(text.replace("SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT($,.METRE.)"))
    np.testing.assert_allclose(size(metres), [10, 20, 30], rtol=1e-9)


def _box_stl(path, low=(0, 0, 0), high=(10, 10, 10), drop=0, flip=False, shift=None):
    x, y, z = zip(low, high)
    p = [(x[i], y[j], z[k]) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))][drop:]
    if flip:
        faces = [f[::-1] for f in faces]
    boxes = [np.array(p, dtype=float)] + ([np.array(p, dtype=float) + shift] if shift is not None else [])
    text = "solid box\n"
    for points in boxes:
        for f in faces:
            text += "facet normal 0 0 0\nouter loop\n"
            text += "".join("vertex {} {} {}\n".format(*points[i]) for i in f)
            text += "endloop\nendfacet\n"
    path.write_text(text + "endsolid box\n")
    return path


def test_stl_winding_and_units(tmp_path):
    for flip in (False, True):
        mesh = read_surface(_box_stl(tmp_path / "a.stl", flip=flip), unit="cm", element_m=0.03, source=SourcePlane("x"))
        assert mesh.volume_m3 == pytest.approx(0.1**3)
        assert mesh.source_area_m2 == pytest.approx(0.1**2)


def test_what_cannot_be_used_is_refused(tmp_path):
    good = _box_stl(tmp_path / "good.stl")
    step = tmp_path / "horn.step"
    _plugged_horn().WriteStep(str(step))
    arguments = dict(element_m=0.005, source=SourcePlane())
    for path, more, message in [
        (good, {}, "unit is required"),
        (step, {"unit": "mm"}, "refused for STEP"),
        (good, {"unit": "inch"}, "unit must be"),
        (good, {"unit": "mm", "element_m": 0.0}, "element_m"),
        (good, {"unit": "mm", "source": SourcePlane(at_m=0.005)}, "source plane"),
        (step, {"source": SourcePlane(at_m=0.05)}, "no face"),
        (step, {"element_m": 0.05, "source": DIAPHRAGM}, "smaller element_m"),
        (_box_stl(tmp_path / "open.stl", drop=1), {"unit": "mm"}, "not closed"),
        (_box_stl(tmp_path / "two.stl", shift=(30, 0, 0)), {"unit": "mm"}, "more than one piece"),
        (tmp_path / "a.obj", {}, "expected a"),
    ]:
        with pytest.raises(ValueError, match=message):
            read_surface(path, **{**arguments, **more})
    two = tmp_path / "two.step"
    boxes = [occ.Box(occ.Pnt(x, 0, 0), occ.Pnt(x + 5, 5, 5)) for x in (0, 20)]
    occ.Glue(boxes).WriteStep(str(two))
    with pytest.raises(ValueError, match="one solid body"):
        read_surface(two, **arguments)
    junk = tmp_path / "junk.step"
    junk.write_text("not a step file")
    with pytest.raises(ValueError):
        read_surface(junk, **arguments)
    with pytest.raises(FileNotFoundError):
        read_surface(tmp_path / "none.step", **arguments)
    with pytest.raises(ValueError, match="axis"):
        SourcePlane("-z")
    with pytest.raises(ValueError, match="half_width_m"):
        SourcePlane(half_width_m=0)
