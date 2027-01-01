"""3D bodies from STEP and STL files as closed triangle meshes, for a boundary-element solver.

The file holds one solid body: everything that is not air. The diaphragm is part
of its surface, so an open throat must be closed by a plug in the CAD model.

STEP files state their unit, STL files do not. The mesh is made by Netgen, which
comes with NGSolve: pip install "os-lem[fem]"

``_check_closed`` follows the closed-shell check of ausolveris ``cad_mesh.py``.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .outlines import _scale, _stl_triangles

# How far volume and source area of the mesh may be from those of the file.
_ALLOWED = 0.02
_STEP_UNIT_M = 1e-3  # Netgen converts every STEP file to millimetres.


@dataclass(frozen=True)
class SourcePlane:
    """The moving part of the surface: what lies flat in the plane ``axis`` = ``at_m``.

    With ``half_width_m`` only what lies wholly inside the square of that half
    width around the axis, so that a rim in the same plane stays rigid. In a STEP
    file whole faces are taken or left, in an STL file whole triangles.
    """

    axis: str = "z"
    at_m: float = 0.0
    half_width_m: float | None = None

    def __post_init__(self) -> None:
        if self.axis not in ("x", "y", "z"):
            raise ValueError(f"axis must be x, y or z, got {self.axis!r}")
        if not np.isfinite(self.at_m):
            raise ValueError("at_m must be finite")
        if self.half_width_m is not None and not self.half_width_m > 0:
            raise ValueError("half_width_m must be > 0")

    def holds(self, corners_m: np.ndarray) -> np.ndarray:
        """Whether all of each set of points, shape (sets, points, 3), belongs to the source."""
        i = "xyz".index(self.axis)
        tolerance = 2e-6  # STL coordinates are single precision
        inside = np.abs(corners_m[..., i] - self.at_m) <= tolerance
        if self.half_width_m is not None:
            for j in ((i + 1) % 3, (i + 2) % 3):
                inside &= np.abs(corners_m[..., j]) <= self.half_width_m + tolerance
        return inside.all(axis=-1)


@dataclass(frozen=True, eq=False)
class SurfaceMesh:
    """A closed body as flat triangles; all normals point out of it, into the air."""

    points_m: np.ndarray  # (points, 3)
    triangles: np.ndarray  # (triangles, 3), indices into points_m
    source: np.ndarray  # (triangles,), True where the surface moves

    @property
    def areas_m2(self) -> np.ndarray:
        return np.linalg.norm(_normals(self.points_m[self.triangles]), axis=1) / 2

    @property
    def source_area_m2(self) -> float:
        return float(self.areas_m2[self.source].sum())

    @property
    def volume_m3(self) -> float:
        return _volume(self.points_m[self.triangles])

    @property
    def max_edge_m(self) -> float:
        """The longest edge. A solver needs several elements per wavelength."""
        corners = self.points_m[self.triangles]
        return float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max())


def read_surface(path: str | Path, *, element_m: float, source: SourcePlane, unit: str | None = None) -> SurfaceMesh:
    """Mesh the body in a STEP (.step, .stp) or STL file with triangles of about ``element_m``.

    ``element_m`` is Netgen's aim, not a limit: see ``max_edge_m``. ``unit``
    ("m", "cm" or "mm") is required for STL and refused for STEP. A mesh whose
    volume or source area is more than 2 % from the file's is refused.
    """
    path = Path(path)
    if not np.isfinite(element_m) or element_m <= 0:
        raise ValueError("element_m must be > 0")
    kind = path.suffix.lower()
    if kind not in (".step", ".stp", ".stl"):
        raise ValueError(f"{path}: expected a .step, .stp or .stl file")
    if (kind == ".stl") == (unit is None):
        raise ValueError("unit is required for STL files and refused for STEP files, which state their own")
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        import netgen.meshing
        import netgen.occ
        import netgen.stl
    except ImportError as exc:
        raise ImportError(
            f'read_surface needs Netgen: pip install "os-lem[fem]"; on Ubuntu also: sudo apt install libopenblas0 libquadmath0 ({exc})'
        ) from exc

    level = netgen.meshing.SetMessageImportance(0)
    try:
        if kind == ".stl":
            mesh, volume, area = _mesh_stl(netgen, path, _scale(unit), element_m, source)
        else:
            mesh, volume, area = _mesh_step(netgen, path, element_m, source)
    finally:
        netgen.meshing.SetMessageImportance(level)

    _check_closed(mesh.triangles, path)
    for name, ours, theirs in (("volume", mesh.volume_m3, volume), ("source area", mesh.source_area_m2, area)):
        if not abs(ours - theirs) <= _ALLOWED * theirs:
            raise ValueError(
                f"{path}: the {name} of the mesh is {ours:.6g}, of the file {theirs:.6g}; "
                "use a smaller element_m"
            )
    return mesh


def _mesh_stl(netgen, path, scale, element_m, source):
    corners = _stl_triangles(path)  # in file units
    # Weld equal corners, then refuse what Netgen would be left to guess about.
    points, index = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    _check_closed(faces, path)
    if np.any(np.linalg.norm(_normals(points[faces]), axis=1) == 0):
        raise ValueError(f"{path}: a triangle has no area")
    volume = _volume(corners * scale)
    if volume < 0:  # inside out
        corners, volume = corners[:, ::-1], -volume
    moving = source.holds(corners * scale)
    if not moving.any():
        raise ValueError(f"{path}: nothing lies in the source plane")
    area = float(np.linalg.norm(_normals(corners[moving] * scale), axis=1).sum() / 2)

    # Hand Netgen a binary file of our own, so that both STL forms are read by one reader.
    record = np.zeros(len(corners), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
    record["corners"] = corners
    normals = _normals(corners)
    record["normal"] = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "body.stl"
        copy.write_bytes(bytes(80) + len(record).to_bytes(4, "little") + record.tobytes())
        try:
            made = netgen.stl.STLGeometry(str(copy)).GenerateMesh(maxh=element_m / scale)
        except Exception as exc:
            raise ValueError(f"{path}: Netgen could not mesh the surface: {exc}") from exc
    points, triangles = _arrays(made)
    points = points * scale
    triangles = _outwards(points, triangles, path)
    return SurfaceMesh(points, triangles, source.holds(points[triangles])), volume, area


def _mesh_step(netgen, path, element_m, source):
    occ = netgen.occ
    try:
        shape = occ.OCCGeometry(str(path)).shape
        solids = list(shape.solids)
    except Exception as exc:
        raise ValueError(f"{path}: not a readable STEP file: {exc}") from exc
    if len(solids) != 1:
        raise ValueError(f"{path}: expected one solid body, found {len(solids)}; fuse the parts in the CAD model")
    body = solids[0]
    area = 0.0
    for face in body.faces:
        low, high = (np.array(tuple(p)) * _STEP_UNIT_M for p in face.bounding_box)
        moving = bool(source.holds(np.array([[low, high]]))[0])
        face.name = "source" if moving else "rigid"
        area += face.mass * _STEP_UNIT_M**2 if moving else 0.0
    if not area:
        raise ValueError(f"{path}: no face lies in the source plane")
    try:
        made = occ.OCCGeometry(body).GenerateMesh(maxh=element_m / _STEP_UNIT_M)
    except Exception as exc:
        raise ValueError(f"{path}: Netgen could not mesh the body: {exc}") from exc
    points, triangles = _arrays(made)
    moving = np.array([made.GetBCName(e.index - 1) == "source" for e in made.Elements2D()])
    points = points * _STEP_UNIT_M
    triangles = _outwards(points, triangles, path)
    return SurfaceMesh(points, triangles, moving), body.mass * _STEP_UNIT_M**3, area


def _arrays(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Points and surface triangles of a Netgen mesh, without unused points."""
    points = np.array([list(p.p) for p in mesh.Points()], dtype=float)
    elements = [[v.nr - 1 for v in e.vertices] for e in mesh.Elements2D()]
    if not elements or any(len(e) != 3 for e in elements):
        raise ValueError("Netgen made no triangle mesh of the surface")
    used, triangles = np.unique(np.array(elements), return_inverse=True)
    return points[used], triangles.reshape(-1, 3)


def _normals(corners: np.ndarray) -> np.ndarray:
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def _volume(corners: np.ndarray) -> float:
    """Signed: positive when the normals point outwards."""
    shifted = corners - corners[0, 0]
    return float(np.einsum("ij,ij->", shifted[:, 0], np.cross(shifted[:, 1], shifted[:, 2])) / 6)


def _outwards(points: np.ndarray, triangles: np.ndarray, path) -> np.ndarray:
    _check_closed(triangles, path)
    volume = _volume(points[triangles])
    if volume == 0:
        raise ValueError(f"{path}: the surface encloses no volume")
    return triangles if volume > 0 else triangles[:, ::-1]


def _check_closed(triangles: np.ndarray, path) -> None:
    """One connected surface, every edge used once in each direction."""
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, edge, count = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(count != 2):
        raise ValueError(f"{path}: the surface is not closed (every edge needs exactly two triangles)")
    forward = np.bincount(edge.ravel(), weights=edges[:, 0] < edges[:, 1])
    if np.any(forward != 1):
        raise ValueError(f"{path}: neighbouring triangles face opposite ways")
    # Spread the smallest point number over the edges until nothing changes.
    label = np.arange(triangles.max() + 1)
    while True:
        lowest = label[triangles].min(axis=1)
        new = label.copy()
        np.minimum.at(new, triangles.ravel(), np.repeat(lowest, 3))
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    if len(np.unique(label[triangles])) != 1:
        raise ValueError(f"{path}: the surface is in more than one piece; only one body is supported")
