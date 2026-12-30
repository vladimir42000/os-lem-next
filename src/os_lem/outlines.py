"""Round horn outlines from files, as (z, r) points in metres.

The results go straight into a ``round_horn`` element as ``profile`` and ``outside``.
Files carry no unit, so the caller states it: "m", "cm" or "mm".
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .files import is_number, read_rows
from .units import parse_value

Points = list[tuple[float, float]]


def _scale(unit: str) -> float:
    if unit not in ("m", "cm", "mm"):
        raise ValueError(f"unit must be 'm', 'cm' or 'mm', got {unit!r}")
    return parse_value(f"1 {unit}", "length")


def read_outline_csv(path: str | Path, *, unit: str) -> Points:
    """Two columns, z along the axis and radius r, in the order of the outline.

    Separators and decimal commas as in ``read_response``; "#" starts a comment,
    and one header line is allowed.
    """
    scale = _scale(unit)
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    lines = [(count, line.split("#")[0].strip()) for count, line in enumerate(text.splitlines(), 1)]
    lines = [(count, line) for count, line in lines if line]
    if lines and not any(is_number(word) for word in re.split(r"[\s;,]+", lines[0][1])):
        del lines[0]  # the header
    rows, comments = read_rows(path, lines, (2,), "z and r")
    if any(comments):
        raise ValueError(f"{path}: expected z and r, got {next(filter(None, comments))!r} behind them")
    points: Points = [(z * scale, r * scale) for z, r in rows]
    if len(points) < 2 or not np.isfinite(points).all() or min(r for _, r in points) < 0:
        raise ValueError(f"{path}: at least two finite points with r >= 0 are needed")
    return points


def read_outline_stl(
    path: str | Path,
    *,
    unit: str,
    axis: str = "z",
    azimuth_deg: float = 7.3,
    tolerance_m: float = 5e-5,
    back_depth_m: float = 5e-3,
) -> tuple[Points, Points]:
    """Section a solid, round, open-throated horn; returns ``(profile, outside)``.

    ``axis`` is the horn axis, from throat to mouth: "x", "y", "z" or with a
    leading "-". It must pass through the origin of the file. The wall must have
    thickness and a flat rear face around the throat. Behind the driver the
    outline is closed by a shape of our own, ``back_depth_m`` deep.

    ``tolerance_m`` is how far the returned outline may leave the facets. The
    facets themselves lie inside the true surface by the CAD export's tolerance.
    """
    scale = _scale(unit)
    if axis.lstrip("-") not in ("x", "y", "z") or axis.count("-") > 1:
        raise ValueError(f"axis must be x, y or z, optionally with '-', got {axis!r}")
    if tolerance_m <= 0 or back_depth_m <= 0:
        raise ValueError("tolerance_m and back_depth_m must be > 0")
    i = "xyz".index(axis[-1])
    sign = -1.0 if axis.startswith("-") else 1.0
    triangles = _stl_triangles(Path(path)) * scale
    z = sign * triangles[:, :, i]
    u, v = triangles[:, :, (i + 1) % 3], sign * triangles[:, :, (i + 2) % 3]

    # Weld the corners that triangles share, so the cut can be followed edge by edge.
    corners = np.stack([z, u, v], axis=2).reshape(-1, 3)
    vertices, index = np.unique(np.round(corners, 7), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)

    loop = _section(vertices, faces, np.deg2rad(azimuth_deg), path)
    other = _section(vertices, faces, np.deg2rad(azimuth_deg + 107.0), path)
    # A round body agrees to within the faceting: two sections with each other,
    # and every corner of the mesh with the section turned about the axis.
    widest = max(loop[:, 1].max(), other[:, 1].max())
    allowed = max(10 * tolerance_m, 0.01 * widest)
    turned = np.column_stack([vertices[:, 0], np.hypot(vertices[:, 1], vertices[:, 2])])
    if max(_distance(loop, other).max(), _distance(other, loop).max(), _distance(turned, loop).max()) > allowed:
        raise ValueError(f"{path}: the body is not round about the {axis} axis")
    return _split(loop, tolerance_m, back_depth_m, path)


def _stl_triangles(path: Path) -> np.ndarray:
    """Corners of binary or ASCII STL, shape (triangles, 3, 3)."""
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
    if len(data) == 84 + 50 * count:
        record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
        corners = np.frombuffer(data, dtype=record, offset=84)["corners"].astype(float)
    else:
        words = data.decode("ascii", errors="replace").split()
        corners = [words[n + 1 : n + 4] for n, word in enumerate(words) if word == "vertex"]
        if not corners or len(corners) % 3:
            raise ValueError(f"{path}: not an STL file")
        corners = np.array(corners, dtype=float).reshape(-1, 3, 3)
    if len(corners) == 0 or not np.isfinite(corners).all():
        raise ValueError(f"{path}: no usable triangles")
    return corners


def _section(vertices: np.ndarray, faces: np.ndarray, angle: float, path) -> np.ndarray:
    """The one closed curve where the half-plane at ``angle`` cuts the surface, as (z, r)."""
    z, u, v = vertices.T
    r = u * np.cos(angle) + v * np.sin(angle)
    side = v * np.cos(angle) - u * np.sin(angle)
    above = side >= 0

    points: dict[tuple[int, int], tuple[float, float]] = {}
    links: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face in faces[above[faces].any(axis=1) & ~above[faces].all(axis=1)]:
        ends = []
        for a, b in zip(face, np.roll(face, -1)):
            if above[a] != above[b]:
                edge = (min(a, b), max(a, b))
                t = side[edge[0]] / (side[edge[0]] - side[edge[1]])
                points[edge] = tuple(np.array([z[edge[0]], r[edge[0]]]) * (1 - t) + np.array([z[edge[1]], r[edge[1]]]) * t)
                ends.append(edge)
        if all(points[e][1] > 0 for e in ends):  # the other half of the plane is at r < 0
            links.setdefault(ends[0], []).append(ends[1])
            links.setdefault(ends[1], []).append(ends[0])
    if not links:
        raise ValueError(f"{path}: the section is empty; check the axis")
    if any(len(n) != 2 for n in links.values()):
        raise ValueError(f"{path}: the section is not a closed curve (open mesh, or a body on the axis)")

    start = next(iter(links))
    order = [start]
    previous, here = start, links[start][0]
    while here != start:
        order.append(here)
        previous, here = here, links[here][1] if links[here][0] == previous else links[here][0]
    if len(order) != len(links):
        raise ValueError(f"{path}: the section has more than one curve; only one solid body is supported")
    return np.array([points[e] for e in order])


def _distance(points: np.ndarray, closed: np.ndarray) -> np.ndarray:
    """Distance of each point to a closed polyline."""
    a = closed
    d = np.roll(closed, -1, axis=0) - a
    length2 = np.maximum((d**2).sum(axis=1), 1e-30)
    result = np.empty(len(points))
    for n in range(0, len(points), 256):
        p = points[n : n + 256, None, :]
        t = np.clip(((p - a) * d).sum(axis=2) / length2, 0, 1)
        result[n : n + 256] = np.sqrt((((a + t[..., None] * d) - p) ** 2).sum(axis=2).min(axis=1))
    return result


def _simplify(line: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker: drop points closer than ``tolerance`` to the kept line."""
    keep = np.zeros(len(line), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(line) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = line[b] - line[a]
        t = np.clip((line[a + 1 : b] - line[a]) @ d / max(d @ d, 1e-30), 0, 1)
        away = np.linalg.norm(line[a + 1 : b] - line[a] - t[:, None] * d, axis=1)
        if away.max() > tolerance:
            m = a + 1 + int(away.argmax())
            keep[m] = True
            stack += [(a, m), (m, b)]
    return line[keep]


def _split(loop: np.ndarray, tolerance: float, back_depth: float, path) -> tuple[Points, Points]:
    """Open the closed wall section at the throat and close it on the axis behind."""
    # Throat: the narrowest point, the rearmost one if the entry is cylindrical.
    narrow = np.flatnonzero(loop[:, 1] <= loop[:, 1].min() + tolerance)
    start = narrow[loop[narrow, 0].argmin()]
    loop = np.roll(loop, -start, axis=0)
    z0, r0 = loop[0]
    flat = np.abs(loop[:, 0] - z0) <= tolerance
    # Run forwards along the inner wall; the rear face then comes last.
    if flat[1] and not flat[-1]:
        loop = np.concatenate([loop[:1], loop[:0:-1]])
        flat = np.abs(loop[:, 0] - z0) <= tolerance
    face = 0
    while face + 1 < len(loop) and flat[-1 - face]:
        face += 1
    if face == 0 or flat[1]:
        raise ValueError(f"{path}: no flat rear face at the throat; check the axis direction")
    if loop[:, 0].min() < z0 - tolerance:
        raise ValueError(f"{path}: the body reaches behind the throat; check the axis direction")

    corner = len(loop) - face  # outer edge of the rear face
    # The mouth edge: where the wall first reaches the front (a flat lip has many such points).
    front = loop[: corner + 1, 0]
    mouth = int(np.argmax(front >= front.max() - tolerance))
    profile = _simplify(loop[: mouth + 1], tolerance)
    outside = _simplify(loop[mouth : corner + 1], tolerance)[1:]
    back = z0 - back_depth
    outside = np.concatenate([outside, [[back, outside[-1, 1]], [back, 0.0]]])
    profile[0] = (z0, r0)
    return [(float(a), float(b)) for a, b in profile], [(float(a), float(b)) for a, b in outside]
