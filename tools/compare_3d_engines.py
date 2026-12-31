"""Compare 3D boundary-element engines on three rigid bodies with a vibrating part.

    python tools/compare_3d_engines.py                          # processor only, the horn up to 4 kHz
    python tools/compare_3d_engines.py --gpu --up-to 30000      # the run on the workstation

Prints error, unknowns, memory and time, then the size at 30 kHz worked out from them. An engine that
is not installed is skipped, and the line says how to install it.

- bempp    bempp-cl: flat triangles, linear pressure, dense matrix, LU by scipy on the processor
- beat     BEAT Engine of Boundary Lab: the same elements, dense matrix, Julia; whole body
- beat/4   the same with two symmetry planes, on a quarter of the body
- ngsolve  NGSolve's BEM: curved triangles, cubic pressure, fast multipoles, iterative; no GPU

Cases, all with 1 m/s RMS on the source:

- cap      a cap of 30 degrees on a sphere of 50 mm radius, against its exact series. 3432 Hz is a
           resonance of the air inside the sphere, where a plain boundary-element equation fails.
- disc     a disc of 50 mm radius and 5 mm thickness, both faces moving outwards. By symmetry its middle
           plane is a baffle, so it tends to the baffled piston as it gets thinner: no engine here offers an
           infinite baffle for a flush source. It also shows what a thin wall does. Against our round solver.
- horn     a free-standing conical horn, 25.4 mm throat, 300 mm mouth, 200 mm long, 10 mm wall, against our
           round solver.

All engines solve the Burton-Miller equation, which holds at every frequency.
"""

from __future__ import annotations

import argparse
import base64
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from os_lem.constants import C0, RHO0
from os_lem.round_horn import RoundBody, horn_body, solve_round_body

ENGINES = ("bempp", "beat", "beat/4", "ngsolve")
INSTALL = {
    "bempp": "pip install bempp-cl numba   (for a GPU also: pip install pyopencl)",
    "beat": "Julia 1.12 on the PATH, then: pip install git+https://github.com/JWSound/BEAT_Engine@d140ef6 ; "
    "python -m beat_engine instantiate --backend cpu   (or cuda; not 'beat-engine' from PyPI, a music program)",
    "ngsolve": "pip install 'ngsolve>=6.2.2608'",
}
INSTALL["beat/4"] = INSTALL["beat"]
RIGID, SOURCE = 1, 2
ANGLES_DEG = np.arange(0, 181, 5)
ELEMENTS_PER_WAVELENGTH = {"bempp": 6.0, "beat": 6.0, "beat/4": 6.0, "ngsolve": 2.0}
NGSOLVE_ORDER = 3
# Memory needed over that of the matrix: BEAT on the processor measured at 6000 unknowns; bempp-cl holds two
# operators and a sum. NGSolve's forecast is of all its memory.
MEMORY_OVER_MATRIX = {"bempp": 3.0, "beat": 5.5, "beat/4": 5.5, "ngsolve": 1.0}
MOST_HZ = 30000.0


# ---------------------------------------------------------------- cases


@dataclass(frozen=True)
class Case:
    body: RoundBody
    centre_z_m: float  # the pressure is compared on a half circle of 1 m around this point
    sphere_radius_m: float | None = None  # the outline is a sphere, so engines with curved elements use one


SPHERE_RADIUS_M, CAP_RAD = 0.05, np.pi / 6


def sphere_with_cap(sixths: int) -> RoundBody:
    """Outline of straight pieces with corners on the sphere, ``sixths`` of them over the cap."""
    t = np.linspace(0, np.pi, 6 * sixths + 1)
    points = [(SPHERE_RADIUS_M * np.cos(s), SPHERE_RADIUS_M * np.sin(s)) for s in t]
    points[0], points[-1] = (SPHERE_RADIUS_M, 0.0), (-SPHERE_RADIUS_M, 0.0)
    return RoundBody(tuple(points), tuple(range(sixths)))


def disc(half_thickness_m: float, radius_m: float = 0.05) -> RoundBody:
    t, a = half_thickness_m, radius_m
    return RoundBody(((t, 0.0), (t, a), (-t, a), (-t, 0.0)), (0, 2))


CASES = {
    "cap": Case(sphere_with_cap(40), 0.0, SPHERE_RADIUS_M),
    "disc": Case(disc(0.0025), 0.0),
    "horn": Case(horn_body([(0, 0.0127), (0.2, 0.15)], [(0.2, 0.16), (-0.02, 0.0327), (-0.02, 0)]), 0.2),
}


def observation_points_m(case: Case) -> np.ndarray:
    t = np.deg2rad(ANGLES_DEG)
    return np.column_stack([np.sin(t), 0 * t, case.centre_z_m + np.cos(t)])


def cap_on_sphere(frequency_hz: float, terms: int = 4000) -> tuple[np.ndarray, complex]:
    """Exact pressure at 1 m and mean pressure over the cap (which needs many more terms)."""
    a, c = SPHERE_RADIUS_M, np.cos(CAP_RAD)
    k = 2 * np.pi * frequency_hz / C0
    n = np.arange(terms)
    before, after = np.r_[1.0, eval_legendre(n[:-1], c)], eval_legendre(n + 1, c)
    velocity = np.where(n == 0, 1 - c, before - after) / 2
    average = np.where(n == 0, 1.0, (before - after) / ((2 * n + 1) * (1 - c)))
    # h_n'/h_n = n/x - h_n+1/h_n, the ratio by its recurrence: the functions themselves overflow.
    x, ratio = k * a, np.empty(terms, dtype=complex)
    ratio[0] = 1 / x + 1j
    for i in range(1, terms):
        ratio[i] = (2 * i + 1) / x - 1 / ratio[i - 1]
    surface = -1j * RHO0 * C0 * velocity / (n / x - ratio)

    few = n[: int(x + 6 * x ** (1 / 3)) + 12]
    h = [spherical_jn(few, y) - 1j * spherical_yn(few, y) for y in (k, k * a)]
    legendre = eval_legendre(few[:, None], np.cos(np.deg2rad(ANGLES_DEG)))
    return (surface[few] * h[0] / h[1]) @ legendre, complex(np.sum(surface * average))


def reference(name: str, frequency_hz: float) -> tuple[np.ndarray, complex]:
    """Pressure at the observation points and mean pressure over the source, Pa RMS."""
    if name == "cap":
        return cap_on_sphere(frequency_hz)
    case = CASES[name]
    solution = solve_round_body(case.body, frequency_hz, order=12)  # against order 10: within 0.05 %, 1 to 30 kHz
    x, _, z = observation_points_m(case).T
    return solution.pressure_rms_pa(z, x), solution.source_impedance_pa_s_m3 * solution.source_area_m2


def errors(pressure, mean, exact_pressure, exact_mean) -> dict:
    audible = np.abs(exact_pressure) > np.abs(exact_pressure).max() * 10 ** (-30 / 20)
    level = 20 * np.log10(np.abs(pressure[audible] / exact_pressure[audible]))
    return {
        "field_percent": 100 * float(np.linalg.norm(pressure - exact_pressure) / np.linalg.norm(exact_pressure)),
        "field_db": float(np.max(np.abs(level))),
        "impedance_percent": 100 * float(abs(mean - exact_mean) / abs(exact_mean)),
    }


# ---------------------------------------------------------------- flat triangles for bempp and BEAT


def quarter_mesh(case: Case, element_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, triangles (normals into the air) and tags of the quarter x >= 0, y >= 0 of a free-standing body.

    Elements are ``element_m`` long, or shorter where the body is thin: 24 around the circumference at least.
    """
    body = case.body
    if case.sphere_radius_m:
        body = sphere_with_cap(max(2, int(np.ceil(CAP_RAD * case.sphere_radius_m / element_m))))
    outline = np.asarray(body.points)
    rows: list[np.ndarray] = []
    segment_of_row: list[int] = []
    points: list[tuple[float, float, float]] = []

    def add_ring(z: float, r: float, size: float) -> None:
        count = 0 if r < 1e-12 else max(1, int(np.ceil(np.pi / 2 * r / size - 1e-9)))
        angles = np.linspace(0, np.pi / 2, count + 1) if count else np.zeros(1)
        ring = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(count + 1, z)])
        ring[-1, 0] = 0.0
        rows.append(np.arange(count + 1) + len(points))
        points.extend(map(tuple, ring))

    for i, (start, end) in enumerate(zip(outline, outline[1:])):
        length = float(np.hypot(*(end - start)))
        on_axis = min(start[1], end[1]) < 1e-12

        def size_at(s: float) -> float:
            r = max(start[1], end[1]) if on_axis else start[1] + (end[1] - start[1]) * s / length
            return min(element_m, np.pi / 2 * r / 6)

        steps = [0.0]
        while steps[-1] < length:
            steps.append(steps[-1] + size_at(steps[-1]))
        steps = np.array(steps) * length / steps[-1]
        for s in steps[:-1]:
            z, r = start + (end - start) * s / length
            add_ring(z, r, size_at(s))
            segment_of_row.append(i)
    add_ring(*outline[-1], element_m)

    triangles, tags = [], []
    for one, two, segment in zip(rows, rows[1:], segment_of_row):
        i, j, m, n = 0, 0, len(one) - 1, len(two) - 1
        while i < m or j < n:
            if j == n or (i < m and (i + 1) * n <= (j + 1) * m):
                triangles.append((one[i], two[j], one[i + 1]))
                i += 1
            else:
                triangles.append((one[i], two[j], two[j + 1]))
                j += 1
            tags.append(SOURCE if segment in body.source_segments else RIGID)
    return np.array(points), np.array(triangles), np.array(tags)


def whole_mesh(quarter: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The quarter and its three mirror images, joined."""
    points, triangles, tags = quarter
    mirrored = [(sx, sy) for sx in (1, -1) for sy in (1, -1)]
    all_points = np.vstack([points * [sx, sy, 1] for sx, sy in mirrored])
    all_triangles = np.vstack(
        [(triangles if sx * sy > 0 else triangles[:, ::-1]) + i * len(points) for i, (sx, sy) in enumerate(mirrored)]
    )
    _, first, new = np.unique(np.round(all_points / 1e-9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return all_points[first], new.ravel()[all_triangles], np.tile(tags, 4)


def triangle_areas_m2(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


# ---------------------------------------------------------------- engines
# Each returns the pressure at the observation points and the mean over the source (Pa RMS, exp(+j*omega*t)),
# the unknowns, the elements, and the seconds to assemble and to solve.


def solve_bempp(name: str, frequency_hz: float, element_m: float, gpu: bool):
    import bempp_cl.api as bempp
    from scipy.linalg import solve

    # Said outright: with pyopencl installed bempp-cl would take OpenCL on the processor, which crashed here.
    bempp.DEFAULT_DEVICE_INTERFACE = "opencl" if gpu else "numba"
    if gpu:
        bempp.BOUNDARY_OPERATOR_DEVICE_TYPE = bempp.POTENTIAL_OPERATOR_DEVICE_TYPE = "gpu"
    case = CASES[name]
    points, triangles, tags = whole_mesh(quarter_mesh(case, element_m))
    grid = bempp.Grid(points.T.copy(), triangles.T.astype("uint32"), tags.astype("uint32"))
    linear = bempp.function_space(grid, "P", 1)
    constant = bempp.function_space(grid, "DP", 0, segments=[SOURCE])
    k = 2 * np.pi * frequency_hz / C0
    coupling = 1j / k  # bempp's waves are exp(-i*omega*t); the result is conjugated at the end
    slope = np.full(constant.global_dof_count, 1j * k * RHO0 * C0)  # dp/dn of 1 m/s
    operators, sparse = bempp.operators.boundary.helmholtz, bempp.operators.boundary.sparse

    def dense(operator, space):
        return np.asarray(operator(space, linear, linear, k, precision="single").weak_form().A)

    def identity(space):
        return sparse.identity(space, linear, linear).weak_form().to_sparse()

    started = time.perf_counter()
    matrix = dense(operators.hypersingular, linear) * np.complex64(coupling)
    matrix -= dense(operators.double_layer, linear)
    entries = identity(linear).tocoo()
    np.add.at(matrix, (entries.row, entries.col), (0.5 * entries.data).astype(np.complex64))
    right = -dense(operators.single_layer, constant) @ slope
    right -= coupling * (dense(operators.adjoint_double_layer, constant) @ slope + 0.5 * identity(constant) @ slope)
    assembled = time.perf_counter()
    pressure = solve(matrix, right.astype(np.complex64), overwrite_a=True)
    solved = time.perf_counter()

    at = observation_points_m(case).T
    potential = bempp.operators.potential.helmholtz
    field = potential.double_layer(linear, at, k) * bempp.GridFunction(linear, coefficients=pressure.astype(complex))
    field = field - potential.single_layer(constant, at, k) * bempp.GridFunction(constant, coefficients=slope)
    source = tags == SOURCE
    weights = triangle_areas_m2(points, triangles[source])
    mean = weights @ pressure[linear.local2global[source]].mean(axis=1) / weights.sum()
    return np.conj(field[0]), np.conj(mean), linear.global_dof_count, len(triangles), assembled - started, solved - assembled


def solve_beat(name: str, frequency_hz: float, element_m: float, gpu: bool, quarter: bool = False):
    from beat_engine import EngineWorker, engine_paths

    case, backend = CASES[name], "cuda" if gpu else "cpu"

    def mesh_of(size_m):
        mesh = quarter_mesh(case, size_m)
        return mesh if quarter else whole_mesh(mesh)

    paths = engine_paths(backend)
    worker = EngineWorker(julia_executable=shutil.which("julia"), solver_script=paths.system_solver,
                          julia_project=paths.project, julia_threads=os.cpu_count())
    try:
        for size_m in (0.05, element_m):  # the first one lets Julia compile
            points, triangles, tags = mesh_of(size_m)
            request = _beat_request(points, triangles, tags, observation_points_m(case), frequency_hz, backend, quarter)
            for event in worker.submit(request):
                if event["type"] == "failed":
                    raise RuntimeError(event["error"])
                if event["type"] == "result":
                    result = event["result"]
    finally:
        worker.terminate()
    quantities = {}
    for quantity in result["quantities"]:
        dtype = np.dtype(quantity["values"]["dtype"]).newbyteorder("<")
        quantities[quantity["id"]] = np.frombuffer(base64.b64decode(quantity["values"]["content_base64"]), dtype)
    area = triangle_areas_m2(points, triangles[tags == SOURCE]).sum() * (4 if quarter else 1)
    timings = result["diagnostics"]["timings"]
    return (quantities["field"], quantities["force"][0] / area, len(points), len(triangles),
            timings["assembly_s"], timings["solve_s"])


def _beat_request(points, triangles, tags, at_m, frequency_hz, backend, quarter) -> dict:
    """BEAT's compiled system, version 1: one mesh in the open air, one part of it moving."""

    def packed(array, dtype):
        array = np.ascontiguousarray(array, dtype=dtype)
        return {"dtype": dtype, "shape": list(array.shape), "data": base64.b64encode(array.tobytes()).decode()}

    def named(key, **rest):
        return {"id": key, "name": key, **rest}

    def boundary(kind, tag):
        group = {"mesh_id": "mesh", "dimension": 2, "tag": tag, "name": None}
        return named(kind, kind=kind, region_id="air", group=group, parameters={})

    mesh_data = {
        "schema_version": 1,
        "points": packed(points, "<f8"),
        "cells": [{"type": "triangle", "connectivity": packed(triangles, "<i8"), "physical_tags": packed(tags, "<i8")}],
        "physical_names": {"rigid": [RIGID, 2], "moving": [SOURCE, 2]},
    }
    system = named(
        "compare",
        contract_version=1,
        meshes=[named("mesh", file="", mesh_data=mesh_data, purpose="bem_surface", scale_to_m=1.0, translation_m=[0, 0, 0])],
        regions=[named("air", kind="unbounded_air", mesh_ids=["mesh"], volume_groups=[], sound_speed_m_per_s=C0,
                       density_kg_per_m3=RHO0, loss_model={})],
        boundaries=[boundary("rigid", RIGID), boundary("moving", SOURCE)],
        interfaces=[],
        components=[named("piston", kind="ideal_velocity_source", boundary_ids=["moving"], parameters={})],
        excitation_ports=[named("drive", component_id="piston", kind="normal_velocity")],
    )
    return {
        "schema_version": 1,
        "compiled_system": system,
        "frequencies_hz": [frequency_hz],
        "excitation_port_ids": ["drive"],
        "outputs": [
            {"id": "field", "quantity": "exterior_pressure", "target_ids": [], "options": {"points_m": at_m.tolist()}},
            {"id": "force", "quantity": "radiation_impedance", "target_ids": [], "options": {}},
        ],
        "solver_options": {"precision": "float32", "bem_backend": backend, "symmetry": "xy" if quarter else "off",
                           "phasor_convention": "exp(+i omega t)"},
    }


def solve_ngsolve(name: str, frequency_hz: float, element_m: float, gpu: bool, order: int = NGSOLVE_ORDER):
    import ngsolve as ng
    from netgen.occ import Axes, Axis, Box, Glue, OCCGeometry, Pnt, Sphere, WorkPlane, X, Y, Z
    from ngsolve.bem import HelmholtzDL, HelmholtzSL

    case = CASES[name]
    if case.sphere_radius_m:
        a = case.sphere_radius_m
        cut = a * np.cos(CAP_RAD)
        half = Box(Pnt(-1, -1, cut), Pnt(1, 1, 1))
        ball = Sphere(Pnt(0, 0, 0), a)
        moving = [face for face in (ball * half).faces if face.center.z > cut + 1e-6]
        rigid = [face for face in (ball - half).faces if face.center.z < cut - 1e-6]
    else:
        # The outline lies in the plane y = 0 and is turned around the z axis, segment by segment.
        moving, rigid = [], []
        plane = Axes((0, 0, 0), n=-Y, h=X)  # local coordinates are (r, z)
        z, r = np.asarray(case.body.points)[::-1].T  # from front to back the normals would point inwards
        path = WorkPlane(plane).MoveTo(r[0], z[0])
        for i in range(1, len(z)):
            path = path.LineTo(r[i], z[i])
        solid = path.Close().Face().Revolve(Axis((0, 0, 0), Z), 360)
        for face in solid.faces:
            (moving if _lies_on_source(face, case.body) else rigid).append(face)
    for face in moving:
        face.name = "source"
    for face in rigid:
        face.name = "rigid"
    mesh = ng.Mesh(OCCGeometry(Glue(moving + rigid)).GenerateMesh(maxh=element_m)).Curve(order)

    k = 2 * np.pi * frequency_hz / C0
    coupling = 1j / k  # exp(-i*omega*t), as in solve_bempp
    slope = 1j * k * RHO0 * C0
    normal = ng.specialcf.normal(3)
    # Gauss: only if all normals point into the air, as the double layer needs them, is this the volume.
    volume = ng.Integrate(ng.CF((ng.x, ng.y, ng.z)) * normal, mesh, ng.BND, order=2 * order) / 3
    if abs(volume / _volume_m3(case) - 1) > 0.02:
        raise RuntimeError(f"the normals of the mesh are wrong: volume {volume:.3g} instead of {_volume_m3(case):.3g} m3")
    fast = {"fmm_minorder": 8}  # the default of 20 is four times slower and changes nothing above 1e-5
    everywhere, moving_part = ng.ds(bonus_intorder=1), ng.ds("source", bonus_intorder=1)
    space = ng.Compress(ng.H1(mesh, order=order, complex=True, definedon=mesh.Boundaries(".*")))
    patches = ng.Compress(ng.SurfaceL2(mesh, order=0, complex=True, definedon=mesh.Boundaries("source")))
    (u, v), (w, t) = space.TnT(), patches.TnT()
    curl_u, curl_v = (ng.Cross(normal, ng.grad(f).Trace()) for f in (u, v))
    steps = []
    started = time.perf_counter()
    with ng.TaskManager():
        mass = ng.BilinearForm(u * v * ng.ds).Assemble()
        double = HelmholtzDL(u * everywhere, k, **fast) * v * everywhere
        curls = HelmholtzSL(curl_u * everywhere, k, **fast) * curl_v * everywhere
        normals = HelmholtzSL(u * normal * everywhere, k, **fast) * (v * normal) * everywhere
        single = HelmholtzSL(w * moving_part, k, **fast) * v * everywhere
        adjoint = HelmholtzDL(u * everywhere, k, **fast) * t * moving_part  # used transposed
        matrix = 0.5 * mass.mat - double.mat + coupling * curls.mat - coupling * k * k * normals.mat
        given = ng.GridFunction(patches)
        given.vec[:] = slope
        half = ng.LinearForm(slope * v * ng.ds("source")).Assemble()
        right, part = half.vec.CreateVector(), half.vec.CreateVector()
        right.data = -1 * (single.mat * given.vec)
        part.data = adjoint.mat.T * given.vec
        right.data -= coupling * part
        right.data -= 0.5 * coupling * half.vec
        assembled = time.perf_counter()
        pressure = ng.GridFunction(space)
        ng.solvers.GMRes(A=matrix, b=right, x=pressure.vec, pre=mass.mat.Inverse(inverse="sparsecholesky"), tol=1e-6,
                         maxsteps=1000, printrates=False, callback=lambda *_: steps.append(1))
        solved = time.perf_counter()

        rule = ng.IntegrationRule(ng.TRIG, 2 * order + 4)
        places = mesh.MapToAllElements(rule, ng.BND)

        def values(f):
            return np.asarray(f(places)).reshape(len(places), -1)

        jacobian = values(ng.specialcf.JacobianMatrix(3, 2)).real.reshape(-1, 3, 2)
        weights = np.linalg.norm(np.cross(jacobian[:, :, 0], jacobian[:, :, 1]), axis=1)
        weights = weights * np.tile([point.weight for point in rule], len(places) // len(rule))
        where, outwards = values(ng.CF((ng.x, ng.y, ng.z))).real, values(normal).real
        surface = values(pressure)[:, 0]
        source = values(mesh.BoundaryCF({"source": 1.0}, default=0.0))[:, 0].real
    if len(steps) >= 1000:
        raise RuntimeError("GMRES did not converge")
    field = []
    for at in observation_points_m(case):
        towards = at - where
        distance = np.linalg.norm(towards, axis=1)
        green = np.exp(1j * k * distance) / (4 * np.pi * distance)
        dipole = green * (1 / distance - 1j * k) * np.sum(towards * outwards, axis=1) / distance
        field.append(np.sum(weights * (dipole * surface - green * source * slope)))
    mean = np.sum(weights * source * surface) / np.sum(weights * source)
    return np.conj(field), np.conj(mean), space.ndof, mesh.GetNE(ng.BND), assembled - started, solved - assembled


def _volume_m3(case: Case) -> float:
    if case.sphere_radius_m:
        return 4 / 3 * np.pi * case.sphere_radius_m**3
    z, r = np.asarray(case.body.points).T
    return abs(float(np.sum(np.diff(z) * (r[1:] ** 2 + r[1:] * r[:-1] + r[:-1] ** 2)))) * np.pi / 3


def _lies_on_source(face, body: RoundBody) -> bool:
    """The sources of the turned bodies here are discs across the axis: compare height and radius."""
    outline = np.asarray(body.points)
    low, high = face.bounding_box
    for i in body.source_segments:
        z, r = outline[[i, i + 1]].T
        if abs(low[2] - z[0]) < 1e-5 and abs(high[2] - z[0]) < 1e-5 and abs(high[0] - r.max()) < 1e-4 * r.max() + 1e-5:
            return True
    return False


def solve(engine: str, name: str, frequency_hz: float, element_m: float, gpu: bool = False):
    if engine == "bempp":
        return solve_bempp(name, frequency_hz, element_m, gpu)
    if engine == "ngsolve":
        return solve_ngsolve(name, frequency_hz, element_m, gpu)
    return solve_beat(name, frequency_hz, element_m, gpu, quarter=engine == "beat/4")


# ---------------------------------------------------------------- running and reporting


def missing(engine: str) -> str | None:
    """Why the engine cannot run here, or None."""
    if engine.startswith("beat"):
        spec = importlib.util.find_spec("beat_engine")
        if spec is None:
            return "not installed"
        if importlib.util.find_spec("beat_engine.beat_contract") is None:
            return "the package 'beat_engine' here is another program"
        return None if shutil.which("julia") else "no Julia on the PATH"
    modules = {"bempp": ("bempp_cl", "numba"), "ngsolve": ("ngsolve",)}[engine]
    absent = [m for m in modules if importlib.util.find_spec(m) is None]
    return f"not installed ({', '.join(absent)})" if absent else None


def version(engine: str) -> str:
    package = {"bempp": "bempp-cl", "ngsolve": "ngsolve"}.get(engine, "beat-engine")
    return f"{package} {importlib.metadata.version(package)}"


def element_size_m(engine: str, frequency_hz: float, finer: float = 1.0) -> float:
    return C0 / frequency_hz / ELEMENTS_PER_WAVELENGTH[engine] / finer


def memory_in_use_bytes(pid: int) -> int:
    """Resident memory of a process and everything it started (Linux)."""
    parents, resident = {}, {}
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            lines = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
            parents[int(lines["Pid"])] = int(lines["PPid"])
            resident[int(lines["Pid"])] = 1024 * int(lines.get("VmRSS", "0 kB").split()[0])
        except (OSError, ValueError, KeyError):
            continue
    family = {pid}
    while grown := {child for child, parent in parents.items() if parent in family} - family:
        family |= grown
    return sum(resident.get(member, 0) for member in family)


def gpu_memory_in_use_bytes() -> int:
    """Of the first NVIDIA card, all programs together."""
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--id=0"]
    try:
        return int(subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()[0]) * 2**20
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return 0


def run_alone(engine: str, name: str, frequency_hz: float, element_m: float, gpu: bool, limit_s: float) -> dict:
    """One solution in a process of its own, with its largest memory use."""
    command = [sys.executable, __file__, "--one", json.dumps([engine, name, frequency_hz, element_m, gpu])]
    before = gpu_memory_in_use_bytes() if gpu else 0
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    peak = {"memory": 0, "gpu": 0}
    over = threading.Event()

    def watch():
        while not over.wait(0.1):
            peak["memory"] = max(peak["memory"], memory_in_use_bytes(process.pid))
            if gpu:
                peak["gpu"] = max(peak["gpu"], gpu_memory_in_use_bytes() - before)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        out, err = process.communicate(timeout=limit_s)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, 9)  # with the Julia worker it may have started
        process.communicate()
        return {"failed": f"stopped after {limit_s / 60:.0f} minutes"}
    finally:
        over.set()
        watcher.join()
    found = [line for line in out.splitlines() if line.startswith("RESULT ")]
    if process.returncode or not found:
        lines = err.strip().splitlines() or [f"exit code {process.returncode}"]
        reason = next((line for line in lines if re.match(r"[\w.]+(Error|Exception)\b", line)), lines[-1])
        if process.returncode == -9 or "code -9" in reason:
            reason = "killed by the system: out of memory"
        return {"failed": reason[:200]}
    return {**json.loads(found[-1][7:]), "memory_bytes": peak["memory"], "gpu_bytes": peak["gpu"]}


def one(engine: str, name: str, frequency_hz: float, element_m: float, gpu: bool) -> dict:
    if engine == "bempp":
        solve(engine, "disc", 1000.0, 0.05, gpu)  # lets Numba or OpenCL compile
    pressure, mean, unknowns, elements, assembly_s, solve_s = solve(engine, name, frequency_hz, element_m, gpu)
    if not np.all(np.isfinite(pressure)):
        raise RuntimeError("the result is not finite")
    return {**errors(pressure, mean, *reference(name, frequency_hz)), "unknowns": int(unknowns), "elements": int(elements),
            "assembly_s": float(assembly_s), "solve_s": float(solve_s)}


def forecast(engine: str, runs: list[dict], element_m: float) -> dict:
    """Unknowns, matrix size and time on the horn at another element size, from the runs on it so far.

    Dense: the elements are counted on the real mesh; assembly goes with their square, the LU with the
    cube of the unknowns. NGSolve: unknowns go with the surface; time and memory by the power law
    through the last two runs, and no slower than the surface.
    """
    last = runs[-1]
    if engine != "ngsolve":
        points, triangles, _ = quarter_mesh(CASES["horn"], element_m)
        if engine != "beat/4":
            points, triangles, _ = whole_mesh((points, triangles, triangles[:, 0]))
        seconds = last["assembly_s"] * (len(triangles) / last["elements"]) ** 2
        seconds += last["solve_s"] * (len(points) / last["unknowns"]) ** 3
        return {"unknowns": len(points), "matrix_bytes": 8 * len(points) ** 2, "seconds": seconds}
    growth = (last["element_m"] / element_m) ** 2
    power = {"assembly_s": 1.0, "solve_s": 1.0, "memory_bytes": 1.0}
    if len(runs) > 1:
        before = runs[-2]
        step = np.log(last["unknowns"] / before["unknowns"])
        power = {key: max(1.0, float(np.log(last[key] / before[key]) / step)) if step > 0.1 else 1.0 for key in power}
    return {"unknowns": int(last["unknowns"] * growth), "matrix_bytes": last["memory_bytes"] * growth ** power["memory_bytes"],
            "seconds": sum(last[key] * growth ** power[key] for key in ("assembly_s", "solve_s"))}


def free_memory_bytes() -> float:
    try:
        lines = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return 1024.0 * int(lines["MemAvailable"].split()[0])
    except (OSError, KeyError):
        return float("inf")


def horn_frequencies_hz(up_to_hz: float) -> list[float]:
    octaves = [f for f in (1000.0, 2000.0, 4000.0, 8000.0, 16000.0) if f < up_to_hz]
    return [*octaves, up_to_hz]


def duration(seconds: float) -> str:
    if seconds < 100:
        return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 6000 else f"{seconds / 3600:.1f} h"


HEADER = (f"{'case':5}{'Hz':>7} {'engine':8}{'elements':>9}{'unknowns':>9}{'field':>8}{'worst':>9}{'impedance':>10}"
          f"{'assembly':>10}{'solve':>8}{'memory':>9}{'GPU':>8}")


def row(name: str, frequency_hz: float, engine: str, run: dict) -> str:
    start = f"{name:5}{frequency_hz:7.0f} {engine:8}"
    if "failed" in run:
        return f"{start} {run['failed']}"
    card = f"{run['gpu_bytes'] / 1e9:5.1f} GB" if run["gpu_bytes"] else "-"
    return (f"{start}{run['elements']:9}{run['unknowns']:9}{run['field_percent']:6.2f} %{run['field_db']:6.2f} dB"
            f"{run['impedance_percent']:8.2f} %{duration(run['assembly_s']):>10}{duration(run['solve_s']):>8}"
            f"{run['memory_bytes'] / 1e9:6.1f} GB{card:>8}")


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--up-to", type=float, default=4000.0, metavar="HZ", help="highest frequency of the horn (4000)")
    parser.add_argument("--gpu", action="store_true", help="BEAT on CUDA, bempp-cl on OpenCL; NGSolve stays on the processor")
    parser.add_argument("--finer", type=float, default=1.0, help="this many times more elements per wavelength")
    parser.add_argument("--limit-minutes", type=float, default=15.0, help="skip or stop a solution that takes longer (15)")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    options = parser.parse_args(arguments)
    if options.one:
        print("RESULT " + json.dumps(one(*json.loads(options.one))), flush=True)
        return 0
    if not 1000 < options.up_to <= MOST_HZ or not 0.5 <= options.finer <= 10 or options.limit_minutes <= 0:
        parser.error("--up-to must lie above 1000 and at most at 30000, --finer between 0.5 and 10, --limit-minutes above 0")

    ready = []
    for engine in options.engines:
        if reason := missing(engine):
            print(f"{engine}: skipped, {reason}. {INSTALL[engine]}")
        else:
            print(f"{engine}: {version(engine)}")
            ready.append(engine)
    if not ready:
        return 1
    print(f"\n{os.cpu_count()} processor threads, {free_memory_bytes() / 1e9:.0f} GB free. Error of the pressure at 1 m, 0 to 180 degrees:")
    print("as a whole, and the worst level down to 30 dB below the highest; error of the mean pressure on the source.\n")
    print(HEADER, flush=True)
    frequencies = {"cap": [3432.0, 10000.0], "disc": [2000.0, 8000.0], "horn": horn_frequencies_hz(options.up_to)}
    limit_s = 60 * options.limit_minutes
    on_horn: dict[str, list[dict]] = {engine: [] for engine in ready}
    for name in options.cases:
        for frequency_hz in frequencies[name]:
            for engine in ready:
                element_m = element_size_m(engine, frequency_hz, options.finer)
                if name == "horn" and on_horn[engine]:
                    expected = forecast(engine, on_horn[engine], element_m)
                    room = free_memory_bytes()
                    needed = expected["matrix_bytes"] * MEMORY_OVER_MATRIX[engine]
                    if options.gpu and engine.startswith("beat"):
                        needed = 0  # on the card; whether it fits is what that run is to show
                    if expected["seconds"] > limit_s or needed > 0.9 * room:
                        why = f"skipped: about {duration(expected['seconds'])} and {needed / 1e9:.1f} GB of memory"
                        print(row(name, frequency_hz, engine, {"failed": f"{why}, {room / 1e9:.0f} free"}), flush=True)
                        continue
                run = run_alone(engine, name, frequency_hz, element_m, options.gpu, 2 * limit_s + 300)
                print(row(name, frequency_hz, engine, run), flush=True)
                if name == "horn" and "failed" not in run:
                    on_horn[engine].append({**run, "element_m": element_m, "frequency_hz": frequency_hz})
    print_outlook(on_horn, options)
    return 0


def print_outlook(on_horn: dict[str, list[dict]], options) -> None:
    expected = {}
    if any(on_horn.values()):
        print("\nThe horn at 30 kHz, one frequency, from the last run of each engine on this computer:")
    for engine, runs in on_horn.items():
        if not runs:
            continue
        expected[engine] = e = forecast(engine, runs, element_size_m(engine, MOST_HZ, options.finer))
        what = "in all" if engine == "ngsolve" else f"matrix, {MEMORY_OVER_MATRIX[engine]:.1f} times that in all"
        print(f"  {engine:8}{e['unknowns']:8} unknowns, {e['matrix_bytes'] / 1e9:6.1f} GB {what}, about {duration(e['seconds'])}"
              f"   (from {runs[-1]['frequency_hz']:.0f} Hz)")
    if options.gpu or not expected:
        return
    print("\nWhat the run with --gpu --up-to 30000 on the workstation must show:")
    if "beat/4" in expected:
        matrix_gb = expected["beat/4"]["matrix_bytes"] / 1e9
        print(f"  beat/4   whether the matrix of {matrix_gb:.1f} GB and its working space fit the card at 30 kHz,")
        print("           the seconds per frequency, and the error at 16 and 30 kHz")
    if "beat" in expected:
        print("  beat     up to which frequency a body without symmetry fits the card")
    if "bempp" in expected:
        matrix_gb = expected["bempp"]["matrix_bytes"] / 1e9
        print(f"  bempp    the time to assemble on the card; its matrix ({matrix_gb:.0f} GB for the whole horn) and the LU stay")
        print("           in main memory: up to which frequency they fit; it has no symmetry")
    if "ngsolve" in expected:
        print("  ngsolve  time and memory of the whole horn at 8, 16 and 30 kHz on the processor alone (it uses no card)")


if __name__ == "__main__":
    sys.exit(main())
