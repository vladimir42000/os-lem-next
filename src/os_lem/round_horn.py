"""Rotationally symmetric horns and radiators, solved with high-order FEM.

The air outside the body is meshed and closed by an absorbing layer (PML), so
there is no plane-wave or infinite-baffle assumption. Beyond the mesh the field
is continued exactly with spherical waves.

Phasors are RMS with exp(+j*omega*t), as in the LEM kernel.
Needs NGSolve: pip install "os-lem[fem]"
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from .constants import AIR, P_REF, Air

Point = tuple[float, float]


@dataclass(frozen=True)
class RoundBody:
    """Outline of a rigid body of revolution, as (z, r) points in metres.

    The outline runs from the axis in front of the body (largest z, or the
    throat disc) to the axis behind it. ``source_segments`` lists the segments
    (0 is the first) that vibrate; all others are rigid.

    With ``baffled=True`` the outline ends at r > 0 on the plane z = 0, which
    is a rigid infinite baffle with the listener on the side z > 0.
    """

    points: tuple[Point, ...]
    source_segments: tuple[int, ...] = (0,)
    baffled: bool = False

    def __post_init__(self) -> None:
        p = np.asarray(self.points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("points must be at least two finite (z, r) pairs")
        if np.any(p[:, 1] < 0) or np.any(p[1:-1, 1] == 0):
            raise ValueError("only the first and last points may lie on the axis")
        if np.any(np.hypot(*np.diff(p, axis=0).T) == 0):
            raise ValueError("consecutive points must differ")
        if p[0, 1] != 0:
            raise ValueError("the outline must start on the axis (r = 0)")
        if self.baffled:
            if p[-1, 0] != 0 or p[-1, 1] <= 0 or np.any(p[:, 0] > 0):
                raise ValueError("a baffled outline must stay at z <= 0 and end at z = 0, r > 0")
        elif p[-1, 1] != 0:
            raise ValueError("a free-standing outline must end on the axis (r = 0)")
        if not self.source_segments or not set(self.source_segments) <= set(range(len(p) - 1)):
            raise ValueError("source_segments must name existing segments")


def horn_body(profile: Sequence[Point], outside: Sequence[Point] | None = None) -> RoundBody:
    """Horn driven by a flat piston filling its throat.

    ``profile`` is the inner wall as (z, r) from throat to mouth edge.
    ``outside`` continues from the mouth edge around the back to the axis; it
    must end at r = 0. Without it, the mouth is flush in an infinite baffle and
    z is shifted so that the mouth plane is z = 0.
    """
    inner = [(float(z), float(r)) for z, r in profile]
    if outside is None:
        z_mouth = inner[-1][0]
        if any(z > z_mouth for z, _ in inner):
            raise ValueError("the wall reaches beyond its mouth edge (a rolled-back lip), so it cannot end in a baffle")
        inner = [(z - z_mouth, r) for z, r in inner]
        return RoundBody(((inner[0][0], 0.0), *inner), baffled=True)
    return RoundBody(((inner[0][0], 0.0), *inner, *((float(z), float(r)) for z, r in outside)))


@dataclass(frozen=True)
class RoundSolution:
    """Field of one body at one frequency."""

    frequency_hz: float
    source_impedance_pa_s_m3: complex  # mean source pressure / volume velocity
    source_area_m2: float
    unknowns: int
    air: Air
    _centre_z_m: float
    _radius_m: float
    _coefficients: np.ndarray
    # Derivatives with respect to omega, on the same mesh.
    _impedance_slope: complex
    _coefficients_slope: np.ndarray
    _baffled: bool = False

    @property
    def source_impedance_normalized(self) -> complex:
        """Source impedance divided by rho*c/area."""
        return self.source_impedance_pa_s_m3 * self.source_area_m2 / self.air.impedance_pa_s_per_m

    def beside(self, frequency_hz: float) -> RoundSolution:
        """This solution continued to a frequency very close by, to first order.

        Two solutions of their own have different meshes, whose errors would swamp a small difference.
        """
        step = 2 * np.pi * (frequency_hz - self.frequency_hz)
        return replace(
            self,
            frequency_hz=frequency_hz,
            source_impedance_pa_s_m3=self.source_impedance_pa_s_m3 + step * self._impedance_slope,
            _coefficients=self._coefficients + step * self._coefficients_slope,
        )

    def pressure_rms_pa(self, z_m, r_m) -> np.ndarray:
        """Complex pressure at points outside the sphere that just encloses the body."""
        z = np.asarray(z_m, dtype=float) - self._centre_z_m
        r = np.asarray(r_m, dtype=float)
        distance = np.hypot(z, r)
        # The series holds only the half in front of the baffle; behind it, it would mirror the front.
        if self._baffled and np.any(z < -1e-9 * distance):
            raise ValueError("a horn in an infinite baffle has no field behind it (z < 0)")
        if np.any(distance < self._radius_m * (1 - 1e-9)):
            raise ValueError(f"points must be at least {self._radius_m:.3f} m from z = {self._centre_z_m:.3f} m")
        k = 2 * np.pi * self.frequency_hz / self.air.sound_speed_m_per_s
        total = np.zeros(np.broadcast(z, r).shape, dtype=complex)
        for n, a in enumerate(self._coefficients):
            total = total + a * _hankel(n, k * distance) / _hankel(n, k * self._radius_m) * eval_legendre(n, z / distance)
        return total

    def polar_spl_db(self, angles_deg, distance_m: float = 1.0, origin_z_m: float = 0.0) -> np.ndarray:
        """SPL on an arc around (origin_z_m, r = 0); 0 degrees is on axis."""
        t = np.deg2rad(np.asarray(angles_deg, dtype=float))
        p = self.pressure_rms_pa(origin_z_m + distance_m * np.cos(t), distance_m * np.abs(np.sin(t)))
        return 20 * np.log10(np.maximum(np.abs(p), 1e-30) / P_REF)


def _hankel(n, x):
    """Outgoing spherical wave for exp(+j*omega*t)."""
    return spherical_jn(n, x) - 1j * spherical_yn(n, x)


def solve_round_body(
    body: RoundBody,
    frequency_hz: float,
    velocity_rms_m_s: complex = 1.0,
    *,
    order: int = 6,
    elements_per_wavelength: float = 2.0,
    air: Air = AIR,
) -> RoundSolution:
    """Radiation of a body whose source segments move with a given normal velocity.

    Raise ``order`` by 2 to check mesh convergence.
    """
    try:
        import ngsolve as ng
        from netgen.geom2d import SplineGeometry
    except ImportError as exc:
        raise ImportError(
            f'solve_round_body needs NGSolve: pip install "os-lem[fem]"; on Ubuntu also: sudo apt install libopenblas0 libquadmath0 ({exc})'
        ) from exc

    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be > 0")
    if order < 2 or elements_per_wavelength <= 0:
        raise ValueError("order must be >= 2 and elements_per_wavelength > 0")

    outline = np.asarray(body.points, dtype=float)
    k = 2 * np.pi * frequency_hz / air.sound_speed_m_per_s
    wavelength = air.sound_speed_m_per_s / frequency_hz
    if body.baffled:
        centre = 0.0
        extent = float(np.max(outline[:, 1]))
    else:
        centre = 0.5 * float(outline[:, 0].min() + outline[:, 0].max())
        extent = float(np.max(np.hypot(outline[:, 0] - centre, outline[:, 1])))
    inner = extent * 1.05 + 0.1 * wavelength
    outer = inner + 0.8 * wavelength

    # Geometry in (x, y) = (r, z - centre); air is on the left of the outline.
    geo = SplineGeometry()
    ids = [geo.AppendPoint(float(r), float(z - centre)) for z, r in outline]
    for i, pair in enumerate(zip(ids, ids[1:])):
        name = "source" if i in body.source_segments else "rigid"
        geo.Append(["line", *pair], bc=name, leftdomain=1, rightdomain=0)

    end = np.pi / 2 if body.baffled else np.pi
    arcs = []
    for radius, left, right in ((inner, 2, 1), (outer, 0, 2)):
        steps = np.linspace(0.0, end, 7 if body.baffled else 13)
        nodes = [geo.AppendPoint(0.0, radius)]
        for a, b in zip(steps, steps[1:]):
            mid, control = 0.5 * (a + b), radius / np.cos(0.5 * (b - a))
            c = geo.AppendPoint(control * np.sin(mid), control * np.cos(mid))
            last = b == steps[-1]
            x = 0.0 if last and not body.baffled else radius * np.sin(b)
            y = 0.0 if last and body.baffled else radius * np.cos(b)
            nodes.append(geo.AppendPoint(x, y))
            geo.Append(["spline3", nodes[-2], c, nodes[-1]], bc="arc", leftdomain=left, rightdomain=right)
        arcs.append(nodes)
    # Symmetry axis and baffle are both natural (zero normal velocity) boundaries.
    geo.Append(["line", ids[0], arcs[0][0]], bc="rigid", leftdomain=0, rightdomain=1)
    geo.Append(["line", arcs[0][0], arcs[1][0]], bc="rigid", leftdomain=0, rightdomain=2)
    geo.Append(["line", ids[-1], arcs[0][-1]], bc="rigid", leftdomain=1, rightdomain=0)
    geo.Append(["line", arcs[0][-1], arcs[1][-1]], bc="rigid", leftdomain=2, rightdomain=0)
    geo.SetMaterial(1, "air")
    geo.SetMaterial(2, "pml")
    mesh = ng.Mesh(geo.GenerateMesh(maxh=min(wavelength / elements_per_wavelength, inner / 3)))
    mesh.Curve(order)
    mesh.SetPML(ng.pml.Radial(rad=inner, alpha=1j, origin=(0, 0)), "pml")

    # NGSolve's PML absorbs exp(-i*omega*t) waves; conjugate the result at the end.
    # It stretches derivatives but not the axisymmetric weight, so stretch r here,
    # by material: a deep baffled horn also reaches past the radius `inner`.
    rho = ng.sqrt(ng.x**2 + ng.y**2)
    weight = mesh.MaterialCF({"air": ng.x, "pml": ng.x * (1 + 1j * (rho - inner) / rho)})
    space = ng.H1(mesh, order=order, complex=True)
    u, v = space.TnT()
    a = ng.BilinearForm(weight * (ng.grad(u) * ng.grad(v) - k * k * u * v) * ng.dx, symmetric=True)
    mass = ng.BilinearForm(weight * u * v * ng.dx, symmetric=True)
    load = ng.LinearForm(-1j * k * air.impedance_pa_s_per_m * ng.x * v * ng.ds("source"))
    with ng.TaskManager():
        a.Assemble()
        mass.Assemble()
        load.Assemble()
        inverse = a.mat.Inverse(space.FreeDofs(), inverse="sparsecholesky")
        field, slope = ng.GridFunction(space), ng.GridFunction(space)
        field.vec.data = inverse * load.vec
        # The k-derivative of a(k) field = load(k). The load is proportional to k; mesh and
        # absorbing layer stay as they are.
        right = load.vec.CreateVector()
        right.data = float(1 / k) * load.vec + float(2 * k) * (mass.mat * field.vec)
        slope.vec.data = inverse * right

    area = 2 * np.pi * ng.Integrate(ng.x * ng.ds("source"), mesh)
    mean, mean_slope = (2 * np.pi * ng.Integrate(g * ng.x * ng.ds("source"), mesh) / area for g in (field, slope))

    # Project the field on a sphere close to the body on Legendre polynomials.
    radius = min(1.1 * extent, inner * (1 - 1e-6))
    modes = int(np.ceil(k * radius + 6 * (k * radius) ** (1 / 3))) + 20
    x, w = np.polynomial.legendre.leggauss(2 * modes)
    if body.baffled:
        x, w = x[x > 0], 2 * w[x > 0]
    places = [mesh(radius * np.sqrt(1 - c * c), radius * c) for c in x]
    coefficients, coefficients_slope = (
        np.array(
            [
                0.0 if body.baffled and n % 2 else (n + 0.5) * np.sum(w * values * eval_legendre(n, x))
                for n in range(modes)
            ]
        )
        for values in (np.array([g(place) for place in places]) for g in (field, slope))
    )
    return RoundSolution(
        frequency_hz=float(frequency_hz),
        source_impedance_pa_s_m3=complex(np.conj(mean)) / area,
        source_area_m2=float(area),
        unknowns=int(space.ndof),
        air=air,
        _baffled=body.baffled,
        _centre_z_m=centre,
        _radius_m=float(radius),
        _coefficients=np.conj(coefficients) * velocity_rms_m_s,
        _impedance_slope=complex(np.conj(mean_slope)) / area / air.sound_speed_m_per_s,
        _coefficients_slope=np.conj(coefficients_slope) * velocity_rms_m_s / air.sound_speed_m_per_s,
    )


@lru_cache(maxsize=4096)
def unit_velocity_solution(body: RoundBody, frequency_hz: float, air: Air = AIR) -> RoundSolution:
    """Remembered ``solve_round_body`` at 1 m/s RMS.

    The field does not depend on the driver, so changing a driver or a chamber
    costs no new field solution.
    """
    return solve_round_body(body, frequency_hz, air=air)
