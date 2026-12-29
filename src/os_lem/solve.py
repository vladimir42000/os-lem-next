"""Frequency-domain coupled electro-mechano-acoustic solve and observations.

All driven quantities are RMS phasors, because the source voltage is RMS.
Time convention: exp(+j*omega*t).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_banded

from .assemble import (
    AssembledElement,
    AssembledSystem,
)
from .constants import C0, P_REF, RHO0
from .elements.duct import duct_admittance
from .elements.radiator import (
    default_radiation_space_for_model,
    normalize_radiation_space,
    on_axis_circular_piston_directivity,
    radiator_impedance,
    solid_angle_for_radiation_space,
)
from .elements.volume import volume_admittance
from .elements.waveguide_1d import (
    area_at_position,
    propagation_and_impedance,
    segment_endpoint_positions,
    segment_midpoint_areas,
    uniform_segment_admittance,
)
from .model import (
    DuctElement,
    NormalizedModel,
    RadiatorElement,
    RoundHornElement,
    VolumeElement,
    Waveguide1DElement,
)


@dataclass(slots=True, frozen=True)
class AcousticMatrixBuild:
    """Acoustic nodal matrix for one frequency."""

    frequency_hz: float
    omega_rad_s: float
    Yaa: np.ndarray


@dataclass(slots=True, frozen=True)
class CoupledSystemBuild:
    """Full first coupled linear system for one frequency."""

    frequency_hz: float
    omega_rad_s: float
    A: np.ndarray
    b: np.ndarray
    acoustic_matrix: np.ndarray


@dataclass(slots=True, frozen=True)
class WaveguideEndpointFlowPoint:
    """Complex endpoint flows for one waveguide at one frequency."""

    node_a: complex
    node_b: complex


@dataclass(slots=True, frozen=True)
class WaveguideEndpointFlowSweep:
    """Complex endpoint flows for one waveguide over a sweep."""

    node_a: np.ndarray
    node_b: np.ndarray


@dataclass(slots=True, frozen=True)
class WaveguideEndpointVelocityPoint:
    """Complex endpoint particle velocities for one waveguide at one frequency."""

    node_a: complex
    node_b: complex


@dataclass(slots=True, frozen=True)
class WaveguideEndpointVelocitySweep:
    """Complex endpoint particle velocities for one waveguide over a sweep."""

    node_a: np.ndarray
    node_b: np.ndarray


@dataclass(slots=True, frozen=True)
class WaveguideLineProfile:
    """Sampled one-frequency line profile for one waveguide quantity."""

    quantity: str
    x_m: np.ndarray
    values: np.ndarray


@dataclass(slots=True, frozen=True)
class SolvedFrequencyPoint:
    """Solved first coupled state for one frequency."""

    frequency_hz: float
    omega_rad_s: float
    node_order: tuple[str, ...]
    pressures: np.ndarray
    coil_current: complex
    cone_velocity: complex
    cone_displacement: complex
    waveguide_endpoint_flow: Mapping[str, WaveguideEndpointFlowPoint]
    waveguide_endpoint_velocity: Mapping[str, WaveguideEndpointVelocityPoint]
    solution_vector: np.ndarray


@dataclass(slots=True, frozen=True)
class SolvedFrequencySweep:
    """Solved state arrays over a frequency sweep."""

    frequency_hz: np.ndarray
    omega_rad_s: np.ndarray
    node_order: tuple[str, ...]
    pressures: np.ndarray
    coil_current: np.ndarray
    cone_velocity: np.ndarray
    cone_displacement: np.ndarray
    waveguide_endpoint_flow: Mapping[str, WaveguideEndpointFlowSweep]
    waveguide_endpoint_velocity: Mapping[str, WaveguideEndpointVelocitySweep]
    source_voltage_rms: float

    @property
    def input_impedance(self) -> np.ndarray:
        """Electrical input impedance V / I over the sweep."""

        return self.source_voltage_rms / self.coil_current


def _solve_tridiagonal(matrix, rhs):
    """Pivoted O(n) banded solve for the internal chain, without dense LU."""
    n = len(matrix)
    bands = np.zeros((3, n), dtype=complex)
    bands[0, 1:] = np.diag(matrix, 1)
    bands[1] = np.diag(matrix)
    bands[2, :-1] = np.diag(matrix, -1)
    return solve_banded((1, 1), bands, rhs, check_finite=False)


def _waveguide_full_admittance_matrix(
    omega: float,
    payload: Waveguide1DElement,
) -> np.ndarray:
    """Return the segmented full nodal admittance of one waveguide_1d."""

    areas = segment_midpoint_areas(
        payload.length_m,
        payload.area_start_m2,
        payload.area_end_m2,
        payload.segments,
        profile=payload.profile,
    )
    dx = payload.length_m / payload.segments

    n_nodes = payload.segments + 1
    Y_full = np.zeros((n_nodes, n_nodes), dtype=np.complex128)

    gamma, zc = propagation_and_impedance(omega, areas, float(payload.loss or 0), payload.flow_resistivity)
    sh = np.sinh(gamma * dx)
    if abs(sh) < 1e-15:
        raise ZeroDivisionError("sinh(gamma*L) too small for stable segment evaluation")
    diagonal = np.cosh(gamma * dx) / (zc * sh)
    off = -1 / (zc * sh)
    indices = np.arange(payload.segments)
    Y_full[indices, indices] += diagonal
    Y_full[indices + 1, indices + 1] += diagonal
    Y_full[indices, indices + 1] = off
    Y_full[indices + 1, indices] = off

    return Y_full


def _waveguide_equivalent_admittance_matrix(
    omega: float,
    payload: Waveguide1DElement,
) -> np.ndarray:
    """Return the reduced 2x2 nodal admittance of a segmented waveguide_1d."""

    Y_full = _waveguide_full_admittance_matrix(omega, payload)
    n_nodes = payload.segments + 1

    if n_nodes == 2:
        return Y_full

    end_idx = np.array([0, n_nodes - 1], dtype=int)
    internal_idx = np.arange(1, n_nodes - 1, dtype=int)

    Y_ee = Y_full[np.ix_(end_idx, end_idx)]
    Y_ei = Y_full[np.ix_(end_idx, internal_idx)]
    Y_ie = Y_full[np.ix_(internal_idx, end_idx)]
    Y_ii = Y_full[np.ix_(internal_idx, internal_idx)]

    return Y_ee - Y_ei @ _solve_tridiagonal(Y_ii, Y_ie)


def _waveguide_internal_nodal_pressures(
    omega: float,
    payload: Waveguide1DElement,
    pressure_a: complex,
    pressure_b: complex,
) -> np.ndarray:
    """Recover all segmented nodal pressures from the endpoint pressures."""

    nodal_pressures = np.empty(payload.segments + 1, dtype=np.complex128)
    nodal_pressures[0] = pressure_a
    nodal_pressures[-1] = pressure_b

    if payload.segments == 1:
        return nodal_pressures

    Y_full = _waveguide_full_admittance_matrix(omega, payload)
    end_idx = np.array([0, payload.segments], dtype=int)
    internal_idx = np.arange(1, payload.segments, dtype=int)

    Y_ie = Y_full[np.ix_(internal_idx, end_idx)]
    Y_ii = Y_full[np.ix_(internal_idx, internal_idx)]
    end_pressures = np.array([pressure_a, pressure_b], dtype=np.complex128)
    nodal_pressures[1:-1] = -_solve_tridiagonal(Y_ii, Y_ie @ end_pressures)
    return nodal_pressures




def _waveguide_segment_left_flows(
    omega: float,
    payload: Waveguide1DElement,
    nodal_pressures: np.ndarray,
) -> np.ndarray:
    """Return the +x-directed left-endpoint flow of each waveguide segment."""

    areas = segment_midpoint_areas(
        payload.length_m,
        payload.area_start_m2,
        payload.area_end_m2,
        payload.segments,
        profile=payload.profile,
    )
    dx = payload.length_m / payload.segments
    left_flows = np.empty(payload.segments, dtype=np.complex128)

    for seg_idx, area_m2 in enumerate(areas):
        Y_seg = uniform_segment_admittance(omega, dx, float(area_m2), loss_np_per_m=float(payload.loss or 0.0), flow_resistivity=payload.flow_resistivity)
        p_seg = np.array(
            [nodal_pressures[seg_idx], nodal_pressures[seg_idx + 1]],
            dtype=np.complex128,
        )
        q_seg = Y_seg @ p_seg
        left_flows[seg_idx] = q_seg[0]

    return left_flows


def _waveguide_sample_profile_quantity(
    point: SolvedFrequencyPoint,
    system: AssembledSystem,
    waveguide_id: str,
    points: int,
    quantity: str,
) -> WaveguideLineProfile:
    """Return a sampled one-frequency line profile for one waveguide quantity."""

    if points < 2:
        raise ValueError("points must be >= 2")

    if quantity not in {"pressure", "volume_velocity", "particle_velocity"}:
        raise ValueError(f"unsupported waveguide line profile quantity {quantity!r}")

    element = _find_waveguide_element(system, waveguide_id)
    payload = element.payload
    assert isinstance(payload, Waveguide1DElement)
    assert element.node_b is not None

    pressure_a = complex(point.pressures[element.node_a])
    pressure_b = complex(point.pressures[element.node_b])
    nodal_pressures = _waveguide_internal_nodal_pressures(
        point.omega_rad_s,
        payload,
        pressure_a,
        pressure_b,
    )

    segment_positions = segment_endpoint_positions(payload.length_m, payload.segments)
    segment_areas = segment_midpoint_areas(
        payload.length_m,
        payload.area_start_m2,
        payload.area_end_m2,
        payload.segments,
        profile=payload.profile,
    )
    dx = payload.length_m / payload.segments

    x_m = np.linspace(0.0, payload.length_m, points, dtype=float)
    values = np.empty(points, dtype=np.complex128)

    gamma, _ = propagation_and_impedance(point.omega_rad_s, 1.0, float(payload.loss or 0), payload.flow_resistivity)
    gamma_dx = gamma * dx
    sinh_gamma_dx = np.sinh(gamma_dx)

    for idx, x_sample in enumerate(x_m):
        if np.isclose(x_sample, payload.length_m):
            seg_idx = payload.segments - 1
            x_local = dx
        else:
            seg_idx = int(np.searchsorted(segment_positions, x_sample, side="right") - 1)
            seg_idx = max(0, min(seg_idx, payload.segments - 1))
            x_local = x_sample - segment_positions[seg_idx]

        p_left = complex(nodal_pressures[seg_idx])
        p_right = complex(nodal_pressures[seg_idx + 1])
        _, zc_a = propagation_and_impedance(point.omega_rad_s, float(segment_areas[seg_idx]), float(payload.loss or 0), payload.flow_resistivity)
        left_weight = np.sinh(gamma * (dx - x_local)) / sinh_gamma_dx
        right_weight = np.sinh(gamma * x_local) / sinh_gamma_dx
        pressure = left_weight * p_left + right_weight * p_right
        volume_velocity = -(
            1.0 / (zc_a * sinh_gamma_dx)
        ) * (
            -p_left * np.cosh(gamma * (dx - x_local))
            + p_right * np.cosh(gamma * x_local)
        )

        if quantity == "pressure":
            values[idx] = pressure
        elif quantity == "volume_velocity":
            values[idx] = volume_velocity
        else:
            local_area_m2 = area_at_position(
                payload.length_m,
                payload.area_start_m2,
                payload.area_end_m2,
                x_sample,
                payload.profile,
            )
            values[idx] = volume_velocity / local_area_m2

    return WaveguideLineProfile(quantity=quantity, x_m=x_m, values=values)


def build_acoustic_matrix(system: AssembledSystem, frequency_hz: float) -> AcousticMatrixBuild:
    """Build the acoustic nodal admittance matrix for one frequency.

    Supported stamps:
    - volume: shunt admittance to reference
    - radiator: shunt admittance to reference
    - round_horn: shunt admittance to reference, from the field solver
    - duct: branch admittance between two acoustic nodes
    - waveguide_1d: reduced 2-port branch admittance between two acoustic nodes
    """

    if frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be > 0")

    omega = 2.0 * np.pi * frequency_hz
    n = len(system.node_order)
    Yaa = np.zeros((n, n), dtype=np.complex128)

    for element in system.shunt_elements:
        if element.kind == "volume":
            payload = element.payload
            assert isinstance(payload, VolumeElement)
            y = volume_admittance(omega, payload.value_m3)
            Yaa[element.node_a, element.node_a] += y

        elif element.kind == "radiator":
            payload = element.payload
            assert isinstance(payload, RadiatorElement)
            z = radiator_impedance(payload.model, omega, payload.area_m2)
            y = 1.0 / z
            Yaa[element.node_a, element.node_a] += y

        elif element.kind == "round_horn":
            payload = element.payload
            assert isinstance(payload, RoundHornElement)
            z = payload.unit_solution(frequency_hz).source_impedance_pa_s_m3
            Yaa[element.node_a, element.node_a] += 1.0 / z

        else:
            raise RuntimeError(f"unsupported shunt element kind {element.kind!r}")

    for element in system.branch_elements:
        i = element.node_a
        j = element.node_b
        assert j is not None

        if element.kind == "duct":
            payload = element.payload
            assert isinstance(payload, DuctElement)
            y = duct_admittance(omega, payload.length_m, payload.area_m2)

            Yaa[i, i] += y
            Yaa[j, j] += y
            Yaa[i, j] -= y
            Yaa[j, i] -= y

        elif element.kind == "waveguide_1d":
            payload = element.payload
            assert isinstance(payload, Waveguide1DElement)
            Y_branch = _waveguide_equivalent_admittance_matrix(omega, payload)

            Yaa[i, i] += Y_branch[0, 0]
            Yaa[i, j] += Y_branch[0, 1]
            Yaa[j, i] += Y_branch[1, 0]
            Yaa[j, j] += Y_branch[1, 1]

        else:
            raise RuntimeError(f"unsupported branch element kind {element.kind!r}")

    return AcousticMatrixBuild(
        frequency_hz=frequency_hz,
        omega_rad_s=omega,
        Yaa=Yaa,
    )


def _electrical_impedance(model: NormalizedModel, omega: float) -> complex:
    driver = model.driver
    return complex(driver.Re + driver.series_resistance_ohm, omega * driver.Le)


def _mechanical_impedance(model: NormalizedModel, omega: float) -> complex:
    driver = model.driver
    return complex(driver.Rms, omega * driver.Mms - 1.0 / (omega * driver.Cms))


def build_coupled_system(
    model: NormalizedModel,
    system: AssembledSystem,
    frequency_hz: float,
) -> CoupledSystemBuild:
    """Build the first coupled electromechano-acoustic linear system.

    Unknown vector ordering:
        [p_0, p_1, ..., p_(N-1), i_vc, u_cone]

    where:
    - p_k are acoustic node pressures
    - i_vc is voice-coil current
    - u_cone is cone velocity

    This is the minimal Phase 1 coupled model.
    """

    acoustic = build_acoustic_matrix(system, frequency_hz)
    omega = acoustic.omega_rad_s
    Yaa = acoustic.Yaa
    n = Yaa.shape[0]

    driver = model.driver
    A = np.zeros((n + 2, n + 2), dtype=np.complex128)
    b = np.zeros(n + 2, dtype=np.complex128)

    # Acoustic block.
    A[:n, :n] = Yaa

    # Cone velocity coupling into acoustic nodes.
    #
    # Convention used here:
    # - positive cone velocity injects +Sd volume velocity into the front node
    # - positive cone velocity injects -Sd volume velocity into the rear node
    #
    # With acoustic equations written as A x = b, this becomes:
    #   Yaa p + c*u = 0
    # where c has:
    #   c_front = -Sd
    #   c_rear  = +Sd
    cone_col = n + 1
    A[system.driver_front_index, cone_col] += -driver.Sd
    A[system.driver_rear_index, cone_col] += +driver.Sd

    # Electrical equation:
    #   Ze * i + Bl * u = Vs
    row_e = n
    col_i = n
    col_u = n + 1
    A[row_e, col_i] = _electrical_impedance(model, omega)
    A[row_e, col_u] = driver.Bl
    b[row_e] = driver.source_voltage_rms

    # Mechanical equation:
    #   Bl * i + Zm * u - Sd * p_front + Sd * p_rear = 0
    row_m = n + 1
    A[row_m, system.driver_front_index] = -driver.Sd
    A[row_m, system.driver_rear_index] = +driver.Sd
    A[row_m, col_i] = driver.Bl
    A[row_m, col_u] = -_mechanical_impedance(model, omega)

    return CoupledSystemBuild(
        frequency_hz=frequency_hz,
        omega_rad_s=omega,
        A=A,
        b=b,
        acoustic_matrix=Yaa.copy(),
    )


def _waveguide_endpoint_flows_for_pressures(
    system: AssembledSystem,
    omega: float,
    pressures: np.ndarray,
) -> dict[str, WaveguideEndpointFlowPoint]:
    """Return endpoint flows for assembled waveguide branches.

    The sign/orientation follows the reduced branch two-port relation
    q = Y_branch @ [p(node_a), p(node_b)]^T, with port 0 mapped to node_a
    and port 1 mapped to node_b.
    """

    endpoint_flows: dict[str, WaveguideEndpointFlowPoint] = {}

    for element in system.branch_elements:
        if element.kind != "waveguide_1d":
            continue

        payload = element.payload
        assert isinstance(payload, Waveguide1DElement)
        assert element.node_b is not None

        endpoint_pressures = np.array(
            [pressures[element.node_a], pressures[element.node_b]],
            dtype=np.complex128,
        )
        Y_branch = _waveguide_equivalent_admittance_matrix(omega, payload)
        endpoint_flow = Y_branch @ endpoint_pressures

        endpoint_flows[element.id] = WaveguideEndpointFlowPoint(
            node_a=complex(endpoint_flow[0]),
            node_b=complex(endpoint_flow[1]),
        )

    return endpoint_flows


def _find_waveguide_element(system: AssembledSystem, waveguide_id: str) -> AssembledElement:
    for element in system.branch_elements:
        if element.kind == "waveguide_1d" and element.id == waveguide_id:
            return element
    raise ValueError(f"unknown waveguide id {waveguide_id!r}")


def _waveguide_endpoint_velocity_for_flow(
    system: AssembledSystem,
    endpoint_flow: Mapping[str, WaveguideEndpointFlowPoint],
) -> dict[str, WaveguideEndpointVelocityPoint]:
    """Return endpoint particle velocities for assembled waveguide branches."""

    endpoint_velocity: dict[str, WaveguideEndpointVelocityPoint] = {}

    for element in system.branch_elements:
        if element.kind != "waveguide_1d":
            continue

        payload = element.payload
        assert isinstance(payload, Waveguide1DElement)

        flow = endpoint_flow[element.id]
        endpoint_velocity[element.id] = WaveguideEndpointVelocityPoint(
            node_a=flow.node_a / payload.area_start_m2,
            node_b=flow.node_b / payload.area_end_m2,
        )

    return endpoint_velocity


def solve_frequency_point(
    model: NormalizedModel,
    system: AssembledSystem,
    frequency_hz: float,
) -> SolvedFrequencyPoint:
    """Solve the first coupled one-frequency system."""

    built = build_coupled_system(model, system, frequency_hz)
    x = np.linalg.solve(built.A, built.b)

    n = len(system.node_order)
    pressures = x[:n].copy()
    coil_current = complex(x[n])
    cone_velocity = complex(x[n + 1])
    cone_displacement = cone_velocity / (1j * built.omega_rad_s)
    waveguide_endpoint_flow = _waveguide_endpoint_flows_for_pressures(
        system,
        built.omega_rad_s,
        pressures,
    )
    waveguide_endpoint_velocity = _waveguide_endpoint_velocity_for_flow(
        system,
        waveguide_endpoint_flow,
    )

    return SolvedFrequencyPoint(
        frequency_hz=frequency_hz,
        omega_rad_s=built.omega_rad_s,
        node_order=system.node_order,
        pressures=pressures,
        coil_current=coil_current,
        cone_velocity=cone_velocity,
        cone_displacement=cone_displacement,
        waveguide_endpoint_flow=waveguide_endpoint_flow,
        waveguide_endpoint_velocity=waveguide_endpoint_velocity,
        solution_vector=x,
    )


def waveguide_line_profile_pressure(
    point: SolvedFrequencyPoint,
    system: AssembledSystem,
    waveguide_id: str,
    points: int,
) -> WaveguideLineProfile:
    """Return a sampled one-frequency pressure profile for one waveguide."""

    return _waveguide_sample_profile_quantity(
        point,
        system,
        waveguide_id,
        points,
        quantity="pressure",
    )


def _waveguide_discrete_boundary_flows(point, system, waveguide_id):
    element = _find_waveguide_element(system, waveguide_id)
    payload = element.payload
    idx = {name: i for i, name in enumerate(system.node_order)}
    nodal_pressures = _waveguide_internal_nodal_pressures(
        point.omega_rad_s,
        payload,
        point.pressures[idx[payload.node_a]],
        point.pressures[idx[payload.node_b]],
    )
    dx = payload.length_m / payload.segments
    areas = segment_midpoint_areas(
        payload.length_m,
        payload.area_start_m2,
        payload.area_end_m2,
        payload.segments,
        profile=payload.profile,
    )
    endpoint_flow = point.waveguide_endpoint_flow[waveguide_id]
    boundary_flows = np.empty(payload.segments + 1, dtype=np.complex128)
    boundary_flows[0] = endpoint_flow.node_a
    boundary_flows[-1] = -endpoint_flow.node_b
    for seg_idx, area_m2 in enumerate(areas[:-1]):
        Y_seg = uniform_segment_admittance(point.omega_rad_s, dx, float(area_m2), loss_np_per_m=float(payload.loss or 0.0), flow_resistivity=payload.flow_resistivity)
        q_seg = Y_seg @ np.array(
            [nodal_pressures[seg_idx], nodal_pressures[seg_idx + 1]],
            dtype=np.complex128,
        )
        boundary_flows[seg_idx + 1] = -q_seg[1]
    return boundary_flows


def waveguide_line_profile_volume_velocity(point, system, waveguide_id, points=101):
    profile = _waveguide_sample_profile_quantity(
        point, system, waveguide_id, points, quantity="volume_velocity"
    )
    element = _find_waveguide_element(system, waveguide_id)
    payload = element.payload
    values = np.array(profile.values, copy=True)
    endpoint_flow = point.waveguide_endpoint_flow[waveguide_id]
    if values.size:
        values[0] = endpoint_flow.node_a
        values[-1] = -endpoint_flow.node_b
    if int(points) == int(payload.segments) + 1 and values.size == int(payload.segments) + 1:
        values[:] = _waveguide_discrete_boundary_flows(point, system, waveguide_id)
    return WaveguideLineProfile(quantity=profile.quantity, x_m=profile.x_m, values=values)


def waveguide_line_profile_particle_velocity(point, system, waveguide_id, points=101):
    profile = _waveguide_sample_profile_quantity(
        point, system, waveguide_id, points, quantity="particle_velocity"
    )
    flow_profile = waveguide_line_profile_volume_velocity(point, system, waveguide_id, points)
    element = _find_waveguide_element(system, waveguide_id)
    payload = element.payload
    local_areas = np.array(
        [
            area_at_position(
                payload.length_m,
                payload.area_start_m2,
                payload.area_end_m2,
                float(x_m),
                payload.profile,
            )
            for x_m in profile.x_m
        ],
        dtype=float,
    )
    values = flow_profile.values / local_areas
    endpoint_velocity = point.waveguide_endpoint_velocity[waveguide_id]
    if values.size:
        values[0] = endpoint_velocity.node_a
        values[-1] = -endpoint_velocity.node_b
    return WaveguideLineProfile(quantity=profile.quantity, x_m=profile.x_m, values=values)


def solve_frequency_sweep(
    model: NormalizedModel,
    system: AssembledSystem,
    frequencies_hz: np.ndarray | list[float] | tuple[float, ...],
) -> SolvedFrequencySweep:
    """Solve the current coupled model over a 1D frequency sweep."""

    frequency_hz = np.asarray(frequencies_hz, dtype=np.float64)
    if frequency_hz.ndim != 1:
        raise ValueError("frequencies_hz must be a 1D sequence")
    if frequency_hz.size == 0:
        raise ValueError("frequencies_hz must not be empty")
    if not np.all(np.isfinite(frequency_hz) & (frequency_hz > 0.0)):
        raise ValueError("all frequencies_hz values must be finite and > 0")

    points = [solve_frequency_point(model, system, float(f)) for f in frequency_hz]

    pressures = np.stack([point.pressures for point in points], axis=0)
    coil_current = np.array([point.coil_current for point in points], dtype=np.complex128)
    cone_velocity = np.array([point.cone_velocity for point in points], dtype=np.complex128)
    cone_displacement = np.array([point.cone_displacement for point in points], dtype=np.complex128)
    omega_rad_s = np.array([point.omega_rad_s for point in points], dtype=np.float64)

    waveguide_ids = tuple(points[0].waveguide_endpoint_flow.keys())
    waveguide_endpoint_flow = {
        waveguide_id: WaveguideEndpointFlowSweep(
            node_a=np.array(
                [point.waveguide_endpoint_flow[waveguide_id].node_a for point in points],
                dtype=np.complex128,
            ),
            node_b=np.array(
                [point.waveguide_endpoint_flow[waveguide_id].node_b for point in points],
                dtype=np.complex128,
            ),
        )
        for waveguide_id in waveguide_ids
    }
    waveguide_endpoint_velocity = {
        waveguide_id: WaveguideEndpointVelocitySweep(
            node_a=np.array(
                [point.waveguide_endpoint_velocity[waveguide_id].node_a for point in points],
                dtype=np.complex128,
            ),
            node_b=np.array(
                [point.waveguide_endpoint_velocity[waveguide_id].node_b for point in points],
                dtype=np.complex128,
            ),
        )
        for waveguide_id in waveguide_ids
    }

    return SolvedFrequencySweep(
        frequency_hz=frequency_hz.copy(),
        omega_rad_s=omega_rad_s,
        node_order=points[0].node_order,
        pressures=pressures,
        coil_current=coil_current,
        cone_velocity=cone_velocity,
        cone_displacement=cone_displacement,
        waveguide_endpoint_flow=waveguide_endpoint_flow,
        waveguide_endpoint_velocity=waveguide_endpoint_velocity,
        source_voltage_rms=model.driver.source_voltage_rms,
    )


def _radiator_observation_transfer(
    model_name: str,
    omega: float,
    distance_m: float,
    radiation_space: str | None = None,
) -> complex:
    if distance_m <= 0.0:
        raise ValueError("distance_m must be > 0")

    token = default_radiation_space_for_model(model_name) if radiation_space is None else normalize_radiation_space(radiation_space)
    scale = solid_angle_for_radiation_space(token) * distance_m
    return 1j * omega * RHO0 / scale


def _find_radiator_element(system: AssembledSystem, radiator_id: str) -> AssembledElement:
    for element in system.shunt_elements:
        if element.kind == "radiator" and element.id == radiator_id:
            return element
    raise ValueError(f"unknown radiator id {radiator_id!r}")


def _connected_aperture_area_for_passive_radiator(system: AssembledSystem, element: AssembledElement) -> tuple[float, str]:
    """Return the unique connected branch endpoint area for one passive radiator node."""

    connected: list[tuple[float, str]] = []
    for branch in system.branch_elements:
        if branch.kind == "duct":
            payload = branch.payload
            assert isinstance(payload, DuctElement)
            if branch.node_a == element.node_a or branch.node_b == element.node_a:
                connected.append((payload.area_m2, branch.id))
        elif branch.kind == "waveguide_1d":
            payload = branch.payload
            assert isinstance(payload, Waveguide1DElement)
            if branch.node_a == element.node_a:
                connected.append((payload.area_start_m2, branch.id))
            if branch.node_b == element.node_a:
                connected.append((payload.area_end_m2, branch.id))

    if len(connected) != 1:
        raise ValueError(
            "observable_contract='mouth_directivity_only' requires exactly one connected duct/waveguide endpoint"
        )

    return connected[0]


def _validate_mouth_observable_area_consistency(system: AssembledSystem, element: AssembledElement, payload: RadiatorElement) -> float:
    """Return the physical mouth area used by the bounded mouth observation contract."""

    connected_area_m2, branch_id = _connected_aperture_area_for_passive_radiator(system, element)
    if not np.isclose(connected_area_m2, payload.area_m2, rtol=1.0e-9, atol=1.0e-12):
        raise ValueError(
            "observable_contract='mouth_directivity_only' requires radiator area to match connected aperture area; "
            f"radiator {payload.id!r} area={payload.area_m2:.12g} m^2, "
            f"branch {branch_id!r} endpoint area={connected_area_m2:.12g} m^2"
        )
    return float(connected_area_m2)


def round_horn_volume_velocity(sweep: SolvedFrequencySweep, element: AssembledElement) -> np.ndarray:
    """RMS volume velocity into the throat of a round horn."""
    payload = element.payload
    assert isinstance(payload, RoundHornElement)
    impedance = np.array([payload.unit_solution(float(f)).source_impedance_pa_s_m3 for f in sweep.frequency_hz])
    return sweep.pressures[:, element.node_a] / impedance


def round_horn_pressure(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    horn_id: str,
    angles_deg,
    distance_m: float = 1.0,
) -> np.ndarray:
    """Complex RMS pressure, shape (frequencies, angles), around the mouth centre."""
    element = next((e for e in system.shunt_elements if e.kind == "round_horn" and e.id == horn_id), None)
    if element is None:
        raise ValueError(f"unknown round_horn id {horn_id!r}")
    if distance_m <= 0.0:
        raise ValueError("distance_m must be > 0")
    payload = element.payload
    assert isinstance(payload, RoundHornElement)
    angles = np.deg2rad(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    if payload.body.baffled and np.any(np.cos(angles) < -1e-9):
        raise ValueError("a horn in an infinite baffle has no field beyond 90 degrees")
    z = payload.mouth_z_m + distance_m * np.cos(angles)
    r = distance_m * np.abs(np.sin(angles))
    velocity = round_horn_volume_velocity(sweep, element) / payload.throat_area_m2
    unit = np.array([payload.unit_solution(float(f)).pressure_rms_pa(z, r) for f in sweep.frequency_hz])
    return unit * velocity[:, None]


def radiator_observation_pressure(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_id: str,
    distance_m: float,
    radiation_space: str | None = None,
    *,
    observable_contract: str | None = None,
) -> np.ndarray:
    """Return complex on-axis pressure for one radiator or round horn over a sweep.

    For a radiator: far field, without the time of flight over ``distance_m``.
    For a round horn: the computed field, time of flight included, valid outside
    the sphere that encloses the body; ``radiation_space`` does not apply to it.
    """

    if any(e.kind == "round_horn" and e.id == radiator_id for e in system.shunt_elements):
        return round_horn_pressure(sweep, system, radiator_id, 0.0, distance_m)[:, 0]

    element = _find_radiator_element(system, radiator_id)
    payload = element.payload
    assert isinstance(payload, RadiatorElement)

    contract = "raw" if observable_contract is None else str(observable_contract).strip()
    if contract not in {"raw", "mouth_directivity_only"}:
        raise ValueError(
            f"Unsupported observable_contract {observable_contract!r}; expected one of ['mouth_directivity_only', 'raw']"
        )

    node_pressures = sweep.pressures[:, element.node_a]
    observation_pressure = np.empty(len(sweep.frequency_hz), dtype=np.complex128)

    directivity_area_m2 = payload.area_m2
    if contract == "mouth_directivity_only":
        if element.node_a == system.driver_front_index:
            raise ValueError("observable_contract='mouth_directivity_only' is only supported for passive mouth/port radiators")
        directivity_area_m2 = _validate_mouth_observable_area_consistency(system, element, payload)

    for idx, (omega, node_pressure) in enumerate(zip(sweep.omega_rad_s, node_pressures, strict=True)):
        # The flow that leaves through this radiator. On the driver's node it is
        # not the cone flow when a chamber or a duct shares that node.
        q_rad = node_pressure / radiator_impedance(payload.model, float(omega), payload.area_m2)
        h_q = _radiator_observation_transfer(payload.model, float(omega), distance_m, radiation_space)
        p_obs = h_q * q_rad
        if contract == "mouth_directivity_only":
            p_obs = p_obs * on_axis_circular_piston_directivity(float(omega), directivity_area_m2)
        observation_pressure[idx] = p_obs

    return observation_pressure


def _coerce_distance_m(value: Any) -> float:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(" m"):
            return float(text[:-2].strip())
        return float(text)
    return float(value)


def summed_radiator_observation_pressure(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_terms: Sequence[Mapping[str, Any]],
    *,
    radiation_space: str | None = None,
    observable_contract: str | None = None,
) -> np.ndarray:
    """Return the complex summed far-field pressure for a bounded radiator set.

    Each term must provide ``target`` and may optionally override ``distance``,
    ``radiation_space``, and ``observable_contract``. Parent defaults are used
    when a term omits one of those fields.

    Path phase: the far-field radiator formula leaves out the time of flight
    (as AKABAK's exports do), a round horn's computed field includes it. With
    any radiator among the terms, the sum is referred to the smallest distance
    r0: exp(-jk(r - r0)) for a radiator, exp(+jk r0) for a round horn. A sum of
    round horns only keeps the full time of flight.
    """

    horns = {e.id for e in system.shunt_elements if e.kind == "round_horn"}
    reference_m = None
    if any(str(term["target"]) not in horns for term in radiator_terms):
        reference_m = min(_coerce_distance_m(term.get("distance", 1.0)) for term in radiator_terms)
    wavenumber = sweep.omega_rad_s / C0

    total = np.zeros(len(sweep.frequency_hz), dtype=np.complex128)
    for term in radiator_terms:
        target = str(term["target"])
        distance_m = _coerce_distance_m(term.get("distance", 1.0))
        term_space = term.get("radiation_space", radiation_space)
        term_contract = term.get("observable_contract", observable_contract)
        pressure = radiator_observation_pressure(
            sweep,
            system,
            target,
            distance_m,
            term_space,
            observable_contract=None if term_contract is None else str(term_contract),
        )
        if reference_m is not None:
            path_m = -reference_m if target in horns else distance_m - reference_m
            pressure = pressure * np.exp(-1j * wavenumber * path_m)
        total = total + pressure
    return total


def summed_radiator_spl(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_terms: Sequence[Mapping[str, Any]],
    *,
    radiation_space: str | None = None,
    observable_contract: str | None = None,
) -> np.ndarray:
    """Return dB SPL for a bounded complex sum of radiator observation pressures."""

    p_obs = summed_radiator_observation_pressure(
        sweep,
        system,
        radiator_terms,
        radiation_space=radiation_space,
        observable_contract=observable_contract,
    )
    return 20.0 * np.log10(np.maximum(np.abs(p_obs), 1.0e-30) / P_REF)


def radiator_spl(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_id: str,
    distance_m: float,
    radiation_space: str | None = None,
    *,
    observable_contract: str | None = None,
) -> np.ndarray:
    """Return one-radiator SPL in dB over a sweep."""

    p_obs = radiator_observation_pressure(
        sweep,
        system,
        radiator_id,
        distance_m,
        radiation_space,
        observable_contract=observable_contract,
    )
    return 20.0 * np.log10(np.maximum(np.abs(p_obs), 1.0e-30) / P_REF)
