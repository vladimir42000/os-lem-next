"""Frequency-domain coupled electro-mechano-acoustic solve and observations.

All driven quantities are RMS phasors, because the source voltage is RMS.
Time convention: exp(+j*omega*t).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_banded

from .assemble import (
    AssembledElement,
    AssembledSystem,
)
from .constants import P_REF, Air
from .errors import ValidationError
from .elements.duct import duct_admittance
from .elements.radiator import on_axis_gain, radiator_impedance, radiator_observation_transfer
from .elements.volume import volume_admittance
from .elements.waveguide_1d import (
    area_at_position,
    propagation_and_impedance,
    segment_midpoint_areas,
)
from .model import (
    DuctElement,
    NormalizedModel,
    RadiatorElement,
    RoundHornElement,
    VolumeElement,
    Waveguide1DElement,
)
from .round_horn import RoundSolution


@dataclass(slots=True, frozen=True)
class AcousticMatrixBuild:
    """Acoustic equations for one frequency.

    Unknowns: the node pressures, then for each waveguide the two waves sent into
    its ends. Rows: the flow balance of each node, then for each waveguide the
    pressure at node_a and at node_b.
    """

    frequency_hz: float
    omega_rad_s: float
    matrix: np.ndarray
    waveguide_responses: Mapping[str, np.ndarray]  # see _waveguide_wave_response


@dataclass(slots=True, frozen=True)
class CoupledSystemBuild:
    """Full first coupled linear system for one frequency."""

    frequency_hz: float
    omega_rad_s: float
    A: np.ndarray
    b: np.ndarray
    acoustic_matrix: np.ndarray
    waveguide_responses: Mapping[str, np.ndarray]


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
    # Per waveguide, shape (segments + 1, 2): pressure and flow towards node_b at each segment boundary.
    waveguide_states: Mapping[str, np.ndarray]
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


def _waveguide_segments(omega: float, payload: Waveguide1DElement, air: Air) -> tuple[complex, np.ndarray]:
    """Propagation constant, and characteristic impedance of each segment."""
    areas = segment_midpoint_areas(
        payload.length_m,
        payload.area_start_m2,
        payload.area_end_m2,
        payload.segments,
        profile=payload.profile,
    )
    gamma, zc = propagation_and_impedance(omega, areas, float(payload.loss or 0.0), payload.flow_resistivity, air)
    # Per metre a line absorbs Re(gamma Zc) |flow|^2 + Re(gamma / Zc) |pressure|^2. The stuffing
    # law is a fit to measurements; extended to very low frequencies it makes this negative.
    if np.any((gamma * zc).real < 0) or np.any((gamma / zc).real < 0):
        raise ValidationError(
            f"waveguide_1d {payload.id!r}: at {omega / (2 * np.pi):.6g} Hz the stuffing model gives out power instead "
            f"of absorbing it. With flow_resistivity {payload.flow_resistivity:g} Pa s/m2 and no other loss it can be "
            f"used from about {8.06e-4 * payload.flow_resistivity:.3g} Hz up: raise the lowest frequency or lower "
            "the resistivity."
        )
    return gamma, zc


def _waveguide_wave_response(omega: float, payload: Waveguide1DElement, air: Air) -> np.ndarray:
    """Pressure and flow along a waveguide for a wave of 1 Pa sent into either end.

    Shape (segments + 1, 2, 2): segment boundary; pressure (Pa) or flow towards
    node_b (m3/s); wave sent in at node_a or at node_b. Any state of the line is
    a sum of the two.

    End pressures do not determine a line that is a half wave long, so its
    admittance is infinite there. The waves sent in always do. Within a segment
    p + Zc q travels towards node_b and p - Zc q towards node_a; each is multiplied
    by exp(-gamma dx) on its way. No division, and no growing exponential.
    """
    n = payload.segments
    gamma, zc = _waveguide_segments(omega, payload, air)
    travel = np.exp(-gamma * payload.length_m / n)
    # The unknowns alternate: pressure, and flow times this impedance.
    scale = abs(zc[0])
    z = zc / scale

    # Banded storage: bands[2 + row - column, column].
    bands = np.zeros((5, 2 * n + 2), dtype=np.complex128)
    p, q = np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)
    # p + Zc q at the end of a segment is what entered it, times travel.
    bands[3, p], bands[2, q], bands[1, p + 2], bands[0, q + 2] = travel, travel * z, -1.0, -z
    # p - Zc q likewise, in the other direction.
    bands[4, p], bands[3, q], bands[2, p + 2], bands[1, q + 2] = 1.0, -z, -travel, travel * z
    # The waves sent in, measured against the real impedances |Zc| of the end segments.
    bands[2, 0], bands[1, 1] = 1.0, 1.0
    bands[3, 2 * n], bands[2, 2 * n + 1] = 1.0, -abs(z[-1])
    sent = np.zeros((2 * n + 2, 2))
    sent[0, 0] = sent[-1, 1] = 1.0

    states = solve_banded((2, 2), bands, sent, check_finite=False).reshape(n + 1, 2, 2)
    states[:, 1] /= scale
    return states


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

    payload = _find_waveguide_element(system, waveguide_id).payload
    assert isinstance(payload, Waveguide1DElement)

    pressure, flow = point.waveguide_states[waveguide_id].T
    gamma, zc = _waveguide_segments(point.omega_rad_s, payload, system.air)
    dx = payload.length_m / payload.segments
    x_m = np.linspace(0.0, payload.length_m, points, dtype=float)
    left = np.minimum((x_m / dx).astype(int), payload.segments - 1)
    from_left = x_m - left * dx
    z = zc[left]
    towards_b = 0.5 * (pressure[left] + z * flow[left]) * np.exp(-gamma * from_left)
    towards_a = 0.5 * (pressure[left + 1] - z * flow[left + 1]) * np.exp(-gamma * (dx - from_left))

    if quantity == "pressure":
        values = towards_b + towards_a
    else:
        values = (towards_b - towards_a) / z
    if quantity == "particle_velocity":
        values = values / np.array(
            [
                area_at_position(
                    payload.length_m, payload.area_start_m2, payload.area_end_m2, float(x), payload.profile
                )
                for x in x_m
            ]
        )

    return WaveguideLineProfile(quantity=quantity, x_m=x_m, values=values)


def build_acoustic_matrix(system: AssembledSystem, frequency_hz: float) -> AcousticMatrixBuild:
    """Build the acoustic equations for one frequency.

    Supported stamps:
    - volume: shunt admittance to reference
    - radiator: shunt admittance to reference
    - round_horn: shunt admittance to reference, from the field solver
    - duct: branch admittance between two acoustic nodes
    - waveguide_1d: two unknown waves, which give flow and pressure at both nodes
    """

    if frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be > 0")

    omega = 2.0 * np.pi * frequency_hz
    n = len(system.node_order)
    size = n + 2 * sum(element.kind == "waveguide_1d" for element in system.branch_elements)
    matrix = np.zeros((size, size), dtype=np.complex128)
    Yaa = matrix[:n, :n]
    waveguide_responses: dict[str, np.ndarray] = {}

    for element in system.shunt_elements:
        if element.kind == "volume":
            payload = element.payload
            assert isinstance(payload, VolumeElement)
            y = volume_admittance(omega, payload.value_m3, system.air)
            Yaa[element.node_a, element.node_a] += y

        elif element.kind == "radiator":
            payload = element.payload
            assert isinstance(payload, RadiatorElement)
            z = radiator_impedance(payload.model, omega, payload.area_m2, system.air)
            y = 1.0 / z
            Yaa[element.node_a, element.node_a] += y

        elif element.kind == "round_horn":
            payload = element.payload
            assert isinstance(payload, RoundHornElement)
            z = payload.unit_solution(frequency_hz, system.air).source_impedance_pa_s_m3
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
            y = duct_admittance(omega, payload.length_m, payload.area_m2, system.air)

            Yaa[i, i] += y
            Yaa[j, j] += y
            Yaa[i, j] -= y
            Yaa[j, i] -= y

        elif element.kind == "waveguide_1d":
            payload = element.payload
            assert isinstance(payload, Waveguide1DElement)
            response = _waveguide_wave_response(omega, payload, system.air)
            wave = n + 2 * len(waveguide_responses)
            waves = slice(wave, wave + 2)
            matrix[i, waves] += response[0, 1]
            matrix[j, waves] -= response[-1, 1]
            matrix[wave, waves] = response[0, 0]
            matrix[wave, i] = -1.0
            matrix[wave + 1, waves] = response[-1, 0]
            matrix[wave + 1, j] = -1.0
            waveguide_responses[element.id] = response

        else:
            raise RuntimeError(f"unsupported branch element kind {element.kind!r}")

    return AcousticMatrixBuild(
        frequency_hz=frequency_hz,
        omega_rad_s=omega,
        matrix=matrix,
        waveguide_responses=waveguide_responses,
    )


def _electrical_impedance(model: NormalizedModel, omega: float) -> complex:
    driver = model.driver
    return complex(driver.Re + driver.series_resistance_ohm, omega * driver.Le)


def _mechanical_impedance(model: NormalizedModel, omega: float) -> complex:
    driver = model.driver
    return complex(driver.Rms, omega * driver.Mmd - 1.0 / (omega * driver.Cms))


def build_coupled_system(
    model: NormalizedModel,
    system: AssembledSystem,
    frequency_hz: float,
) -> CoupledSystemBuild:
    """Build the first coupled electromechano-acoustic linear system.

    Unknown vector ordering:
        [p_0, p_1, ..., p_(N-1), waves, i_vc, u_cone]

    where:
    - p_k are acoustic node pressures
    - waves are two per waveguide_1d (see AcousticMatrixBuild)
    - i_vc is voice-coil current
    - u_cone is cone velocity

    This is the minimal Phase 1 coupled model.
    """

    acoustic = build_acoustic_matrix(system, frequency_hz)
    omega = acoustic.omega_rad_s
    n = acoustic.matrix.shape[0]

    driver = model.driver
    A = np.zeros((n + 2, n + 2), dtype=np.complex128)
    b = np.zeros(n + 2, dtype=np.complex128)

    # Acoustic block.
    A[:n, :n] = acoustic.matrix

    # Cone velocity coupling into acoustic nodes.
    #
    # Convention used here:
    # - positive cone velocity injects +Sd volume velocity into the front node
    # - positive cone velocity injects -Sd volume velocity into the rear node
    #
    # With acoustic equations written as A x = b, this becomes:
    #   (flow out of the node) + c*u = 0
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
        acoustic_matrix=acoustic.matrix,
        waveguide_responses=acoustic.waveguide_responses,
    )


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
    coil_current = complex(x[-2])
    cone_velocity = complex(x[-1])
    cone_displacement = cone_velocity / (1j * built.omega_rad_s)
    waveguide_states = {
        waveguide_id: response @ x[n + 2 * k : n + 2 * k + 2]
        for k, (waveguide_id, response) in enumerate(built.waveguide_responses.items())
    }
    # Flow into the waveguide, at either end.
    waveguide_endpoint_flow = {
        waveguide_id: WaveguideEndpointFlowPoint(node_a=complex(state[0, 1]), node_b=complex(-state[-1, 1]))
        for waveguide_id, state in waveguide_states.items()
    }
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
        waveguide_states=waveguide_states,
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


def waveguide_line_profile_volume_velocity(point, system, waveguide_id, points=101):
    return _waveguide_sample_profile_quantity(point, system, waveguide_id, points, quantity="volume_velocity")


def waveguide_line_profile_particle_velocity(point, system, waveguide_id, points=101):
    return _waveguide_sample_profile_quantity(point, system, waveguide_id, points, quantity="particle_velocity")


def checked_frequencies(frequencies_hz) -> np.ndarray:
    frequency_hz = np.asarray(frequencies_hz, dtype=np.float64)
    if frequency_hz.ndim != 1:
        raise ValueError("frequencies_hz must be a 1D sequence")
    if frequency_hz.size == 0:
        raise ValueError("frequencies_hz must not be empty")
    if not np.all(np.isfinite(frequency_hz) & (frequency_hz > 0.0)):
        raise ValueError("all frequencies_hz values must be finite and > 0")
    return frequency_hz


def solve_frequency_sweep(
    model: NormalizedModel,
    system: AssembledSystem,
    frequencies_hz: np.ndarray | list[float] | tuple[float, ...],
) -> SolvedFrequencySweep:
    """Solve the current coupled model over a 1D frequency sweep."""

    frequency_hz = checked_frequencies(frequencies_hz)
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


BESIDE = 1e-5  # relative frequency step of a derivative: rounding and curvature both stay small
# Step and weight of each point of a fourth-order difference.
DIFFERENCE = ((-2, 1 / 12), (-1, -2 / 3), (1, 2 / 3), (2, -1 / 12))


@dataclass(slots=True)
class _RoundHornBeside(RoundHornElement):
    """A round horn at frequencies right beside solved ones, without a field solution of its own."""

    solved_hz: np.ndarray

    def unit_solution(self, frequency_hz: float, air: Air) -> RoundSolution:
        nearest = float(self.solved_hz[np.argmin(np.abs(self.solved_hz - frequency_hz))])
        return RoundHornElement.unit_solution(self, nearest, air).beside(frequency_hz)


def solve_beside(
    model: NormalizedModel, system: AssembledSystem, sweep: SolvedFrequencySweep
) -> list[tuple[AssembledSystem, SolvedFrequencySweep]]:
    """The sweep again for each step of DIFFERENCE, every frequency f moved by step * BESIDE * f; each with its system."""

    def nearby(element: AssembledElement) -> AssembledElement:
        if element.kind != "round_horn":
            return element
        horn = {f.name: getattr(element.payload, f.name) for f in fields(RoundHornElement)}
        return replace(element, payload=_RoundHornBeside(**horn, solved_hz=sweep.frequency_hz))

    system = replace(system, shunt_elements=tuple(map(nearby, system.shunt_elements)))
    return [
        (system, solve_frequency_sweep(model, system, sweep.frequency_hz * (1.0 + step * BESIDE)))
        for step, _ in DIFFERENCE
    ]


def _find_radiator_element(system: AssembledSystem, radiator_id: str) -> AssembledElement:
    for element in system.shunt_elements:
        if element.kind == "radiator" and element.id == radiator_id:
            return element
    raise ValueError(f"unknown radiator id {radiator_id!r}")


def round_horn_volume_velocity(sweep: SolvedFrequencySweep, element: AssembledElement, air: Air) -> np.ndarray:
    """RMS volume velocity into the throat of a round horn."""
    payload = element.payload
    assert isinstance(payload, RoundHornElement)
    impedance = np.array([payload.unit_solution(float(f), air).source_impedance_pa_s_m3 for f in sweep.frequency_hz])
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
    velocity = round_horn_volume_velocity(sweep, element, system.air) / payload.throat_area_m2
    unit = np.array([payload.unit_solution(float(f), system.air).pressure_rms_pa(z, r) for f in sweep.frequency_hz])
    return unit * velocity[:, None]


def radiator_observation_pressure(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_id: str,
    distance_m: float,
    radiation_space: str | None = None,
) -> np.ndarray:
    """Return complex on-axis pressure for one radiator or round horn over a sweep.

    The phase holds the time of flight, so pressures of different sources add.
    For a radiator: far field on its own axis, ``distance_m`` from its centre.
    For a round horn: the computed field, ``distance_m`` from the centre of the
    mouth, valid outside the sphere that encloses the body; ``radiation_space``
    does not apply to it.
    """

    if any(e.kind == "round_horn" and e.id == radiator_id for e in system.shunt_elements):
        return round_horn_pressure(sweep, system, radiator_id, 0.0, distance_m)[:, 0]

    element = _find_radiator_element(system, radiator_id)
    payload = element.payload
    assert isinstance(payload, RadiatorElement)

    node_pressures = sweep.pressures[:, element.node_a]
    observation_pressure = np.empty(len(sweep.frequency_hz), dtype=np.complex128)

    for idx, (omega, node_pressure) in enumerate(zip(sweep.omega_rad_s, node_pressures, strict=True)):
        # The flow that leaves through this radiator. On the driver's node it is
        # not the cone flow when a chamber or a duct shares that node.
        q_rad = node_pressure / radiator_impedance(payload.model, float(omega), payload.area_m2, system.air)
        h_q = radiator_observation_transfer(
            payload.model, float(omega), distance_m, radiation_space=radiation_space, air=system.air
        )
        gain = on_axis_gain(payload.model, float(omega), payload.area_m2, radiation_space, system.air)
        observation_pressure[idx] = h_q * gain * q_rad

    return observation_pressure


def summed_radiator_observation_pressure(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_terms: Sequence[Mapping[str, Any]],
    *,
    radiation_space: str | None = None,
) -> np.ndarray:
    """Return the complex summed far-field pressure for a bounded radiator set.

    Each term must provide ``target`` and may optionally override ``distance`` (m)
    and ``radiation_space``. Parent defaults are used when a term omits one of
    those fields.
    """

    total = np.zeros(len(sweep.frequency_hz), dtype=np.complex128)
    for term in radiator_terms:
        target = str(term["target"])
        distance_m = float(term.get("distance", 1.0))
        term_space = term.get("radiation_space", radiation_space)
        pressure = radiator_observation_pressure(
            sweep,
            system,
            target,
            distance_m,
            term_space,
        )
        total = total + pressure
    return total


def summed_radiator_spl(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_terms: Sequence[Mapping[str, Any]],
    *,
    radiation_space: str | None = None,
) -> np.ndarray:
    """Return dB SPL for a bounded complex sum of radiator observation pressures."""

    p_obs = summed_radiator_observation_pressure(
        sweep,
        system,
        radiator_terms,
        radiation_space=radiation_space,
    )
    return 20.0 * np.log10(np.maximum(np.abs(p_obs), 1.0e-30) / P_REF)


def radiator_spl(
    sweep: SolvedFrequencySweep,
    system: AssembledSystem,
    radiator_id: str,
    distance_m: float,
    radiation_space: str | None = None,
) -> np.ndarray:
    """Return one-radiator SPL in dB over a sweep."""

    p_obs = radiator_observation_pressure(
        sweep,
        system,
        radiator_id,
        distance_m,
        radiation_space,
    )
    return 20.0 * np.log10(np.maximum(np.abs(p_obs), 1.0e-30) / P_REF)
