"""Public entry point: model dictionary in, plottable result out.

Driven quantities (pressure, velocity, displacement, current) are RMS phasors.
AKABAK and Hornresp plot *peak* cone excursion, so excursion is exposed under
two explicit names and never as a bare "excursion".
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .assemble import AssembledElement, AssembledSystem, assemble_system
from .elements.duct import duct_admittance
from .elements.waveguide_1d import (
    SEGMENT_ERROR_WARNING,
    propagation_and_impedance,
    segment_error,
    segments_needed,
)
from .elements.radiator import radiator_impedance
from .constants import C0, P_REF
from .model import (
    DuctElement,
    NormalizedModel,
    Observation,
    RadiatorElement,
    RoundHornElement,
    Waveguide1DElement,
)
from .parser import normalize_model, resolved_radiation_space_for_term
from .solve import (
    SolvedFrequencySweep,
    checked_frequencies,
    round_horn_pressure,
    round_horn_volume_velocity,
    radiator_observation_pressure,
    radiator_spl,
    solve_frequency_point,
    solve_frequency_sweep,
    summed_radiator_observation_pressure,
    summed_radiator_spl,
    waveguide_line_profile_particle_velocity,
    waveguide_line_profile_pressure,
    waveguide_line_profile_volume_velocity,
)

DUCT_MAX_KL = 0.5  # there the reactance of an open pipe is 9 % above the mass of a duct


@dataclass(slots=True, frozen=True)
class LineProfileResult:
    """Sampled one-frequency line-profile output exposed by the frontend facade."""

    frequency_hz: float
    quantity: str
    x_m: np.ndarray
    values: np.ndarray


@dataclass(slots=True, frozen=True)
class SimulationResult:
    """High-level simulation result intended for frontend consumption."""

    model: NormalizedModel
    system: AssembledSystem
    sweep: SolvedFrequencySweep
    warnings: tuple[str, ...]
    series: Mapping[str, np.ndarray | LineProfileResult]
    units: Mapping[str, str]
    observation_types: Mapping[str, str]
    model_dict: Mapping[str, Any]  # the input, as given

    @property
    def frequencies_hz(self) -> np.ndarray:
        return self.sweep.frequency_hz

    @property
    def zin_complex_ohm(self) -> np.ndarray | None:
        return self._first_series_for_type("input_impedance")

    @property
    def zin_mag_ohm(self) -> np.ndarray | None:
        series = self.zin_complex_ohm
        if series is None:
            return None
        return np.abs(series)

    @property
    def cone_velocity_m_per_s(self) -> np.ndarray | None:
        return self._first_series_for_type("cone_velocity")

    @property
    def cone_displacement_m(self) -> np.ndarray | None:
        return self._first_series_for_type("cone_displacement")

    @property
    def cone_excursion_rms_mm(self) -> np.ndarray | None:
        """RMS cone excursion magnitude in mm."""
        series = self.cone_displacement_m
        if series is None:
            return None
        return np.abs(series) * 1.0e3

    @property
    def cone_excursion_peak_mm(self) -> np.ndarray | None:
        """One-way peak cone excursion in mm (AKABAK / Hornresp convention)."""
        rms = self.cone_excursion_rms_mm
        return None if rms is None else rms * np.sqrt(2.0)

    def get_series(self, observation_id: str) -> np.ndarray | LineProfileResult:
        return self.series[observation_id]

    def polar_spl_db(self, round_horn_id: str, angles_deg, distance_m: float = 1.0) -> np.ndarray:
        """SPL of a round horn, shape (frequencies, angles); 0 degrees is on axis.

        The microphone moves on a circle around the centre of the mouth.
        """
        return _spl_db(round_horn_pressure(self.sweep, self.system, round_horn_id, angles_deg, distance_m))

    def pressure_rms_pa(self, observation_id: str) -> np.ndarray:
        """Complex RMS pressure behind an ``spl`` or ``spl_sum`` observation.

        The phase holds the whole time of flight from every source, so pressures
        of different observations may be added.
        """
        observation = next((o for o in self.model.observations if o.id == observation_id), None)
        if observation is None or observation.type not in ("spl", "spl_sum"):
            raise ValueError(f"{observation_id!r} is not an spl or spl_sum observation")
        return _observation_pressure(self.model, self.system, self.sweep, observation)

    def _first_series_for_type(self, obs_type: str) -> np.ndarray | None:
        for obs_id, current_type in self.observation_types.items():
            if current_type == obs_type:
                value = self.series[obs_id]
                if isinstance(value, LineProfileResult):
                    return None
                return value
        return None


def run_simulation(model_dict: Mapping[str, Any], frequencies_hz: Sequence[float]) -> SimulationResult:
    """Run the current loudspeaker pipeline from a Python mapping.

    Parameters
    ----------
    model_dict:
        User-facing model dictionary matching the current YAML schema.
    frequencies_hz:
        1D frequency sweep in Hz.
    """

    if not isinstance(model_dict, Mapping):
        raise TypeError("model_dict must be a mapping")

    normalized_model, warnings = normalize_model(dict(model_dict))
    # A line profile solves the whole network at a frequency of its own.
    solved_hz = np.unique([
        *checked_frequencies(frequencies_hz),
        *(o.data["frequency"] for o in normalized_model.observations if o.type == "line_profile"),
    ])
    for line in normalized_model.waveguides:
        if line.flow_resistivity > 0:
            warnings.append(f"{line.id}: experimental Miki equivalent-fluid stuffing; full cross-section, rigid fibres. Material density/resistivity calibration requires external validation.")
            ratios = solved_hz / line.flow_resistivity
            if np.any((ratios < 0.01) | (ratios > 1)):
                warnings.append(f"{line.id}: some frequencies are outside 0.01 <= f/resistivity <= 1; porous-model extrapolation is unvalidated.")
        warnings.extend(_settle_segments(line, solved_hz))
    for duct in normalized_model.ducts:
        limit_hz = DUCT_MAX_KL * C0 / (2 * np.pi * duct.length_m)
        if solved_hz[-1] > limit_hz:
            warnings.append(
                f"{duct.id}: a duct is a lumped mass, too long for it above {limit_hz:.0f} Hz (k*L > {DUCT_MAX_KL:g}) and "
                "more wrong the higher the frequency. Use a waveguide_1d of the same length and area."
            )
    system = assemble_system(normalized_model)
    sweep = solve_frequency_sweep(normalized_model, system, frequencies_hz)
    series, units, observation_types = _evaluate_supported_observations(normalized_model, system, sweep)

    return SimulationResult(
        model=normalized_model,
        system=system,
        sweep=sweep,
        warnings=tuple(warnings),
        series=series,
        units=units,
        observation_types=observation_types,
        model_dict=deepcopy(dict(model_dict)),
    )


def _settle_segments(line: Waveguide1DElement, solved_hz: np.ndarray) -> list[str]:
    """Choose the number of segments if none is given; say so if the given one is too coarse."""
    gamma = np.array([
        propagation_and_impedance(2 * np.pi * f, 1.0, float(line.loss or 0.0), line.flow_resistivity)[0]
        for f in solved_hz
    ])
    shape = (gamma * line.length_m, line.length_m, line.area_start_m2, line.area_end_m2, line.profile)
    needed, left = segments_needed(*shape)
    if line.segments is None:
        line.segments = needed
        if left > SEGMENT_ERROR_WARNING:
            return [f"{line.id}: even {needed} segments are too coarse for this area change and these frequencies."]
        return []
    if line.segments >= needed:
        return []
    error = segment_error(*shape, line.segments, needed)
    wrong = error > SEGMENT_ERROR_WARNING
    if not np.any(wrong):
        return []
    return [
        f"{line.id}: segments: {line.segments} is too coarse from {solved_hz[wrong][0]:.0f} Hz up; the waves the line "
        f"reflects and passes on are off by up to {100 * np.max(error):.2g} % of the wave sent in. "
        f"Leave 'segments' out, or give {needed}."
    ]


def _spl_db(pressure_rms_pa: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(pressure_rms_pa), 1.0e-30) / P_REF)


def _evaluate_supported_observations(
    model: NormalizedModel,
    system: AssembledSystem,
    sweep: SolvedFrequencySweep,
) -> tuple[dict[str, np.ndarray | LineProfileResult], dict[str, str], dict[str, str]]:
    series: dict[str, np.ndarray | LineProfileResult] = {}
    units: dict[str, str] = {}
    observation_types: dict[str, str] = {}

    for obs in model.observations:
        observation_types[obs.id] = obs.type
        value, unit = _evaluate_observation(model, system, sweep, obs, series)
        series[obs.id] = value
        units[obs.id] = unit

    return series, units, observation_types


def _evaluate_observation(
    model: NormalizedModel,
    system: AssembledSystem,
    sweep: SolvedFrequencySweep,
    obs: Observation,
    resolved_series: Mapping[str, np.ndarray | LineProfileResult],
) -> tuple[np.ndarray | LineProfileResult, str]:
    data = obs.data
    otype = obs.type

    if otype == "input_impedance":
        return sweep.input_impedance.copy(), "ohm"

    if otype == "cone_velocity":
        return sweep.cone_velocity.copy(), "m/s"

    if otype == "cone_displacement":
        return sweep.cone_displacement.copy(), "m"

    if otype == "node_pressure":
        node = str(data["target"])
        idx = system.node_index[node]
        return sweep.pressures[:, idx].copy(), "Pa"

    if otype == "spl":
        target = str(data["target"])
        distance_m = data.get("distance", 1.0)
        if "angle_deg" in data:
            angle = data["angle_deg"]
            return _spl_db(round_horn_pressure(sweep, system, target, angle, distance_m)[:, 0]), "dB"
        radiation_space = _resolve_radiation_space(model, data.get("radiation_space"))
        return radiator_spl(
            sweep,
            system,
            target,
            distance_m,
            radiation_space=radiation_space,
        ), "dB"

    if otype == "spl_sum":
        parent_space = _resolve_radiation_space(model, data.get("radiation_space"))
        return summed_radiator_spl(
            sweep,
            system,
            data["terms"],
            radiation_space=parent_space,
        ), "dB"

    if otype in {"element_volume_velocity", "element_particle_velocity"}:
        return _evaluate_element_observation(system, sweep, data, quantity=otype)

    if otype == "line_profile":
        frequency_hz = data["frequency"]
        point = solve_frequency_point(model, system, frequency_hz)
        quantity = str(data["quantity"])
        points = int(data["points"])
        target = str(data["target"])
        if quantity == "pressure":
            profile = waveguide_line_profile_pressure(point, system, target, points)
            unit = "Pa"
        elif quantity == "volume_velocity":
            profile = waveguide_line_profile_volume_velocity(point, system, target, points)
            unit = "m^3/s"
        elif quantity == "particle_velocity":
            profile = waveguide_line_profile_particle_velocity(point, system, target, points)
            unit = "m/s"
        else:  # pragma: no cover - parser should reject earlier
            raise ValueError(f"Unsupported line_profile quantity: {quantity!r}")
        return LineProfileResult(
            frequency_hz=frequency_hz,
            quantity=profile.quantity,
            x_m=profile.x_m.copy(),
            values=profile.values.copy(),
        ), unit

    if otype == "group_delay":
        target_id = str(data["target"])
        target_series = resolved_series.get(target_id)
        if target_series is None:
            raise ValueError(f"group_delay target {target_id!r} has not been evaluated")
        if isinstance(target_series, LineProfileResult):
            raise NotImplementedError("group_delay does not support line_profile targets in os_lem.api")
        # SPL is a real-valued dB magnitude; its angle is not acoustic phase.
        # Recover the SAME complex pressure that generated the target SPL,
        # including its radiation, distance and coherent-sum conventions.
        target_observation = next(o for o in model.observations if o.id == target_id)
        flight_s = 0.0
        if target_observation.type in ("spl", "spl_sum"):
            target_series = _observation_pressure(model, system, sweep, target_observation)
            flight_s = min(source["distance_m"] for source in spl_sources(model, target_observation)) / C0
        elif not np.iscomplexobj(target_series):
            raise ValueError("group_delay requires a complex response or an SPL observation")
        if len(sweep.frequency_hz) < 3:
            raise ValueError("group_delay requires at least three frequencies")
        if np.any(np.diff(sweep.frequency_hz) <= 0):
            raise ValueError("group_delay requires strictly increasing frequencies")
        # The flight over the shortest distance is known: added as a number, it cannot turn the
        # phase by half a turn between two frequencies (at 1 m, that takes a step of 172 Hz).
        omega = 2.0 * np.pi * sweep.frequency_hz
        phase = np.unwrap(np.angle(target_series * np.exp(1j * omega * flight_s)))
        return flight_s - np.gradient(phase, omega), "s"

    raise NotImplementedError(
        f"Observation type {otype!r} is not supported by os_lem.api"
    )


def spl_sources(model: NormalizedModel, observation: Observation) -> list[dict[str, Any]]:
    """The sources of an spl or spl_sum observation, and where its microphone stands from each."""
    data = observation.data
    parent_space = _resolve_radiation_space(model, data.get("radiation_space"))
    radiator_models = {r.id: r.model for r in model.radiators}
    baffled = {h.id: h.body.baffled for h in model.round_horns}
    sources = []
    for term in data["terms"] if observation.type == "spl_sum" else [data]:
        target = str(term["target"])
        source = {
            "target": target,
            "distance_m": term.get("distance", 1.0),
            "distance_from": "centre of the mouth" if target in baffled else "centre of the radiator",
            "angle_deg": term.get("angle_deg", 0.0),
        }
        if target in baffled:
            source["mounting"] = "infinite baffle" if baffled[target] else "free-standing"
        else:
            source["radiation_space"] = resolved_radiation_space_for_term(model, radiator_models, term, parent_space)
        sources.append(source)
    return sources



def _observation_pressure(
    model: NormalizedModel,
    system: AssembledSystem,
    sweep: SolvedFrequencySweep,
    observation: Observation,
) -> np.ndarray:
    """Complex pressure of an spl or spl_sum observation, with its distance and radiation settings."""
    data = observation.data
    if "angle_deg" in data:
        angle = data["angle_deg"]
        distance_m = data.get("distance", 1.0)
        return round_horn_pressure(sweep, system, str(data["target"]), angle, distance_m)[:, 0]
    space = _resolve_radiation_space(model, data.get("radiation_space"))
    if observation.type == "spl":
        return radiator_observation_pressure(
            sweep,
            system,
            str(data["target"]),
            data.get("distance", 1.0),
            radiation_space=space,
        )
    return summed_radiator_observation_pressure(sweep, system, data["terms"], radiation_space=space)


def _evaluate_element_observation(
    system: AssembledSystem,
    sweep: SolvedFrequencySweep,
    data: Mapping[str, Any],
    *,
    quantity: str,
) -> tuple[np.ndarray, str]:
    target = str(data["target"])
    location = _resolve_waveguide_location(data.get("location"))
    element = _find_element(system, target)

    if element.kind == "duct":
        if location is not None:
            raise ValueError(f"{quantity} does not accept location for duct target {target!r}")
        payload = element.payload
        assert isinstance(payload, DuctElement)
        assert element.node_b is not None
        pa = sweep.pressures[:, element.node_a]
        pb = sweep.pressures[:, element.node_b]
        admittance = np.array(
            [duct_admittance(float(omega), payload.length_m, payload.area_m2) for omega in sweep.omega_rad_s],
            dtype=np.complex128,
        )
        values = admittance * (pa - pb)
        if quantity == "element_particle_velocity":
            values = values / payload.area_m2
            return values, "m/s"
        return values, "m^3/s"

    if element.kind == "radiator":
        if location is not None:
            raise ValueError(f"{quantity} does not accept location for radiator target {target!r}")
        payload = element.payload
        assert isinstance(payload, RadiatorElement)
        pressure = sweep.pressures[:, element.node_a]
        impedance = np.array(
            [radiator_impedance(payload.model, float(omega), payload.area_m2) for omega in sweep.omega_rad_s],
            dtype=np.complex128,
        )
        values = pressure / impedance
        if quantity == "element_particle_velocity":
            values = values / payload.area_m2
            return values, "m/s"
        return values, "m^3/s"

    if element.kind == "round_horn":
        if location is not None:
            raise ValueError(f"{quantity} does not accept location for round_horn target {target!r}")
        payload = element.payload
        assert isinstance(payload, RoundHornElement)
        values = round_horn_volume_velocity(sweep, element)
        if quantity == "element_particle_velocity":
            return values / payload.throat_area_m2, "m/s"
        return values, "m^3/s"

    if element.kind == "waveguide_1d":
        if location is None:
            raise ValueError(f"{quantity} requires location 'a' or 'b' for waveguide_1d target {target!r}")
        payload = element.payload
        assert isinstance(payload, Waveguide1DElement)
        if quantity == "element_volume_velocity":
            values = (
                sweep.waveguide_endpoint_flow[target].node_a
                if location == "a"
                else -sweep.waveguide_endpoint_flow[target].node_b
            )
            return values.copy(), "m^3/s"
        values = (
            sweep.waveguide_endpoint_velocity[target].node_a
            if location == "a"
            else -sweep.waveguide_endpoint_velocity[target].node_b
        )
        return values.copy(), "m/s"

    raise NotImplementedError(
        f"Observation type {quantity!r} does not support target element kind {element.kind!r} in os_lem.api"
    )


def _find_element(system: AssembledSystem, element_id: str) -> AssembledElement:
    for element in (*system.branch_elements, *system.shunt_elements):
        if element.id == element_id:
            return element
    raise ValueError(f"unknown element id {element_id!r}")


def _resolve_waveguide_location(local_value: Any) -> str | None:
    if local_value is None:
        return None
    token = str(local_value).strip()
    if token == "":
        return None
    if token not in {"a", "b"}:
        raise ValueError(f"Unsupported waveguide location {local_value!r}; expected one of ['a', 'b']")
    return token


def _resolve_radiation_space(model: NormalizedModel, local_value: Any) -> str | None:
    if local_value is not None:
        return str(local_value)
    meta_value = model.metadata.get("radiation_space")
    if meta_value is not None:
        return str(meta_value)
    return None
