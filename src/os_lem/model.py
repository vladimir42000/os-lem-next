"""Canonical normalized internal model types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .constants import AIR, Air
from .round_horn import RoundBody, RoundSolution, unit_velocity_solution


@dataclass(slots=True)
class Driver:
    id: str
    Re: float
    Le: float
    Bl: float
    Mmd: float  # bare moving mass, kg: the air is added by the elements on the nodes
    Cms: float
    Rms: float
    Sd: float
    node_front: str
    node_rear: str
    source_voltage_rms: float
    series_resistance_ohm: float = 0.0


@dataclass(slots=True)
class VolumeElement:
    id: str
    node: str
    value_m3: float


@dataclass(slots=True)
class DuctElement:
    id: str
    node_a: str
    node_b: str
    length_m: float
    area_m2: float
    loss: float | None = None


@dataclass(slots=True)
class Waveguide1DElement:
    id: str
    node_a: str
    node_b: str
    length_m: float
    area_start_m2: float
    area_end_m2: float
    profile: str | tuple[tuple[float, float], ...]  # name, or (x, radius) table
    segments: int | None = None  # None: run_simulation chooses it for the frequencies solved
    loss: float | None = None
    flow_resistivity: float = 0.0


@dataclass(slots=True)
class RadiatorElement:
    id: str
    node: str
    model: str
    area_m2: float


@dataclass(slots=True)
class RoundHornElement:
    """Horn throat at ``node``, loaded by the round-horn field solver."""

    id: str
    node: str
    body: RoundBody
    throat_area_m2: float
    mouth_z_m: float  # in the coordinates of ``body``; SPL distances start here

    def unit_solution(self, frequency_hz: float, air: Air) -> RoundSolution:
        """Field for a throat velocity of 1 m/s RMS."""
        return unit_velocity_solution(self.body, frequency_hz, air)


@dataclass(slots=True)
class Observation:
    id: str
    type: str
    data: dict[str, Any]


@dataclass(slots=True)
class NormalizedModel:
    driver: Driver
    volumes: list[VolumeElement] = field(default_factory=list)
    ducts: list[DuctElement] = field(default_factory=list)
    waveguides: list[Waveguide1DElement] = field(default_factory=list)
    radiators: list[RadiatorElement] = field(default_factory=list)
    round_horns: list[RoundHornElement] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    node_order: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    air: Air = AIR
