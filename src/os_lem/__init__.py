"""os-lem: general lumped-element and 1D-waveguide loudspeaker simulation."""

from .api import run_simulation, SimulationResult, LineProfileResult
from .constants import RHO0, C0, Z0, P_REF, DEFAULT_DRIVE_V_RMS
from .files import ResponseData, read_response, write_bundle, write_frd, write_zma
from .outlines import read_outline_csv, read_outline_stl
from .surfaces import SourcePlane, SurfaceMesh, read_surface
from .model import (
    Driver,
    VolumeElement,
    DuctElement,
    Waveguide1DElement,
    RadiatorElement,
    RoundHornElement,
    Observation,
    NormalizedModel,
)

__version__ = "0.1.0"

__all__ = [
    "ResponseData",
    "read_response",
    "write_bundle",
    "write_frd",
    "write_zma",
    "read_outline_csv",
    "read_outline_stl",
    "read_surface",
    "SourcePlane",
    "SurfaceMesh",
    "RHO0",
    "C0",
    "Z0",
    "P_REF",
    "DEFAULT_DRIVE_V_RMS",
    "run_simulation",
    "SimulationResult",
    "LineProfileResult",
    "Driver",
    "VolumeElement",
    "DuctElement",
    "Waveguide1DElement",
    "RadiatorElement",
    "RoundHornElement",
    "Observation",
    "NormalizedModel",
]
