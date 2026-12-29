"""Response files (FRD, ZMA, REW text exports) and result bundles.

A data line holds frequency in Hz, a magnitude and optionally a phase in degrees.
Phase follows exp(+j*omega*t), as in AKABAK.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .api import SimulationResult

_NUMBER = re.compile(r"[+-]?\d+([.,]\d+)?([eE][+-]?\d+)?")


@dataclass(frozen=True)
class ResponseData:
    frequency_hz: np.ndarray
    magnitude: np.ndarray  # in the file's unit: dB SPL in FRD, ohm in ZMA
    phase_deg: np.ndarray | None

    @property
    def complex_values(self) -> np.ndarray:
        """magnitude * exp(j*phase). For SPL, convert dB to pascal first."""
        if self.phase_deg is None:
            raise ValueError("the file has no phase")
        return self.magnitude * np.exp(1j * np.deg2rad(self.phase_deg))


def _fields(line: str) -> list[str]:
    """Split a line on tabs, spaces, semicolons or commas; a comma may be the decimal mark."""
    if ";" in line:
        return [t.replace(",", ".") for t in re.split(r"[;\s]+", line.strip()) if t]
    tokens = line.split()
    # "20,5 68,25": when the first two words are numbers, a comma in them is a decimal mark.
    first = tokens[:2]
    if len(first) == 2 and all(_NUMBER.fullmatch(t) for t in first) and any("," in t for t in first):
        if any("." in t and _NUMBER.fullmatch(t) for t in tokens[:3]):
            raise ValueError(f"mixed decimal marks: {line.strip()!r}")
        return [t.replace(",", ".") for t in tokens]
    return [t for t in re.split(r"[,\s]+", line.strip()) if t]


def _number(token: str) -> float | None:
    try:
        return float(token)
    except ValueError:
        return None


def read_response(path: str | Path) -> ResponseData:
    """Read FRD, ZMA or a REW / AKABAK text export.

    Lines that do not start with a number are headers or comments and are skipped.
    """
    rows: list[list[float]] = []
    # Headers may hold degree signs in an old code page; the data is ASCII.
    for count, line in enumerate(Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        try:
            fields = _fields(line)
        except ValueError as error:
            raise ValueError(f"{path}, line {count}: {error}") from None
        if not fields or _number(fields[0]) is None:
            continue
        values: list[float] = []
        for token in fields[:3]:
            value = _number(token)
            if value is None:
                break
            values.append(value)
        if len(values) < 2:
            raise ValueError(f"{path}, line {count}: expected frequency and magnitude, got {line!r}")
        if rows and len(values) != len(rows[0]):
            raise ValueError(f"{path}, line {count}: the number of columns changes")
        rows.append(values)
    if not rows:
        raise ValueError(f"{path}: no data lines")
    table = np.array(rows)
    if not np.isfinite(table).all() or np.any(table[:, 0] < 0) or np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError(f"{path}: values must be finite and frequencies must increase")
    return ResponseData(table[:, 0], table[:, 1], table[:, 2] if table.shape[1] == 3 else None)


def write_frd(path: str | Path, frequency_hz, spl_db, phase_deg) -> None:
    """SPL in dB re 20 uPa RMS and phase in degrees."""
    _write_table(path, "Freq(Hz)\tSPL(dB)\tPhase(deg)", frequency_hz, spl_db, phase_deg)


def write_zma(path: str | Path, frequency_hz, impedance_ohm) -> None:
    """Complex electrical impedance, written as ohm and degrees."""
    z = np.asarray(impedance_ohm, dtype=complex)
    _write_table(path, "Freq(Hz)\tZ(ohm)\tPhase(deg)", frequency_hz, np.abs(z), np.angle(z, deg=True))


def _write_table(path: str | Path, header: str, *columns) -> None:
    table = [np.asarray(c, dtype=float) for c in columns]
    if any(c.ndim != 1 or len(c) != len(table[0]) for c in table):
        raise ValueError("columns must be one-dimensional and of equal length")
    if not all(np.isfinite(c).all() for c in table):
        raise ValueError("values must be finite")
    _require_increasing(table[0])
    lines = [f"* {header}"] + ["\t".join(f"{v:.10g}" for v in row) for row in zip(*table)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def _require_increasing(frequency_hz: np.ndarray) -> None:
    if not np.all(np.isfinite(frequency_hz)) or np.any(frequency_hz < 0) or np.any(np.diff(frequency_hz) <= 0):
        raise ValueError("frequencies must be finite, not negative and increasing")


def write_bundle(result: SimulationResult, directory: str | Path) -> list[Path]:
    """Write every observation of a result to a folder, with a summary.json.

    SPL goes to FRD with the phase of the pressure: a radiator's is without the
    time of flight to the microphone (as in AKABAK's exports), a round horn's
    includes it (see ``summed_radiator_observation_pressure`` for sums). SPL is
    floored at -506 dB, where the phase means nothing.
    Input impedance goes to ZMA, everything else to CSV. Velocity, displacement,
    pressure and flow are RMS. Existing files of the same name are replaced.
    """
    from . import __version__
    from .api import LineProfileResult

    names = [name.lower() for name in result.series]
    for name in result.series:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_ .-]*", name) or names.count(name.lower()) > 1:
            raise ValueError(f"observation id {name!r} cannot be used as a file name")
    _require_increasing(np.asarray(result.frequencies_hz))  # before anything is written
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    f = result.frequencies_hz
    observations = {}
    for name, series in result.series.items():
        kind, unit = result.observation_types[name], result.units[name]
        entry = {"type": kind, "unit": unit}
        if kind in ("spl", "spl_sum"):
            path = directory / f"{name}.frd"
            write_frd(path, f, series, np.angle(result.pressure_rms_pa(name), deg=True))
        elif kind == "input_impedance":
            path = directory / f"{name}.zma"
            write_zma(path, f, series)
        else:
            path = directory / f"{name}.csv"
            if isinstance(series, LineProfileResult):
                axis, x, values = "x_m", series.x_m, series.values
                entry["frequency_hz"] = series.frequency_hz
            else:
                axis, x, values = "frequency_hz", f, series
            unit_name = unit.replace("^", "").replace("/", "_per_")
            if np.iscomplexobj(values):
                header = f"{axis},magnitude_{unit_name}_rms,phase_deg"
                columns = [x, np.abs(values), np.angle(values, deg=True)]
            else:
                header = f"{axis},{kind}_{unit_name}"
                columns = [x, values]
            np.savetxt(path, np.column_stack(columns), delimiter=",", header=header, comments="", fmt="%.10g")
        entry["file"] = path.name
        observations[name] = entry

    summary = directory / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "os_lem_version": __version__,
                "phase_convention": "exp(+j*omega*t), degrees",
                "frequencies_hz": f.tolist(),
                "observations": observations,
                "warnings": list(result.warnings),
                "model": result.model_dict,
            },
            indent=2,
            default=lambda value: value.tolist(),  # numpy numbers and arrays
        )
        + "\n",
        encoding="utf-8",
    )
    return [directory / entry["file"] for entry in observations.values()] + [summary]
