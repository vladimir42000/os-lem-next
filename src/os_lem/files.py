"""Response files (FRD, ZMA, REW text exports) and result bundles.

A data line holds frequency in Hz, a magnitude and optionally a phase in degrees.
Phase follows exp(+j*omega*t), as in AKABAK.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .constants import P_REF

if TYPE_CHECKING:
    from .api import SimulationResult

_POINT = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|(?:nan|inf)\b)", re.IGNORECASE)
_COMMA = re.compile(r"[+-]?\d+(?:,\d+)?(?:e[+-]?\d+)?", re.IGNORECASE)
_STARTS_A_NUMBER = re.compile(r"[+-]?(?:[.,]?\d|(?:nan|inf)\b)", re.IGNORECASE)
_FORMATS = tuple(  # separator, number
    (re.compile(separator), number)
    for separator, number in (
        (r"\s+", _POINT),
        (r"\s+", _COMMA),
        (r"\s*;\s*", _POINT),
        (r"\s*;\s*", _COMMA),
        (r"\s*,\s*", _POINT),
        (r"\s*,\s+", _COMMA),
    )
)


@dataclass(frozen=True)
class ResponseData:
    frequency_hz: np.ndarray
    magnitude: np.ndarray  # in the unit that ``quantity`` names
    phase_deg: np.ndarray | None
    quantity: str | None = None  # "spl_db" or "impedance_ohm"; None if the file does not say
    # Distance whose time of flight was taken off the phase; None if the file does not say.
    phase_reference_distance_m: float | None = None

    @property
    def pressure_rms_pa(self) -> np.ndarray:
        """Complex RMS pressure from dB SPL (re 20 uPa RMS). Refused if the file is known to hold ohms."""
        self._refuse("impedance_ohm")
        return P_REF * 10.0 ** (self.magnitude / 20.0) * self._phase_factor()

    @property
    def impedance_ohm(self) -> np.ndarray:
        """Complex impedance from ohms. Refused if the file is known to hold dB SPL."""
        self._refuse("spl_db")
        return self.magnitude * self._phase_factor()

    def _refuse(self, quantity: str) -> None:
        if self.quantity == quantity:
            raise ValueError(f"the file holds {quantity}")

    def _phase_factor(self) -> np.ndarray:
        if self.phase_deg is None:
            raise ValueError("the file has no phase")
        return np.exp(1j * np.deg2rad(self.phase_deg))


def is_number(word: str) -> bool:
    return _POINT.fullmatch(word) is not None


def _numbers(line: str, separator: re.Pattern, number: re.Pattern) -> tuple[list[float], str] | None:
    """The numbers a line starts with and the comment behind them, or None if
    the line does not fit this format. A comment never starts like a number."""
    values, rest = [], line.strip()
    while found := number.match(rest):
        values.append(float(found.group().replace(",", ".")))
        rest = rest[found.end() :]
        gap = separator.match(rest)
        if gap is None:
            if rest and rest[0] not in " \t,;":
                return None
            break
        rest = rest[gap.end() :]
    comment = rest.strip(" \t,;")
    return None if _STARTS_A_NUMBER.match(comment) else (values, comment)


def read_rows(
    path: str | Path, lines: list[tuple[int, str]], columns: tuple[int, ...], expected: str
) -> tuple[list[list[float]], list[str]]:
    """Numbers and comments of numbered data lines.

    One separator and one decimal mark must fit every line. Anything else is
    refused, and so is a file that can be read in two ways.
    """
    readings: dict = {form: [] for form in _FORMATS}
    for count, line in lines:
        fits = {form: _numbers(line, *form) for form in readings}
        fits = {form: row for form, row in fits.items() if row is not None and len(row[0]) in columns}
        if not fits:
            raise ValueError(
                f"{path}, line {count}: expected {expected}, with one separator and one decimal mark, got {line!r}"
            )
        fits = {form: row for form, row in fits.items() if all(len(row[0]) == len(r[0]) for r in readings[form][:1])}
        if not fits:
            raise ValueError(f"{path}, line {count}: the number of columns changes")
        readings = {form: readings[form] for form in fits}
        for form, row in fits.items():
            readings[form].append(row)
    first, *others = readings.values()
    if any(other != first for other in others):
        raise ValueError(f"{path}: the commas can be read in two ways, as separator or as decimal mark")
    return [values for values, _ in first], [comment for _, comment in first]


_FLIGHT_NOTE = "* Time of flight taken off the phase:"


def _quantity(name: str, header: str) -> str | None:
    """What the column header names or, if it names neither, what the file ending stands for."""
    named = {
        quantity
        for quantity, words in (("spl_db", r"\b(spl|db)\b"), ("impedance_ohm", r"\b(ohms?|impedance)\b|\u03a9|\u2126"))
        if re.search(words, header, re.IGNORECASE)
    }
    if named:
        return named.pop() if len(named) == 1 else None
    return {".frd": "spl_db", ".zma": "impedance_ohm"}.get(Path(name).suffix.lower())


def read_response(path: str | Path) -> ResponseData:
    """Read FRD, ZMA or a REW / AKABAK text export.

    The result states dB SPL or ohms where the last header line or the file ending does.

    Lines that do not start with a number are headers or comments and are skipped.
    Text behind the numbers of a line is a comment.
    """
    lines: list[tuple[int, str]] = []
    header, flight_m = "", None
    # Headers may hold degree signs in an old code page; the data is ASCII.
    for count, line in enumerate(Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        # Above the data a line may start with a date; between the data that is a damaged number.
        first = re.split(r"[\s;,]", line.strip())[0]
        if is_number(first) or (lines and _STARTS_A_NUMBER.match(first)):
            lines.append((count, line))
        elif not lines and line.strip():
            header = line
            if line.startswith(_FLIGHT_NOTE):
                flight_m = float(line.removeprefix(_FLIGHT_NOTE).strip().removesuffix("m"))
    if not lines:
        raise ValueError(f"{path}: no data lines")
    rows, comments = read_rows(path, lines, (2, 3), "frequency and magnitude, and at most a phase")
    table = np.array(rows)
    if not np.isfinite(table).all() or np.any(table[:, 0] < 0) or np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError(f"{path}: values must be finite and frequencies must increase")
    # Column titles name a frequency too; a title such as "Amplitude (Phase)" of AKABAK does not.
    titles = "phase" in header.lower() and re.search(r"freq|hz", header, re.IGNORECASE)
    if table.shape[1] == 2 and titles:
        found = next(filter(None, comments), None)
        raise ValueError(
            f"{path}: the header names a phase, but "
            + ("its column is empty" if found is None else f"{found!r} is not a number")
        )
    return ResponseData(
        table[:, 0], table[:, 1], table[:, 2] if table.shape[1] == 3 else None, _quantity(str(path), header), flight_m
    )


_FRD_HEADER = "* Freq(Hz)\tSPL(dB)\tPhase(deg)"
_ZMA_HEADER = "* Freq(Hz)\tZ(ohm)\tPhase(deg)"


def write_frd(path: str | Path, frequency_hz, spl_db, phase_deg) -> None:
    """SPL in dB re 20 uPa RMS and phase in degrees."""
    _write_table(path, _FRD_HEADER, frequency_hz, spl_db, phase_deg)


def write_zma(path: str | Path, frequency_hz, impedance_ohm) -> None:
    """Complex electrical impedance, written as ohm and degrees."""
    z = np.asarray(impedance_ohm, dtype=complex)
    _write_table(path, _ZMA_HEADER, frequency_hz, np.abs(z), np.angle(z, deg=True))


def _write_table(path: str | Path, header: str, *columns) -> None:
    Path(path).write_text(_table_text(header, "\t", *columns), encoding="ascii")


def _table_text(header: str, separator: str, *columns, gaps: bool = False) -> str:
    """``gaps`` allows nan behind the first column, for a value that does not exist."""
    table = [np.asarray(c, dtype=float) for c in columns]
    if any(c.ndim != 1 or len(c) != len(table[0]) for c in table):
        raise ValueError("columns must be one-dimensional and of equal length")
    if len(table[0]) == 0:
        raise ValueError("an empty table is not written")
    if not all((np.isfinite(c) | (gaps and i > 0) & np.isnan(c)).all() for i, c in enumerate(table)):
        raise ValueError("values must be finite")
    _require_increasing(table[0])
    # repr is the shortest text that reads back as exactly the same number.
    rows = zip(*(c.tolist() for c in table))
    return "\n".join([header, *(separator.join(map(repr, row)) for row in rows)]) + "\n"


def _require_increasing(axis: np.ndarray) -> None:
    if not np.all(np.isfinite(axis)) or np.any(axis < 0) or np.any(np.diff(axis) <= 0):
        raise ValueError("frequencies (or positions) must be finite, not negative and increasing")


def _git(*arguments: str) -> str | None:
    try:
        run = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), *arguments], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return run.stdout.strip() if run.returncode == 0 else None


@lru_cache(maxsize=1)
def source_commit() -> dict[str, str | bool | None]:
    """The commit of the running code, and whether it was changed since; None where unknown."""
    # A package installed inside somebody else's repository is not tracked there.
    if _git("ls-files", "--error-unmatch", Path(__file__).name) is not None:
        changes = _git("status", "--porcelain", "--", ".")
        return {"commit": _git("rev-parse", "HEAD"), "changed_since": None if changes is None else bool(changes)}
    try:
        origin = json.loads(metadata.distribution("os-lem").read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        origin = {}
    # Written by pip when it installs straight from a git address.
    commit = origin.get("vcs_info", {}).get("commit_id")
    return {"commit": commit, "changed_since": None}


def write_bundle(
    result: SimulationResult, directory: str | Path, *, phase_reference_distance_m: float = 0.0
) -> list[Path]:
    """Write every observation of a result to a folder, with a summary.json.

    SPL goes to FRD with the phase of the pressure, which holds the time of flight
    from every source, so the curves of a bundle may be added. SPL is floored at
    -506 dB, where the phase means nothing.

    ``phase_reference_distance_m`` takes the flight over that one distance off the
    phase of every SPL curve and off its group delay. Levels do not change. Give 1 to
    compare a model observed at 1 m with AKABAK, whose exports hold no time of flight.
    Curves from bundles with different values must not be added.

    Input impedance goes to ZMA, everything else to CSV. Velocity, displacement,
    pressure and flow are RMS. Existing files of the same name are replaced;
    if any value or file cannot be written, the folder stays as it was. A group delay that does not exist is ``nan``.
    """
    from . import __version__
    from .api import LineProfileResult, spl_sources

    if not (np.isfinite(phase_reference_distance_m) and phase_reference_distance_m >= 0):
        raise ValueError("phase_reference_distance_m must be finite and >= 0")
    flight_s = float(phase_reference_distance_m) / result.model.air.sound_speed_m_per_s
    names = [name.lower() for name in result.series]
    for name in result.series:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_ .-]*", name) or names.count(name.lower()) > 1:
            raise ValueError(f"observation id {name!r} cannot be used as a file name")
    _require_increasing(np.asarray(result.frequencies_hz))

    texts: dict[str, str] = {}
    f = result.frequencies_hz
    flight_off = np.exp(2j * np.pi * f * flight_s)
    frd_header = f"{_FLIGHT_NOTE} {float(phase_reference_distance_m)!r} m\n{_FRD_HEADER}"
    given = {observation.id: observation for observation in result.model.observations}
    observations = {}
    for name, series in result.series.items():
        kind, unit = result.observation_types[name], result.units[name]
        entry = {"type": kind, "unit": unit}
        if kind in ("spl", "spl_sum"):
            file = f"{name}.frd"
            pressure = result.pressure_rms_pa(name) * flight_off
            texts[file] = _table_text(frd_header, "\t", f, series, np.angle(pressure, deg=True))
            entry["sources"] = spl_sources(result.model, given[name])
        elif kind == "input_impedance":
            file = f"{name}.zma"
            texts[file] = _table_text(_ZMA_HEADER, "\t", f, np.abs(series), np.angle(series, deg=True))
        else:
            file = f"{name}.csv"
            if isinstance(series, LineProfileResult):
                axis, x, values = "x_m", series.x_m, series.values
                entry["frequency_hz"] = series.frequency_hz
            else:
                axis, x, values = "frequency_hz", f, series
                if kind == "group_delay" and given[given[name].data["target"]].type in ("spl", "spl_sum"):
                    values = values - flight_s
            unit_name = unit.replace("^", "").replace("/", "_per_")
            if np.iscomplexobj(values):
                header = f"{axis},magnitude_{unit_name}_rms,phase_deg"
                columns = [x, np.abs(values), np.angle(values, deg=True)]
            else:
                header = f"{axis},{kind}_{unit_name}"
                columns = [x, values]
            texts[file] = _table_text(header, ",", *columns, gaps=kind == "group_delay")
        entry["file"] = file
        observations[name] = entry

    driver = result.model.driver
    summary = {
        "os_lem_version": __version__,
        "os_lem_source": source_commit(),
        "phase_convention": "exp(+j*omega*t), degrees",
        "amplitudes": "RMS; dB SPL re 20 uPa RMS",
        "phase_reference_distance_m": float(phase_reference_distance_m),
        "phase_reference_note": "The time of flight over this distance was taken off every spl and spl_sum "
        "phase and off their group delays; 0 means the phase holds all of it. Levels are at distance_m.",
        "speed_of_sound_m_per_s": result.model.air.sound_speed_m_per_s,
        "air_density_kg_per_m3": result.model.air.density_kg_per_m3,
        "frequencies_hz": f.tolist(),
        "observations": observations,
        "warnings": list(result.warnings),
        "waveguide_segments_used": {line.id: line.segments for line in result.model.waveguides},
        "driver_used": {
            "Mmd_bare_kg": driver.Mmd,
            "Cms_m_per_N": driver.Cms,
            "Rms_mechanical_N_s_per_m": driver.Rms,
            "Bl_N_per_A": driver.Bl,
            "Re_ohm": driver.Re,
            "Le_H": driver.Le,
            "Sd_m2": driver.Sd,
            "series_resistance_ohm": driver.series_resistance_ohm,
            "source_voltage_rms_V": driver.source_voltage_rms,
        },
        "model": result.model_dict,
    }
    # numpy numbers and arrays become plain ones
    texts["summary.json"] = json.dumps(summary, indent=2, default=lambda value: value.tolist()) + "\n"

    directory = Path(directory)
    _write_all(directory, texts)
    return [directory / file for file in texts]


def _write_all(directory: Path, texts: dict[str, str]) -> None:
    """Write every file or, on an error, leave the folder as it was."""
    created = [folder for folder in (directory, *directory.parents) if not folder.exists()]
    placed: list[str] = []
    kept: list[str] = []
    try:
        directory.mkdir(parents=True, exist_ok=True)
        # A folder on the same disk, so that moving a file is one step that needs no space.
        with tempfile.TemporaryDirectory(dir=directory, prefix=".unfinished_") as work:
            new, old = Path(work, "new"), Path(work, "old")
            new.mkdir()
            old.mkdir()
            for file, text in texts.items():
                (new / file).write_text(text, encoding="utf-8")
            try:
                for file in texts:
                    if (directory / file).exists():
                        if not (directory / file).is_file():
                            raise FileExistsError(f"{directory / file} is not a file")
                        os.replace(directory / file, old / file)
                        kept.append(file)
                    os.replace(new / file, directory / file)
                    placed.append(file)
            except BaseException:
                for file in placed:
                    (directory / file).unlink()
                for file in kept:
                    os.replace(old / file, directory / file)
                raise
    except BaseException:
        for folder in created:  # the innermost first
            if folder.exists():
                folder.rmdir()
        raise
