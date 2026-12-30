"""Numbers with units. Each unit belongs to a quantity: a mass in mm is refused."""

from __future__ import annotations

import math
import re
from numbers import Real

from .errors import SchemaError, ValidationError

# Factors to the first unit of each quantity, which is also that of a bare number.
_UNITS: dict[str, dict[str, float]] = {
    "number": {},
    "length": {"m": 1.0, "cm": 1e-2, "mm": 1e-3},
    "speed": {"m/s": 1.0},
    "density": {"kg/m3": 1.0},
    "area": {"m2": 1.0, "cm2": 1e-4, "mm2": 1e-6},
    "volume": {"m3": 1.0, "l": 1e-3, "ml": 1e-6, "dm3": 1e-3, "cm3": 1e-6},
    "frequency": {"Hz": 1.0, "kHz": 1e3},
    "inductance": {"H": 1.0, "mH": 1e-3, "uH": 1e-6},
    "electrical resistance": {"ohm": 1.0, "mohm": 1e-3},
    "voltage": {"V": 1.0, "mV": 1e-3},
    "mass": {"kg": 1.0, "g": 1e-3, "mg": 1e-6},
    "compliance": {"m/N": 1.0, "mm/N": 1e-3, "um/N": 1e-6},
    "force factor": {"N/A": 1.0, "T m": 1.0, "Tm": 1.0, "V s/m": 1.0, "Vs/m": 1.0},
    "mechanical resistance": {"kg/s": 1.0, "g/s": 1e-3, "N s/m": 1.0, "Ns/m": 1.0},
    "angle": {"deg": 1.0},
    "attenuation": {"Np/m": 1.0, "dB/m": math.log(10.0) / 20.0},
    "flow resistivity": {"Pa s/m2": 1.0, "Pas/m2": 1.0, "N s/m4": 1.0, "Ns/m4": 1.0},
}
_FOLDED = {
    quantity: {unit.lower(): (unit, factor) for unit, factor in units.items()} for quantity, units in _UNITS.items()
}

_TOKEN_RE = re.compile(r"\s*([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)(?:\s*([^\s0-9.,+-].*?))?\s*")
_SPELLING = str.maketrans({"²": "2", "³": "3", "⁴": "4", "µ": "u", "μ": "u", "\u03a9": "ohm", "\u2126": "ohm", "°": "deg", "^": ""})


def _factor(unit: str, quantity: str) -> float | None:
    """Capitals do not matter, except that M is not milli."""
    plain = re.sub(r"\s*/\s*", "/", re.sub(r"[\s·⋅*.]+", " ", unit.translate(_SPELLING)).strip())
    name, factor = _FOLDED[quantity].get(plain.lower(), (None, None))
    if name is None or (plain[0] == "M" and name[0] == "m" and name[1:2].isalpha()):
        return None
    return factor


def parse_value(raw: float | int | str, quantity: str) -> float:
    """A number, or text like "12 mm", in SI units (angles: degrees). A bare number is in SI already."""
    if isinstance(raw, Real) and not isinstance(raw, bool):
        return float(raw)
    if not isinstance(raw, str):
        raise SchemaError(f"expected a number, got {raw!r}")
    match = _TOKEN_RE.fullmatch(raw)
    if not match:
        raise SchemaError(f"could not read {raw!r} as a number with a unit")
    value, unit = float(match[1]), match[2]
    if unit is None:
        return value
    factor = _factor(unit, quantity)
    if factor is None:
        known = ", ".join(_UNITS[quantity]) or "none"
        raise SchemaError(f"{unit!r} is not a unit of {quantity} known here ({known})")
    return value * factor


def read_value(
    name: str, raw: float | int | str, quantity: str, *, above: float | None = None, at_least: float | None = None
) -> float:
    """``parse_value`` for the field ``name``, finite and within the limit."""
    try:
        value = parse_value(raw, quantity)
    except SchemaError as exc:
        raise SchemaError(f"{name}: {exc}") from exc
    limit = ""
    if above is not None:
        limit = f" and must be > {above:g}"
    elif at_least is not None:
        limit = f" and must be >= {at_least:g}"
    if (
        not math.isfinite(value)
        or (above is not None and value <= above)
        or (at_least is not None and value < at_least)
    ):
        raise ValidationError(f"{name} must be finite{limit}, got {raw!r}")
    return value
