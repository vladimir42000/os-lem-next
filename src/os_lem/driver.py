"""Driver data to the bare driver that the solver needs.

The air that moves with a cone is not part of the driver: the elements on its nodes
add it. Data sheet values hold it, so it is taken off here, once and whatever the
enclosure. Fs, Qes, Qms and Mms are assumed to be measured in free air without a
baffle, where the air on both sides together weighs 8/3 rho a^3. In a large baffle
it weighs twice that; for such data give ``Mmd``, the bare moving mass.
"""

from __future__ import annotations

import math
from dataclasses import asdict

from .constants import C0, PARSER_ABS_TOL, PARSER_REL_TOL, RHO0
from .errors import ValidationError
from .model import Driver
from .units import parse_value

_TS_REQUIRED = {
    "id",
    "model",
    "Re",
    "Le",
    "Fs",
    "Qes",
    "Qms",
    "Vas",
    "Sd",
    "node_front",
    "node_rear",
}

_EXPLICIT_REQUIRED = {
    "id",
    "model",
    "Re",
    "Le",
    "Bl",
    "Cms",
    "Rms",
    "Sd",
    "node_front",
    "node_rear",
}

_ALLOWED_KEYS = _TS_REQUIRED | _EXPLICIT_REQUIRED | {
    "Mms", "Mmd", "source_voltage", "source_voltage_rms", "series_resistance_ohm"
}
# A given Mmd that moves the free-air resonance further than this from Fs is reported.
_FS_WARNING_REL = 0.05


def _close_enough(a: float, b: float) -> bool:
    return abs(a - b) <= max(PARSER_ABS_TOL, PARSER_REL_TOL * abs(b))


def _require_positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise ValidationError(f"Driver parameter {name!r} must be finite and > 0, got {value!r}")


def free_air_load_kg(Sd: float) -> float:
    """Air moving with an unbaffled piston, both sides together, well below ka = 1."""
    return 8.0 / 3.0 * RHO0 * (Sd / math.pi) ** 1.5


def _bare_mass(total_kg: float, Sd: float, source: str) -> float:
    air = free_air_load_kg(Sd)
    if not total_kg > air:
        raise ValidationError(
            f"The moving mass from {source} is {total_kg * 1e3:.4g} g, air included, but the air on a cone of "
            f"{Sd * 1e4:.4g} cm2 alone weighs {air * 1e3:.4g} g. Check the values, or give the bare mass as Mmd."
        )
    return total_kg - air


def _series_resistance(raw: dict) -> float:
    value = parse_value(raw.get("series_resistance_ohm", 0.0))
    if not math.isfinite(value) or value < 0:
        raise ValidationError("series_resistance_ohm must be finite and >= 0")
    return value


def canonical_from_ts_classic(raw: dict) -> Driver:
    missing = sorted(_TS_REQUIRED - raw.keys())
    if missing:
        raise ValidationError(f"Missing required ts_classic fields: {missing}")

    Re = parse_value(raw["Re"])
    Le = parse_value(raw["Le"])
    Fs = parse_value(raw["Fs"])
    Qes = float(raw["Qes"])
    Qms = float(raw["Qms"])
    Vas = parse_value(raw["Vas"])
    Sd = parse_value(raw["Sd"])

    for name, value in {
        "Re": Re,
        "Le": Le,
        "Fs": Fs,
        "Qes": Qes,
        "Qms": Qms,
        "Vas": Vas,
        "Sd": Sd,
    }.items():
        _require_positive(name, value)

    w_s = 2.0 * math.pi * Fs
    Cms = Vas / (RHO0 * C0 * C0 * Sd * Sd)
    # Fs, Qes and Qms were measured with the air on.
    Mms = 1.0 / (w_s * w_s * Cms)
    Rms = w_s * Mms / Qms
    Bl = math.sqrt(w_s * Mms * Re / Qes)
    if "Mmd" in raw:
        Mmd = parse_value(raw["Mmd"])
        _require_positive("Mmd", Mmd)
    else:
        Mmd = _bare_mass(Mms, Sd, "Fs and Vas")

    return Driver(
        id=str(raw["id"]),
        Re=Re,
        Le=Le,
        Bl=Bl,
        Mmd=Mmd,
        Cms=Cms,
        Rms=Rms,
        Sd=Sd,
        node_front=str(raw["node_front"]),
        node_rear=str(raw["node_rear"]),
        series_resistance_ohm=_series_resistance(raw),
        source_voltage_rms=parse_value(raw.get("source_voltage_rms", raw.get("source_voltage", 2.83))),
    )


def canonical_from_explicit(raw: dict) -> Driver:
    missing = sorted(_EXPLICIT_REQUIRED - raw.keys())
    if missing:
        raise ValidationError(f"Missing required em_explicit fields: {missing}")
    if ("Mms" in raw) == ("Mmd" in raw):
        raise ValidationError(
            "Give the moving mass once: Mmd (bare) or Mms (data sheet value, with the air it moves in free air)"
        )
    Sd = parse_value(raw["Sd"])
    _require_positive("Sd", Sd)
    if "Mmd" in raw:
        Mmd = parse_value(raw["Mmd"])
    else:
        Mms = parse_value(raw["Mms"])
        _require_positive("Mms", Mms)
        Mmd = _bare_mass(Mms, Sd, "Mms")

    driver = Driver(
        id=str(raw["id"]),
        Re=parse_value(raw["Re"]),
        Le=parse_value(raw["Le"]),
        Bl=parse_value(raw["Bl"]),
        Mmd=Mmd,
        Cms=parse_value(raw["Cms"]),
        Rms=parse_value(raw["Rms"]),
        Sd=Sd,
        node_front=str(raw["node_front"]),
        node_rear=str(raw["node_rear"]),
        series_resistance_ohm=_series_resistance(raw),
        source_voltage_rms=parse_value(raw.get("source_voltage_rms", raw.get("source_voltage", 2.83))),
    )

    for key, value in asdict(driver).items():
        if key in {"id", "node_front", "node_rear", "series_resistance_ohm"}:
            continue
        _require_positive(key, float(value))
    return driver


def normalize_driver(raw: dict) -> tuple[Driver, list[str]]:
    unknown = sorted(set(raw.keys()) - _ALLOWED_KEYS)
    if unknown:
        raise ValidationError(f"Unknown driver fields: {unknown}")

    model = raw.get("model")
    if model not in {"ts_classic", "em_explicit"}:
        raise ValidationError(f"Unsupported driver model: {model!r}")

    warnings: list[str] = []

    if model == "ts_classic":
        canonical = canonical_from_ts_classic(raw)
        explicit_fields_present = {"Bl", "Mms", "Cms", "Rms"} & raw.keys()
        if explicit_fields_present:
            explicit = canonical_from_explicit(raw)
            air = free_air_load_kg(canonical.Sd)
            for key in ("Re", "Le", "Bl", "Mms", "Cms", "Rms", "Sd"):
                a = canonical.Mmd + air if key == "Mms" else getattr(canonical, key)
                b = explicit.Mmd + air if key == "Mms" else getattr(explicit, key)
                if not _close_enough(a, b):
                    raise ValidationError(
                        f"Mixed driver data inconsistent for {key}: derived={a!r}, explicit={b!r}"
                    )
            warnings.append("Mixed ts_classic + explicit driver data accepted: values consistent within tolerance.")
        if "Mmd" in raw:
            fs = parse_value(raw["Fs"])
            implied = 1.0 / (2.0 * math.pi * math.sqrt((canonical.Mmd + free_air_load_kg(canonical.Sd)) * canonical.Cms))
            if abs(implied / fs - 1.0) > _FS_WARNING_REL:
                warnings.append(
                    f"Mmd = {canonical.Mmd * 1e3:.4g} g with the compliance from Vas puts the free-air resonance at "
                    f"{implied:.4g} Hz, not at the given Fs = {fs:.4g} Hz. Mmd is used."
                )
        return canonical, warnings

    return canonical_from_explicit(raw), warnings
