"""Driver data to the bare driver that the solver needs.

The air that moves with a cone is not part of the driver: the elements on its nodes
add it. Data sheet values hold it, so it is taken off here, once and whatever the
enclosure. Fs, Qes, Qms and Mms are assumed to be measured in free air without a
baffle, where the air on both sides together weighs 8/3 rho a^3. In a large baffle
it weighs twice that, and Qms holds twice the sound radiated to one side. For such data
give ``Mmd`` and ``Rms`` beside Fs, Qes, Qms and Vas: the bare moving mass and the
mechanical resistance without radiation. Bl and Cms need no correction.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .constants import AIR, DEFAULT_DRIVE_V_RMS, PARSER_ABS_TOL, PARSER_REL_TOL, Air
from .elements.radiator import radiator_impedance
from .errors import ValidationError
from .model import Driver
from .units import read_value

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
    "Mms_with_air", "Mmd", "source_voltage", "source_voltage_rms", "series_resistance_ohm"
}
# Quantity of each value; all are > 0 but the series resistance, which may be 0.
_QUANTITIES = {
    "Re": "electrical resistance",
    "Le": "inductance",
    "Fs": "frequency",
    "Qes": "number",
    "Qms": "number",
    "Vas": "volume",
    "Sd": "area",
    "Bl": "force factor",
    "Cms": "compliance",
    "Rms": "mechanical resistance",
    "Mmd": "mass",
    "Mms_with_air": "mass",
    "source_voltage": "voltage",
    "source_voltage_rms": "voltage",
}
_MASS_KEYS = (
    "Mmd (bare, as in Hornresp) or Mms_with_air (data sheet Mms, measured in free air, with the air it moves)"
)
# A given Mmd or Rms further than this from what Fs or Qms allow, measured with
# or without a baffle, is reported.
_WARNING_REL = 0.05


def _close_enough(a: float, b: float) -> bool:
    return abs(a - b) <= max(PARSER_ABS_TOL, PARSER_REL_TOL * abs(b))


def _read(raw: dict, key: str) -> float:
    return read_value(f"driver.{key}", raw[key], _QUANTITIES[key], above=0.0)


def free_air_load_kg(Sd: float, air: Air = AIR) -> float:
    """Air moving with an unbaffled piston, both sides together, well below ka = 1."""
    return 8.0 / 3.0 * air.density_kg_per_m3 * (Sd / math.pi) ** 1.5


def _bare_mass(total_kg: float, Sd: float, source: str, air: Air) -> float:
    load = free_air_load_kg(Sd, air)
    if not total_kg > load:
        raise ValidationError(
            f"The moving mass from {source} is {total_kg * 1e3:.4g} g, air included, but the air on a cone of "
            f"{Sd * 1e4:.4g} cm2 alone weighs {load * 1e3:.4g} g. Check the values, or give the bare mass as Mmd."
        )
    return total_kg - load


def _common(raw: dict) -> dict:
    """What both driver models read alike."""
    if "source_voltage" in raw and "source_voltage_rms" in raw:
        raise ValidationError("Give source_voltage_rms or source_voltage, which is the same, not both")
    voltage_key = "source_voltage" if "source_voltage" in raw else "source_voltage_rms"
    return {
        "id": str(raw["id"]),
        "Re": _read(raw, "Re"),
        "Le": _read(raw, "Le"),
        "Sd": _read(raw, "Sd"),
        "node_front": str(raw["node_front"]),
        "node_rear": str(raw["node_rear"]),
        "series_resistance_ohm": read_value(
            "driver.series_resistance_ohm", raw.get("series_resistance_ohm", 0.0), "electrical resistance", at_least=0.0
        ),
        "source_voltage_rms": _read({"source_voltage_rms": DEFAULT_DRIVE_V_RMS, **raw}, voltage_key),
    }


def canonical_from_ts_classic(raw: dict, air: Air = AIR) -> Driver:
    missing = sorted(_TS_REQUIRED - raw.keys())
    if missing:
        raise ValidationError(f"Missing required ts_classic fields: {missing}")
    common = _common(raw)
    Fs, Qes, Qms, Vas = (_read(raw, key) for key in ("Fs", "Qes", "Qms", "Vas"))
    Re, Sd = common["Re"], common["Sd"]

    w_s = 2.0 * math.pi * Fs
    Cms = Vas / (air.stiffness_pa * Sd * Sd)
    # Fs, Qes and Qms were measured with the air on.
    Mms = 1.0 / (w_s * w_s * Cms)
    return Driver(
        **common,
        Bl=math.sqrt(w_s * Mms * Re / Qes),
        Mmd=_read(raw, "Mmd") if "Mmd" in raw else _bare_mass(Mms, Sd, "Fs and Vas", air),
        Cms=Cms,
        Rms=w_s * Mms / Qms,
    )


def canonical_from_explicit(raw: dict, air: Air = AIR) -> Driver:
    missing = sorted(_EXPLICIT_REQUIRED - raw.keys())
    if missing:
        raise ValidationError(f"Missing required em_explicit fields: {missing}")
    if ("Mms_with_air" in raw) == ("Mmd" in raw):
        raise ValidationError(f"Give the moving mass once, as {_MASS_KEYS}")
    common = _common(raw)
    if "Mmd" in raw:
        Mmd = _read(raw, "Mmd")
    else:
        Mmd = _bare_mass(_read(raw, "Mms_with_air"), common["Sd"], "Mms_with_air", air)
    return Driver(**common, Bl=_read(raw, "Bl"), Mmd=Mmd, Cms=_read(raw, "Cms"), Rms=_read(raw, "Rms"))


def _bare_value_warnings(driver: Driver, Fs: float, Qms: float, rms_given: bool, air: Air) -> list[str]:
    """Compare a given Mmd, and Rms, with Fs and Qms measured in free air or in a large baffle."""
    warnings = []
    free_air_kg = free_air_load_kg(driver.Sd, air)
    highest, lowest = (
        1.0 / (2.0 * math.pi * math.sqrt((driver.Mmd + load) * driver.Cms)) for load in (free_air_kg, 2.0 * free_air_kg)
    )
    if not lowest * (1.0 - _WARNING_REL) <= Fs <= highest * (1.0 + _WARNING_REL):
        warnings.append(
            f"Mmd = {driver.Mmd * 1e3:.4g} g with the compliance from Vas puts the resonance at {highest:.4g} Hz in "
            f"free air and {lowest:.4g} Hz in a baffle, not at the given Fs = {Fs:.4g} Hz. Mmd is used."
        )
    if rms_given:
        w_s = 2.0 * math.pi * Fs
        total = 1.0 / (w_s * driver.Cms * Qms)
        radiated = 2.0 * driver.Sd**2 * radiator_impedance("infinite_baffle_piston", w_s, driver.Sd, air).real
        if not (total - radiated) * (1.0 - _WARNING_REL) <= driver.Rms <= total * (1.0 + _WARNING_REL):
            warnings.append(
                f"Rms = {driver.Rms:.4g} N s/m does not fit Qms, which gives {total:.4g} N s/m, of which sound "
                f"radiated in a baffle is {radiated:.4g}. Rms is used."
            )
    return warnings


def normalize_driver(raw: dict, air: Air = AIR) -> tuple[Driver, list[str]]:
    if "Mms" in raw:
        raise ValidationError(
            f"Driver field 'Mms' is not accepted: before 2026-12-30 it was read as the bare mass here, while data "
            f"sheets include air. Rename it to {_MASS_KEYS}. In a file written before that date it is Mmd."
        )
    unknown = sorted(set(raw.keys()) - _ALLOWED_KEYS)
    if unknown:
        raise ValidationError(f"Unknown driver fields: {unknown}")

    model = raw.get("model")
    if model not in {"ts_classic", "em_explicit"}:
        raise ValidationError(f"Unsupported driver model: {model!r}")
    if model == "em_explicit":
        return canonical_from_explicit(raw, air), []

    canonical = canonical_from_ts_classic(raw, air)
    warnings: list[str] = []
    explicit_fields = {"Bl", "Mms_with_air", "Cms", "Rms"} & raw.keys()
    rms_given = explicit_fields == {"Rms"}
    if rms_given:
        if "Mmd" not in raw:
            raise ValidationError(
                "Rms in ts_classic needs Mmd beside it: both are for values measured in a baffle. "
                "Without them, both follow from Fs, Qms and Vas measured in free air."
            )
        canonical = replace(canonical, Rms=_read(raw, "Rms"))
    elif explicit_fields:
        explicit = canonical_from_explicit(raw, air)
        load = free_air_load_kg(canonical.Sd, air)
        for key in ("Re", "Le", "Bl", "Mms_with_air", "Cms", "Rms", "Sd"):
            a = canonical.Mmd + load if key == "Mms_with_air" else getattr(canonical, key)
            b = explicit.Mmd + load if key == "Mms_with_air" else getattr(explicit, key)
            if not _close_enough(a, b):
                raise ValidationError(f"Mixed driver data inconsistent for {key}: derived={a!r}, explicit={b!r}")
        warnings.append("Mixed ts_classic + explicit driver data accepted: values consistent within tolerance.")
    if "Mmd" in raw:
        warnings += _bare_value_warnings(canonical, _read(raw, "Fs"), _read(raw, "Qms"), rms_given, air)
    return canonical, warnings
