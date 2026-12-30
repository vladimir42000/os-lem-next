import pytest

from os_lem.constants import VALIDATION_REL_TOL, VALIDATION_ABS_TOL
from os_lem.errors import SchemaError, ValidationError
from os_lem.units import parse_value, read_value


def _close_enough(a: float, b: float) -> bool:
    """Use frozen validation tolerance."""
    return abs(a - b) <= max(VALIDATION_ABS_TOL, VALIDATION_REL_TOL * abs(b))


def test_parse_value_si_passthrough():
    assert _close_enough(parse_value(0.123, "length"), 0.123)


def test_parse_value_engineering_units():
    assert _close_enough(parse_value("100 cm", "length"), 1.0)
    assert _close_enough(parse_value("132 cm2", "area"), 132e-4)
    assert _close_enough(parse_value("18 l", "volume"), 18e-3)
    assert _close_enough(parse_value("0.35 mH", "inductance"), 0.35e-3)


@pytest.mark.parametrize("text, quantity, value", [
    ("10 g", "mass", 0.01), ("0.01 kg", "mass", 0.01), ("870 mg", "mass", 8.7e-4),
    ("0.62 mm/N", "compliance", 6.2e-4), ("620 µm/N", "compliance", 6.2e-4), ("6.2e-4 m/N", "compliance", 6.2e-4),
    ("6.33 N/A", "force factor", 6.33), ("6.33 Tm", "force factor", 6.33), ("6.33 T·m", "force factor", 6.33),
    ("1.39 kg/s", "mechanical resistance", 1.39), ("1.39 N s/m", "mechanical resistance", 1.39),
    ("1.39 N*s/m", "mechanical resistance", 1.39), ("1.39 Ns / m", "mechanical resistance", 1.39),
    ("132cm²", "area", 0.0132), ("250 cm^3", "volume", 2.5e-4), ("3 L", "volume", 3e-3),
    ("1.2 kHz", "frequency", 1200), ("34 HZ", "frequency", 34), ("6 \u03a9", "electrical resistance", 6),
    ("6 \u2126", "electrical resistance", 6), ("2.83 V", "voltage", 2.83), ("30°", "angle", 30),
    ("5000 Pa s/m2", "flow resistivity", 5000), ("20 dB/m", "attenuation", 2.302585092994046),
    ("1e-4", "compliance", 1e-4), ("50 mm2", "area", 5e-5), ("120 mohm", "electrical resistance", 0.12),
    ("1390 g/s", "mechanical resistance", 1.39), ("35 uH", "inductance", 3.5e-5), ("250 ml", "volume", 2.5e-4),
    ("3 dm3", "volume", 3e-3), ("500 mV", "voltage", 0.5), ("7 mm", "length", 0.007),
])
def test_unit_of_its_quantity(text, quantity, value):
    assert parse_value(text, quantity) == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("text, quantity", [
    ("10 mm", "mass"), ("10 g", "length"), ("132 cm", "area"), ("18 cm2", "volume"), ("0.35 ms", "inductance"),
    ("5 N/m", "compliance"), ("0.4 m", "number"), ("1 N/A", "mechanical resistance"),
    ("1 MH", "inductance"), ("1 Mohm", "electrical resistance"), ("10 Mg", "mass"),  # M is not milli
    ("0,35 mH", "inductance"), ("1 2", "length"), ("1 000 m", "length"), ("0.11/m", "attenuation"),
    ("m", "length"), ("", "length"), ("nan", "length"), (True, "length"), (None, "length"), ([1], "length"),
])
def test_what_is_not_clear_is_refused(text, quantity):
    with pytest.raises(SchemaError):
        parse_value(text, quantity)


def test_errors_name_the_field_and_limits_hold():
    with pytest.raises(SchemaError, match="driver.Mmd.*mm.*mass"):
        read_value("driver.Mmd", "10 mm", "mass")
    for bad in (float("nan"), float("inf"), "1e999 m", 0.0, -1):
        with pytest.raises(ValidationError, match="x must be finite and must be > 0"):
            read_value("x", bad, "length", above=0.0)
    assert read_value("x", 0, "length", at_least=0.0) == 0.0
