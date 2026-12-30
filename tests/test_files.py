"""Response files and result bundles. The AKABAK exports are the independent reference."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from os_lem import read_response, run_simulation, write_bundle, write_frd, write_zma

ROOT = Path(__file__).parents[1]
POC3 = ROOT / "tests/reference/poc3"


def _wrap(degrees):
    return (degrees + 180) % 360 - 180


def test_reads_akabak_exports_with_and_without_phase():
    spl = read_response(POC3 / "POC3SP.FRD")
    assert len(spl.frequency_hz) == 239
    assert (spl.frequency_hz[1], spl.magnitude[1], spl.phase_deg[1]) == (20.589, 26.12187, -6.41994)
    impedance = read_response(POC3 / "POC3IMP.ZMA")
    assert impedance.magnitude[0] == 7.23472 and impedance.phase_deg is None
    with pytest.raises(ValueError, match="no phase"):
        impedance.impedance_ohm


@pytest.mark.parametrize(
    "text, expected_phase",
    [
        # comma separated with header and trailing comment, as on REW's "Importing Measurement Data" page
        ("SPL measurements acquired by REW V3.08\n* Freq(Hz) SPL(dB)\n20.5, 68.25, this line has a comment\n27.0, 68.5\n", None),
        ("* Freq(Hz) Z(Ohms) Phase(degrees)\n20.5 68.25 1\n27 68.5 -2\n", [1, -2]),
        ("20,5\t68,25\t1\n27,0\t68,5\t-2\n", [1, -2]),
        ("20,5;68,25;1\n27;68,5;-2\n", [1, -2]),
        ("20,5 68,25\n27 68,5\n", None),
        ('"XSim comment"\n# HOLM comment\n20.5,68.25,1\n27,68.5,-2\n', [1, -2]),
        # the phase alone shows the decimal mark of its line
        ("20,5 68,25 1,5\n27 68,5 -2,25\n", [1.5, -2.25]),
        ("20,5;68,25;1,5\n27;68,5;-2,25 a comment\n", [1.5, -2.25]),
        ("20,5, 68,25, 1,5\n27, 68,5, -2,25\n", [1.5, -2.25]),
        ("20.5, 68.25, 1.5 a comment\n27, 68.5, -2.25\n", [1.5, -2.25]),
        ("20.5\t68.25\t1.5\ta comment\n2.7e1\t68.5\t-2.25\n", [1.5, -2.25]),
    ],
)
def test_reads_the_usual_separators_and_decimal_marks(tmp_path, text, expected_phase):
    path = tmp_path / "a.txt"
    path.write_text(text)
    data = read_response(path)
    np.testing.assert_array_equal(data.frequency_hz, [20.5, 27.0])
    np.testing.assert_array_equal(data.magnitude, [68.25, 68.5])
    if expected_phase is None:
        assert data.phase_deg is None
    else:
        np.testing.assert_array_equal(data.phase_deg, expected_phase)


def test_a_decimal_comma_in_the_phase_only_is_kept(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("20 80 10,5\n30 81 20,5\n")
    data = read_response(path)
    np.testing.assert_array_equal(data.magnitude, [80, 81])
    np.testing.assert_array_equal(data.phase_deg, [10.5, 20.5])


@pytest.mark.parametrize(
    "text",
    [
        "20,5 .5 1",  # mixed marks
        "1.234,5 80",
        "20 80 1.234,5",
        "20 80\n21 80,5\n22 80.5",  # the marks change between lines
        "20 80 10 5",  # more than frequency, magnitude and phase
        "20,80,10,5",
        "20 80 12x",  # starts like a number
        "20 80\n2 1 80",
        "20 80\n21x 80",
    ],
)
def test_refuses_what_it_cannot_read_for_certain(tmp_path, text):
    path = tmp_path / "a.txt"
    path.write_text(text + "\n")
    with pytest.raises(ValueError):
        read_response(path)


def test_refuses_two_readings_and_a_phase_that_is_no_number(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("20,5, 80\n")  # 20.5 Hz and 80 dB, or 20 Hz, 5 dB and 80 degrees
    with pytest.raises(ValueError, match="two ways"):
        read_response(path)
    path.write_text("* Freq SPL Phase\n20 80 rubbish\n")
    with pytest.raises(ValueError, match="phase"):
        read_response(path)
    path.write_text("20 80 rubbish\n")  # REW allows a comment there
    assert read_response(path).phase_deg is None


@pytest.mark.parametrize(
    "text, message",
    [
        ("* nothing\n", "no data"),
        ("20 80\n20 81\n", "increase"),
        ("20 80 1\n30 81\n", "columns"),
        ("20 abc\n", "expected frequency and magnitude"),
    ],
)
def test_rejects_bad_files(tmp_path, text, message):
    path = tmp_path / "a.frd"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_response(path)


def test_written_files_read_back(tmp_path):
    f = np.array([20.0, 1234.5678, 30000.0])
    z = np.array([8 + 1j, 20 - 5j, 6 + 30j])
    write_zma(tmp_path / "a.zma", f, z)
    np.testing.assert_allclose(read_response(tmp_path / "a.zma").impedance_ohm, z, rtol=1e-14)
    write_frd(tmp_path / "a.frd", f, [80, 90, 100], [0, 90, -90])
    # a second reader that is not ours
    table = np.loadtxt(tmp_path / "a.frd", comments="*")
    np.testing.assert_allclose(table, np.column_stack([f, [80, 90, 100], [0, 90, -90]]))
    with pytest.raises(ValueError, match="equal length"):
        write_frd(tmp_path / "a.frd", f, [80], [0])


def test_written_numbers_read_back_exactly(tmp_path):
    f = np.array([100.0, 100.000000001, 1000 / 3, 1e4 * np.pi])
    spl, phase = np.array([80.1, -300.0, 1 / 3, 1e-7]), np.array([0.1, -180.0, 2 / 3, 1e-20])
    write_frd(tmp_path / "a.frd", f, spl, phase)
    data = read_response(tmp_path / "a.frd")
    for read, written in ((data.frequency_hz, f), (data.magnitude, spl), (data.phase_deg, phase)):
        np.testing.assert_array_equal(read, written)


def test_an_empty_table_is_not_written(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        write_frd(tmp_path / "a.frd", [], [], [])
    assert not (tmp_path / "a.frd").exists()


def test_decibels_and_ohms_are_converted_by_name(tmp_path):
    """93.98 dB re 20 uPa is 1 Pa RMS, 80 dB is 0.2 Pa; -90 degrees is -j."""
    write_frd(tmp_path / "a.frd", [100, 200], [80, 93.9794000867], [0, -90])
    data = read_response(tmp_path / "a.frd")
    np.testing.assert_allclose(data.pressure_rms_pa, [0.2, -1j], atol=1e-10)
    assert not hasattr(data, "complex_values")


def test_a_failed_bundle_writes_nothing(tmp_path):
    model = yaml.safe_load((POC3 / "model.yaml").read_text())
    result = run_simulation(model, [100.0, 200.0])
    last = list(result.series)[-1]
    broken = replace(result, series={**result.series, last: np.array([80.0, np.nan])})
    with pytest.raises(ValueError, match="finite"):
        write_bundle(broken, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_bundle_agrees_with_akabak_in_level_and_phase(tmp_path):
    reference = read_response(POC3 / "POC3SP.FRD")
    model = yaml.safe_load((POC3 / "model.yaml").read_text())
    result = run_simulation(model, reference.frequency_hz)
    paths = write_bundle(result, tmp_path / "out", phase_reference_distance_m=1.0)
    assert sorted(p.name for p in paths) == sorted(
        ["zin.zma", "xcone.csv", "spl_front.frd", "spl_mouth.frd", "spl_total.frd", "summary.json"]
    )

    total = read_response(tmp_path / "out/spl_total.frd")
    band = total.frequency_hz < 5000
    # AKABAK exports no time of flight; over 1 m it is about 5000 degrees at 5 kHz
    assert np.median(np.abs(_wrap(total.phase_deg - reference.phase_deg)[band])) < 2.0
    assert np.mean(np.abs(total.magnitude - reference.magnitude)[band]) < 0.6

    header = (tmp_path / "out/xcone.csv").read_text().splitlines()[0]
    assert header == "frequency_hz,magnitude_m_rms,phase_deg"
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "out/xcone.csv", delimiter=",", skiprows=1)[:, 1] * np.sqrt(2) * 1e3,
        result.cone_excursion_peak_mm,
        rtol=1e-8,
    )

    summary = json.loads((tmp_path / "out/summary.json").read_text())
    entry = summary["observations"]["spl_total"]
    assert (entry["type"], entry["unit"], entry["file"]) == ("spl_sum", "dB", "spl_total.frd")
    assert entry["sources"] == [
        {"target": target, "distance_m": 1.0, "distance_from": "centre of the radiator", "angle_deg": 0.0,
         "radiation_space": "2pi"}
        for target in ("front_rad", "mouth_rad")
    ]
    again = run_simulation(summary["model"], summary["frequencies_hz"])
    np.testing.assert_allclose(again.zin_complex_ohm, result.zin_complex_ohm)


def test_bundle_takes_line_profiles_and_group_delay(tmp_path):
    model = yaml.safe_load((ROOT / "examples/conical_line.yaml").read_text())
    model["observations"] += [
        {"id": "z_again", "type": "input_impedance", "target": model["driver"]["id"]},
        {"id": "z_delay", "type": "group_delay", "target": "z_again"},
    ]
    result = run_simulation(model, np.geomspace(20, 2000, 30))
    write_bundle(result, tmp_path)
    assert (tmp_path / "z_delay.csv").read_text().startswith("frequency_hz,group_delay_s\n")
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "z_delay.csv", delimiter=",", skiprows=1)[:, 1], result.series["z_delay"], rtol=1e-8
    )
    kinds = set(result.observation_types.values())
    assert "line_profile" in kinds
    for name, kind in result.observation_types.items():
        if kind == "line_profile":
            assert (tmp_path / f"{name}.csv").read_text().startswith("x_m,magnitude_")


def test_bundle_rejects_an_id_that_leaves_the_folder(tmp_path):
    model = yaml.safe_load((POC3 / "model.yaml").read_text())
    model["observations"][0]["id"] = "../zin"
    with pytest.raises(ValueError, match="file name"):
        write_bundle(run_simulation(model, [100.0]), tmp_path / "out")
    assert not (tmp_path / "out").exists()
