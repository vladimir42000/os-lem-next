"""Response files and result bundles. The AKABAK exports are the independent reference."""

import json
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
        impedance.complex_values


@pytest.mark.parametrize(
    "text",
    [
        # comma separated with header and trailing comment, as on REW's "Importing Measurement Data" page
        "SPL measurements acquired by REW V3.08\n* Freq(Hz) SPL(dB)\n20.5, 68.25, this line has a comment\n27.0, 68.5\n",
        "* Freq(Hz) Z(Ohms) Phase(degrees)\n20.5 68.25 1\n27 68.5 -2\n",
        "20,5\t68,25\t1\n27,0\t68,5\t-2\n",
        "20,5;68,25;1\n27;68,5;-2\n",
        "20,5 68,25\n27 68,5\n",
        '"XSim comment"\n# HOLM comment\n20.5,68.25,1\n27,68.5,-2\n',
    ],
)
def test_reads_the_usual_separators_and_decimal_marks(tmp_path, text):
    path = tmp_path / "a.txt"
    path.write_text(text)
    data = read_response(path)
    np.testing.assert_array_equal(data.frequency_hz, [20.5, 27.0])
    np.testing.assert_array_equal(data.magnitude, [68.25, 68.5])
    if data.phase_deg is not None:
        np.testing.assert_array_equal(data.phase_deg, [1, -2])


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
    np.testing.assert_allclose(read_response(tmp_path / "a.zma").complex_values, z, rtol=1e-9)
    write_frd(tmp_path / "a.frd", f, [80, 90, 100], [0, 90, -90])
    # a second reader that is not ours
    table = np.loadtxt(tmp_path / "a.frd", comments="*")
    np.testing.assert_allclose(table, np.column_stack([f, [80, 90, 100], [0, 90, -90]]))
    with pytest.raises(ValueError, match="equal length"):
        write_frd(tmp_path / "a.frd", f, [80], [0])


def test_bundle_agrees_with_akabak_in_level_and_phase(tmp_path):
    reference = read_response(POC3 / "POC3SP.FRD")
    model = yaml.safe_load((POC3 / "model.yaml").read_text())
    result = run_simulation(model, reference.frequency_hz)
    paths = write_bundle(result, tmp_path / "out")
    assert sorted(p.name for p in paths) == sorted(
        ["zin.zma", "xcone.csv", "spl_front.frd", "spl_mouth.frd", "spl_total.frd", "summary.json"]
    )

    total = read_response(tmp_path / "out/spl_total.frd")
    band = total.frequency_hz < 5000
    # neither has the time of flight over 1 m, about 5000 degrees at 5 kHz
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
    assert summary["observations"]["spl_total"] == {"type": "spl_sum", "unit": "dB", "file": "spl_total.frd"}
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
