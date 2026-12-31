"""The studio through its web server, as the page uses it, against a closed form."""

import http.client
import io
import json
import re
import threading
import zipfile
from urllib.parse import urlencode

import numpy as np
import pytest
import yaml
from test_driven_round_horn import baffled_piston_closed_form, level_db
from test_driven_round_horn import BL, CMS, FRONT, LE, MMD, RE, REAR, RMS, SD, VOLTAGE
from test_outlines import OUTSIDE, PROFILE, WALL, _netgen_stl

from os_lem import profiles, run_simulation, studio
from os_lem.constants import C0
from os_lem.driver import free_air_load_kg

RADIUS = 0.03


@pytest.fixture(scope="module")
def ask():
    server = studio.make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def request(path, body=None, headers=()):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        data = body if body is None or isinstance(body, bytes) else json.dumps(body)
        connection.request("GET" if body is None else "POST", path, data, dict(headers))
        answer = connection.getresponse()
        content = answer.read()
        connection.close()
        return answer.status, content

    yield request
    server.shutdown()
    server.server_close()


def _request(**changes):
    """Units and names as the page sends them. A horn of zero length is a baffled piston."""
    mass = MMD + free_air_load_kg(SD)
    return {
        "driver": {
            "id": "driver", "model": "em_explicit", "node_front": "front", "node_rear": "rear", "Re": f"{RE} ohm",
            "Le": f"{LE * 1e3} mH", "Sd": f"{SD * 1e4} cm2", "Bl": f"{BL} T m", "Mms_with_air": f"{mass * 1e3!r} g",
            "Cms": f"{CMS * 1e3} mm/N", "Rms": f"{RMS} N s/m", "source_voltage_rms": f"{VOLTAGE} V",
            "series_resistance_ohm": "0 ohm",
        },
        "elements": [
            {"id": "rear_volume", "type": "volume", "node": "rear", "value": f"{REAR * 1e3} l"},
            {"id": "front_chamber", "type": "volume", "node": "front", "value": f"{FRONT * 1e6} cm3"},
            {"id": "horn", "type": "round_horn", "node": "front", "profile": [[0, RADIUS]]},
        ],
        "from_hz": 50, "to_hz": 20000, "count": 9,
        **changes,
    }


def _simulate(ask, request):
    status, content = ask("/api/simulate", request)
    assert status == 200
    return [json.loads(line) for line in content.splitlines()]


def test_curves_equal_the_closed_form_of_a_baffled_piston(ask):
    *progress, last = _simulate(ask, _request())
    assert progress == [{"done": n, "of": 9} for n in range(9)]
    result = last["result"]
    f = np.array(result["frequency_hz"])
    np.testing.assert_allclose(f, np.geomspace(50, 20000, 9))
    z, velocity, pressure = baffled_piston_closed_form(f, RADIUS, FRONT)
    np.testing.assert_allclose(result["impedance_ohm"], np.abs(z), rtol=1e-3)
    np.testing.assert_allclose(result["impedance_phase_deg"], np.angle(z, deg=True), atol=0.1)
    peak_mm = np.sqrt(2) * np.abs(velocity) / (2 * np.pi * f) * 1e3
    np.testing.assert_allclose(result["excursion_peak_mm"], peak_mm, rtol=3e-3)
    np.testing.assert_allclose(result["spl_db"]["0"], level_db(pressure), atol=0.05)
    polar = np.array(result["polar"]["spl_db"])
    assert result["polar"]["angle_deg"] == list(range(0, 91, 2))  # nothing behind the baffle
    np.testing.assert_allclose(polar[:, [0, 15, 30]].T, list(result["spl_db"].values()), atol=1e-9)
    # The delay left is the driver's own, without the 2.9 ms of flight.
    below, above = (baffled_piston_closed_form(f * (1 + step), RADIUS, FRONT)[2] for step in (-1e-5, 1e-5))
    delay_ms = -np.angle(above / below) / (2 * np.pi * f * 2e-5) * 1e3 - 1e3 / C0
    np.testing.assert_allclose(result["group_delay_ms"], delay_ms, atol=2e-4, rtol=2e-3)
    assert np.max(np.abs(delay_ms)) > 0.5


def test_a_free_standing_horn_is_shown_all_around(ask):
    request = _request(count=2, from_hz=500, to_hz=1000)
    request["elements"][-1] = {"id": "horn", "type": "round_horn", "node": "front", "profile": [[0, 0.0127], [0.12, 0.06]],
                               "outside": {"thickness": "5 mm"}}
    polar = _simulate(ask, request)[-1]["result"]["polar"]
    assert polar["angle_deg"] == list(range(0, 181, 2)) and np.shape(polar["spl_db"]) == (2, 91)


def test_saved_files_hold_the_same_result(ask):
    f, request = np.geomspace(50, 20000, 9), _request(flight_off=True)
    status, content = ask("/api/bundle", request)
    assert status == 200
    archive = zipfile.ZipFile(io.BytesIO(content))
    texts = {name: archive.read(name).decode() for name in archive.namelist()}
    spl = level_db(baffled_piston_closed_form(f, RADIUS, FRONT)[2])
    np.testing.assert_allclose(np.loadtxt(io.StringIO(texts["spl_0deg.frd"]), comments="*")[:, 1], spl, atol=0.05)
    polar = np.loadtxt(io.StringIO(texts["polar.csv"]), delimiter=",", skiprows=1)
    np.testing.assert_allclose(polar[:, 1], spl, atol=0.05)
    assert json.loads(texts["summary.json"])["phase_reference_distance_m"] == 1.0
    again = run_simulation(yaml.safe_load(texts["model.yaml"]), f)
    np.testing.assert_allclose(again.series["spl_0deg"], polar[:, 1], atol=1e-9)
    # With the box not ticked the phase keeps the flight over the 1 m.
    whole = zipfile.ZipFile(io.BytesIO(ask("/api/bundle", _request())[1]))
    assert json.loads(whole.read("summary.json"))["phase_reference_distance_m"] == 0.0
    phases = [np.loadtxt(io.StringIO(text), comments="*")[:, 2]
              for text in (whole.read("spl_0deg.frd").decode(), texts["spl_0deg.frd"])]
    turn = np.exp(1j * np.deg2rad(phases[0] - phases[1]))
    np.testing.assert_allclose(turn, np.exp(-2j * np.pi * f / C0), atol=1e-6)


def test_a_bad_input_is_named_before_the_long_part(ask):
    request = _request()
    request["driver"]["Bl"] = "0 T m"
    assert "Bl" in _simulate(ask, request)[0]["error"]
    assert "30000" in _simulate(ask, _request(to_hz=40000))[0]["error"]
    for count in (1, 2.5, 1001):
        assert "whole number from 2 to 1000" in _simulate(ask, _request(count=count))[0]["error"]
    assert "exactly one round_horn" in _simulate(ask, _request(elements=request["elements"][:2]))[0]["error"]
    assert ask("/api/simulate", b"{")[0] == 400
    lip = {"id": "horn", "type": "round_horn", "node": "front", "profile": [[0, 0.01], [0.05, 0.05], [0.04, 0.06]]}
    status, content = ask("/api/outline", {"horn": lip})
    assert status == 400 and "rolled-back lip" in json.loads(content)["error"]


def test_a_missing_value_is_a_gap():
    assert studio._listed([1.0, np.nan]) == [1.0, None]


def test_every_shape_on_the_page_is_one_the_library_knows(ask):
    """The page's own defaults, sent as the page sends them."""
    page = ask("/")[1].decode()
    table = page.split("const SHAPES = {")[1].split("\n};")[0]
    shapes = {}
    for line in table.strip().splitlines():
        name, fields = line.split(":", 1)
        rows = re.findall(r'\["(\w+)", "[^"]+", ([\d.]+), "(\w*)"\]', fields)
        shapes[name.strip()] = {key: f"{value} {unit}".strip() for key, value, unit in rows}
    assert set(shapes) == set(profiles.SHAPES)
    for name, values in shapes.items():
        horn = {"id": "horn", "type": "round_horn", "node": "front", "profile": {"shape": name, **values},
                "outside": {"thickness": "5 mm"}}
        status, content = ask("/api/outline", {"horn": horn})
        assert status == 200, content
        assert json.loads(content)["points"][1][1] == pytest.approx(0.0127)


def test_a_drawn_wall_passes_through_its_points(ask):
    drawn = [[0, 0.0127], [0.04, 0.02], [0.08, 0.045], [0.11, 0.1]]
    horn = {"id": "horn", "type": "round_horn", "node": "front", "profile": drawn}
    smooth, plain = (json.loads(ask("/api/outline", {"horn": horn, "smooth": s})[1]) for s in (True, False))
    assert plain["horn"]["profile"] == drawn and len(plain["points"]) == 1 + len(drawn)
    wall = np.array(smooth["horn"]["profile"])
    assert len(wall) >= studio.SMOOTH_POINTS
    np.testing.assert_allclose(np.array(smooth["points"])[1:] - [smooth["points"][1][0], 0], wall, atol=1e-12)
    for point in drawn:
        assert np.min(np.hypot(*(wall - point).T)) < 1e-12
    assert np.all(np.diff(wall[:, 1]) > 0)
    # A straight cone stays one.
    cone = np.array(studio.smooth_wall([[0, 0.01], [0.05, 0.02], [0.1, 0.03]]))
    np.testing.assert_allclose(cone[:, 1], 0.01 + 0.2 * cone[:, 0], atol=1e-12)
    with pytest.raises(ValueError, match="forwards"):
        studio.smooth_wall([[0, 0.01], [0.05, 0.02], [0.04, 0.03]])


def test_files_are_read_and_errors_name_them(ask):
    def upload(kind, text, **query):
        status, content = ask(f"/api/{kind}?{urlencode(query)}", text.encode())
        return status, json.loads(content)

    assert upload("response", "20 80 1\n30 81 2\n", name="a.frd")[1]["quantity"] == "spl_db"
    assert upload("response", "20 80 1\n30 81 2\n", name="a.txt")[1]["quantity"] is None
    status, answer = upload("response", "20 80\n20 81\n", name="mine.frd")
    assert status == 400 and answer["error"].startswith("mine.frd:")
    status, answer = upload("outline_file", "0 12.7\n100 50\n", name="h.csv", unit="mm", axis="z")
    assert answer == {"profile": [[0, 0.0127], [0.1, 0.05]], "outside": None}


def test_an_stl_is_read_in_the_unit_and_along_the_axis_chosen(ask, tmp_path):
    data = _netgen_stl(tmp_path / "horn.stl", WALL, axis="-x", h=4.0).read_bytes()
    query = urlencode({"name": "Horn.STL", "unit": "cm", "axis": "-x"})  # the file is in mm: ten times too large
    answer = json.loads(ask(f"/api/outline_file?{query}", data)[1])
    np.testing.assert_allclose(answer["profile"][0], 10 * PROFILE[0], atol=3e-3)
    np.testing.assert_allclose(answer["profile"][-1], 10 * PROFILE[-1], atol=3e-3)
    np.testing.assert_allclose(answer["outside"][0], 10 * OUTSIDE[0], atol=3e-3)


def test_the_server_listens_on_this_computer_only():
    server = studio.make_server()
    assert server.server_address[0] == "127.0.0.1"
    server.server_close()


def test_other_web_sites_cannot_use_the_server(ask):
    assert ask("/", headers={"Host": "evil.example"})[0] == 403
    assert ask("/api/outline", {}, {"Origin": "http://evil.example"})[0] == 403
