"""Studio: one local web page for a driver on a round horn.

    python -m os_lem.studio

The page (``studio.html``) sends a driver and elements as in a model file; this module adds
the observations and answers with curves. It listens on this computer only.
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import threading
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Mapping
from urllib.parse import parse_qs, urlsplit

import numpy as np
import yaml
from scipy.interpolate import PchipInterpolator

from .api import SimulationResult, run_simulation
from .errors import OSLemError
from .files import read_response, write_bundle
from .model import NormalizedModel
from .outlines import read_outline_csv, read_outline_stl
from .parser import normalize_model

PAGE = Path(__file__).with_name("studio.html")
DISTANCE_M = 1.0
SPL_ANGLES_DEG = (0, 30, 60)
POLAR_STEP_DEG = 2
HIGHEST_HZ = 30_000.0  # the field solver is tested up to here
MOST_FREQUENCIES = 1000
LARGEST_UPLOAD = 200_000_000
SMOOTH_POINTS = 81

_solving = threading.Lock()  # one field solution at a time


def build_model(request: Mapping[str, Any]) -> dict[str, Any]:
    """The model file for a request: its driver and elements, observed at 1 m."""
    driver, elements = request["driver"], request["elements"]
    horns = [e["id"] for e in elements if e.get("type") == "round_horn"]
    if len(horns) != 1:
        raise ValueError("the studio needs exactly one round_horn")
    observations: list[dict[str, Any]] = [
        {"id": "impedance", "type": "input_impedance", "target": driver["id"]},
        {"id": "excursion", "type": "cone_displacement", "target": driver["id"]},
    ]
    observations += [
        {"id": f"spl_{angle}deg", "type": "spl", "target": horns[0], "distance": DISTANCE_M, "angle_deg": angle}
        for angle in SPL_ANGLES_DEG
    ]
    observations.append({"id": "group_delay", "type": "group_delay", "target": "spl_0deg"})
    return {"meta": {"name": "studio"}, "driver": driver, "elements": elements, "observations": observations}


def sweep_hz(request: Mapping[str, Any]) -> np.ndarray:
    lowest, highest, count = float(request["from_hz"]), float(request["to_hz"]), float(request["count"])
    if not 0 < lowest < highest <= HIGHEST_HZ:
        raise ValueError(f"frequencies must rise from above 0 to at most {HIGHEST_HZ:g} Hz")
    if not (2 <= count <= MOST_FREQUENCIES and count == int(count)):
        raise ValueError(f"the number of frequencies must be a whole number from 2 to {MOST_FREQUENCIES}")
    return np.geomspace(lowest, highest, int(count))


def polar_angles_deg(model: NormalizedModel) -> np.ndarray:
    return np.arange(0, 91 if model.round_horns[0].body.baffled else 181, POLAR_STEP_DEG)


def _listed(values) -> list:
    """For JSON, which has no nan: such a value is a gap."""
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values), values, None).tolist()


def curves(result: SimulationResult) -> dict[str, Any]:
    """What the page draws. The group delay is without the flight over the 1 m."""
    horn = result.model.round_horns[0]
    angles = polar_angles_deg(result.model)
    return {
        "frequency_hz": _listed(result.frequencies_hz),
        "impedance_ohm": _listed(result.zin_mag_ohm),
        "impedance_phase_deg": _listed(np.angle(result.zin_complex_ohm, deg=True)),
        "excursion_peak_mm": _listed(result.cone_excursion_peak_mm),
        "spl_db": {str(angle): _listed(result.series[f"spl_{angle}deg"]) for angle in SPL_ANGLES_DEG},
        "group_delay_ms": _listed((result.series["group_delay"] - DISTANCE_M / result.model.air.sound_speed_m_per_s) * 1e3),
        "polar": {
            "angle_deg": angles.tolist(),
            "spl_db": _listed(result.polar_spl_db(horn.id, angles, DISTANCE_M)),
        },
        "warnings": list(result.warnings),
    }


def simulate(request: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Progress messages, then the curves."""
    model, frequencies = build_model(request), sweep_hz(request)
    normalized = normalize_model(model)[0]  # refuses a bad model before the long part
    for done, frequency in enumerate(frequencies):
        yield {"done": done, "of": len(frequencies)}
        with _solving:
            normalized.round_horns[0].unit_solution(float(frequency), normalized.air)  # remembered, so run_simulation finds it
    with _solving:
        result = run_simulation(model, frequencies)
        answer = curves(result)
    yield {"result": answer}


def bundle_zip(request: Mapping[str, Any]) -> bytes:
    """``write_bundle``, the polar map and the model file, as one zip file."""
    model = build_model(request)
    with _solving:
        result = run_simulation(model, sweep_hz(request))
        angles = polar_angles_deg(result.model)
        polar = result.polar_spl_db(result.model.round_horns[0].id, angles, DISTANCE_M)
    table = np.column_stack([result.frequencies_hz, polar])
    header = ",".join(["frequency_hz", *(f"spl_db_{angle}deg" for angle in angles)])
    with tempfile.TemporaryDirectory() as folder:
        reference_m = DISTANCE_M if request.get("flight_off") else 0.0
        paths = write_bundle(result, folder, phase_reference_distance_m=reference_m)
        rows = [header, *(",".join(map(repr, row)) for row in table.tolist())]
        Path(folder, "polar.csv").write_text("\n".join(rows) + "\n", encoding="ascii")
        text = yaml.safe_dump(model, sort_keys=False, allow_unicode=True)
        Path(folder, "model.yaml").write_text(text, encoding="utf-8")
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in [*paths, Path(folder, "polar.csv"), Path(folder, "model.yaml")]:
                archive.write(path, path.name)
    return packed.getvalue()


def smooth_wall(points: list[list[float]]) -> list[list[float]]:
    """A smooth wall through drawn points; it never swings past them (monotone cubic)."""
    z, r = np.array(points, dtype=float).T
    if len(z) < 3:
        return points
    if np.any(np.diff(z) <= 0):
        raise ValueError("a smooth wall needs points that go forwards only; switch smoothing off")
    fine = np.union1d(np.linspace(z[0], z[-1], SMOOTH_POINTS), z)
    return np.column_stack([fine, PchipInterpolator(z, r)(fine)]).tolist()


def outline(request: Mapping[str, Any]) -> dict[str, Any]:
    """The horn element as it will be solved, and its outline from axis to axis (or to the baffle)."""
    horn = dict(request["horn"])
    if request.get("smooth"):
        horn["profile"] = smooth_wall(horn["profile"])
    model = {
        "driver": {"id": "d", "model": "em_explicit", "Re": 1, "Le": 1e-3, "Bl": 1, "Mmd": 1, "Cms": 1, "Rms": 1,
                   "Sd": 1e-3, "node_front": horn["node"], "node_rear": "rear"},
        "elements": [horn, {"id": "v", "type": "volume", "node": "rear", "value": 1}],
        "observations": [],
    }
    body = normalize_model(model)[0].round_horns[0].body
    return {"horn": horn, "points": [list(p) for p in body.points], "baffled": body.baffled}


def read_upload(kind: str, data: bytes, query: Mapping[str, str]) -> dict[str, Any]:
    """A measured curve or a horn outline from the bytes of a file."""
    name = query.get("name", "")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "upload" + Path(name).suffix.lower())
        path.write_bytes(data)
        try:
            if kind == "outline":
                if path.suffix == ".stl":
                    profile, outside = read_outline_stl(path, unit=query["unit"], axis=query["axis"])
                    return {"profile": profile, "outside": outside}
                return {"profile": read_outline_csv(path, unit=query["unit"]), "outside": None}
            curve = read_response(path)
        except ValueError as exc:
            raise ValueError(str(exc).replace(str(path), name)) from exc
    return {
        "quantity": curve.quantity,
        "frequency_hz": curve.frequency_hz.tolist(),
        "magnitude": curve.magnitude.tolist(),
    }


class _Handler(BaseHTTPRequestHandler):
    def _trusted(self) -> bool:
        """Only this page may ask: other web sites can reach a local server through the browser."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def _answer(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: Any) -> None:
        self._answer(status, "application/json", json.dumps(value, allow_nan=False).encode())

    def do_GET(self) -> None:
        if not self._trusted():
            self._json(403, {"error": "not from this page"})
        elif self.path == "/":
            self._answer(200, "text/html; charset=utf-8", PAGE.read_bytes())
        else:
            self._json(404, {"error": "no such page"})

    def do_POST(self) -> None:
        if not self._trusted():
            return self._json(403, {"error": "not from this page"})
        address = urlsplit(self.path)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= LARGEST_UPLOAD:
                raise ValueError("the file is too large")
            data = self.rfile.read(length)
            if address.path in ("/api/response", "/api/outline_file"):
                query = {key: values[0] for key, values in parse_qs(address.query).items()}
                kind = "outline" if address.path == "/api/outline_file" else "response"
                return self._json(200, read_upload(kind, data, query))
            request = json.loads(data)
            if address.path == "/api/outline":
                return self._json(200, outline(request))
            if address.path == "/api/bundle":
                return self._answer(200, "application/zip", bundle_zip(request))
            if address.path == "/api/simulate":
                return self._stream(simulate(request))
            self._json(404, {"error": "no such page"})
        except (ConnectionError, TimeoutError):
            pass  # the page was closed or asked for something newer
        except Exception as exc:  # the page shows it; a broken request must not look like an empty one
            self._json(400, {"error": _message(exc)})

    def _stream(self, messages: Iterator[dict[str, Any]]) -> None:
        """One JSON object per line. If the page goes away, writing fails and the work stops."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for message in messages:
                self.wfile.write(json.dumps(message, allow_nan=False).encode() + b"\n")
        except ConnectionError:
            raise
        except Exception as exc:
            self.wfile.write(json.dumps({"error": _message(exc)}).encode() + b"\n")

    def log_message(self, *arguments) -> None:
        pass


def _message(exc: Exception) -> str:
    known = isinstance(exc, (OSLemError, ValueError, ImportError))
    return str(exc) if known else f"{type(exc).__name__}: {exc}"


def make_server(port: int = 0) -> ThreadingHTTPServer:
    """A server for this computer only; port 0 takes a free one."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m os_lem.studio", description="Driver on a round horn, in the browser.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    arguments = parser.parse_args()
    server = make_server(arguments.port)
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"os-lem studio: {address}   (Ctrl+C stops it)", flush=True)
    if not arguments.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
