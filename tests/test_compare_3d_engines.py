"""The comparison of 3D engines: its references, its meshes, and the one engine that the tests install."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import j1, struve

from os_lem.constants import C0
from os_lem.round_horn import solve_round_body

TOOL = Path(__file__).parents[1] / "tools" / "compare_3d_engines.py"
spec = importlib.util.spec_from_file_location("compare_3d_engines", TOOL)
compare = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = compare
spec.loader.exec_module(compare)


@pytest.mark.parametrize("f", [500, 3432, 10000])
def test_the_exact_cap_equals_the_round_solver(f):
    """Two calculations with nothing in common but the sphere, on its surface too."""
    case = compare.CASES["cap"]
    solution = solve_round_body(case.body, f, order=8)
    x, _, z = compare.observation_points_m(case).T
    error = compare.errors(
        solution.pressure_rms_pa(z, x), solution.source_impedance_pa_s_m3 * solution.source_area_m2, *compare.cap_on_sphere(f)
    )
    assert error["field_percent"] < 0.1 and error["impedance_percent"] < 0.1


@pytest.mark.parametrize("ka", [0.5, 2.0, 5.0])
def test_a_thin_disc_tends_to_the_baffled_piston(ka):
    exact = 1 - j1(2 * ka) / ka + 1j * struve(1, 2 * ka) / ka
    f = ka * C0 / (2 * np.pi * 0.05)
    off = [abs(solve_round_body(compare.disc(t), f).source_impedance_normalized - exact) / abs(exact) for t in (2e-3, 1e-3, 5e-4)]
    assert off[2] < 0.01 and off[2] < 0.62 * off[1] < 0.62**2 * off[0]


@pytest.mark.parametrize("name", compare.CASES)
@pytest.mark.parametrize("element_m", [0.057, 0.0095])
def test_meshes_are_closed_and_face_outwards(name, element_m):
    case = compare.CASES[name]
    quarter = compare.quarter_mesh(case, element_m)
    points, triangles, tags = compare.whole_mesh(quarter)
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    there, back = (set(map(tuple, e)) for e in (edges, edges[:, ::-1]))
    assert len(there) == len(edges) and there == back  # each edge once in either direction: closed, one orientation
    a, b, c = (points[triangles[:, i]] for i in range(3))
    volume = np.sum(a * np.cross(b, c)) / 6
    # Flat triangles inside a round body: 24 around lose 1.1 % of a cylinder, and a sphere a little more.
    assert 0.965 < volume / compare._volume_m3(case) < 1
    outline = np.asarray(case.body.points)
    source = sum(
        np.pi * (outline[i + 1, 1] + outline[i, 1]) * np.hypot(*(outline[i + 1] - outline[i])) for i in case.body.source_segments
    )
    areas = compare.triangle_areas_m2(points, triangles)
    assert areas[tags == compare.SOURCE].sum() == pytest.approx(source, rel=0.025)
    sides = np.sort([np.linalg.norm(d, axis=1) for d in (b - a, c - b, a - c)], axis=0)
    assert sides[2].max() < 1.5 * element_m
    assert (2 * areas / (sides[1] * sides[2])).min() > np.sin(np.deg2rad(12))  # no slivers
    assert np.all(quarter[0][:, :2] >= 0) and len(triangles) == 4 * len(quarter[1])


def test_ngsolve_meets_the_exact_cap_at_a_resonance_inside_the_sphere():
    """Also through the process of its own that the command line uses."""
    run = compare.run_alone("ngsolve", "cap", 3432.0, compare.element_size_m("ngsolve", 3432.0), False, 600)
    assert "failed" not in run, run
    assert run["field_percent"] < 0.05 and run["field_db"] < 0.01 and run["impedance_percent"] < 0.3
    assert run["unknowns"] < 1500 and run["assembly_s"] > 0 and run["memory_bytes"] > 5e7


def test_the_size_at_another_frequency():
    small = 0.0143
    run = {"assembly_s": 1.0, "solve_s": 1.0, "memory_bytes": 1e9, "element_m": small}
    for engine in ("beat", "beat/4"):
        first = compare.quarter_mesh(compare.CASES["horn"], small)
        first = first if engine == "beat/4" else compare.whole_mesh(first)
        run |= {"unknowns": len(first[0]), "elements": len(first[1])}
        same = compare.forecast(engine, [run], small)
        assert same["seconds"] == 2 and same["unknowns"] == run["unknowns"]
        # Squares of 1.9 mm, cut in two, over the 0.291 m2 of the horn: as many corners as squares.
        finest = compare.forecast(engine, [run], 0.0019)
        whole = 0.291 / 0.0019**2
        assert finest["unknowns"] == pytest.approx(whole / (4 if engine == "beat/4" else 1), rel=0.06)
        assert finest["matrix_bytes"] == 8 * finest["unknowns"] ** 2
    # Four times the unknowns took eight times as long to solve: again so for the next four times.
    before = {"unknowns": 1000, "elements": 0, "assembly_s": 1.0, "solve_s": 1.0, "memory_bytes": 1e9, "element_m": 0.04}
    last = {"unknowns": 4000, "elements": 0, "assembly_s": 4.0, "solve_s": 8.0, "memory_bytes": 2e9, "element_m": 0.02}
    next_one = compare.forecast("ngsolve", [before, last], 0.01)
    assert next_one["unknowns"] == 16000
    assert next_one["seconds"] == pytest.approx(16 + 64) and next_one["matrix_bytes"] == pytest.approx(8e9)


def test_a_missing_engine_is_skipped_with_what_it_needs(monkeypatch, capsys):
    monkeypatch.setattr(compare.importlib.util, "find_spec", lambda name: None)
    assert compare.main(["--engines", "bempp", "beat"]) == 1
    out = capsys.readouterr().out
    assert "bempp: skipped, not installed" in out and "pip install bempp-cl" in out
    assert "beat: skipped, not installed" in out and "JWSound/BEAT_Engine" in out


def test_a_failing_solution_is_a_line_and_not_the_end(monkeypatch):
    run = compare.run_alone("ngsolve", "no such case", 1000.0, 0.05, False, 60)
    assert set(run) == {"failed"} and "failed" in compare.row("cap", 1.0, "ngsolve", {"failed": "failed"})
    slow = compare.run_alone("ngsolve", "cap", 3432.0, 0.05, False, 0.5)
    assert "stopped" in slow["failed"]


def test_the_card_s_memory_is_read(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert compare.gpu_memory_in_use_bytes() == 0
    (tmp_path / "nvidia-smi").write_text("#!/bin/sh\necho 1234\n")
    (tmp_path / "nvidia-smi").chmod(0o755)
    assert compare.gpu_memory_in_use_bytes() == 1234 * 2**20


def test_what_would_not_fit_is_skipped(monkeypatch, capsys):
    """One solution of 100 s at 1 kHz: with 4 minutes to spare 2 kHz is tried, 4 kHz is not."""
    tried = []

    def quick(engine, name, frequency_hz, element_m, gpu, limit_s):
        tried.append(frequency_hz)
        points, triangles, _ = compare.whole_mesh(compare.quarter_mesh(compare.CASES[name], element_m))
        return {"unknowns": len(points), "elements": len(triangles), "assembly_s": 100.0, "solve_s": 0.0, "field_percent": 1.0,
                "field_db": 0.1, "impedance_percent": 1.0, "memory_bytes": 1e9, "gpu_bytes": 0}

    monkeypatch.setattr(compare, "run_alone", quick)
    monkeypatch.setattr(compare, "missing", lambda engine: None)
    monkeypatch.setattr(compare, "version", lambda engine: engine)
    assert compare.main(["--engines", "beat", "--cases", "horn", "--limit-minutes", "4"]) == 0
    out = capsys.readouterr().out
    assert tried == [1000, 2000] and "skipped: about 6 min" in out
    assert "81598 unknowns,   53.3 GB matrix" in out and "without symmetry" in out
    monkeypatch.setattr(compare, "free_memory_bytes", lambda: 1e7)
    tried.clear()
    compare.main(["--engines", "beat", "--cases", "horn"])
    assert tried == [1000] and "of memory, 0 free" in capsys.readouterr().out


def test_the_command_line_refuses_nonsense():
    for wrong in (["--up-to", "500"], ["--up-to", "40000"], ["--finer", "0"], ["--limit-minutes", "-1"]):
        done = subprocess.run([sys.executable, TOOL, *wrong], capture_output=True, text=True)
        assert done.returncode == 2 and "--up-to must" in done.stderr
    assert compare.horn_frequencies_hz(30000) == [1000, 2000, 4000, 8000, 16000, 30000]
