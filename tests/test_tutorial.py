"""The tutorial runs, and what it prints agrees with textbook formulas."""

import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_tutorial(tmp_path, capsys):
    found = runpy.run_path(str(ROOT / "examples/tutorial.py"))["main"](tmp_path)

    # Small: fc = Fs sqrt(1 + Vas / Vb)
    assert found["closed_fc_hz"] == pytest.approx(34 * np.sqrt(1 + 55 / 18), rel=0.005)
    # Helmholtz with the end corrections of an unflanged (0.61 a) and a flanged (0.85 a) pipe end
    radius = np.sqrt(24e-4 / np.pi)
    for name, ends in (("vented_fb_hz", 0.61), ("vented_flanged_fb_hz", 0.61 + 0.85)):
        helmholtz = 343.2 / (2 * np.pi) * np.sqrt(24e-4 / (28e-3 * (0.18 + ends * radius)))
        assert found[name] == pytest.approx(helmholtz, rel=0.01), name
    assert found["zma_points"] == 4000
    assert (tmp_path / "spl_front.frd").exists()
    # the horn narrows as the frequency rises
    spl = found["horn_spl_db"]
    assert np.all(np.diff(spl, axis=1) < 0)
    assert spl[-1, 0] - spl[-1, -1] > spl[0, 0] - spl[0, -1]
    assert "warning:" not in capsys.readouterr().out


def test_readme_program(monkeypatch):
    program = (ROOT / "README.md").read_text().split("```python\n")[1].split("```")[0]
    monkeypatch.chdir(ROOT)
    names = {}
    exec(program, names)
    assert np.all(names["result"].zin_mag_ohm > 5.8)
    assert np.all(names["result"].cone_excursion_peak_mm > 0)
