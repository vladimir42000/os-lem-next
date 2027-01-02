# os-lem-next

Open-source loudspeaker and horn simulation in Python. This is the restart of
[os-lem](https://github.com/vladimir42000/os-lem).

## Install (Ubuntu 24.04)

```
sudo apt update
sudo apt install -y git python3-venv libopenblas0 libquadmath0
git clone https://github.com/vladimir42000/os-lem-next
cd os-lem-next
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[fem]"
python examples/tutorial.py
```

`[fem]` adds NGSolve, which round horns and the studio need; leave it out for boxes and lines only.
In a new terminal, run `. .venv/bin/activate` in the folder again.

## Use

[examples/tutorial.py](examples/tutorial.py) is the tutorial: a closed box, a vented box, curves
out and a horn, with comments. The shortest program, run in this folder:

```python
import numpy as np
from os_lem import run_simulation
from os_lem.parser import load_model

model = load_model("examples/vented_box.yaml")  # refuses a key given twice
result = run_simulation(model, np.geomspace(20, 20000, 300))
print(result.zin_mag_ohm, result.cone_excursion_peak_mm)
```

In the browser, a driver on a round horn that you choose, draw or load; nothing leaves your computer:

```
python -m os_lem.studio
```

Round horns, free-standing or baffled, up to 30 kHz:

```
python examples/round_horn.py picture.png
```

The same solver against a measured horn, 10 to 90 degrees off axis:

```
python examples/measured_horn.py picture.png
```

Search for a horn with smooth directivity and impedance, with weights you can change (about ten minutes):

```
python examples/optimize_horn.py
```

A driver with rear volume and front chamber on such a horn is an ordinary model file,
[examples/driven_round_horn.yaml](examples/driven_round_horn.yaml); polar curves come from
`result.polar_spl_db("horn", angles)`.

Curves go out as FRD and ZMA with `write_bundle(result, "folder")`; `read_response` reads them and
REW text exports. Their phase holds the time of flight, so they may be added; AKABAK leaves it out, so
compare with `phase_reference_distance_m=1` for a microphone at 1 m. `read_outline_stl` and `read_outline_csv` give a round horn's outline from a file.

A 3D body from CAD becomes a closed triangle mesh for the coming 3D solver (no model uses it yet). Draw the solid
with the throat plugged, and name the plane of the diaphragm:

```python
from os_lem import SourcePlane, read_surface

mesh = read_surface("horn.step", element_m=0.004, source=SourcePlane("z", at_m=0.0, half_width_m=0.013))
```

A driver's `Mms_with_air` is the data sheet's Mms, with the air it moves in free air; `Mmd` is the bare mass, as in
Hornresp. Plain `Mms` is refused. `ts_classic` (Fs, Qes, Qms, Vas) assumes values measured without a baffle; for
values from a baffle add `Mmd` and `Rms`. Values take units (`Mmd: 15.2 g`, `Cms: 0.62 mm/N`); bare numbers are SI.

The air is 343.2 m/s and 1.2041 kg/m3. A model may state its own, or only one of the two:
`air: {sound_speed: 344 m/s, density: 1.205 kg/m3}` is what Hornresp uses.

To run the tests: `pip install -e ".[dev]"`, then `python -m pytest`.
See [docs/STATUS.md](docs/STATUS.md) for what works and what comes next.
