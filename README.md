# os-lem-next

Open-source loudspeaker and horn simulation in Python. This is the restart of
[os-lem](https://github.com/vladimir42000/os-lem).

```python
import numpy as np, yaml
from os_lem import run_simulation

model = yaml.safe_load(open("examples/vented_box.yaml"))
result = run_simulation(model, np.geomspace(20, 20000, 300))
print(result.zin_mag_ohm, result.cone_excursion_peak_mm)
```

Round horns, free-standing or baffled, up to 30 kHz:

```
python examples/round_horn.py picture.png
```

Install with `pip install -e ".[dev]"` and test with `python -m pytest`.
See [docs/STATUS.md](docs/STATUS.md) for what works and what comes next.
