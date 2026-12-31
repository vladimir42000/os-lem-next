"""Laws that hold for every network, on random ones with ducts, lines, loops, volumes and any air.

Nothing here knows an enclosure type. Energy: what the amplifier gives is lost in the coil and the
suspension or leaves through the radiators. Turning a line around, with its areas, changes nothing.
"""

import numpy as np
import pytest

from os_lem import run_simulation

FREQUENCIES = np.geomspace(10, 20000, 25)
VOLTAGE = 2.83


def random_model(seed):
    random = np.random.default_rng(seed)

    def between(low, high):
        return float(np.exp(random.uniform(np.log(low), np.log(high))))

    nodes = ["front", "rear", "n1", "n2", "n3", "n4"][: random.integers(3, 7)]
    driver = {"id": "d", "model": "em_explicit", "Re": between(3, 8), "Le": between(1e-5, 2e-3), "Bl": between(1, 20),
              "Mmd": between(1e-3, 0.1), "Cms": between(1e-5, 3e-3), "Rms": between(0.1, 5), "Sd": between(1e-3, 0.05),
              "source_voltage_rms": VOLTAGE, "node_front": "front", "node_rear": "rear"}
    # Every node hangs on an earlier one; a few more branches close loops.
    pairs = [(nodes[i], nodes[random.integers(i)]) for i in range(1, len(nodes))]
    pairs += [tuple(map(str, random.choice(nodes, 2, replace=False))) for _ in range(random.integers(3))]
    elements = []
    for i, (a, b) in enumerate(pairs):
        branch = {"id": f"branch{i}", "node_a": a, "node_b": b}
        if random.random() < 0.25:
            elements.append({**branch, "type": "duct", "length": between(0.01, 0.3), "area": between(1e-4, 0.03)})
        else:
            elements.append({**branch, "type": "waveguide_1d", "length": between(0.02, 2), "area_start": between(1e-4, 0.1),
                             "area_end": between(1e-4, 0.1), "profile": str(random.choice(["conical", "exponential"]))})
    for node in nodes:
        kind = random.random()
        if node == "front" or kind < 0.4:
            model = random.choice(["infinite_baffle_piston", "flanged_piston", "unflanged_piston"])
            elements.append({"id": f"radiator_{node}", "type": "radiator", "node": node, "model": str(model),
                             "area": between(3e-4, 0.1)})
        elif kind < 0.7:
            elements.append({"id": f"volume_{node}", "type": "volume", "node": node, "value": between(1e-5, 0.1)})
    air = {"sound_speed": between(320, 360), "density": between(1.0, 1.3)}
    return {"driver": driver, "elements": elements, "observations": [], "air": air}


@pytest.mark.parametrize("seed", range(20))
def test_energy_and_turned_lines(seed):
    model = random_model(seed)
    radiators = [e for e in model["elements"] if e["type"] == "radiator"]
    model["observations"] = [{"id": "z", "type": "input_impedance", "target": "d"},
                             {"id": "u", "type": "cone_velocity", "target": "d"}]
    for r in radiators:
        model["observations"] += [{"id": f"p_{r['id']}", "type": "node_pressure", "target": r["node"]},
                                  {"id": f"q_{r['id']}", "type": "element_volume_velocity", "target": r["id"]}]
    result = run_simulation(model, FREQUENCIES)
    z, series, driver = result.zin_complex_ohm, result.series, model["driver"]
    current = VOLTAGE / z
    radiated = sum((series[f"p_{r['id']}"] * np.conj(series[f"q_{r['id']}"])).real for r in radiators)
    lost = np.abs(current) ** 2 * driver["Re"] + np.abs(series["u"]) ** 2 * driver["Rms"]
    np.testing.assert_allclose(lost + radiated, VOLTAGE * current.real, rtol=1e-9)
    assert np.all(radiated > 0)

    for e in model["elements"]:
        if e["type"] == "waveguide_1d":
            e["node_a"], e["node_b"], e["area_start"], e["area_end"] = e["node_b"], e["node_a"], e["area_end"], e["area_start"]
    turned = run_simulation(model, FREQUENCIES)
    np.testing.assert_allclose(turned.zin_complex_ohm, z, rtol=1e-9)
    assert [w.segments for w in turned.model.waveguides] == [w.segments for w in result.model.waveguides]
