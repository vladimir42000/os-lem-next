"""Topology checks for normalized models."""

from __future__ import annotations

from collections import Counter, defaultdict, deque

from .errors import ValidationError
from .model import NormalizedModel


def _connected_components(graph: dict[str, set[str]]) -> list[set[str]]:
    seen: set[str] = set()
    components: list[set[str]] = []

    for start in graph:
        if start in seen:
            continue
        comp: set[str] = set()
        q = deque([start])
        seen.add(start)
        while q:
            node = q.popleft()
            comp.add(node)
            for nxt in graph[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        components.append(comp)
    return components


def validate_topology(model: NormalizedModel) -> None:
    if model.driver.node_front == model.driver.node_rear:
        raise ValidationError("driver.node_front and driver.node_rear must not be the same node")

    loaded = {e.node for e in model.volumes + model.radiators + model.round_horns}
    loaded |= {node for e in model.ducts + model.waveguides for node in (e.node_a, e.node_b)}
    for face in ("node_front", "node_rear"):
        node = getattr(model.driver, face)
        if node not in loaded:
            raise ValidationError(
                f"driver.{face} {node!r} has no element, so nothing says what this side of the cone sees. "
                "Check the spelling of the node, or add an element, for example a radiator."
            )

    graph: dict[str, set[str]] = defaultdict(set)
    shunt_nodes: set[str] = set()

    for node in model.node_order:
        graph[node]

    graph[model.driver.node_front].add(model.driver.node_rear)
    graph[model.driver.node_rear].add(model.driver.node_front)

    for duct in model.ducts:
        graph[duct.node_a].add(duct.node_b)
        graph[duct.node_b].add(duct.node_a)

    for line in model.waveguides:
        graph[line.node_a].add(line.node_b)
        graph[line.node_b].add(line.node_a)

    for vol in model.volumes:
        shunt_nodes.add(vol.node)

    for rad in model.radiators:
        shunt_nodes.add(rad.node)

    for horn in model.round_horns:
        shunt_nodes.add(horn.node)

    for comp in _connected_components(graph):
        if comp and not (comp & shunt_nodes):
            raise ValidationError(
                "Acoustic connected component lacks a valid shunt path to reference"
            )


def dead_end_duct_warnings(model: NormalizedModel) -> list[str]:
    """A duct is a lumped mass: with nothing at one end no air flows in it, which is seldom meant."""
    uses = Counter([model.driver.node_front, model.driver.node_rear])
    uses.update(e.node for e in model.volumes + model.radiators + model.round_horns)
    uses.update(node for e in model.ducts + model.waveguides for node in (e.node_a, e.node_b))
    return [
        f"{duct.id}: nothing else is at node {node!r}, so no air flows in this duct. Check the spelling of the node."
        for duct in model.ducts
        for node in (duct.node_a, duct.node_b)
        if uses[node] == 1
    ]
