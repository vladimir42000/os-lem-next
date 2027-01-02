"""Strict parser and normalizer for the frozen v1 input subset."""

from __future__ import annotations

import inspect
import math

from pathlib import Path
from typing import Any

import yaml

from .constants import Air
from .driver import normalize_driver
from .elements.radiator import default_radiation_space_for_model, normalize_radiation_space
from .elements.waveguide_1d import check_profile_name
from .profiles import SHAPES, HornProfile, closed_back
from .round_horn import horn_body
from .errors import SchemaError, ValidationError
from .model import (
    DuctElement,
    NormalizedModel,
    Observation,
    RadiatorElement,
    RoundHornElement,
    VolumeElement,
    Waveguide1DElement,
)
from .topology import dead_end_duct_warnings, validate_topology
from .units import read_value

_TOP_LEVEL_ALLOWED = {"driver", "elements", "observations", "output", "meta", "air"}

_ALLOWED_ELEMENT_TYPES = {"volume", "duct", "waveguide_1d", "radiator", "round_horn"}
_ALLOWED_RADIATOR_MODELS = {"infinite_baffle_piston", "unflanged_piston", "flanged_piston"}

# Fields of each observation, beside id and type.
_OBSERVATION_KEYS = {
    "input_impedance": {"target"},
    "cone_velocity": {"target"},
    "cone_displacement": {"target"},
    "node_pressure": {"target"},
    "spl": {"target", "distance", "angle_deg", "radiation_space", "observable_contract"},
    "spl_sum": {"terms", "radiation_space", "observable_contract"},
    "element_volume_velocity": {"target", "location"},
    "element_particle_velocity": {"target", "location"},
    "line_profile": {"target", "frequency", "quantity", "points"},
    "group_delay": {"target"},
}
_TERM_KEYS = {"target", "distance", "angle_deg", "radiation_space", "observable_contract"}
_LINE_PROFILE_QUANTITIES = ("pressure", "volume_velocity", "particle_velocity")

# Field of the air, its name in ``Air`` and its quantity.
_AIR_KEYS = {"sound_speed": ("sound_speed_m_per_s", "speed"), "density": ("density_kg_per_m3", "density")}

_VOLUME_KEYS = {"id", "type", "node", "value"}
_DUCT_KEYS = {"id", "type", "node_a", "node_b", "length", "area", "loss"}
_WAVEGUIDE_KEYS = {
    "id",
    "type",
    "node_a",
    "node_b",
    "length",
    "area_start",
    "area_end",
    "profile",
    "segments",
    "flow_resistivity",
    "loss",
}
_RADIATOR_KEYS = {"id", "type", "node", "model", "area"}
_ROUND_HORN_KEYS = {"id", "type", "node", "profile", "outside"}


def load_yaml(text: str) -> Any:
    """Like ``yaml.safe_load``, but a key given twice is refused; YAML would silently keep the last."""
    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if root is None:
            return None
        waiting, seen = [root], set()
        while waiting:
            node = waiting.pop()
            if id(node) in seen or isinstance(node, yaml.ScalarNode):
                continue
            seen.add(id(node))
            if isinstance(node, yaml.SequenceNode):
                waiting += node.value
                continue
            lines: dict[Any, int] = {}
            for key, value in node.value:
                waiting += [key, value]
                if isinstance(key, yaml.ScalarNode):
                    line = key.start_mark.line + 1
                    if key.value in lines:
                        raise SchemaError(f"{key.value!r} is given twice, in lines {lines[key.value]} and {line}")
                    lines[key.value] = line
        return loader.construct_document(root)
    finally:
        loader.dispose()


def load_model(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    data = load_yaml(text)
    if not isinstance(data, dict):
        raise SchemaError("Top-level YAML object must be a mapping")
    return data


def _require_top_level(data: dict[str, Any]) -> None:
    unknown = sorted(set(data.keys()) - _TOP_LEVEL_ALLOWED)
    if unknown:
        raise SchemaError(f"Unknown top-level fields: {unknown}")
    if "driver" not in data:
        raise SchemaError("Missing top-level 'driver'")
    if "elements" not in data:
        raise SchemaError("Missing top-level 'elements'")
    if "observations" not in data:
        raise SchemaError("Missing top-level 'observations'")


def _read_air(raw: Any) -> Air:
    """What is left out keeps its default."""
    if not isinstance(raw, dict):
        raise SchemaError(f"Top-level 'air' must be a mapping with {' and '.join(_AIR_KEYS)}")
    _refuse_unknown(raw, set(_AIR_KEYS), "air")
    return Air(**{
        _AIR_KEYS[key][0]: read_value(f"air.{key}", value, _AIR_KEYS[key][1], above=0.0) for key, value in raw.items()
    })


def _validate_radiation_space_field(space: Any, context: str) -> str:
    if not isinstance(space, str):
        raise ValidationError(f"{context} radiation_space must be a string")
    try:
        return normalize_radiation_space(space)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


def _parse_outline(raw: Any, context: str) -> list[tuple[float, float]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValidationError(f"{context} must be a non-empty list of [z, r] points")
    points = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValidationError(f"{context} must contain [z, r] points, got {point!r}")
        points.append(tuple(read_value(context, value, "length") for value in point))
    return points


# YAML names that carry a unit in the Python name.
_SHAPE_KEY_ARGS = {
    "throat_radius": "throat_radius_m",
    "mouth_radius": "mouth_radius_m",
    "length": "length_m",
    "cutoff": "cutoff_hz",
}


def _shape_quantity(arg: str) -> str:
    endings = {"_m": "length", "_hz": "frequency", "_deg": "angle"}
    return next((quantity for ending, quantity in endings.items() if arg.endswith(ending)), "number")


def _parse_shape(raw: dict[str, Any], context: str, air: Air) -> HornProfile:
    name = raw.get("shape")
    if name not in SHAPES:
        raise ValidationError(f"{context}.shape {name!r} is not supported; expected one of {', '.join(SHAPES)}")
    parameters = dict(inspect.signature(SHAPES[name]).parameters)
    # A cutoff frequency is a size only together with a speed of sound: that of the model, not a field of the shape.
    from_air = {"sound_speed_m_per_s": air.sound_speed_m_per_s} if parameters.pop("sound_speed_m_per_s", None) else {}
    keys = {key: arg for key, arg in _SHAPE_KEY_ARGS.items() if arg in parameters}
    keys.update({arg: arg for arg in parameters if arg not in _SHAPE_KEY_ARGS.values()})
    unknown = sorted(set(raw) - set(keys) - {"shape"})
    if unknown:
        raise ValidationError(f"Unknown {context} fields for shape {name}: {unknown}")
    missing = [key for key, arg in keys.items() if parameters[arg].default is inspect.Parameter.empty and key not in raw]
    if missing:
        raise ValidationError(f"Missing {context} fields for shape {name}: {missing}")
    values = {
        keys[key]: read_value(f"{context}.{key}", value, _shape_quantity(keys[key]))
        for key, value in raw.items()
        if key != "shape"
    }
    try:
        return SHAPES[name](**values, **from_air)
    except ValueError as exc:
        raise ValidationError(f"{context}: {exc}") from exc


def _normalize_shaped_waveguide(raw: dict[str, Any], air: Air) -> dict[str, Any]:
    """Fill in length, end areas and area table from the shape."""
    context = f"waveguide_1d[{raw.get('id')}].profile"
    given = sorted({"length", "area_start", "area_end"} & set(raw))
    if given:
        raise ValidationError(f"{context} has a shape, which already sets {given}")
    table = _parse_shape(raw["profile"], context, air).area_law
    if table is None:
        raise ValidationError(f"{context}: the wall turns back, so there is no 1D model; use round_horn")
    return {
        **raw,
        "length": table[-1][0],
        "area_start": math.pi * table[0][1] ** 2,
        "area_end": math.pi * table[-1][1] ** 2,
        "profile": table,
    }


def _normalize_round_horn(raw: dict[str, Any], air: Air) -> RoundHornElement:
    unknown = sorted(set(raw.keys()) - _ROUND_HORN_KEYS)
    if unknown:
        raise ValidationError(f"Unknown round_horn fields: {unknown}")
    for req in ("id", "type", "node", "profile"):
        if req not in raw:
            raise ValidationError(f"Missing required round_horn field: {req}")
    context = f"round_horn[{raw['id']}]"
    if isinstance(raw["profile"], dict):
        profile = _parse_shape(raw["profile"], f"{context}.profile", air).wall
    else:
        profile = _parse_outline(raw["profile"], f"{context}.profile")
    outside = raw.get("outside")
    if isinstance(outside, dict):
        if set(outside) != {"thickness"}:
            raise ValidationError(f"{context}.outside mapping takes only 'thickness'")
        thickness_m = read_value(f"{context}.outside.thickness", outside["thickness"], "length", above=0.0)
        try:
            outside = closed_back(tuple(profile), thickness_m)
        except ValueError as exc:
            raise ValidationError(f"{context}.outside: {exc}") from exc
    elif outside is not None:
        outside = _parse_outline(outside, f"{context}.outside")
    if not profile[0][1] > 0:
        raise ValidationError(f"{context} throat radius must be > 0, got {profile[0][1]!r}")
    try:
        body = horn_body(profile, outside)
    except ValueError as exc:
        raise ValidationError(f"{context}: {exc}") from exc
    return RoundHornElement(
        id=str(raw["id"]),
        node=str(raw["node"]),
        body=body,
        throat_area_m2=math.pi * profile[0][1] ** 2,
        mouth_z_m=0.0 if body.baffled else max(z for z, _ in profile),  # a rolled lip ends further back
    )


def _normalize_element(raw: dict[str, Any], air: Air):
    etype = raw.get("type")
    if etype not in _ALLOWED_ELEMENT_TYPES:
        raise ValidationError(f"Unsupported element type: {etype!r}")

    if etype == "round_horn":
        return _normalize_round_horn(raw, air)

    if etype == "volume":
        unknown = sorted(set(raw.keys()) - _VOLUME_KEYS)
        if unknown:
            raise ValidationError(f"Unknown volume fields: {unknown}")
        for req in ("id", "type", "node", "value"):
            if req not in raw:
                raise ValidationError(f"Missing required volume field: {req}")
        value_m3 = read_value(f"volume[{raw['id']}].value", raw["value"], "volume", above=0.0)
        return VolumeElement(id=str(raw["id"]), node=str(raw["node"]), value_m3=value_m3)

    if etype == "duct":
        unknown = sorted(set(raw.keys()) - _DUCT_KEYS)
        if unknown:
            raise ValidationError(f"Unknown duct fields: {unknown}")
        for req in ("id", "type", "node_a", "node_b", "length", "area"):
            if req not in raw:
                raise ValidationError(f"Missing required duct field: {req}")
        length_m = read_value(f"duct[{raw['id']}].length", raw["length"], "length", above=0.0)
        area_m2 = read_value(f"duct[{raw['id']}].area", raw["area"], "area", above=0.0)
        loss = None
        if "loss" in raw and raw["loss"] is not None:
            raise ValidationError("duct.loss is reserved for future work and not supported in the current checkpoint")
        return DuctElement(
            id=str(raw["id"]),
            node_a=str(raw["node_a"]),
            node_b=str(raw["node_b"]),
            length_m=length_m,
            area_m2=area_m2,
            loss=loss,
        )

    if etype == "waveguide_1d":
        if isinstance(raw.get("profile"), dict):
            raw = _normalize_shaped_waveguide(raw, air)
        unknown = sorted(set(raw.keys()) - _WAVEGUIDE_KEYS)
        if unknown:
            raise ValidationError(f"Unknown waveguide_1d fields: {unknown}")
        for req in ("id", "type", "node_a", "node_b", "length", "area_start", "area_end", "profile"):
            if req not in raw:
                raise ValidationError(f"Missing required waveguide_1d field: {req}")
        context = f"waveguide_1d[{raw['id']}]"
        length_m = read_value(f"{context}.length", raw["length"], "length", above=0.0)
        area_start_m2 = read_value(f"{context}.area_start", raw["area_start"], "area", above=0.0)
        area_end_m2 = read_value(f"{context}.area_end", raw["area_end"], "area", above=0.0)
        segments = _whole_number(f"{context}.segments", raw["segments"], 1) if "segments" in raw else None
        loss = raw.get("loss")
        if loss is not None:
            loss = read_value(f"{context}.loss", loss, "attenuation", at_least=0.0)
        flow_resistivity = read_value(
            f"{context}.flow_resistivity", raw.get("flow_resistivity", 0.0), "flow resistivity", at_least=0.0
        )
        profile = raw.get("profile", "conical")
        if not isinstance(profile, (str, tuple)):
            raise ValidationError(f"waveguide_1d[{raw['id']}].profile must be a string")
        if isinstance(profile, str):
            try:
                check_profile_name(profile)
            except ValueError as exc:
                raise ValidationError(f"waveguide_1d[{raw['id']}]: {exc}") from exc
        if profile == "stretched_tractrix" and area_end_m2 < area_start_m2:
            raise ValidationError(f"waveguide_1d[{raw['id']}]: stretched_tractrix requires area_end >= area_start")
        return Waveguide1DElement(
            id=str(raw["id"]),
            node_a=str(raw["node_a"]),
            node_b=str(raw["node_b"]),
            length_m=length_m,
            area_start_m2=area_start_m2,
            area_end_m2=area_end_m2,
            profile=profile,
            flow_resistivity=flow_resistivity,
            segments=segments,
            loss=loss,
        )

    unknown = sorted(set(raw.keys()) - _RADIATOR_KEYS)
    if unknown:
        raise ValidationError(f"Unknown radiator fields: {unknown}")
    for req in ("id", "type", "node", "model", "area"):
        if req not in raw:
            raise ValidationError(f"Missing required radiator field: {req}")
    if raw["model"] not in _ALLOWED_RADIATOR_MODELS:
        raise ValidationError(f"Unsupported radiator model: {raw['model']!r}")
    area_m2 = read_value(f"radiator[{raw['id']}].area", raw["area"], "area", above=0.0)
    return RadiatorElement(
        id=str(raw["id"]),
        node=str(raw["node"]),
        model=str(raw["model"]),
        area_m2=area_m2,
    )


def _whole_number(name: str, raw: Any, at_least: int) -> int:
    value = read_value(name, raw, "number", at_least=at_least)
    if value != int(value):
        raise ValidationError(f"{name} must be a whole number, got {raw!r}")
    return int(value)


def _refuse_unknown(raw: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ValidationError(f"{context}: unknown fields {unknown}; it takes {sorted(allowed)}")


def _normalize_observation(raw: dict[str, Any]) -> Observation:
    if "id" not in raw:
        raise ValidationError("Observation missing required field: id")
    if "type" not in raw:
        raise ValidationError(f"Observation {raw['id']!r} missing required field: type")
    if raw["type"] not in _OBSERVATION_KEYS:
        raise ValidationError(f"Unsupported observation type: {raw['type']!r}")
    context = f"Observation {raw['id']!r}"
    _refuse_unknown(raw, _OBSERVATION_KEYS[raw["type"]] | {"id", "type"}, context)
    data = _read_observation_values(raw, context)
    if raw["type"] == "line_profile":
        for key in ("frequency", "quantity", "points"):
            if key not in data:
                raise ValidationError(f"{context} missing required field: {key}")
        if data["quantity"] not in _LINE_PROFILE_QUANTITIES:
            raise ValidationError(
                f"{context}: quantity {data['quantity']!r} is not one of {', '.join(_LINE_PROFILE_QUANTITIES)}"
            )
        data["points"] = _whole_number(f"{context}: points", data["points"], 2)
    if isinstance(data.get("terms"), list):
        for term in data["terms"]:
            if isinstance(term, dict):
                _refuse_unknown(term, _TERM_KEYS, f"{context}, term {term.get('target')!r}")
        data["terms"] = [
            _read_observation_values(term, context) if isinstance(term, dict) else term for term in data["terms"]
        ]
    return Observation(id=str(raw["id"]), type=str(raw["type"]), data=data)


def _read_observation_values(raw: dict[str, Any], context: str) -> dict[str, Any]:
    """The same fields with distance in m, frequency in Hz and angle_deg in degrees."""
    data = dict(raw)
    for key, quantity, above in (("distance", "length", 0.0), ("frequency", "frequency", 0.0), ("angle_deg", "angle", None)):
        if key in data:
            data[key] = read_value(f"{context}: {key}", data[key], quantity, above=above)
    return data


def normalize_model(data: dict[str, Any]) -> tuple[NormalizedModel, list[str]]:
    _require_top_level(data)

    meta = data.get("meta", {})
    if meta is not None and not isinstance(meta, dict):
        raise SchemaError("Top-level 'meta' must be a mapping when present")
    if isinstance(meta, dict) and "radiation_space" in meta:
        _validate_radiation_space_field(meta["radiation_space"], "meta")

    air = _read_air(data["air"]) if "air" in data else Air()

    driver_raw = data["driver"]
    if not isinstance(driver_raw, dict):
        raise SchemaError("Top-level 'driver' must be a mapping")

    elements_raw = data["elements"]
    observations_raw = data["observations"]
    if not isinstance(elements_raw, list):
        raise SchemaError("'elements' must be a list")
    if not isinstance(observations_raw, list):
        raise SchemaError("'observations' must be a list")

    warnings: list[str] = []

    driver, driver_warnings = normalize_driver(driver_raw, air)
    warnings.extend(driver_warnings)

    ids: set[str] = {driver.id}
    node_order: list[str] = []
    seen_nodes: set[str] = set()

    def add_node(name: str) -> None:
        if name not in seen_nodes:
            seen_nodes.add(name)
            node_order.append(name)

    add_node(driver.node_front)
    add_node(driver.node_rear)

    volumes = []
    ducts = []
    waveguides = []
    radiators = []
    round_horns = []

    for raw in elements_raw:
        if not isinstance(raw, dict):
            raise SchemaError("Each element entry must be a mapping")
        elem = _normalize_element(raw, air)
        if elem.id in ids:
            raise ValidationError(f"Duplicate id detected: {elem.id}")
        ids.add(elem.id)

        if hasattr(elem, "node"):
            add_node(elem.node)
        if hasattr(elem, "node_a"):
            add_node(elem.node_a)
        if hasattr(elem, "node_b"):
            add_node(elem.node_b)

        if isinstance(elem, VolumeElement):
            volumes.append(elem)
        elif isinstance(elem, DuctElement):
            ducts.append(elem)
        elif isinstance(elem, Waveguide1DElement):
            waveguides.append(elem)
        elif isinstance(elem, RadiatorElement):
            radiators.append(elem)
        elif isinstance(elem, RoundHornElement):
            round_horns.append(elem)

    observations = []
    for raw in observations_raw:
        if not isinstance(raw, dict):
            raise SchemaError("Each observation entry must be a mapping")
        obs = _normalize_observation(raw)
        if obs.id in ids:
            raise ValidationError(f"Duplicate id detected: {obs.id}")
        ids.add(obs.id)
        observations.append(obs)

    model = NormalizedModel(
        driver=driver,
        volumes=volumes,
        ducts=ducts,
        waveguides=waveguides,
        radiators=radiators,
        round_horns=round_horns,
        observations=observations,
        node_order=node_order,
        metadata=dict(data.get("meta", {})),
        air=air,
    )

    _validate_observation_references(model)
    warnings.extend(_collect_observation_warnings(model))
    validate_topology(model)
    warnings.extend(dead_end_duct_warnings(model))

    return model, warnings


def _validate_observable_contract(data: dict[str, Any], context: str) -> None:
    contract = data.get("observable_contract")
    if contract is None or str(contract).strip() in ("", "raw"):
        return
    if str(contract).strip() == "mouth_directivity_only":
        raise ValidationError(
            f"{context}: observable_contract 'mouth_directivity_only' was removed. It put the piston factor for "
            "90 degrees off axis on the axis, where there is none. Leave the line out, or write 'raw'."
        )
    raise ValidationError(f"{context}: unsupported observable_contract {contract!r}; only 'raw' exists")


def _validate_spl_target(data: dict[str, Any], is_round_horn: bool, context: str) -> None:
    """A round horn has a computed field; other radiators have an assumed one."""
    _validate_observable_contract(data, context)
    if is_round_horn:
        for key in ("radiation_space", "observable_contract"):
            if key in data:
                raise ValidationError(f"{context}: {key} does not apply to a round_horn")
    elif "angle_deg" in data:
        raise ValidationError(f"{context}: angle_deg needs a round_horn target")


def _validate_observation_references(model: NormalizedModel) -> None:
    element_ids = {e.id for e in model.volumes + model.ducts + model.waveguides + model.radiators + model.round_horns}
    duct_ids = {e.id for e in model.ducts}
    waveguide_ids = {e.id for e in model.waveguides}
    radiator_ids = {e.id for e in model.radiators}
    round_horn_ids = {e.id for e in model.round_horns}
    supported_element_observable_ids = duct_ids | waveguide_ids | radiator_ids | round_horn_ids
    obs_ids = {o.id for o in model.observations}
    node_ids = set(model.node_order)
    driver_id = model.driver.id

    for obs in model.observations:
        data = obs.data
        otype = obs.type

        if otype == "input_impedance":
            target = data.get("target")
            if target != driver_id:
                raise ValidationError(f"Observation {obs.id!r} must target driver id {driver_id!r}")

        elif otype in {"cone_velocity", "cone_displacement"}:
            target = data.get("target")
            if target != driver_id:
                raise ValidationError(f"Observation {obs.id!r} must target driver id {driver_id!r}")

        elif otype == "node_pressure":
            if data.get("target") not in node_ids:
                raise ValidationError(f"Observation {obs.id!r} references missing node target")

        elif otype in {"spl", "element_volume_velocity", "element_particle_velocity", "line_profile"}:
            target = data.get("target")
            if target not in element_ids:
                raise ValidationError(f"Observation {obs.id!r} references missing element target")
            if otype == "line_profile" and target not in waveguide_ids:
                raise ValidationError(f"Observation {obs.id!r} needs a waveguide_1d as target, not {target!r}")
            if otype == "spl":
                _validate_spl_target(data, target in round_horn_ids, f"Observation {obs.id!r}")
            if otype == "spl" and "radiation_space" in data:
                _validate_radiation_space_field(data["radiation_space"], f"observation {obs.id!r}")
            if otype in {"element_volume_velocity", "element_particle_velocity"}:
                if target not in supported_element_observable_ids:
                    raise ValidationError(
                        f"Observation {obs.id!r} requires target element type duct, radiator, or waveguide_1d (or round_horn)"
                    )
                location_value = data.get("location")
                location = None if location_value is None else str(location_value).strip()
                if target in waveguide_ids:
                    if location not in {"a", "b"}:
                        raise ValidationError(
                            f"Observation {obs.id!r} requires location 'a' or 'b' for waveguide_1d target {target!r}"
                        )
                elif location not in {None, ""}:
                    raise ValidationError(
                        f"Observation {obs.id!r} does not accept location for target {target!r}"
                    )

        elif otype == "group_delay":
            if data.get("target") not in obs_ids:
                raise ValidationError(f"Observation {obs.id!r} references missing observation target")

        elif otype == "spl_sum":
            _validate_observable_contract(data, f"Observation {obs.id!r}")
            if "radiation_space" in data:
                _validate_radiation_space_field(data["radiation_space"], f"observation {obs.id!r}")
            terms = data.get("terms")
            if not isinstance(terms, list) or not terms:
                raise ValidationError(f"Observation {obs.id!r} requires non-empty terms")
            for term in terms:
                if not isinstance(term, dict) or term.get("target") not in element_ids:
                    raise ValidationError(f"Observation {obs.id!r} has invalid spl_sum term target")
                _validate_spl_target(term, term["target"] in round_horn_ids, f"Observation {obs.id!r}")
                if "angle_deg" in term:
                    raise ValidationError(f"Observation {obs.id!r}: spl_sum is on axis only")
                if "radiation_space" in term:
                    _validate_radiation_space_field(term["radiation_space"], f"observation {obs.id!r} term {term.get('target')!r}")



def resolved_radiation_space_for_term(
    model: NormalizedModel,
    target_to_radiator_model: dict[str, str],
    term: dict[str, Any],
    parent_space: str | None = None,
) -> str | None:
    if "radiation_space" in term:
        return normalize_radiation_space(str(term["radiation_space"]))
    if parent_space is not None:
        return parent_space
    meta_space = model.metadata.get("radiation_space")
    if meta_space is not None:
        return normalize_radiation_space(str(meta_space))
    target = term.get("target")
    if isinstance(target, str) and target in target_to_radiator_model:
        return default_radiation_space_for_model(target_to_radiator_model[target])
    return None


def _collect_observation_warnings(model: NormalizedModel) -> list[str]:
    warnings: list[str] = []
    target_to_radiator_model = {r.id: r.model for r in model.radiators}

    for obs in model.observations:
        if obs.type != "spl_sum":
            continue
        data = obs.data
        parent_space = None
        if "radiation_space" in data:
            parent_space = normalize_radiation_space(str(data["radiation_space"]))
        terms = data.get("terms", [])
        resolved = []
        for term in terms:
            if isinstance(term, dict):
                space = resolved_radiation_space_for_term(model, target_to_radiator_model, term, parent_space)
                if space is not None:
                    resolved.append(space)
        if resolved and len(set(resolved)) > 1:
            warnings.append(
                f"Observation {obs.id!r} sums sources with different radiation_space values; "
                "low-frequency summation may be unphysical."
            )
    return warnings

def load_and_normalize(path: str | Path) -> tuple[NormalizedModel, list[str]]:
    return normalize_model(load_model(path))
