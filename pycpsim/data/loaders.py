from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from pycpsim.config_validation import (
    read_json_file,
    FILE_KEY_OWNERS,
    GRID_KEYS,
    parse_finite_number,
    parse_integer,
    reject_unknown_keys,
    require_key,
    require_list,
    require_mapping,
)
from pycpsim.device_types import device_capabilities_for_type

from .case import (
    AdvanceSettings,
    DeviceSpec,
    BasicSettings,
    BusSpec,
    CPPSCase,
    LineSpec,
)

_MISSING = object()


@dataclass(frozen=True)
class _RecordField:
    target: str
    kind: str
    default: object = _MISSING


# Kinds the table's own builder parses after the record is read (device
# parameters).
_TABLE_PARSED_KINDS = frozenset({"parameters"})

_BASIC_SCHEMA = {
    "Fs": _RecordField("fs", "number"),
    "Fbase": _RecordField("fbase", "number"),
}
ADVANCE_SCHEMA = {
    "DiscretizationTheta": _RecordField("discretization_theta", "number", 0.5),
}
# Only BusNo and BusType are required. An omitted Qmin/Qmax leaves a PV bus
# unlimited; on other bus types the keys are rejected (BusSpec).
_BUS_SCHEMA = {
    "BusNo": _RecordField("bus_no", "integer"),
    "BusType": _RecordField("bus_type", "integer"),
    "Voltage": _RecordField("voltage", "number", 1.0),
    "Theta": _RecordField("theta", "number", 0.0),
    "PLi": _RecordField("p_l", "number", 0.0),
    "QLi": _RecordField("q_l", "number", 0.0),
    "Qmin": _RecordField("qmin", "number", -math.inf),
    "Qmax": _RecordField("qmax", "number", math.inf),
}
_DEVICE_SCHEMA = {
    "BusNo": _RecordField("bus_no", "integer"),
    "Type": _RecordField("type_code", "integer"),
    "Para": _RecordField("parameters", "parameters", {}),
    "P": _RecordField("p", "number", None),
    "Q": _RecordField("q", "number", None),
    "S_rated": _RecordField("s_rated", "number", None),
}
# An omitted R or wL is NaN: no series R-L element, allowed only on a
# self-loop (shunt) row.
_LINE_SCHEMA = {
    "FromBus": _RecordField("from_bus", "integer"),
    "ToBus": _RecordField("to_bus", "integer"),
    "R": _RecordField("r", "number", math.nan),
    "wL": _RecordField("x", "number", math.nan),
    "wC": _RecordField("b", "number", 0.0),
    "G": _RecordField("g", "number", 0.0),
    "TurnsRatio": _RecordField("turns_ratio", "number", 1.0),
}

def _parse_record(raw: object, schema: dict[str, _RecordField], where: str) -> dict[str, object]:
    values = dict(require_mapping(raw, where))
    reject_unknown_keys(values, set(schema), where)
    parsed: dict[str, object] = {}
    for name, rule in schema.items():
        if name not in values:
            if rule.default is _MISSING:
                require_key(values, name, where)
            parsed[rule.target] = rule.default.copy() if isinstance(rule.default, dict) else rule.default
            continue
        value = values[name]
        field = f"{where}.{name}"
        if rule.kind == "number":
            value = parse_finite_number(value, field)
        elif rule.kind == "integer":
            value = parse_integer(value, field)
        elif rule.kind not in _TABLE_PARSED_KINDS:
            raise AssertionError(f"Unknown record parser {rule.kind!r}.")
        parsed[rule.target] = value
    return parsed


def load_case(path: Path) -> CPPSCase:
    if path.suffix.lower() != ".json":
        raise ValueError(f"Unsupported case format: {path}; a grid file is a .json file.")
    return parse_json_case(read_json_file(path), path=path)


def parse_json_case(raw: object, *, path: Path) -> CPPSCase:
    """Parse an already-loaded JSON case without reading its file again."""
    raw = require_mapping(raw, str(path))
    reject_unknown_keys(raw, GRID_KEYS, str(path), owners=FILE_KEY_OWNERS)
    basic = BasicSettings(
        **_parse_record(require_key(raw, "Basic", str(path)), _BASIC_SCHEMA, f"{path}: Basic")
    )
    advance = AdvanceSettings(
        **_parse_record(
            require_key(raw, "Advance", str(path)),
            ADVANCE_SCHEMA,
            f"{path}: Advance",
        )
    )

    raw_buses = require_list(require_key(raw, "Bus", str(path)), f"{path}: Bus")
    buses_list: list[BusSpec] = []
    for index, raw_item in enumerate(raw_buses):
        where = f"{path}: Bus[{index}]"
        buses_list.append(BusSpec(**_parse_record(raw_item, _BUS_SCHEMA, where)))
    buses = tuple(buses_list)

    raw_lines = require_list(require_key(raw, "NetworkLine", str(path)), f"{path}: NetworkLine")
    lines = tuple(
        _line_from_json(item, where=f"{path.name} NetworkLine[{index}]")
        for index, item in enumerate(raw_lines)
    )

    raw_devices = require_list(require_key(raw, "Device", str(path)), f"{path}: Device")
    devices = tuple(
        _device_from_json(item, basic, where=f"{path.name}.Device[{index}]")
        for index, item in enumerate(raw_devices)
    )
    case = CPPSCase(path, basic, advance, buses, lines, devices)
    _validate_minimum_case(case)
    return case


def _validate_minimum_case(case: CPPSCase) -> None:
    if not case.buses:
        raise ValueError("Case does not contain any bus data.")
    if not case.lines:
        raise ValueError("Case does not contain any line data.")
    if not case.devices:
        raise ValueError("Case does not contain any device data.")
    seen: dict[int, int] = {}
    errors: list[str] = []
    for index, bus in enumerate(case.buses):
        if bus.bus_no in seen:
            errors.append(f"Bus[{index}].BusNo duplicates bus {bus.bus_no} from Bus[{seen[bus.bus_no]}]")
        else:
            seen[bus.bus_no] = index
    bus_numbers = set(seen)
    for index, line in enumerate(case.lines):
        missing = [bus for bus in (line.from_bus, line.to_bus) if bus not in bus_numbers]
        if missing:
            errors.append(
                f"NetworkLine[{index}] {line.from_bus}->{line.to_bus} references missing bus(es) {missing}"
            )
    for index, device in enumerate(case.devices):
        missing = [bus for bus in device.bus_no if bus not in bus_numbers]
        if missing:
            errors.append(
                f"Device[{index}] type {device.type_code} references missing bus(es) {missing}"
            )
    if errors:
        raise ValueError("Invalid grid references: " + "; ".join(errors) + ".")


def _line_from_json(item: object, *, where: str) -> LineSpec:
    line = LineSpec(**_parse_record(item, _LINE_SCHEMA, where))
    if line.from_bus != line.to_bus and not (math.isfinite(line.r) and math.isfinite(line.x)):
        raise ValueError(
            f"{where}: branch {line.from_bus}->{line.to_bus} needs a finite series impedance R and wL; "
            "only self-loop (shunt) rows may omit them."
        )
    if line.turns_ratio <= 0.0:
        raise ValueError(f"{where}: every line needs a finite positive TurnsRatio, got {line.turns_ratio!r}.")
    return line


def _device_from_json(item: object, basic: BasicSettings, *, where: str) -> DeviceSpec:
    values = _parse_record(item, _DEVICE_SCHEMA, where)
    type_code = values["type_code"]
    parameters = {
        str(key): parse_finite_number(value, f"{where}.Para.{key}")
        for key, value in require_mapping(values["parameters"], f"{where}.Para").items()
    }
    if type_code in {11, 21}:
        parameters.setdefault("w0", basic.wbase)
    from pycpsim.models.system import validate_device_parameters

    validate_device_parameters(type_code, parameters, basic.wbase, where=where)
    s_rated = values["s_rated"]
    if s_rated is not None:
        # The rating counts toward the station capacity dispatch AGC/AVC shares out.
        if not device_capabilities_for_type(type_code).accepts_dispatch:
            raise ValueError(f"{where}.S_rated: device type {type_code} has no rated capacity parameter.")
        if not s_rated > 0.0:
            raise ValueError(f"{where}.S_rated must be finite and > 0, got {s_rated!r}.")
    return DeviceSpec(
        bus_no=(values["bus_no"],),
        type_code=type_code,
        parameters=parameters,
        p=values["p"],
        q=values["q"],
        s_rated=s_rated,
    )
