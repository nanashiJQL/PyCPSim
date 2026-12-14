from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import ClassVar
from numbers import Real
from pathlib import Path

from pycpsim.models.base import DeviceCommand
from pycpsim.config_validation import (
    SEED_RULE,
    FieldRule,
    dataclass_from_mapping,
    dataclass_with_context,
    normalize_declared_dataclass,
    parse_declared_value,
    parse_enum,
    parse_finite_number,
    reject_unknown_keys,
    require_key,
    require_list,
    require_mapping,
    validate_t_stop,
)
from pycpsim.simulation.time_grid import validate_report_age_limit


@dataclass(frozen=True)
class ADCConfig:
    """How every controller samples its local measurements (information.json
    ``measurement.adc_default``).

    A controller samples every ``sample_every_n_steps`` (h) simulation steps
    and updates on those steps only, holding its measurements, command and
    outputs in between (``DeviceSpec.control_states``). On each sample it
    reads the sample taken ``delay_steps`` samples earlier, rounded to a
    multiple of ``quantization_step`` (0: not rounded), plus Gaussian noise of
    standard deviation ``noise_std`` (0: none) drawn from the device's own
    generator, seeded with the scenario seed plus its bus number.
    """

    sample_every_n_steps: int = field(default=1, metadata={"schema": FieldRule("integer", minimum=1)})
    quantization_step: float = field(default=0.0, metadata={"schema": FieldRule("number", minimum=0.0)})
    delay_steps: int = field(default=0, metadata={"schema": FieldRule("integer", minimum=0)})
    noise_std: float = field(default=0.0, metadata={"schema": FieldRule("number", minimum=0.0)})

    def __post_init__(self) -> None:
        normalize_declared_dataclass(self)


def _latency_range(value: object, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be [min_ms, max_ms].")
    minimum, maximum = (
        parse_finite_number(item, f"{name}[{index}]", minimum=0.0) for index, item in enumerate(value)
    )
    if maximum < minimum:
        raise ValueError(f"{name} must satisfy 0 <= min <= max.")
    return minimum, maximum


@dataclass(frozen=True)
class DispatchNetworkConfig:
    """The dispatch layer's link: its latency and how often it sends station
    targets. Nothing above dispatch receives reports, so it has no report rate."""

    latency_ms: tuple[float, float] = field(
        metadata={"schema": FieldRule("numbers", minimum=0.0, parser=_latency_range)}
    )
    command_send_hz: int = field(metadata={"schema": FieldRule("integer", minimum=1)})

    def __post_init__(self) -> None:
        normalize_declared_dataclass(self)


@dataclass(frozen=True)
class InformationLayerNetworkConfig(DispatchNetworkConfig):
    """A station or device layer's link, which also reports upward."""

    report_hz: int = field(metadata={"schema": FieldRule("integer", minimum=1)})


def _network_layer_rule(default: DispatchNetworkConfig) -> FieldRule:
    """A layer given partially keeps the layer's defaults for the keys it omits."""

    layer = type(default)

    def parse(value: object, name: str) -> DispatchNetworkConfig:
        if type(value) is layer:
            return value
        merged = {**asdict(default), **dict(require_mapping(value, name))}
        return dataclass_from_mapping(layer, merged, name)

    return FieldRule("object", default=default, item=layer, parser=parse)


_DISPATCH_NETWORK = DispatchNetworkConfig(latency_ms=(50.0, 200.0), command_send_hz=1)
_STATION_NETWORK = InformationLayerNetworkConfig(latency_ms=(20.0, 100.0), command_send_hz=5, report_hz=5)
_DEVICE_NETWORK = InformationLayerNetworkConfig(latency_ms=(1.0, 20.0), command_send_hz=50, report_hz=50)


@dataclass(frozen=True)
class InformationNetworkConfig:
    dispatch: DispatchNetworkConfig = field(
        default=_DISPATCH_NETWORK, metadata={"schema": _network_layer_rule(_DISPATCH_NETWORK)}
    )
    station: InformationLayerNetworkConfig = field(
        default=_STATION_NETWORK, metadata={"schema": _network_layer_rule(_STATION_NETWORK)}
    )
    device: InformationLayerNetworkConfig = field(
        default=_DEVICE_NETWORK, metadata={"schema": _network_layer_rule(_DEVICE_NETWORK)}
    )

    def __post_init__(self) -> None:
        normalize_declared_dataclass(self)


def _nonnegative(default: float) -> object:
    return field(default=default, metadata={"schema": FieldRule("number", minimum=0.0)})


def _flag(default: bool) -> object:
    return field(default=default, metadata={"schema": FieldRule("bool")})


@dataclass(frozen=True)
class DeviceSafetyConfig:
    saturation_enabled: bool = _flag(False)

    def __post_init__(self) -> None:
        normalize_declared_dataclass(self)


def _enum_ignoring_case(default: str, *choices: str) -> object:
    allowed = frozenset(choices)
    return field(
        default=default,
        metadata={
            "schema": FieldRule(
                "enum",
                parser=lambda value, name: parse_enum(value, name, allowed, normalize_case=True),
            )
        },
    )


def _number(default: float | None, **bounds: object) -> object:
    return field(default=default, metadata={"schema": FieldRule("number", allow_none=default is None, **bounds)})


def _report_age_field(default: float) -> object:
    def parse(value: object, name: str) -> float:
        seconds = _report_age(value, name)
        validate_report_age_limit(seconds, name)
        return seconds

    return field(default=default, metadata={"schema": FieldRule("number", parser=parse)})


def _number_map(minimum: float | None = None) -> object:
    return field(
        default_factory=dict,
        metadata={
            "schema": FieldRule(
                "numeric_mapping", parser=lambda value, name: _numeric_mapping(value, name, minimum=minimum)
            )
        },
    )


def _limit_map() -> object:
    return field(
        default_factory=dict,
        metadata={"schema": FieldRule("limit_mapping", parser=lambda value, name: _limit_mapping(value, name))},
    )


def _limit_pair_field(default: tuple[float | None, float | None]) -> object:
    # An explicit null keeps the default pair.
    return field(
        default=default,
        metadata={
            "schema": FieldRule(
                "limit_pair", parser=lambda value, name: _limit_pair(default if value is None else value, name)
            )
        },
    )


@dataclass(frozen=True)
class StationSecondaryControlConfig:
    enabled: bool = _flag(False)
    control_mode: str = _enum_ignoring_case("droop", "droop", "pi")
    controlled_types: tuple[int, ...] = field(
        default=(21, 1), metadata={"schema": FieldRule("integers")}
    )
    # In-service time: the WHOLE controller (proportional AND integral parts)
    # stays inactive before this. integral_start_s additionally gates the
    # integral only.
    start_s: float = _nonnegative(0.0)
    # None => track the case nominal frequency (basic.fbase), resolved at
    # prepare() time. A concrete value overrides it.
    f_ref_hz: float | None = _number(None)
    v_ref_pu: float = _number(1.0)
    p_droop_gain: float = _number(0.08)
    q_droop_gain: float = _number(0.15)
    p_integral_gain: float = _number(4.0)
    q_integral_gain: float = _number(0.0)
    integral_start_s: float = _nonnegative(4.0)
    v_ref_gain: float = _number(1.0)
    frequency_deadband_hz: float = _nonnegative(0.0)
    voltage_deadband_pu: float = _nonnegative(0.0)
    ema_alpha: float = _number(1.0, minimum=0.0, maximum=1.0, minimum_exclusive=True)
    max_report_age_s: float = _report_age_field(1.0)
    participation_factors: dict[str, float] = _number_map()
    p_limits: dict[str, tuple[float | None, float | None]] = _limit_map()
    q_limits: dict[str, tuple[float | None, float | None]] = _limit_map()
    v_limits: dict[str, tuple[float | None, float | None]] = _limit_map()
    ramp_limits: dict[str, float] = _number_map()
    p_integral_limits: tuple[float | None, float | None] = _limit_pair_field((-0.7, 0.7))
    q_integral_limits: tuple[float | None, float | None] = _limit_pair_field((-1.0, 1.0))

    def __post_init__(self) -> None:
        normalize_declared_dataclass(self)
        # Import lazily to keep configuration parsing independent of model
        # construction while deriving command semantics from the registry.
        from pycpsim.device_types import device_capabilities_for_type

        invalid = sorted(
            int(type_code)
            for type_code in set(self.controlled_types)
            if not device_capabilities_for_type(
                type_code
            ).accepts_station_secondary_p_control
        )
        if invalid:
            raise ValueError(
                "station_secondary_control.controlled_types contains device "
                f"types {invalid} that do not accept station-local active-power "
                "secondary control."
            )


@dataclass(frozen=True)
class DispatchControlConfig:
    """Dispatch AGC/AVC (information.json ``control.dispatch``).

    On each command round a dispatch node aggregates its healthy stations'
    reports into a capacity-weighted system frequency and voltage and the
    system total P and Q, and sets P_ref = P_sch + agc_gain*db(f_ref - f_sys)
    and Q_ref = Q_sch + avc_gain*db(V_ref - V_sys); the schedules default to
    the present system totals, and zero gains track the schedules. The
    changes are shared out among the healthy stations by participation
    factor, within each station's limits and ramp rate (both channels);
    voltage-controlled stations receive ``v_ref_pu`` instead of Q. Without
    ``v_ref_pu`` dispatch leaves the voltage alone: no AVC term and no
    voltage reference. Station maps are keyed by station id, with "default"
    for the others.
    """

    enabled: bool = _flag(False)
    f_ref_hz: float | None = _number(None)  # None => case nominal frequency (see StationSecondaryControlConfig)
    v_ref_pu: float | None = _number(None)
    p_schedule: float | None = _number(None)
    q_schedule: float | None = _number(None)
    station_participation_factors: dict[str, float] = _number_map(minimum=0.0)
    station_p_limits: dict[str, tuple[float | None, float | None]] = _limit_map()
    station_q_limits: dict[str, tuple[float | None, float | None]] = _limit_map()
    station_ramp_limits: dict[str, float] = _number_map(minimum=0.0)
    frequency_deadband_hz: float = _nonnegative(0.0)
    voltage_deadband_pu: float = _nonnegative(0.0)
    agc_gain: float = _number(0.0)
    avc_gain: float = _number(0.0)

    def __post_init__(self) -> None:
        normalize_declared_dataclass(self)
        if self.avc_gain != 0.0 and self.v_ref_pu is None:
            raise ValueError("avc_gain acts on v_ref_pu - V_sys; set v_ref_pu, or leave avc_gain at 0.")


def parse_device_safety_config(raw: object, *, field: str = "device_safety") -> DeviceSafetyConfig:
    return dataclass_from_mapping(DeviceSafetyConfig, {} if raw is None else raw, field)


def parse_station_secondary_control_config(
    raw: object, *, field: str = "station_secondary_control"
) -> StationSecondaryControlConfig:
    return dataclass_from_mapping(
        StationSecondaryControlConfig,
        {} if raw is None else raw,
        field,
    )


@dataclass(frozen=True)
class DeviceCommandScheduleEntry:
    """One piecewise-constant step of a per-device dispatch order.

    ``device_id`` uses the information-topology node id form
    ``device.bus.<bus>.type<type_code>``. From ``t_s`` on (until a later entry
    for the same device) the dispatch node keeps re-issuing this order through
    the ordinary dispatch -> station -> device message chain; delivery therefore
    lags ``t_s`` by the dispatch command cadence plus the per-layer latencies.
    Command fields follow the global DeviceCommand convention (generation-
    positive ``p_ref``: a load step DOWNWARD in consumption is a p_ref step UP).
    """

    JSON_EXTRA_FIELDS: ClassVar[dict[str, FieldRule]] = {
        "bus": FieldRule("integer"),
        "type": FieldRule("integer"),
    }
    # In JSON, the device may be named by ``bus`` and ``type`` instead
    # (JSON_EXTRA_FIELDS); the parser builds device_id from them.
    device_id: str = field(
        metadata={"schema": FieldRule("device", default=None)}
    )
    t_s: float = field(
        metadata={"schema": FieldRule("number", minimum=0.0)}
    )
    p_ref: float | None = field(
        default=None,
        metadata={"schema": FieldRule("number", allow_none=True)},
    )
    q_ref: float | None = field(
        default=None,
        metadata={"schema": FieldRule("number", allow_none=True)},
    )
    v_ref: float | None = field(
        default=None,
        metadata={"schema": FieldRule("number", allow_none=True)},
    )
    enable: bool = field(
        default=True,
        metadata={"schema": FieldRule("bool")},
    )
    curtailment: float = field(
        default=0.0,
        metadata={
            "schema": FieldRule(
                "number",
                minimum=0.0,
                maximum=1.0,
            )
        },
    )

    def __post_init__(self) -> None:
        normalize_declared_dataclass(self)
        DeviceCommand(curtailment=self.curtailment)


@dataclass(frozen=True)
class ScenarioConfig:
    source_path: Path
    t_stop: float
    seed: int = field(metadata={"schema": SEED_RULE})
    adc_default: ADCConfig
    information_network: InformationNetworkConfig
    device_safety: DeviceSafetyConfig
    station_secondary_control: StationSecondaryControlConfig
    dispatch_control: DispatchControlConfig
    device_command_schedule: tuple[DeviceCommandScheduleEntry, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "t_stop", validate_t_stop(self.t_stop))
        object.__setattr__(
            self,
            "seed",
            parse_declared_value(self.seed, SEED_RULE, "seed"),
        )
        object.__setattr__(self, "device_command_schedule", tuple(self.device_command_schedule))


def parse_scenario(
    raw: dict,
    *,
    source_path: Path,
    t_stop: float | None = None,
) -> ScenarioConfig:
    location = str(source_path)
    raw = dict(require_mapping(raw, location))
    scenario_keys = {
        item.name
        for item in fields(ScenarioConfig)
        if item.name != "source_path"
    } | {"description"}
    reject_unknown_keys(raw, scenario_keys, location)
    if "description" in raw and not isinstance(raw["description"], str):
        raise ValueError(f"{location}: description must be a string.")
    file_t_stop = require_key(raw, "t_stop", location)
    effective_t_stop = file_t_stop if t_stop is None else t_stop
    adc_default = dataclass_from_mapping(ADCConfig, raw.get("adc_default", {}), f"{location}: adc_default")
    information_network = dataclass_from_mapping(
        InformationNetworkConfig, raw.get("information_network", {}), f"{location}: information_network"
    )
    device_safety = parse_device_safety_config(
        raw.get("device_safety", {}), field=f"{location}: device_safety"
    )
    station_secondary_control = parse_station_secondary_control_config(
        raw.get("station_secondary_control", {}),
        field=f"{location}: station_secondary_control",
    )
    dispatch_control = dataclass_from_mapping(
        DispatchControlConfig, raw.get("dispatch_control", {}), f"{location}: dispatch_control"
    )
    device_command_schedule = _parse_device_command_schedule(
        raw["device_command_schedule"] if "device_command_schedule" in raw else [],
        field=f"{location}: device_command_schedule",
    )
    return dataclass_with_context(
        ScenarioConfig,
        location,
        source_path=source_path,
        t_stop=effective_t_stop,
        seed=raw.get("seed", 0),
        adc_default=adc_default,
        information_network=information_network,
        device_safety=device_safety,
        station_secondary_control=station_secondary_control,
        dispatch_control=dispatch_control,
        device_command_schedule=device_command_schedule,
    )


def validate_scenario_targets(scenario: ScenarioConfig, topology: object) -> None:
    """Validate scheduled device commands against the resolved topology: each
    entry addresses a device there and sets (gives a value other than the
    ``DeviceCommand`` default) only command fields its type declares."""
    from pycpsim.models.system import command_names_for_type, reject_undeclared_commands

    nodes = {node.node_id: node for node in topology.device_nodes}
    defaults = asdict(DeviceCommand())
    for index, entry in enumerate(scenario.device_command_schedule):
        node = nodes.get(entry.device_id)
        if node is None:
            raise ValueError(
                f"device_command_schedule[{index}].device_id={entry.device_id!r} is not "
                "a device in the resolved information topology."
            )
        values = asdict(entry)
        reject_undeclared_commands(
            f"device_command_schedule[{index}]: device type {node.device_type}",
            command_names_for_type(node.device_type),
            [name for name, default in defaults.items() if values[name] != default],
        )

def validate_information_scenario_runtime(case: object, topology: object, scenario: ScenarioConfig) -> None:
    """Dry-run information-mode construction and time-grid validation."""

    from pycpsim.data.case import simulation_fs_hz as normalize_simulation_fs_hz
    from pycpsim.simulation.information_runtime import AsyncInformationRuntime
    from pycpsim.simulation.pipelines import InformationControlPipeline

    validate_scenario_targets(scenario, topology)
    pipeline = InformationControlPipeline(topology, scenario)
    simulation_fs_hz = normalize_simulation_fs_hz(case.basic.fs)
    pipeline.prepare_time_grid(simulation_fs_hz)
    AsyncInformationRuntime(
        topology,
        scenario.information_network,
        simulation_fs_hz=simulation_fs_hz,
        seed=scenario.seed,
    )


def _parse_device_command_schedule(
    raw: object, *, field: str = "device_command_schedule"
) -> tuple[DeviceCommandScheduleEntry, ...]:
    if raw is None:
        raise ValueError(f"{field} must be a list of entries; explicit null is not the same as omission.")
    raw = require_list(raw, field)
    declared = {item.name for item in fields(DeviceCommandScheduleEntry)}
    command_keys = declared - {"device_id", "t_s"}
    entries: list[DeviceCommandScheduleEntry] = []
    for index, item in enumerate(raw):
        item_field = f"{field}[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{item_field} must be an object.")
        target_fields = DeviceCommandScheduleEntry.JSON_EXTRA_FIELDS
        reject_unknown_keys(item, declared | set(target_fields), item_field)
        if "device_id" in item and ("bus" in item or "type" in item):
            raise ValueError(
                f"device_command_schedule[{index}] names its device twice; give either "
                "'device_id' or 'bus'+'type'."
            )
        if "device_id" in item:
            device_id = item["device_id"]
        elif "bus" in item and "type" in item:
            bus_no, type_code = (
                parse_declared_value(item[name], target_fields[name], f"{item_field}.{name}")
                for name in ("bus", "type")
            )
            device_id = f"device.bus.{bus_no}.type{type_code}"
        else:
            raise ValueError(
                f"device_command_schedule[{index}] needs either 'device_id' or 'bus'+'type'."
            )
        if not (command_keys & set(item)):
            raise ValueError(
                f"device_command_schedule[{index}] carries no command field (one of {sorted(command_keys)})."
            )
        entry = dataclass_from_mapping(
            DeviceCommandScheduleEntry,
            {
                **{key: value for key, value in item.items() if key in declared},
                "device_id": device_id,
            },
            item_field,
        )
        entries.append(entry)
    return tuple(entries)


def _numeric_mapping(raw: object, field_name: str, *, minimum: float | None = None) -> dict[str, float]:
    if raw is None:
        return {}
    return {
        str(key): parse_finite_number(value, f"{field_name}.{key}", minimum=minimum)
        for key, value in require_mapping(raw, field_name).items()
    }


def _limit_pair(raw: object, field_name: str) -> tuple[float | None, float | None]:
    values = require_list(raw, field_name)
    if len(values) != 2:
        raise ValueError(f"{field_name} must be [min, max].")
    lower = _optional_number(values[0], f"{field_name}[0]")
    upper = _optional_number(values[1], f"{field_name}[1]")
    if lower is not None and upper is not None and upper < lower:
        raise ValueError(f"{field_name} must satisfy min <= max.")
    return lower, upper


def _limit_mapping(raw: object, field_name: str) -> dict[str, tuple[float | None, float | None]]:
    if raw is None:
        return {}
    return {
        str(key): _limit_pair(value, f"{field_name}.{key}")
        for key, value in require_mapping(raw, field_name).items()
    }


def _report_age(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            f"{field} must be a JSON number; use a negative number or infinity "
            "only to disable report-age checking."
        )
    number = float(value)
    if math.isnan(number):
        raise ValueError(f"{field} must not be NaN.")
    return number


def _optional_number(
    value: object,
    field: str,
    *,
    minimum: float | None = None,
) -> float | None:
    if value is None:
        return None
    return parse_finite_number(value, field, minimum=minimum)
