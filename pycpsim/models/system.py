from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Iterable, Literal

import numpy as np

from pycpsim.config_validation import reject_unknown_keys, validate_theta
from pycpsim.data.case import DeviceSpec, BusSpec, CPPSCase, LineSpec
from pycpsim.device_types import (
    DeviceCapabilities,
    ReactiveDispatchMode,
    register_device_capabilities,
    station_controls,
)
from pycpsim.models.base import DeviceCommand, alphabeta_to_complex, complex_to_alphabeta
from pycpsim.models.aggregated_load import AGGREGATED_LOAD_DEVICE_TYPE, AggregatedVariableLoad
from pycpsim.models.bus_fault import BUS_FAULT_DEVICE_TYPE, BusFault
from pycpsim.devices.gfl import GFL11
from pycpsim.devices.gfm import GFM21
from pycpsim.devices.sg_type1 import SG1
from pycpsim.models.parameter_rules import check_parameters
from pycpsim.models.gfl import GridFollowingVSI
from pycpsim.models.gfm import GridFormingVSI
from pycpsim.models.infinite_bus import (
    DeviceReferenceBoundary,
    InfiniteBusAc,
    ReferenceForming,
    SlackVoltageProvider,
)
from pycpsim.models.sg_type1 import SynchronousMachineType1
from pycpsim.simulation.network_solver import (
    ACNetworkSolver,
    BranchValueSequence,
    DiscreteCShuntBranch,
    DiscreteRLBranch,
    StaticBusShunt,
    initial_branch_current_ab,
    initial_branch_voltage_ab,
)
from pycpsim.simulation.power_flow import PowerFlowBusResult, resolved_bus_type, solve_power_flow


# Offset for the virtual internal-EMF node B' = INTERNAL_BUS_OFFSET + terminal bus.
# Kept far above any real bus number so it never collides with a case bus.
INTERNAL_EMF_BUS_OFFSET = 1_000_000


_TYPE40_PARAMETER_NAMES = ("Ron", "Roff", "t_fault", "t_clear", "ClearMode")
_TYPE40_REQUIRED_PARAMETER_NAMES = ("t_fault", "t_clear")


def _reject_unknown_parameters(
    raw: dict[str, float],
    type_code: int,
    *,
    where: str | None = None,
) -> None:
    legal = set(device_parameter_names(type_code))
    unknown = sorted(set(raw) - legal)
    if unknown:
        registered_types = sorted(_DEVICE_REGISTRY)
        for key in unknown:
            applicable_types = [
                candidate
                for candidate in registered_types
                if candidate != type_code
                and key in device_parameter_names(candidate)
            ]
            if applicable_types:
                raise ValueError(
                    f"{where or f'device type {type_code} Para'}: {key!r} is not used "
                    f"by device type {type_code}; it applies to types "
                    f"{', '.join(str(candidate) for candidate in applicable_types)}."
                )
    reject_unknown_keys(
        raw,
        legal,
        where or f"device type {type_code} Para",
    )


def _checked_vector(type_code: int, names: tuple[str, ...], values: dict[str, float]) -> np.ndarray:
    """The parameter vector in ``names`` order, after the type's value rules."""

    checked = {name: values[name] for name in names}
    check_parameters(type_code, checked)
    return np.array([float(checked[name]) for name in names], dtype=float)


def _type1_defaults() -> dict[str, float]:
    return {
        "X": 0.2,
        "R": 0.002,
        "Xd": 1.8,
        "Xd1": 0.3,
        "Xd2": 0.25,
        "Td1": 8.0,
        "Td2": 0.03,
        "Xq": 1.7,
        "Xq1": 0.55,
        "Xq2": 0.25,
        "Tq1": 0.4,
        "Tq2": 0.05,
        "H": 3.5,
        "D": 1.0,
        "TR": 0.02,
        "KA": 200.0,
        "TA": 0.02,
        "VRmax": 5.0,
        "VRmin": -5.0,
        "KE": 1.0,
        "TE": 0.5,
        "E1": 3.1,
        "SE1": 0.33,
        "E2": 2.3,
        "SE2": 0.1,
        "KF": 0.03,
        "TF": 1.0,
        "KP": 1.0,
        "KI": 20.0,
        "KD": 0.0,
        "TD": 0.01,
        "Rgov": 0.05,
        "T1gov": 0.2,
        "T2gov": 0.5,
        "T3gov": 0.3,
        "Dtgov": 0.0,
    }


def _build_type1_parameter_vector(raw: dict[str, float]) -> np.ndarray:
    # The declared name tuple is the parameter-vector layout and closed schema;
    # the defaults mapping only supplies values.
    _reject_unknown_parameters(raw, 1)
    return _checked_vector(1, SG1.params, {**_type1_defaults(), **raw})


def _build_gfl_parameter_vector(raw: dict[str, float], wbase: float) -> np.ndarray:
    """The Type 11 parameters, in their declared order."""
    defaults = {
        "f_pll": 5.0,
        "zeta_pll": 1.0,
        "f_tau_pll": 300.0,
        "f_i_dq": 500.0,
        "wLf": 0.05,
        "R": 0.001,
        "w0": wbase,
    }
    _reject_unknown_parameters(raw, 11)
    defaults.update(raw)
    return _checked_vector(11, GFL11.params, defaults)


def _build_gfm_parameter_vector(raw: dict[str, float], wbase: float) -> np.ndarray:
    defaults = {
        "wLf": 0.05,
        "Rf": 0.01,
        "wCf": 0.02,
        "wLc": 0.01,
        "Rc": 0.002,
        "Xov": 0.0,
        "Dw": 0.05,
        "f_droop": 10.0,
        "f_v_dq": 300.0,
        "f_i_dq": 600.0,
        "Dv": 0.05,
        "f_qdroop": 10.0,
        "w0": wbase,
    }
    _reject_unknown_parameters(raw, 21)
    defaults.update(raw)
    return _checked_vector(21, GFM21.params, defaults)


def _build_type40_parameter_vector(raw: dict[str, float]) -> np.ndarray:
    """Bus fault (type 40): (Ron, Roff, t_fault, t_clear, ClearMode).

    ``t_fault`` and ``t_clear`` are mandatory (no default exists: a fault
    element without a schedule is meaningless and a silent default would put
    a fault into a case that never asked for one).  ``ClearMode`` is optional
    and defaults to 0 (instant clearing, the historical behaviour); 1 selects
    zero-crossing clearing.  The value rules are declared in parameter_rules
    and checked where ``BusFault`` is built, since the required keys have no
    defaults for this builder to check.
    """

    defaults: dict[str, float] = {
        "Ron": 1.0e-3,
        "Roff": 1.0e6,
        "ClearMode": 0.0,
    }
    # Closed key set: a silently ignored typo ("t_fualt") would run the case
    # with a defaulted / never-firing fault, which is far worse than failing loud.
    _reject_unknown_parameters(raw, 40)
    for required in _TYPE40_REQUIRED_PARAMETER_NAMES:
        if required not in raw:
            raise ValueError(f"BusFault (type 40) requires the parameter {required!r} in Para.")
    defaults.update(raw)
    return np.array(
        [float(defaults[key]) for key in _TYPE40_PARAMETER_NAMES], dtype=float
    )


def _build_no_parameter_vector(
    raw: dict[str, float], _wbase: float, type_code: int
) -> np.ndarray:
    _reject_unknown_parameters(raw, type_code)
    return np.empty(0, dtype=float)


ParameterBuilder = Callable[[dict[str, float], float, int], np.ndarray]


@dataclass(frozen=True)
class DeviceRegistryEntry:
    """Model construction and information-layer capabilities for one type."""

    device_class: type
    parameter_builder: ParameterBuilder
    parameter_names: tuple[str, ...]
    capabilities: DeviceCapabilities


def _registry_entry(
    device_class: type,
    parameter_builder: ParameterBuilder,
    *,
    parameter_names: tuple[str, ...],
    reactive_dispatch_mode: ReactiveDispatchMode = ReactiveDispatchMode.NONE,
    reports_frequency: bool = True,
    accepts_station_secondary_p_control: bool = False,
    accepts_dispatch: bool = False,
) -> DeviceRegistryEntry:
    return DeviceRegistryEntry(
        device_class=device_class,
        parameter_builder=parameter_builder,
        parameter_names=parameter_names,
        capabilities=DeviceCapabilities(
            # A device with a controller is an information-layer node: it
            # reports to its station and receives commands.
            reports_to_information_layer=bool(device_class.control_enabled),
            reactive_dispatch_mode=reactive_dispatch_mode,
            reports_frequency=reports_frequency,
            accepts_station_secondary_p_control=(
                accepts_station_secondary_p_control
            ),
            accepts_dispatch=accepts_dispatch,
        ),
    )


# The entry is the single source for station control, aggregation and report
# semantics. Type 90 (infinite bus) is a boundary marker handled directly in
# build_model, not a dynamic device.
_DEVICE_REGISTRY = {21: _registry_entry(GridFormingVSI, lambda raw, wbase, code: _build_gfm_parameter_vector(raw, wbase), parameter_names=GFM21.params, reactive_dispatch_mode=ReactiveDispatchMode.Q, accepts_station_secondary_p_control=True, accepts_dispatch=True), 11: _registry_entry(GridFollowingVSI, lambda raw, wbase, code: _build_gfl_parameter_vector(raw, wbase), parameter_names=GFL11.params), 1: _registry_entry(SynchronousMachineType1, lambda raw, wbase, code: _build_type1_parameter_vector(raw), parameter_names=SG1.params, reactive_dispatch_mode=ReactiveDispatchMode.VOLTAGE, accepts_station_secondary_p_control=True, accepts_dispatch=True)}


# Public device catalog: the compact distribution exposes only these six types.
_DEVICE_REGISTRY.update({
    AGGREGATED_LOAD_DEVICE_TYPE: _registry_entry(
        AggregatedVariableLoad, _build_no_parameter_vector, parameter_names=(),
        reports_frequency=False, accepts_station_secondary_p_control=True,
    ),
    BUS_FAULT_DEVICE_TYPE: _registry_entry(
        BusFault, lambda raw, wbase, code: _build_type40_parameter_vector(raw),
        parameter_names=_TYPE40_PARAMETER_NAMES, reports_frequency=False,
    ),
})


def validate_device_parameters(
    type_code: int,
    parameters: dict[str, float],
    wbase: float,
    *,
    where: str | None = None,
) -> None:
    """Validate a device's ``Type`` and its ``Para`` mapping, the latter through
    its model's real parameter builder. ``where`` names the device entry
    (``grid.json.Device[1]``); messages point at its ``.Type`` or ``.Para``."""

    type_code = int(type_code)
    para_where = None if where is None else f"{where}.Para"
    if type_code == 90:
        # The infinite-bus marker takes no parameters.
        _reject_unknown_parameters(parameters, type_code, where=para_where)
        return
    entry = _DEVICE_REGISTRY.get(type_code)
    if entry is None:
        raise ValueError(f"{where or 'Device'}.Type uses unsupported device type {type_code}.")
    try:
        entry.parameter_builder(dict(parameters), float(wbase), type_code)
    except ValueError as exc:
        if para_where is None or str(exc).startswith(para_where):
            raise
        raise ValueError(f"{para_where}: {exc}") from exc


def device_parameter_names(type_code: int) -> tuple[str, ...]:
    """Return every named ``Para`` key accepted by one device type."""

    entry = _DEVICE_REGISTRY.get(int(type_code))
    if entry is None:
        return ()
    return entry.parameter_names


def _declared_commands(device_class: type | None, type_code: int) -> tuple[str, ...]:
    # Devices outside the contract declare no commands.
    spec = getattr(device_class, "SPECS", {}).get(int(type_code))
    return () if spec is None else spec.commands


def reject_undeclared_commands(where: str, declared: tuple[str, ...], names: Iterable[str]) -> None:
    """The one rule for every source of device commands: a command sets only
    fields its device type declares in ``commands``."""
    undeclared = [name for name in names if name not in declared]
    if undeclared:
        raise ValueError(
            f"{where} does not accept command field(s) {', '.join(undeclared)}; "
            f"it declares {', '.join(declared) or 'no commands'}."
        )


def _install_registry(registry: dict[int, DeviceRegistryEntry]) -> None:
    """Check every entry and publish its capabilities; a failed check changes nothing.

    Station secondary control and the dispatch allocation write ``p_ref`` and
    the reactive channel of ``reactive_dispatch_mode``, and station secondary
    control ``enable``/``curtailment`` when it blocks a device whose report
    went stale, so a type either controls declares those it writes.
    """
    for type_code, entry in registry.items():
        capabilities = entry.capabilities
        controls = station_controls(capabilities)
        if controls:
            reactive = {ReactiveDispatchMode.Q: ("q_ref",), ReactiveDispatchMode.VOLTAGE: ("v_ref",)}.get(
                capabilities.reactive_dispatch_mode, ()
            )
            reject_undeclared_commands(
                f"Device type {type_code} accepts {' and '.join(controls)} but",
                _declared_commands(entry.device_class, type_code),
                (
                    "p_ref",
                    *reactive,
                    *(("enable", "curtailment") if capabilities.accepts_station_secondary_p_control else ()),
                ),
            )
    register_device_capabilities({type_code: entry.capabilities for type_code, entry in registry.items()})


_install_registry(_DEVICE_REGISTRY)


def register_device_type(
    type_code: int,
    device_class: type,
    parameter_builder: ParameterBuilder,
    *,
    parameter_names: tuple[str, ...],
    reactive_dispatch_mode: ReactiveDispatchMode = ReactiveDispatchMode.NONE,
    reports_frequency: bool = True,
    accepts_station_secondary_p_control: bool = False,
    accepts_dispatch: bool = False,
) -> None:
    """Register a device type defined outside this package.

    ``device_class`` is the block ``build_model`` creates for a ``Device``
    entry of this ``Type`` (for example a ``pycpsim.devices.ContractDevice``
    with its ``DeviceSpec``). ``parameter_builder(raw, wbase, type_code)``
    turns the entry's ``Para`` mapping into the block's parameter vector, and
    ``parameter_names`` lists the ``Para`` keys the type accepts. Validation,
    running and recording then treat the type like a built-in one.

    A class with ``control_enabled = True`` is a node of the information
    layer. ``reports_frequency`` says whether its reports carry a frequency,
    ``accepts_station_secondary_p_control`` whether station secondary control
    may write its ``p_ref``, ``reactive_dispatch_mode`` which reactive
    command that control adjusts alongside, and ``accepts_dispatch`` whether
    dispatch AGC/AVC counts its rating (``Device.S_rated``) and shares out its
    targets to it.
    """

    type_code = int(type_code)
    if type_code in _DEVICE_REGISTRY or type_code == 90:
        raise ValueError(f"Device type {type_code} is already registered.")
    entry = _registry_entry(
        device_class,
        parameter_builder,
        parameter_names=tuple(parameter_names),
        reactive_dispatch_mode=reactive_dispatch_mode,
        reports_frequency=reports_frequency,
        accepts_station_secondary_p_control=accepts_station_secondary_p_control,
        accepts_dispatch=accepts_dispatch,
    )
    _install_registry({**_DEVICE_REGISTRY, type_code: entry})
    _DEVICE_REGISTRY[type_code] = entry


def device_type_codes() -> frozenset[int]:
    """Device type codes that build_model instantiates as dynamic devices."""
    return frozenset(_DEVICE_REGISTRY)


def frequency_state_type_codes() -> frozenset[int]:
    """Device type codes with a physical frequency state ``w``.

    Read from each registered type's ``DeviceSpec.has_frequency_state``, so a
    newly registered device type is covered without editing type lists.
    """
    return frozenset(
        code for code, entry in _DEVICE_REGISTRY.items() if entry.device_class.spec_for(code).has_frequency_state
    )


def command_names_for_type(type_code: int) -> tuple[str, ...]:
    """Commands accepted by the registered type's device contract."""
    entry = _DEVICE_REGISTRY.get(int(type_code))
    return _declared_commands(None if entry is None else entry.device_class, type_code)


def _carried_port_power_parts(type_code: int) -> tuple[bool, bool]:
    entry = _DEVICE_REGISTRY.get(type_code)
    if entry is None:
        return (True, True)
    carries_p, carries_q = getattr(entry.device_class, "carries_port_power", (True, True))
    return bool(carries_p), bool(carries_q)


def carried_port_power(devices: Iterable[DeviceSpec]) -> tuple[bool, bool]:
    carries_p = carries_q = False
    for device in devices:
        device_p, device_q = _carried_port_power_parts(device.type_code)
        carries_p = carries_p or device_p
        carries_q = carries_q or device_q
    return carries_p, carries_q


def device_power_sources(case: CPPSCase) -> dict[int, tuple[float, float]]:
    bus_types = {bus.bus_no: bus.bus_type for bus in case.buses}
    generation: dict[int, tuple[float, float]] = {}
    for device in case.devices:
        bus_no = device.bus_no[0]
        bus_type = bus_types[bus_no]
        where = f"Device on bus {bus_no} (Type {device.type_code})"
        carries_p, carries_q = _carried_port_power_parts(device.type_code)
        for name, value, carried in (("P", device.p, carries_p), ("Q", device.q, carries_q)):
            if value is not None and not carried:
                raise ValueError(f"{where}: this device type injects no {'active' if name == 'P' else 'reactive'} power; remove {name}.")
        if bus_type == 1:
            if device.p is not None or device.q is not None:
                raise ValueError(f"{where}: the power flow sets the slack bus's power; remove P and Q.")
            continue
        if bus_type == 2 and device.q is not None:
            raise ValueError(f"{where}: the power flow sets a PV bus's reactive power; remove Q.")
        if carries_p and device.p is None:
            raise ValueError(f"{where}: a device on a {'PV' if bus_type == 2 else 'PQ'} bus needs P.")
        if bus_type == 3 and carries_q and device.q is None:
            raise ValueError(f"{where}: a device on a PQ bus needs Q.")
        p_sum, q_sum = generation.get(bus_no, (0.0, 0.0))
        generation[bus_no] = (p_sum if device.p is None else p_sum + device.p, q_sum if device.q is None else q_sum + device.q)
    return generation


def _forms_reference(type_code: int) -> bool:
    """Whether the device class registered for this type can form the slack reference."""
    entry = _DEVICE_REGISTRY.get(type_code)
    return entry is not None and issubclass(entry.device_class, ReferenceForming)


@dataclass(frozen=True)
class PvBusSolvedAsPq:
    """A PV bus the power flow solved as PQ because nothing on it injects reactive power."""

    bus_no: int
    set_voltage: float
    solved_voltage: float
    device_types: tuple[int, ...]

    @property
    def message(self) -> str:
        if self.device_types:
            hosted = "only " + ", ".join(f"Type {code}" for code in self.device_types)
        else:
            hosted = "no device"
        return (
            f"Bus {self.bus_no} is BusType=2 (PV) but nothing on it injects reactive power ({hosted}), "
            "so the power flow solves it as PQ with no reactive injection: its voltage is "
            f"{self.solved_voltage:.6g} pu instead of the set point {self.set_voltage:.6g} pu. Add the "
            "device that holds this voltage, or set BusType=3 (PQ)."
        )


def find_pv_buses_solved_as_pq(
    case: CPPSCase,
    power_flow: dict[int, PowerFlowBusResult],
) -> tuple[PvBusSolvedAsPq, ...]:
    """PV buses whose voltage set point the power flow dropped.

    A PV bus (``BusType = 2``) without a reactive carrier on it
    (carried_port_power) is solved as PQ with no reactive injection, so
    the set point is not held. build_model warns about each returned bus; validate_case
    reports them as warnings.
    """
    devices_by_bus = case.devices_by_bus
    findings: list[PvBusSolvedAsPq] = []
    for bus in sorted(case.buses, key=lambda item: item.bus_no):
        _effective_type, missing_reactive_carrier = resolved_bus_type(
            bus.bus_no, bus.bus_type, devices_by_bus
        )
        if not missing_reactive_carrier:
            continue
        hosted = devices_by_bus.get(bus.bus_no, tuple())
        result = power_flow[bus.bus_no]
        findings.append(
            PvBusSolvedAsPq(
                bus_no=bus.bus_no,
                set_voltage=float(bus.voltage),
                solved_voltage=float(result.voltage_mag),
                device_types=tuple(device.type_code for device in hosted),
            )
        )
    return tuple(findings)


BoundaryKind = Literal["explicit", "forming", "implicit"]


@dataclass(frozen=True)
class GridBoundaryResolution:
    """One authoritative classification of the case's slack boundary."""

    kind: BoundaryKind
    slack_bus_no: int
    reference_device_bus_no: int | None
    notice: str | None = None


def _implicit_boundary_notice(slack_bus_no: int, hosted) -> str:
    forming = ", ".join(
        str(code) for code in sorted(_DEVICE_REGISTRY) if _forms_reference(code)
    )
    dynamic = next(
        (device for device in hosted if device.type_code in _DEVICE_REGISTRY),
        None,
    )
    if dynamic is not None:
        return (
            f"Slack bus {slack_bus_no} hosts a dynamic device (Type {dynamic.type_code}) that is not "
            "reference-forming and the case has no Type 90 device, so the boundary falls back to an "
            "implicit infinite bus and the device's slack-bus injection is dropped by the network solve "
            "(the machine dangles against a stiff source). Use an explicit Type 90 device, move the "
            f"device off the slack bus, or use a reference-forming device (Type {forming})."
        )
    if hosted:
        hosted_text = "only " + ", ".join(
            f"Type {device.type_code}" for device in hosted
        )
    else:
        hosted_text = "no device"
    return (
        f"Slack bus {slack_bus_no} (BusType=1) hosts no reference-forming device ({hosted_text}) and "
        "the case has no Type 90 device, so build_model holds the bus at its power-flow voltage as an "
        "implicit stiff infinite bus. Declare the boundary with an explicit Type 90 device on bus "
        f"{slack_bus_no}, or place a reference-forming device (Type {forming}) on it."
    )


def resolve_grid_boundary(
    case: CPPSCase,
    slack_bus_no: int | None = None,
) -> GridBoundaryResolution:
    """Resolve the explicit, device-forming, or implicit slack boundary once."""
    slack_device = [
        device for device in case.devices if device.type_code == 90
    ]
    if slack_device:
        if len(slack_device) != 1:
            raise ValueError("The current implementation expects at most one Type 90 infinite bus.")
        if len(slack_device[0].bus_no) != 1:
            raise ValueError("Type 90 infinite bus must be attached to exactly one bus.")
        explicit_bus_no = int(slack_device[0].bus_no[0])
        bus = case.bus_by_number.get(explicit_bus_no)
        if bus is None or bus.bus_type != 1:
            bus_type = "absent from the Bus table" if bus is None else f"BusType={bus.bus_type}"
            raise ValueError(
                f"Type 90 infinite bus is on bus {explicit_bus_no} ({bus_type}), but it must sit on the "
                "power-flow slack bus: set BusType=1 on that bus and BusType=2 or 3 on the others."
            )
        return GridBoundaryResolution("explicit", explicit_bus_no, None)

    if slack_bus_no is None:
        slack_buses = [bus.bus_no for bus in case.buses if bus.bus_type == 1]
        if len(slack_buses) != 1:
            raise ValueError(
                "A classic AC system must define exactly one slack bus via BusType=1 "
                "when no Type 90 infinite bus exists."
            )
        slack_bus_no = int(slack_buses[0])
    else:
        slack_bus_no = int(slack_bus_no)

    hosted = case.device_at_bus(slack_bus_no)
    if any(_forms_reference(device.type_code) for device in hosted):
        return GridBoundaryResolution("forming", slack_bus_no, slack_bus_no)
    return GridBoundaryResolution(
        "implicit",
        slack_bus_no,
        None,
        _implicit_boundary_notice(slack_bus_no, hosted),
    )


@dataclass(frozen=True)
class DynamicDeviceNode:
    bus_no: int
    type_code: int
    block: object
    # ``Device.S_rated``, system per unit; None if not written.
    s_rated: float | None = None

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(f"bus{self.bus_no}.type{self.type_code}.{name}" for name in self.block.signal_list()[0])

    @property
    def control_enabled(self) -> bool:
        return bool(getattr(self.block, "control_enabled", False))

    @property
    def default_command(self) -> DeviceCommand | None:
        if not self.control_enabled:
            return None
        return getattr(self.block, "device_command")


@dataclass
class PowerSystemModel:
    case: CPPSCase
    power_flow: dict[int, PowerFlowBusResult]
    boundary: SlackVoltageProvider
    network: ACNetworkSolver
    devices: tuple[DynamicDeviceNode, ...]
    # PHYSICAL slack bus (power-flow reference). Not necessarily the network
    # solver's slack: under the internal-EMF decomposition network.slack_bus_no
    # is the virtual node B' and this physical bus is an ordinary unknown --
    # do not use this to index network.unknown_buses.
    slack_bus_no: int
    reference_device_bus_no: int | None
    # When a forming device (SG or GFM) forms the slack via the internal-EMF
    # decomposition, this is the virtual internal node B' that becomes the
    # network slack (the physical terminal bus reference_device_bus_no is a normal
    # unknown). None for the infinite-bus boundary. See build_model.
    reference_internal_bus_no: int | None
    initial_bus_voltages_ab: dict[int, np.ndarray]
    initial_branch_currents_ab: BranchValueSequence
    initial_branch_voltages_ab: BranchValueSequence
    initial_branch_history_currents_ab: BranchValueSequence
    initial_branch_history_voltages_ab: BranchValueSequence
    # Effective discretisation theta this model was built with (build_model
    # resolves explicit kwarg > case Advance.DiscretizationTheta > 0.5,
    # validates it, and always fills this in). Diagnostics read
    # it from here; None only for models constructed outside build_model, in
    # which case readers fall back to a device block (see runner._model_theta).
    theta: float | None = None

    @property
    def ts(self) -> float:
        return self.case.basic.ts

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(name for device in self.devices for name in device.state_names)

    @property
    def controllable_devices(self) -> tuple[DynamicDeviceNode, ...]:
        return tuple(device for device in self.devices if device.control_enabled)

    @property
    def direct_commands(self) -> dict[int, DeviceCommand]:
        return {
            device.bus_no: device.default_command
            for device in self.controllable_devices
            if device.default_command is not None
        }

    def reset(self) -> None:
        self.boundary.setup()
        self.boundary.reset()
        self.network._successful_solves = 0
        for device in self.devices:
            device.block.setup()
            device.block.reset()
        for branch, current, voltage in zip(
            self.network.branches,
            self.initial_branch_history_currents_ab,
            self.initial_branch_history_voltages_ab,
            strict=True,
        ):
            branch.reset(current, voltage)
        for c_shunt in self.network.c_shunts:
            c_shunt.reset_to_seed()


def build_model(
    case: CPPSCase,
    *,
    theta: float | None = None,
) -> PowerSystemModel:
    if theta is None:
        theta = case.advance.discretization_theta
    # One validation point for every consumer of theta (device blocks, RL
    # branches, the dynamic C-shunt companion): the
    # linearized-implicit theta method is only meaningful on [0.5, 1.0]
    # (0.5 = trapezoidal, > 0.5 adds numerical damping, 1.0 = backward Euler).
    theta = validate_theta(theta)
    power_flow = solve_power_flow(case)
    boundary_resolution = resolve_grid_boundary(case)
    slack_bus_no = boundary_resolution.slack_bus_no
    # A PV bus without a reactive source loses its set point. Warn
    # (validate_case reports these warnings) and keep the case as given.
    for demoted in find_pv_buses_solved_as_pq(case, power_flow):
        warnings.warn(demoted.message, RuntimeWarning, stacklevel=2)
    boundary_pf = power_flow[slack_bus_no]
    bus_spec_by_no = {bus.bus_no: bus for bus in case.buses}

    devices: list[DynamicDeviceNode] = []
    for device in case.devices:
        if len(device.bus_no) != 1:
            raise ValueError("Only one-port AC devices are supported in this implementation.")
        bus_no = device.bus_no[0]
        pf = power_flow[bus_no]
        bus_spec = bus_spec_by_no[bus_no]
        # The bus's static load (PLi/QLi) is stamped into the network as a shunt
        # by _passive_load_shunts, so the device equilibrium must carry only the
        # generator's own power: subtract the local load from the net bus power
        # (SimplusGT Load2SelfBranch does the same "UpdatePowerFlow" step; the
        # port originally stamped the shunt but kept the un-split net power,
        # double-counting device-bus loads and leaving every seeded state off
        # the assembled network's true equilibrium by exactly the load current).
        pf_vector = np.array(
            [
                pf.p_load_convention - bus_spec.p_l,
                pf.q_load_convention - bus_spec.q_l,
                pf.voltage_mag,
                pf.angle_rad,
                pf.omega,
            ],
            dtype=float,
        )
        if device.type_code == 90:
            continue
        registry_entry = _DEVICE_REGISTRY.get(device.type_code)
        if registry_entry is None:
            raise ValueError(f"Unsupported device type: {device.type_code}")
        device_cls = registry_entry.device_class
        build_parameters = registry_entry.parameter_builder
        block = device_cls(
            bus_no=bus_no,
            ts=case.basic.ts,
            para=build_parameters(device.parameters, case.basic.wbase, device.type_code),
            power_flow=pf_vector,
            device_type=device.type_code,
        )
        devices.append(
            DynamicDeviceNode(bus_no=bus_no, type_code=device.type_code, block=block, s_rated=device.s_rated)
        )

    # The runner keys device source currents and conductances by bus number; a
    # second dynamic device on the same bus would silently overwrite the
    # first's injection instead of summing with it.
    seen_device_buses: set[int] = set()
    for model_device in devices:
        if model_device.bus_no in seen_device_buses:
            raise ValueError(
                f"Bus {model_device.bus_no} carries more than one dynamic device; the solver "
                "supports at most one dynamic device per bus (injections are keyed by bus)."
            )
        seen_device_buses.add(model_device.bus_no)

    for model_device in devices:
        # theta damps the linearized-implicit state discretisation (0.5 = trapezoidal,
        # unchanged; >0.5 adds numerical damping). It only rescales precomputed
        # discretisation gains, so the per-step physics kernel is theta-agnostic.
        model_device.block.theta = float(theta)
        model_device.block.setup()
        model_device.block.reset()

    # Reference resolution is capability-based: any voltage-forming device
    # (ReferenceForming) sitting on the slack bus becomes the dynamic reference.
    # Without one, and without Type 90, the slack bus falls back to an implicit
    # infinite bus. The same resolution drives this choice and its warning.
    if boundary_resolution.notice is not None:
        warnings.warn(boundary_resolution.notice, RuntimeWarning, stacklevel=2)
    reference_device_bus_no = boundary_resolution.reference_device_bus_no

    # The network slack node and (for the internal-EMF decomposition) the virtual
    # internal node B'. For the infinite bus the network slack stays the physical
    # slack bus; for a device-formed slack (SG or GFM) the network slack becomes
    # B' and the terminal bus is demoted to an ordinary unknown.
    network_slack_bus_no = slack_bus_no
    reference_internal_bus_no: int | None = None
    emf_seed: tuple[complex, float, float, float] | None = None
    if reference_device_bus_no is None:
        # Stiff boundary held at the slack bus's power-flow voltage: an explicit
        # Type 90 device, or the implicit fallback described above.
        boundary: SlackVoltageProvider = InfiniteBusAc(
            ts=case.basic.ts,
            power_flow=np.array(
                [
                    boundary_pf.p_load_convention,
                    boundary_pf.q_load_convention,
                    boundary_pf.voltage_mag,
                    boundary_pf.angle_rad,
                    boundary_pf.omega,
                ],
                dtype=float,
            ),
        )
    else:
        reference_device = next(
            (model_device for model_device in devices if model_device.bus_no == reference_device_bus_no),
            None,
        )
        if reference_device is None:
            raise ValueError(f"Reference device at bus {reference_device_bus_no} was not instantiated.")
        if hasattr(reference_device.block, "emf_decomposition"):
            # Internal-EMF decomposition: the forming device imposes a
            # current-independent internal voltage E on a virtual internal node B'
            # (the network slack), coupled to the terminal bus through its internal
            # impedance as a real branch. SG (Type 1): EMF behind the stator
            # impedance; GFM (Type 21): the LC-filter capacitor voltage
            # behind the connection impedance r_c + jw*lc. Every built-in forming
            # device provides emf_decomposition; the else-branch below (quasi-source
            # directly at the terminal bus) is kept only as a fallback for a
            # hypothetical ReferenceForming device without a decomposition.
            e0_global, _r, _l, _x = reference_device.block.emf_decomposition(case.basic.wbase)
            reference_internal_bus_no = INTERNAL_EMF_BUS_OFFSET + reference_device_bus_no
            network_slack_bus_no = reference_internal_bus_no
            emf_seed = (e0_global, _r, _l, _x)
            boundary = DeviceReferenceBoundary(
                device=reference_device.block,
                initial_voltage_mag=float(np.abs(e0_global)),
            )
        else:
            boundary = DeviceReferenceBoundary(
                device=reference_device.block,
                initial_voltage_mag=boundary_pf.voltage_mag,
            )

    initial_bus_voltages_complex = {
        bus_no: result.voltage_mag * np.exp(1j * result.angle_rad) for bus_no, result in power_flow.items()
    }
    if emf_seed is not None:
        initial_bus_voltages_complex[reference_internal_bus_no] = emf_seed[0]
    initial_bus_voltages_ab = {
        bus_no: complex_to_alphabeta(voltage) for bus_no, voltage in initial_bus_voltages_complex.items()
    }

    branches: list[DiscreteRLBranch] = []
    shunts: list[StaticBusShunt] = []
    c_shunt_specs: list[tuple[int, float]] = []
    initial_branch_currents_ab: list[np.ndarray] = []
    initial_branch_voltages_ab: list[np.ndarray] = []
    initial_branch_history_currents_ab: list[np.ndarray] = []
    initial_branch_history_voltages_ab: list[np.ndarray] = []
    # Companion history = the state one step before the t=0 seed on the steady
    # orbit: one carrier step back (the alpha-beta vector rotates at wbase).
    history_rotation = np.exp(-1j * case.basic.wbase * case.basic.ts)
    for line in case.lines:
        if line.from_bus == line.to_bus:
            shunt, capacitive_b = _self_branch_shunt_split(line)
            if shunt is not None:
                shunts.append(shunt)
            if capacitive_b > 0.0:
                c_shunt_specs.append((line.from_bus, capacitive_b))
            continue
        branch = DiscreteRLBranch(
            from_bus=line.from_bus,
            to_bus=line.to_bus,
            resistance=line.r,
            inductance=line.x / case.basic.wbase,
            ts=case.basic.ts,
            tap_ratio=float(line.turns_ratio),
            theta=theta,
        )
        current_ab = initial_branch_current_ab(
            initial_bus_voltages_complex[line.from_bus],
            initial_bus_voltages_complex[line.to_bus],
            line.r,
            line.x,
            tap_ratio=float(line.turns_ratio),
        )
        voltage_ab = initial_branch_voltage_ab(
            initial_bus_voltages_complex[line.from_bus],
            initial_bus_voltages_complex[line.to_bus],
            tap_ratio=float(line.turns_ratio),
        )
        history_current_ab = complex_to_alphabeta(alphabeta_to_complex(current_ab) * history_rotation)
        history_voltage_ab = complex_to_alphabeta(alphabeta_to_complex(voltage_ab) * history_rotation)
        branch.reset(history_current_ab, history_voltage_ab)
        initial_branch_currents_ab.append(current_ab)
        initial_branch_voltages_ab.append(voltage_ab)
        initial_branch_history_currents_ab.append(history_current_ab)
        initial_branch_history_voltages_ab.append(history_voltage_ab)
        branches.append(branch)
        terminal_statics, terminal_c_specs = _line_terminal_shunts(line)
        shunts.extend(terminal_statics)
        c_shunt_specs.extend(terminal_c_specs)
    shunts.extend(_passive_load_shunts(case.buses, power_flow))

    c_shunts: list[DiscreteCShuntBranch] = []
    for shunt_bus_no, susceptance in c_shunt_specs:
        c_shunt = DiscreteCShuntBranch(
            bus_no=shunt_bus_no,
            capacitance=susceptance / case.basic.wbase,
            ts=case.basic.ts,
            theta=theta,
        )
        # Seed the companion history on the CONTINUOUS steady orbit, like the RL
        # branches. Neither seed is the exact fixed orbit of the discrete
        # recurrence -- the exact discrete admittance is Gc(z-1)/(z+carry), off
        # jwC by (wh)^2/12 at theta=0.5 (first order in (theta-0.5)wh above it)
        # -- consistent with RL-branch practice.
        seed_voltage_complex = initial_bus_voltages_complex[shunt_bus_no] * history_rotation
        seed_current_complex = 1j * case.basic.wbase * c_shunt.capacitance * seed_voltage_complex
        c_shunt.set_seed(
            complex_to_alphabeta(seed_current_complex),
            complex_to_alphabeta(seed_voltage_complex),
        )
        c_shunts.append(c_shunt)

    bus_numbers = case.bus_numbers()
    if emf_seed is not None:
        # Internal-EMF branch B' -> B: the forming device's internal impedance (SG
        # stator / GFM connection branch) as a real network branch, so the terminal
        # current is solved implicitly (no delayed loop).
        e0_global, r_stator, l_stator, x_stator = emf_seed
        internal_branch = DiscreteRLBranch(
            from_bus=reference_internal_bus_no,
            to_bus=reference_device_bus_no,
            resistance=r_stator,
            inductance=l_stator,
            ts=case.basic.ts,
            tap_ratio=1.0,
            theta=theta,
        )
        current_ab = initial_branch_current_ab(
            initial_bus_voltages_complex[reference_internal_bus_no],
            initial_bus_voltages_complex[reference_device_bus_no],
            r_stator,
            x_stator,
        )
        voltage_ab = initial_branch_voltage_ab(
            initial_bus_voltages_complex[reference_internal_bus_no],
            initial_bus_voltages_complex[reference_device_bus_no],
        )
        history_current_ab = complex_to_alphabeta(alphabeta_to_complex(current_ab) * history_rotation)
        history_voltage_ab = complex_to_alphabeta(alphabeta_to_complex(voltage_ab) * history_rotation)
        internal_branch.reset(history_current_ab, history_voltage_ab)
        initial_branch_currents_ab.append(current_ab)
        initial_branch_voltages_ab.append(voltage_ab)
        initial_branch_history_currents_ab.append(history_current_ab)
        initial_branch_history_voltages_ab.append(history_voltage_ab)
        branches.append(internal_branch)
        if reference_internal_bus_no in bus_numbers:
            raise ValueError(
                f"Virtual internal bus B'={reference_internal_bus_no} collides with a real "
                f"bus number; keep case bus numbers below {INTERNAL_EMF_BUS_OFFSET}."
            )
        bus_numbers = tuple(bus_numbers) + (reference_internal_bus_no,)

    network = ACNetworkSolver(
        bus_numbers=bus_numbers,
        slack_bus_no=network_slack_bus_no,
        branches=tuple(branches),
        shunts=tuple(shunts),
        c_shunts=tuple(c_shunts),
    )
    if emf_seed is not None:
        # The decomposed forming device's terminal bus injection is skipped in the
        # solve so it is not double-counted alongside its internal-EMF slack + internal branch.
        network.reference_skip_bus_no = reference_device_bus_no

    return PowerSystemModel(
        case=case,
        power_flow=power_flow,
        boundary=boundary,
        network=network,
        devices=tuple(devices),
        slack_bus_no=slack_bus_no,
        reference_device_bus_no=reference_device_bus_no,
        reference_internal_bus_no=reference_internal_bus_no,
        initial_bus_voltages_ab=initial_bus_voltages_ab,
        initial_branch_currents_ab=BranchValueSequence(branches, initial_branch_currents_ab),
        initial_branch_voltages_ab=BranchValueSequence(branches, initial_branch_voltages_ab),
        initial_branch_history_currents_ab=BranchValueSequence(branches, initial_branch_history_currents_ab),
        initial_branch_history_voltages_ab=BranchValueSequence(branches, initial_branch_history_voltages_ab),
        theta=theta,
    )


def _self_branch_shunt_split(line: LineSpec) -> tuple[StaticBusShunt | None, float]:
    """Split a self-loop line into (static shunt, capacitive susceptance b > 0).

    The capacitive part (``wC``) is peeled off for the dynamic C companion
    (:class:`DiscreteCShuntBranch`) -- stamping it as a static ``jw0C`` admittance
    drops the ``C dv/dt`` term and is numerically unstable in a narrow wC band
    (see the DiscreteCShuntBranch docstring). Conductance, any series-impedance
    admittance and a NEGATIVE (inductive) susceptance keep the static stamp.
    """
    if not np.isfinite(float(line.b)):
        raise ValueError(
            f"Self-loop shunt at bus {line.from_bus} has a non-finite susceptance b={line.b!r}; "
            "a NaN/Inf here would reach the network matrix factorization."
        )
    capacitive_b = float(line.b) if float(line.b) > 0.0 else 0.0
    admittance = complex(float(line.g), float(line.b) - capacitive_b)
    impedance = complex(float(line.r), float(line.x))
    if impedance != 0.0 and np.isfinite(impedance.real) and np.isfinite(impedance.imag):
        admittance += 1.0 / impedance
    if admittance == 0.0:
        return None, capacitive_b
    return (
        StaticBusShunt(
            bus_no=line.from_bus,
            conductance=float(np.real(admittance)),
            susceptance=float(np.imag(admittance)),
        ),
        capacitive_b,
    )


def _line_terminal_shunts(line: LineSpec) -> tuple[tuple[StaticBusShunt, ...], tuple[tuple[int, float], ...]]:
    """Pi-model terminal shunts, split into static stamps and dynamic C specs.

    Returns ``(static_shunts, c_specs)`` where each c_spec is ``(bus_no, b)``
    with ``b > 0`` the capacitive half-charging susceptance at that terminal
    (tap-scaled on the from side), destined for a :class:`DiscreteCShuntBranch`.
    """
    tap_ratio = float(line.turns_ratio)
    if tap_ratio <= 0.0:
        raise ValueError(f"Line {line.from_bus}->{line.to_bus} must define a positive tap ratio.")

    half_b = 0.5 * float(line.b)
    if not np.isfinite(half_b):
        raise ValueError(
            f"Line {line.from_bus}->{line.to_bus} has a non-finite charging susceptance b={line.b!r}; "
            "a NaN/Inf here would reach the network matrix factorization."
        )
    capacitive = half_b > 0.0
    static_b = 0.0 if capacitive else half_b
    shunt_admittance = complex(0.5 * float(line.g), static_b)

    statics: list[StaticBusShunt] = []
    if shunt_admittance != 0.0:
        from_admittance = shunt_admittance / (tap_ratio**2)
        statics = [
            StaticBusShunt(
                bus_no=line.from_bus,
                conductance=float(np.real(from_admittance)),
                susceptance=float(np.imag(from_admittance)),
            ),
            StaticBusShunt(
                bus_no=line.to_bus,
                conductance=float(np.real(shunt_admittance)),
                susceptance=float(np.imag(shunt_admittance)),
            ),
        ]
    c_specs: tuple[tuple[int, float], ...] = ()
    if capacitive:
        c_specs = (
            (line.from_bus, half_b / (tap_ratio**2)),
            (line.to_bus, half_b),
        )
    return tuple(statics), c_specs


def _passive_load_shunts(
    buses: tuple[BusSpec, ...],
    power_flow: dict[int, PowerFlowBusResult],
) -> tuple[StaticBusShunt, ...]:
    shunts: list[StaticBusShunt] = []
    for bus in buses:
        if bus.p_l < 0.0:
            raise ValueError(f"Passive load at bus {bus.bus_no} cannot have negative active power.")
        if bus.p_l == 0.0 and bus.q_l == 0.0:
            continue
        voltage_mag = float(power_flow[bus.bus_no].voltage_mag)
        if voltage_mag <= 0.0:
            raise ValueError(f"Power flow returned a non-positive voltage magnitude at bus {bus.bus_no}.")
        v_sq = voltage_mag**2
        shunts.append(
            StaticBusShunt(
                bus_no=bus.bus_no,
                conductance=float(bus.p_l / v_sq),
                susceptance=float(-bus.q_l / v_sq),
            )
        )
    return tuple(shunts)
