"""Dispatch AGC/AVC (``DispatchControlConfig``) and a station's share-out of
the targets it receives.

On each of its command rounds a dispatch node turns the latest reports of
its stations into station targets (``DispatchController``); each station
shares its target out to its devices on its own command rounds
(``StationTargetAllocator``), before its secondary control.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from pycpsim.data.case import DeviceNodeSpec, ResolvedInformationTopology
from pycpsim.device_types import ReactiveDispatchMode, device_capabilities_for_type
from pycpsim.models.base import DeviceCommand
from pycpsim.simulation.information_runtime import DeviceReport, StationReport, StationTarget
from pycpsim.simulation.scenario import DispatchControlConfig
from pycpsim.simulation.station_secondary import (
    StationSecondaryDeviceMaps,
    _clamp,
    _deadband,
    limit_device_value,
    ramp_device_value,
    reference_frequency_hz,
    report_is_fresh,
)


@dataclass(frozen=True)
class StationTargetAllocationInputs:
    station_id: str
    base_command_map: dict[str, DeviceCommand]
    station_target: StationTarget | None
    device_reports: dict[str, DeviceReport]
    current_time: float
    current_step: int
    max_report_age_steps: int


@dataclass(frozen=True)
class _StationDispatchState:
    station_id: str
    # It has a device report.
    healthy: bool
    available_p_capacity: float
    available_q_capacity: float
    total_p: float
    total_q: float
    frequency_hz: float
    voltage_pu: float


@dataclass(frozen=True)
class _DeviceTargetSample:
    device_id: str
    node: DeviceNodeSpec
    command: DeviceCommand
    p_base: float


def validate_dispatch_station_keys(topology: ResolvedInformationTopology, config: DispatchControlConfig) -> None:
    """Reject a key of a station map of ``control.dispatch`` that is neither a
    station of the information topology nor "default"."""
    known = {station.node_id for station in topology.station_nodes} | {"default"}
    for name, values in (
        ("station_participation_factors", config.station_participation_factors),
        ("station_p_limits", config.station_p_limits),
        ("station_q_limits", config.station_q_limits),
        ("station_ramp_limits", config.station_ramp_limits),
    ):
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(
                f"control.dispatch.{name} names {unknown}, which are not stations of the information "
                f"topology; use a station id ({', '.join(sorted(known - {'default'}))}) or \"default\"."
            )


class DispatchController:
    """Dispatch AGC/AVC (``DispatchControlConfig``) over the healthy stations.

    ``nominal_hz`` is the case's nominal frequency, the frequency reference
    when ``config.f_ref_hz`` is None; ``period_s`` is the dispatch command
    period, over which a station's ramp rate bounds the change of its targets;
    ``voltage_stations`` are the stations dominated by voltage-controlled
    devices, which receive ``v_ref_pu`` instead of a Q target.
    """

    def __init__(
        self,
        topology: ResolvedInformationTopology,
        config: DispatchControlConfig,
        *,
        nominal_hz: float,
        period_s: float,
        voltage_stations: frozenset[str],
    ) -> None:
        self.topology = topology
        self.config = config
        self._f_ref_hz = reference_frequency_hz(config.f_ref_hz, nominal_hz)
        self._period_s = float(period_s)
        self._station_ids_by_dispatch = dict(topology.stations_by_dispatch)
        self._voltage_stations = voltage_stations

    def apply(self, dispatch_id: str, station_reports: dict[str, StationReport]) -> dict[str, StationTarget]:
        """Targets for the stations of ``dispatch_id``, from the dispatch-side
        view of every station's latest report.

        P_ref = P_sch + agc_gain*db(f_ref - f_sys) and Q_ref = Q_sch +
        avc_gain*db(V_ref - V_sys), the schedules defaulting to the totals
        P_sys and Q_sys of the healthy stations. The change P_ref - P_sys is
        shared among the healthy stations with P capacity, and Q_ref - Q_sys
        among those that take a Q target, in proportion to their
        participation factors (``_share``); the voltage-controlled stations
        get ``v_ref_pu`` instead of a Q target. Without ``v_ref_pu`` there is
        no AVC term and no voltage reference. An unhealthy station gets no
        target.
        """
        station_ids = self._station_ids_by_dispatch[dispatch_id]
        if not self.config.enabled:
            return {station_id: StationTarget(station_id=station_id) for station_id in station_ids}

        healthy = [
            state for state in (_station_state(station_reports[station_id]) for station_id in station_ids) if state.healthy
        ]
        config = self.config
        f_sys, v_sys = _system_frequency_and_voltage(healthy)
        # Not measured (None): the term does not act.
        frequency_error = 0.0 if f_sys is None else _deadband(self._f_ref_hz - f_sys, config.frequency_deadband_hz)
        voltage_error = (
            0.0
            if v_sys is None or config.v_ref_pu is None
            else _deadband(config.v_ref_pu - v_sys, config.voltage_deadband_pu)
        )
        p_sys = sum(state.total_p for state in healthy)
        q_sys = sum(state.total_q for state in healthy)
        p_schedule = p_sys if config.p_schedule is None else float(config.p_schedule)
        q_schedule = q_sys if config.q_schedule is None else float(config.q_schedule)
        p_ref = p_schedule + config.agc_gain * frequency_error
        q_ref = q_schedule + config.avc_gain * voltage_error

        # A participation factor of 0 leaves a station out of the share-out
        # and the voltage reference; it still counts in the aggregates.
        left_out = {
            state.station_id
            for state in healthy
            if _lookup_station_value(config.station_participation_factors, state.station_id) == 0.0
        }
        voltage = (
            set()
            if config.v_ref_pu is None
            else {
                state.station_id
                for state in healthy
                if state.station_id in self._voltage_stations and state.station_id not in left_out
            }
        )
        q_stations = [state for state in healthy if state.station_id not in self._voltage_stations]
        p_targets = self._share(
            p_ref - p_sys,
            [(state.station_id, state.total_p, state.available_p_capacity) for state in healthy],
            self.config.station_p_limits,
        )
        q_targets = self._share(
            q_ref - q_sys,
            [(state.station_id, state.total_q, state.available_q_capacity) for state in q_stations],
            self.config.station_q_limits,
        )
        return {
            station_id: StationTarget(
                station_id=station_id,
                p_target=p_targets.get(station_id),
                q_target=q_targets.get(station_id),
                v_target=float(self.config.v_ref_pu) if station_id in voltage else None,
            )
            for station_id in station_ids
        }

    def _share(
        self,
        change: float,
        stations: list[tuple[str, float, float]],
        limits: dict[str, tuple[float | None, float | None]],
    ) -> dict[str, float]:
        """Targets of ``stations`` = (station id, present output, capacity) on
        one channel: target = clip(present + lambda * factor, lower, upper),
        with the one lambda that makes the targets change the channel's
        output by ``change``, or bring it as near as the bounds allow.

        A station takes part when it has capacity on the channel and a
        participation factor (its ``station_participation_factors`` entry,
        else its capacity) other than 0. Its bounds are its limits on the
        channel and its ramp rate times the dispatch period around its
        present output. A share a bound cuts off thus goes to the other
        stations in proportion to their factors.
        """
        factors: dict[str, float] = {}
        present: dict[str, float] = {}
        bounds: dict[str, tuple[float, float]] = {}
        for station_id, output, capacity in stations:
            factor = _lookup_station_value(self.config.station_participation_factors, station_id)
            factor = capacity if factor is None else factor
            if capacity == 0.0 or factor == 0.0:
                continue
            factors[station_id] = factor
            present[station_id] = output
            bounds[station_id] = self._bounds(station_id, output, _lookup_station_limit(limits, station_id))
        if not factors:
            return {}
        multiplier = _projection_multiplier(change, present, factors, bounds)
        return {
            station_id: _clamp(present[station_id] + multiplier * factors[station_id], *bounds[station_id])
            for station_id in factors
        }

    def _bounds(self, station_id: str, present: float, limits: tuple[float | None, float | None] | None) -> tuple[float, float]:
        """A station's target range on one channel: its limits and, with a ramp
        rate, at most rate * period from its present output. Limits further
        than one ramp step away are approached by that step."""
        lower, upper = -math.inf, math.inf
        if limits is not None:
            lower = -math.inf if limits[0] is None else float(limits[0])
            upper = math.inf if limits[1] is None else float(limits[1])
        rate = _lookup_station_value(self.config.station_ramp_limits, station_id)
        if rate is not None:
            step = rate * self._period_s
            ramp_lower, ramp_upper = present - step, present + step
            lower, upper = max(lower, ramp_lower), min(upper, ramp_upper)
            if lower > upper:
                lower = upper = ramp_upper if ramp_upper < lower else ramp_lower
        return lower, upper


def _station_state(report: StationReport) -> _StationDispatchState:
    return _StationDispatchState(
        station_id=report.station_id,
        healthy=bool(report.healthy),
        available_p_capacity=float(report.available_p_capacity),
        available_q_capacity=float(report.available_q_capacity),
        total_p=float(report.total_p),
        total_q=float(report.total_q),
        frequency_hz=float(report.frequency_hz),
        voltage_pu=float(math.hypot(*report.station_voltage_ab)),
    )


class StationTargetAllocator:
    """Shares a station's dispatch target out to the devices that accept
    dispatch, by participation factor (``station_secondary_control``'s, else
    their initial P reference) and within their limits and ramp rates."""

    def __init__(self, topology: ResolvedInformationTopology, device_maps: StationSecondaryDeviceMaps) -> None:
        self._device_maps = device_maps
        self._node_by_id = {node.node_id: node for node in topology.device_nodes}
        self._last_commands_by_station: dict[str, dict[str, DeviceCommand]] = {}
        self._last_time_by_station: dict[str, float] = {}

    def apply(self, inputs: StationTargetAllocationInputs) -> dict[str, DeviceCommand]:
        target = inputs.station_target
        if target is None or (target.p_target is None and target.q_target is None and target.v_target is None):
            return dict(inputs.base_command_map)

        result = dict(inputs.base_command_map)
        samples = self._samples(inputs)
        if not samples:
            return result

        p_weights = _device_weights(samples, self._device_maps.participation_factors)
        q_samples = [sample for sample in samples if dispatch_reactive_mode(sample.node) is ReactiveDispatchMode.Q]
        q_weights = _device_weights(q_samples, self._device_maps.participation_factors)
        p_fixed = _fixed_measured_power(
            inputs.device_reports, allocated_device_ids={sample.device_id for sample in samples}, channel="p"
        )
        q_fixed = _fixed_measured_power(
            inputs.device_reports, allocated_device_ids={sample.device_id for sample in q_samples}, channel="q"
        )
        p_dispatch_target = None if target.p_target is None else float(target.p_target) - p_fixed
        q_dispatch_target = None if target.q_target is None else float(target.q_target) - q_fixed
        previous = self._last_commands_by_station.get(inputs.station_id, {})
        previous_time = self._last_time_by_station.get(inputs.station_id)
        dt = max(0.0, inputs.current_time - previous_time) if previous_time is not None else 0.0
        maps = self._device_maps

        for sample in samples:
            device_id = sample.device_id
            p_ref = sample.command.p_ref
            if p_dispatch_target is not None:
                p_ref = p_weights.get(device_id, 0.0) * p_dispatch_target
                p_ref = limit_device_value(maps, "p", device_id, p_ref)
                p_ref = ramp_device_value(maps, "p_ref", device_id, p_ref, previous.get(device_id), dt)
            q_ref = sample.command.q_ref
            v_ref = sample.command.v_ref
            reactive_mode = dispatch_reactive_mode(sample.node)
            if reactive_mode is ReactiveDispatchMode.Q and q_dispatch_target is not None:
                q_ref = q_weights.get(device_id, 0.0) * q_dispatch_target
                q_ref = limit_device_value(maps, "q", device_id, q_ref)
                q_ref = ramp_device_value(maps, "q_ref", device_id, q_ref, previous.get(device_id), dt)
            elif reactive_mode is ReactiveDispatchMode.VOLTAGE and target.v_target is not None:
                v_ref = limit_device_value(maps, "v", device_id, float(target.v_target))
                v_ref = ramp_device_value(maps, "v_ref", device_id, v_ref, previous.get(device_id), dt)
            result[device_id] = replace(sample.command, p_ref=p_ref, q_ref=q_ref, v_ref=v_ref)

        self._last_commands_by_station[inputs.station_id] = dict(result)
        self._last_time_by_station[inputs.station_id] = float(inputs.current_time)
        return result

    def _samples(self, inputs: StationTargetAllocationInputs) -> list[_DeviceTargetSample]:
        samples: list[_DeviceTargetSample] = []
        for device_id, command in inputs.base_command_map.items():
            node = self._node_by_id[device_id]
            if not device_capabilities_for_type(node.device_type).accepts_dispatch:
                continue
            if not report_is_fresh(inputs.device_reports[device_id], inputs.current_step, inputs.max_report_age_steps):
                continue
            samples.append(
                _DeviceTargetSample(
                    device_id=device_id,
                    node=node,
                    command=command,
                    p_base=0.0 if command.p_ref is None else float(command.p_ref),
                )
            )
        return samples


def _fixed_measured_power(
    reports: dict[str, DeviceReport],
    *,
    allocated_device_ids: set[str],
    channel: str,
) -> float:
    index = 0 if channel == "p" else 1
    return float(
        sum(
            report.generation_power()[index]
            for device_id, report in reports.items()
            if device_id not in allocated_device_ids
        )
    )


def dispatch_reactive_mode(node: DeviceNodeSpec) -> ReactiveDispatchMode:
    """The reactive channel dispatch sets on a device node (see
    ``DeviceCapabilities.dispatch_reactive_mode``)."""
    return device_capabilities_for_type(node.device_type).dispatch_reactive_mode


def voltage_controlled_stations(topology: ResolvedInformationTopology, ratings: dict[str, float]) -> frozenset[str]:
    """The stations dominated by voltage-controlled devices, which dispatch
    sends a voltage reference instead of a Q target: those with a device that
    takes a voltage reference from dispatch, whose devices taking one have
    at least the rating of those taking a Q target. ``ratings`` maps device
    node ids to their ratings."""
    voltage: dict[str, float] = {}
    reactive: dict[str, float] = {}
    for node in topology.device_nodes:
        mode = dispatch_reactive_mode(node)
        if mode is ReactiveDispatchMode.VOLTAGE:
            voltage[node.station_id] = voltage.get(node.station_id, 0.0) + ratings[node.node_id]
        elif mode is ReactiveDispatchMode.Q:
            reactive[node.station_id] = reactive.get(node.station_id, 0.0) + ratings[node.node_id]
    return frozenset(station for station, rating in voltage.items() if rating >= reactive.get(station, 0.0))


def _projection_multiplier(
    change: float,
    present: dict[str, float],
    factors: dict[str, float],
    bounds: dict[str, tuple[float, float]],
) -> float:
    """The lambda of ``DispatchController._share``. The total change
    g(lambda) = sum(clip(present + lambda * factor, lower, upper) - present)
    is non-decreasing and linear between the breakpoints where a station
    meets a bound: lambda solves g(lambda) = change on the segment that holds
    it, exactly, or is the outermost breakpoint when ``change`` lies beyond
    what the bounds allow."""

    def moved(multiplier: float) -> float:
        return sum(_clamp(present[s] + multiplier * factors[s], *bounds[s]) - present[s] for s in factors)

    knots = sorted({(edge - present[s]) / factors[s] for s in factors for edge in bounds[s] if math.isfinite(edge)})
    if not knots:
        return change / sum(factors.values())
    values = [moved(knot) for knot in knots]
    if change < values[0]:
        # Below the first breakpoint only the stations without a lower bound move.
        slope = sum(factors[s] for s in factors if bounds[s][0] == -math.inf)
        return knots[0] - (values[0] - change) / slope if slope else knots[0]
    for left, right, at_left, at_right in zip(knots, knots[1:], values, values[1:]):
        if change <= at_right:
            return left if at_right == at_left else left + (change - at_left) * (right - left) / (at_right - at_left)
    # Above the last breakpoint only the stations without an upper bound move.
    slope = sum(factors[s] for s in factors if bounds[s][1] == math.inf)
    return knots[-1] + (change - values[-1]) / slope if slope else knots[-1]


def _device_weights(
    samples: list[_DeviceTargetSample],
    participation_factors: dict[str, float],
) -> dict[str, float]:
    if not samples:
        return {}
    configured = {
        sample.device_id: participation_factors.get(sample.device_id)
        for sample in samples
    }
    if any(value is not None for value in configured.values()):
        # Unconfigured devices keep their base-power basis (as when none is
        # configured) rather than weight 0.
        raw = {}
        for sample in samples:
            factor = configured[sample.device_id]
            raw[sample.device_id] = (
                max(abs(sample.p_base), 1e-9) if factor is None else max(0.0, float(factor))
            )
    else:
        raw = {sample.device_id: max(abs(sample.p_base), 1e-9) for sample in samples}
    total = sum(raw.values())
    if total <= 1e-9:
        equal = 1.0 / max(1, len(samples))
        return {sample.device_id: equal for sample in samples}
    return {device_id: value / total for device_id, value in raw.items()}


def _lookup_station_value(values: dict[str, float], station_id: str) -> float | None:
    if station_id in values:
        return float(values[station_id])
    if "default" in values:
        return float(values["default"])
    return None


def _lookup_station_limit(
    values: dict[str, tuple[float | None, float | None]],
    station_id: str,
) -> tuple[float | None, float | None] | None:
    if station_id in values:
        return values[station_id]
    return values.get("default")


def _system_frequency_and_voltage(healthy: list[_StationDispatchState]) -> tuple[float | None, float | None]:
    """f_sys and V_sys: averages over the healthy stations weighted by their
    available P and Q capacity respectively. A station with no capacity on a
    channel has no weight there, and a non-finite value (a frequency-less
    station's NaN) none. With no weight at all the quantity is not measured
    (None)."""
    return (
        _capacity_weighted(
            [(state.frequency_hz, state.available_p_capacity) for state in healthy if math.isfinite(state.frequency_hz)]
        ),
        _capacity_weighted(
            [(state.voltage_pu, state.available_q_capacity) for state in healthy if math.isfinite(state.voltage_pu)]
        ),
    )


def _capacity_weighted(items: list[tuple[float, float]]) -> float | None:
    weighted = [(value, weight) for value, weight in items if weight > 0.0]
    if not weighted:
        return None
    return float(sum(value * weight for value, weight in weighted) / sum(weight for _, weight in weighted))
