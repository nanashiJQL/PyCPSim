from __future__ import annotations

from dataclasses import dataclass, replace
import math

from pycpsim.data.case import DeviceNodeSpec, ResolvedInformationTopology
from pycpsim.device_types import ReactiveDispatchMode, device_capabilities_for_type, station_controls
from pycpsim.models.base import DeviceCommand
from pycpsim.simulation.device_keys import DeviceKeyDiagnostic, DeviceKeyResolver
from pycpsim.simulation.information_runtime import DeviceReport, StationReport
from pycpsim.simulation.scenario import StationSecondaryControlConfig


STATION_SECONDARY_RAMP_CHANNELS = ("p_ref", "q_ref", "v_ref")
_STATION_SECONDARY_DEVICE_MAP_NAMESPACES = {
    "participation_factors": (),
    "p_limits": (),
    "q_limits": (),
    "v_limits": (),
    "ramp_limits": STATION_SECONDARY_RAMP_CHANNELS,
}


@dataclass(frozen=True)
class StationSecondaryDeviceMaps:
    participation_factors: dict[str, float]
    limits_by_channel: dict[
        str,
        dict[str, tuple[float | None, float | None]],
    ]
    ramp_limits_by_channel: dict[str, dict[str, float]]
    diagnostics_by_field: dict[str, tuple[DeviceKeyDiagnostic, ...]]


def compile_station_secondary_device_maps(
    topology: ResolvedInformationTopology,
    config: StationSecondaryControlConfig,
) -> StationSecondaryDeviceMaps:
    """Resolve and validate every device-keyed mapping of
    ``station_secondary_control``: station secondary control and the share-out
    of dispatch targets both read them, so a key may name any device either
    acts on."""

    resolver = DeviceKeyResolver(topology)
    eligible_nodes = tuple(
        node
        for node in resolver.nodes
        if station_controls(device_capabilities_for_type(node.device_type))
    )
    compiled = {
        field_name: resolver.compile(
            getattr(config, field_name),
            diagnostic_nodes=eligible_nodes,
            namespace_keys=namespace_keys,
        )
        for field_name, namespace_keys in (
            _STATION_SECONDARY_DEVICE_MAP_NAMESPACES.items()
        )
    }
    resolved_ramps = compiled["ramp_limits"]
    ramp_limits_by_channel = {}
    for channel in STATION_SECONDARY_RAMP_CHANNELS:
        values = dict(resolved_ramps.values_by_node_id)
        if channel in resolved_ramps.namespace_values:
            fallback = resolved_ramps.namespace_values[channel]
            for node in resolver.nodes:
                values.setdefault(node.node_id, fallback)
        ramp_limits_by_channel[channel] = values
    device_maps = StationSecondaryDeviceMaps(
        participation_factors=dict(
            compiled["participation_factors"].values_by_node_id
        ),
        limits_by_channel={
            channel: dict(compiled[f"{channel}_limits"].values_by_node_id)
            for channel in ("p", "q", "v")
        },
        ramp_limits_by_channel=ramp_limits_by_channel,
        diagnostics_by_field={
            field_name: resolved.diagnostics
            for field_name, resolved in compiled.items()
        },
    )
    _validate_station_secondary_device_maps(device_maps)
    return device_maps


def _validate_station_secondary_device_maps(
    device_maps: StationSecondaryDeviceMaps,
) -> None:
    for field_name, diagnostics in device_maps.diagnostics_by_field.items():
        for diagnostic in diagnostics:
            if diagnostic.matching_node_ids:
                continue
            if not diagnostic.explicit_targets and diagnostic.typed_target is None:
                continue
            if not diagnostic.explicit_targets:
                bus_no, type_code = diagnostic.typed_target
                raise ValueError(
                    f"station_secondary_control.{field_name} key "
                    f"{diagnostic.key!r} targets device type {type_code}, but "
                    "no matching device exists in the information topology "
                    f"(bus {bus_no})."
                )
            type_codes = sorted(
                {
                    int(node.device_type)
                    for node in diagnostic.explicit_targets
                }
            )
            raise ValueError(
                f"station_secondary_control.{field_name} key "
                f"{diagnostic.key!r} targets only devices of device types "
                f"{type_codes}, which accept neither station secondary control "
                "nor dispatch."
            )


@dataclass(frozen=True)
class StationSecondaryInputs:
    station_id: str
    command_map: dict[str, DeviceCommand]
    device_reports: dict[str, DeviceReport]
    station_report: StationReport | None
    current_time: float
    current_step: int
    max_report_age_steps: int


@dataclass(frozen=True)
class _DeviceSample:
    device_id: str
    node: DeviceNodeSpec
    command: DeviceCommand
    report: DeviceReport
    p_base: float
    q_base: float
    v_base: float
    p_meas: float
    q_meas: float
    v_meas: float
    f_hz: float


class StationSecondaryController:
    def __init__(
        self,
        topology: ResolvedInformationTopology,
        config: StationSecondaryControlConfig,
        *,
        nominal_hz: float,
        device_maps: StationSecondaryDeviceMaps | None = None,
    ) -> None:
        self._device_maps = (
            device_maps
            if device_maps is not None
            else compile_station_secondary_device_maps(topology, config)
        )
        self.topology = topology
        self.config = config
        self._f_ref_hz = reference_frequency_hz(config.f_ref_hz, nominal_hz)
        self._node_by_id = {node.node_id: node for node in topology.device_nodes}
        self._controlled_types = frozenset(
            int(type_code)
            for type_code in config.controlled_types
            if device_capabilities_for_type(
                type_code
            ).accepts_station_secondary_p_control
        )
        self._ema_by_station: dict[str, dict[str, float]] = {}
        # Frequency EMA kept separately so it is only ever updated on ticks that
        # measured a real frequency (never contaminated by the f_ref fallback).
        self._freq_ema_by_station: dict[str, float] = {}
        self._last_commands_by_station: dict[str, dict[str, DeviceCommand]] = {}
        self._last_time_by_station: dict[str, float] = {}
        self._integral_by_station: dict[str, dict[str, float]] = {}

    def apply(self, inputs: StationSecondaryInputs) -> dict[str, DeviceCommand]:
        if not self.config.enabled:
            return dict(inputs.command_map)
        if inputs.current_time < self.config.start_s:
            # Not in service yet: neither the proportional nor the integral
            # part acts, and no state (EMA/integral/ramp history) accumulates.
            return dict(inputs.command_map)

        result = dict(inputs.command_map)
        self._apply_unhealthy_blocks(result, inputs)
        samples = self._healthy_samples(inputs)
        if not samples:
            return result

        aggregate = self._aggregate(inputs.station_id, inputs.station_report, samples)
        previous_time = self._last_time_by_station.get(inputs.station_id)
        dt = max(0.0, inputs.current_time - previous_time) if previous_time is not None else 0.0
        frequency_error = _deadband(self._f_ref_hz - aggregate["f_hz"], self.config.frequency_deadband_hz)
        voltage_error = _deadband(self.config.v_ref_pu - aggregate["v_pu"], self.config.voltage_deadband_pu)
        delta_p, delta_q = self._control_adjustments(inputs.station_id, frequency_error, voltage_error, dt, inputs.current_time)
        delta_v = self.config.v_ref_gain * (self.config.v_ref_pu - aggregate["v_pu"])

        p_weights = self._participation_weights(samples, channel="p")
        q_weights = self._participation_weights(samples, channel="q")

        previous_commands = self._last_commands_by_station.get(inputs.station_id, {})
        ramp_commands = dict(result)

        for sample in samples:
            p_ref = sample.p_base + p_weights[sample.device_id] * delta_p
            q_ref = sample.q_base + q_weights[sample.device_id] * delta_q
            v_ref = sample.v_base + delta_v
            p_ref = limit_device_value(self._device_maps, "p", sample.device_id, p_ref)
            q_ref = limit_device_value(self._device_maps, "q", sample.device_id, q_ref)
            v_ref = limit_device_value(self._device_maps, "v", sample.device_id, v_ref)
            p_ref, q_ref, v_ref = (
                ramp_device_value(
                    self._device_maps,
                    channel,
                    sample.device_id,
                    value,
                    previous_commands.get(sample.device_id),
                    dt,
                )
                for channel, value in zip(
                    STATION_SECONDARY_RAMP_CHANNELS,
                    (p_ref, q_ref, v_ref),
                )
            )
            # Retain every ramp channel internally, including the reactive
            # channel the device's delivered command does not carry.
            ramp_commands[sample.device_id] = replace(
                sample.command, p_ref=p_ref, q_ref=q_ref, v_ref=v_ref,
            )
            mode = device_capabilities_for_type(sample.node.device_type).reactive_dispatch_mode
            result[sample.device_id] = replace(
                sample.command,
                p_ref=p_ref,
                q_ref=q_ref if mode is ReactiveDispatchMode.Q else sample.command.q_ref,
                v_ref=v_ref if mode is ReactiveDispatchMode.VOLTAGE else sample.command.v_ref,
            )

        self._apply_unhealthy_blocks(result, inputs)
        self._apply_unhealthy_blocks(ramp_commands, inputs)

        self._last_commands_by_station[inputs.station_id] = {
            device_id: command for device_id, command in ramp_commands.items() if device_id in inputs.command_map
        }
        self._last_time_by_station[inputs.station_id] = float(inputs.current_time)
        return result

    def _control_adjustments(
        self,
        station_id: str,
        frequency_error: float,
        voltage_error: float,
        dt: float,
        current_time: float,
    ) -> tuple[float, float]:
        delta_p = self.config.p_droop_gain * frequency_error
        delta_q = self.config.q_droop_gain * voltage_error
        if self.config.control_mode != "pi":
            return delta_p, delta_q
        if current_time < self.config.integral_start_s:
            return delta_p, delta_q
        integral = self._integral_by_station.setdefault(station_id, {"frequency": 0.0, "voltage": 0.0})
        integral["frequency"] = _apply_optional_limits(
            integral["frequency"] + frequency_error * dt,
            self.config.p_integral_limits,
        )
        integral["voltage"] = _apply_optional_limits(
            integral["voltage"] + voltage_error * dt,
            self.config.q_integral_limits,
        )
        return (
            delta_p + self.config.p_integral_gain * integral["frequency"],
            delta_q + self.config.q_integral_gain * integral["voltage"],
        )

    def _apply_unhealthy_blocks(self, result: dict[str, DeviceCommand], inputs: StationSecondaryInputs) -> None:
        for device_id, command in inputs.command_map.items():
            node = self._node_by_id.get(device_id)
            if node is None or node.device_type not in self._controlled_types:
                continue
            report = inputs.device_reports.get(device_id)
            if report is None or report_is_fresh(report, inputs.current_step, inputs.max_report_age_steps):
                continue
            result[device_id] = replace(
                command,
                enable=False,
                curtailment=1.0,
            )

    def _healthy_samples(self, inputs: StationSecondaryInputs) -> list[_DeviceSample]:
        samples: list[_DeviceSample] = []
        for device_id, command in inputs.command_map.items():
            node = self._node_by_id.get(device_id)
            if node is None or node.device_type not in self._controlled_types:
                continue
            report = inputs.device_reports.get(device_id)
            if report is None:
                continue
            if not report_is_fresh(report, inputs.current_step, inputs.max_report_age_steps):
                continue
            v_meas = float(math.hypot(*report.terminal_voltage_ab))
            # Generation positive, like DeviceCommand, so p_base mixes p_meas
            # and command.p_ref safely.
            p_meas, q_meas = report.generation_power()
            p_base = p_meas if command.p_ref is None else float(command.p_ref)
            q_base = q_meas if command.q_ref is None else float(command.q_ref)
            v_base = v_meas if command.v_ref is None else float(command.v_ref)
            samples.append(
                _DeviceSample(
                    device_id=device_id,
                    node=node,
                    command=command,
                    report=report,
                    p_base=p_base,
                    q_base=q_base,
                    v_base=v_base,
                    p_meas=p_meas,
                    q_meas=q_meas,
                    v_meas=v_meas,
                    f_hz=float(report.frequency) / (2.0 * math.pi),
                )
            )
        return samples

    def _aggregate(
        self,
        station_id: str,
        station_report: StationReport | None,
        samples: list[_DeviceSample],
    ) -> dict[str, float]:
        if station_report is None:
            v_pu = _weighted_average([sample.v_meas for sample in samples])
        else:
            v_pu = float(math.hypot(*station_report.station_voltage_ab))
        alpha = self.config.ema_alpha

        # p/q/v EMA: these are always measured, so they smooth normally.
        raw_pqv = {
            "p": sum(sample.p_meas for sample in samples),
            "q": sum(sample.q_meas for sample in samples),
            "v_pu": v_pu,
        }
        previous = self._ema_by_station.get(station_id)
        if previous is None:
            pqv = dict(raw_pqv)
        else:
            pqv = {
                key: alpha * value + (1.0 - alpha) * previous[key]
                for key, value in raw_pqv.items()
            }
        self._ema_by_station[station_id] = pqv

        # Frequency EMA is kept in its OWN state and touched ONLY on ticks that
        # actually measured a frequency. A frequency-less device (a type-33 load
        # in controlled_types) reports NaN and is filtered out. This guarantees:
        #  - a no-frequency tick returns f_ref (zero frequency error) and does
        #    NOT modify the frequency EMA (no fallback leaks into the state);
        #  - the FIRST real frequency initializes the EMA to that value, not to a
        #    fallback-blended one (correct cold start);
        #  - across a gap the EMA resumes from the last REAL frequency.
        finite_freqs = [s.f_hz for s in samples if math.isfinite(s.f_hz)]
        if finite_freqs:
            raw_f = _weighted_average(finite_freqs)
            prev_f = self._freq_ema_by_station.get(station_id)
            f_hz = raw_f if prev_f is None else alpha * raw_f + (1.0 - alpha) * prev_f
            self._freq_ema_by_station[station_id] = f_hz
        else:
            f_hz = self._f_ref_hz  # zero error; frequency EMA state left untouched

        return {**pqv, "f_hz": f_hz}

    def _participation_weights(self, samples: list[_DeviceSample], *, channel: str) -> dict[str, float]:
        configured = {
            sample.device_id: self._device_maps.participation_factors.get(
                sample.device_id
            )
            for sample in samples
        }
        if any(value is not None for value in configured.values()):
            # Unconfigured devices fall back to their base-power basis rather than
            # weight 0, so a partial participation config does not silently drop
            # the devices it omits.
            fallback = {sample.device_id: abs(sample.q_base if channel == "q" else sample.p_base) for sample in samples}
            raw = {
                sample.device_id: (
                    fallback[sample.device_id]
                    if configured[sample.device_id] is None
                    else max(0.0, float(configured[sample.device_id]))
                )
                for sample in samples
            }
        elif channel == "p":
            raw = {sample.device_id: abs(sample.p_base) for sample in samples}
        else:
            raw = {sample.device_id: abs(sample.q_base) for sample in samples}
            if sum(raw.values()) <= 1e-12:
                raw = {sample.device_id: abs(sample.p_base) for sample in samples}
        total = sum(raw.values())
        if total <= 1e-12:
            equal = 1.0 / max(1, len(samples))
            return {sample.device_id: equal for sample in samples}
        return {device_id: value / total for device_id, value in raw.items()}


def reference_frequency_hz(f_ref_hz: float | None, nominal_hz: float) -> float:
    """A control's frequency reference: its ``f_ref_hz``, or the case's
    nominal frequency when that is None."""
    return float(nominal_hz if f_ref_hz is None else f_ref_hz)


def report_is_fresh(report: DeviceReport, current_step: int, max_report_age_steps: int) -> bool:
    """Whether a device report is no older than ``max_report_age_steps`` (negative: any age)."""
    return not (max_report_age_steps >= 0 and int(current_step) - int(report.sample_step) > max_report_age_steps)


def limit_device_value(device_maps: StationSecondaryDeviceMaps, channel: str, device_id: str, value: float) -> float:
    """``value`` within the device's ``<channel>_limits`` (p, q or v)."""
    lower_upper = device_maps.limits_by_channel[channel].get(device_id)
    if lower_upper is None:
        return float(value)
    lower, upper = lower_upper
    if lower is not None and value < lower:
        value = lower
    if upper is not None and value > upper:
        value = upper
    return float(value)


def ramp_device_value(
    device_maps: StationSecondaryDeviceMaps,
    channel: str,
    device_id: str,
    value: float,
    previous: DeviceCommand | None,
    dt: float,
) -> float:
    """``value`` within the device's ``ramp_limits`` for ``channel`` (p_ref,
    q_ref or v_ref) of the ``previous`` command, ``dt`` seconds ago."""
    limit = device_maps.ramp_limits_by_channel[channel].get(device_id)
    if limit is None or previous is None or dt <= 0.0:
        return float(value)
    previous_value = getattr(previous, channel)
    if previous_value is None:
        return float(value)
    max_delta = abs(float(limit)) * dt
    return float(_clamp(value, float(previous_value) - max_delta, float(previous_value) + max_delta))


def _deadband(value: float, deadband: float) -> float:
    deadband = max(0.0, float(deadband))
    if abs(value) <= deadband:
        return 0.0
    return float(math.copysign(abs(value) - deadband, value))


def _apply_optional_limits(value: float, limits: tuple[float | None, float | None]) -> float:
    lower, upper = limits
    if lower is not None and value < lower:
        value = lower
    if upper is not None and value > upper:
        value = upper
    return float(value)


def _weighted_average(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(float(value), float(lower)), float(upper))
