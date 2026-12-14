from __future__ import annotations

from dataclasses import asdict, dataclass, field
import heapq

import numpy as np

from pycpsim.data.case import DeviceNodeSpec, ResolvedInformationTopology, StationNodeSpec
from pycpsim.models.base import DeviceCommand
from pycpsim.simulation.scenario import InformationNetworkConfig
from pycpsim.simulation.time_grid import (
    milliseconds_to_steps_at_least,
    milliseconds_to_steps_at_most,
)


@dataclass(frozen=True)
class ResolvedLayerConfig:
    min_delay_steps: int
    max_delay_steps: int
    command_interval_steps: int


@dataclass(frozen=True)
class ResolvedReportingLayerConfig(ResolvedLayerConfig):
    report_interval_steps: int


@dataclass(frozen=True)
class DeviceReport:
    device_id: str
    bus_no: int
    sample_step: int
    frequency: float
    terminal_voltage_ab: tuple[float, float]
    terminal_current_ab: tuple[float, float]

    def generation_power(self) -> tuple[float, float]:
        """Measured P and Q, generation positive (report currents are load
        convention for every device type, commands generation positive)."""
        v_alpha, v_beta = self.terminal_voltage_ab
        i_alpha, i_beta = self.terminal_current_ab
        return (
            -float(v_alpha * i_alpha + v_beta * i_beta),
            -float(v_beta * i_alpha - v_alpha * i_beta),
        )


@dataclass(frozen=True)
class StationReport:
    """Latest station measurements and dispatch capability.

    ``total_p``/``total_q`` sum the generation-positive power of every
    reporting device; ``frequency_hz`` averages the devices that report a
    frequency. ``available_p_capacity``/``available_q_capacity`` sum the
    ratings of the devices dispatch can share P (Q) out to; the measured
    power of the others is a fixed part of the station's output. A station
    is ``healthy`` when it has a device report.
    """

    station_id: str
    bus_no: int
    sample_step: int
    station_voltage_ab: tuple[float, float]
    latest_device_reports: dict[str, DeviceReport]
    total_p: float
    total_q: float
    frequency_hz: float
    available_p_capacity: float
    available_q_capacity: float
    healthy: bool


@dataclass(frozen=True)
class StationTarget:
    """What a dispatch node sends a station on each command round.

    ``p_target``/``q_target`` are the station's net output and ``v_target``
    its devices' voltage reference from dispatch AGC/AVC (None: not set).
    ``direct_device_commands`` are the scheduled per-device orders
    (``device_command_schedule``, see command_arbiter.py) for the station's
    devices. The station passes them through to the addressed devices
    verbatim, AFTER its allocation and secondary control -- a dispatch direct
    order outranks station-level adjustment. Kept as a tuple of
    (device_id, command) pairs so the payload stays immutable.
    """

    station_id: str
    p_target: float | None = None
    q_target: float | None = None
    v_target: float | None = None
    direct_device_commands: tuple[tuple[str, "DeviceCommand"], ...] = ()


@dataclass(order=True)
class PendingMessage:
    delivery_step: int
    sequence: int
    message_kind: str = field(compare=False)
    target_id: str = field(compare=False)
    payload: object = field(compare=False)


class AsyncInformationRuntime:
    def __init__(
        self,
        topology: ResolvedInformationTopology,
        network: InformationNetworkConfig,
        *,
        simulation_fs_hz: float,
        seed: int,
    ) -> None:
        self.topology = topology
        self.simulation_fs_hz = float(simulation_fs_hz)
        self.rng = np.random.default_rng(seed)
        self.dispatch_config = _resolve_layer_config(network.dispatch, self.simulation_fs_hz, "dispatch")
        self.station_config = _resolve_reporting_layer_config(network.station, self.simulation_fs_hz, "station")
        self.device_config = _resolve_reporting_layer_config(network.device, self.simulation_fs_hz, "device")

        self.station_by_id: dict[str, StationNodeSpec] = {node.node_id: node for node in topology.station_nodes}
        self.device_by_id: dict[str, DeviceNodeSpec] = {node.node_id: node for node in topology.device_nodes}
        self.local_devices_by_station: dict[str, tuple[str, ...]] = {
            station.node_id: tuple(node.node_id for node in topology.device_nodes if node.station_id == station.node_id)
            for station in topology.station_nodes
        }
        self.stations_by_dispatch: dict[str, tuple[str, ...]] = dict(topology.stations_by_dispatch)
        self.sequence = 0
        self.pending_messages: list[PendingMessage] = []

        self.station_command_cache: dict[str, dict[str, DeviceCommand]] = {}
        self.station_target_cache: dict[str, StationTarget | None] = {station_id: None for station_id in self.station_by_id}
        self.device_node_command_cache: dict[str, DeviceCommand] = {}
        self.controller_command_cache: dict[str, DeviceCommand] = {}

        # Global report caches keep the receiver-side delivery view used by the
        # summary. Station-local control reads the receiver-owned child maps
        # below instead of these global aliases.
        self.device_report_cache: dict[str, DeviceReport] = {}
        self.station_child_device_reports: dict[str, dict[str, DeviceReport]] = {station_id: {} for station_id in self.station_by_id}
        # Dispatch-owned view (after the uplink delay) and station-owned view
        # (written locally before the uplink) must never alias one another.
        self.station_report_cache: dict[str, StationReport] = {}
        self.station_local_report_cache: dict[str, StationReport] = {}

        self.dispatch_next_command_send_step = {dispatch_id: self.dispatch_config.command_interval_steps for dispatch_id in self.stations_by_dispatch}
        self.station_next_command_send_step = {station_id: self.station_config.command_interval_steps for station_id in self.station_by_id}
        self.station_next_report_send_step = {station_id: self.station_config.report_interval_steps for station_id in self.station_by_id}
        self.device_next_command_send_step = {
            device_id: self.device_config.command_interval_steps
            for device_id in self.device_by_id
        }
        self.device_next_report_send_step = {
            device_id: self.device_config.report_interval_steps
            for device_id in self.device_by_id
        }

    def initialize(
        self,
        *,
        initial_device_reports: dict[str, DeviceReport],
        initial_station_reports: dict[str, StationReport],
        initial_device_commands: dict[str, DeviceCommand],
    ) -> None:
        self.device_report_cache = dict(initial_device_reports)
        self.station_report_cache = dict(initial_station_reports)
        self.station_local_report_cache = dict(initial_station_reports)
        self.controller_command_cache = dict(initial_device_commands)
        self.device_node_command_cache = dict(initial_device_commands)

        for station_id in self.station_by_id:
            self.station_child_device_reports[station_id] = {
                device_id: self.device_report_cache[device_id]
                for device_id in self.local_devices_by_station[station_id]
                if device_id in self.device_report_cache
            }

        for station_id in self.station_by_id:
            self.station_command_cache[station_id] = {
                device_id: command
                for device_id, command in initial_device_commands.items()
                if device_id in self.local_devices_by_station[station_id]
            }

    def process_due_messages(self, step: int) -> None:
        while self.pending_messages and self.pending_messages[0].delivery_step <= step:
            message = heapq.heappop(self.pending_messages)
            payload = message.payload
            if message.message_kind == "dispatch_target_to_station":
                self.station_target_cache[message.target_id] = payload
            elif message.message_kind == "station_command_to_device":
                self.device_node_command_cache[message.target_id] = payload
            elif message.message_kind == "device_command_to_controller":
                self.controller_command_cache[message.target_id] = payload
            elif message.message_kind == "device_report_to_station":
                station_id, device_id = message.target_id.split("::", maxsplit=1)
                self.station_child_device_reports[station_id][device_id] = payload
                self.device_report_cache[device_id] = payload
            elif message.message_kind == "station_report_to_dispatch":
                self.station_report_cache[message.target_id] = payload
            else:
                raise ValueError(f"Unsupported async message kind: {message.message_kind}")

    def schedule_dispatch_target(self, *, station_id: str, station_target: StationTarget, step: int) -> None:
        self._push(
            delivery_step=step + self._sample_delay_steps(self.dispatch_config),
            message_kind="dispatch_target_to_station",
            target_id=station_id,
            payload=station_target,
        )

    def schedule_station_command_to_device(self, *, device_id: str, command: DeviceCommand, step: int) -> None:
        self._push(
            delivery_step=step + self._sample_delay_steps(self.station_config),
            message_kind="station_command_to_device",
            target_id=device_id,
            payload=command,
        )

    def schedule_device_command_to_controller(self, *, device_id: str, command: DeviceCommand, step: int) -> None:
        self._push(
            delivery_step=step + self._sample_delay_steps(self.device_config),
            message_kind="device_command_to_controller",
            target_id=device_id,
            payload=command,
        )

    def schedule_device_report(self, *, station_id: str, device_report: DeviceReport, step: int) -> None:
        self._push(
            delivery_step=step + self._sample_delay_steps(self.device_config),
            message_kind="device_report_to_station",
            target_id=f"{station_id}::{device_report.device_id}",
            payload=device_report,
        )

    def schedule_station_report_to_dispatch(self, *, station_report: StationReport, step: int) -> None:
        self._push(
            delivery_step=step + self._sample_delay_steps(self.station_config),
            message_kind="station_report_to_dispatch",
            target_id=station_report.station_id,
            payload=station_report,
        )

    def command_for_device(self, device_id: str, *, default_command: DeviceCommand) -> DeviceCommand:
        return self.controller_command_cache.get(device_id, default_command)

    def due_dispatch_command_nodes(self, step: int) -> tuple[str, ...]:
        return self._consume_due(step, self.dispatch_next_command_send_step, self.dispatch_config.command_interval_steps)

    def due_station_command_nodes(self, step: int) -> tuple[str, ...]:
        return self._consume_due(step, self.station_next_command_send_step, self.station_config.command_interval_steps)

    def due_station_report_nodes(self, step: int) -> tuple[str, ...]:
        return self._consume_due(step, self.station_next_report_send_step, self.station_config.report_interval_steps)

    def due_device_command_nodes(self, step: int) -> tuple[str, ...]:
        return self._consume_due(step, self.device_next_command_send_step, self.device_config.command_interval_steps)

    def due_device_report_nodes(self, step: int) -> tuple[str, ...]:
        return self._consume_due(step, self.device_next_report_send_step, self.device_config.report_interval_steps)

    def export_summary(self) -> dict[str, object]:
        summary = {
            "information_network": {
                "dispatch": _resolved_layer_to_dict(self.dispatch_config),
                "station": _resolved_layer_to_dict(self.station_config),
                "device": _resolved_layer_to_dict(self.device_config),
            },
            "final_station_reports": {
                station_id: {
                    "sample_step": report.sample_step,
                    "station_voltage_ab": [float(value) for value in report.station_voltage_ab],
                    "total_p": float(report.total_p),
                    "total_q": float(report.total_q),
                    "frequency_hz": float(report.frequency_hz),
                    "available_p_capacity": float(report.available_p_capacity),
                    "available_q_capacity": float(report.available_q_capacity),
                    "healthy": bool(report.healthy),
                    "device_children": sorted(report.latest_device_reports),
                }
                for station_id, report in self.station_report_cache.items()
            },
            "final_station_targets": {
                station_id: _station_target_to_dict(target)
                for station_id, target in self.station_target_cache.items()
                if target is not None
            },
            "final_device_report_ids": sorted(self.device_report_cache),
        }
        return summary

    def _consume_due(self, step: int, schedule: dict[str, int], interval: int) -> tuple[str, ...]:
        # Fire when the step has reached (not exactly equalled) the next scheduled
        # step, and advance past the current step; node order is preserved
        # (dict insertion order).
        step_interval = max(1, int(interval))
        due = [node_id for node_id, next_step in schedule.items() if step >= next_step]
        for node_id in due:
            next_step = schedule[node_id]
            missed = (step - next_step) // step_interval + 1
            schedule[node_id] = next_step + missed * step_interval
        return tuple(due)

    def _sample_delay_steps(self, config: ResolvedLayerConfig) -> int:
        if config.max_delay_steps <= config.min_delay_steps:
            return config.min_delay_steps
        return int(self.rng.integers(config.min_delay_steps, config.max_delay_steps + 1))

    def _push(self, *, delivery_step: int, message_kind: str, target_id: str, payload: object) -> None:
        self.sequence += 1
        heapq.heappush(
            self.pending_messages,
            PendingMessage(
                delivery_step=int(delivery_step),
                sequence=self.sequence,
                message_kind=message_kind,
                target_id=target_id,
                payload=payload,
            ),
        )


def _resolve_layer_config(layer, simulation_fs_hz: float, layer_name: str) -> ResolvedLayerConfig:
    fs = int(round(simulation_fs_hz))
    command_send_hz = int(layer.command_send_hz)
    if fs % command_send_hz != 0:
        raise ValueError(f"{layer_name}.command_send_hz={command_send_hz} must evenly divide Fs={fs}.")

    # The range itself (0 <= min <= max) is checked where the layer is parsed.
    min_ms, max_ms = layer.latency_ms
    min_delay_steps = milliseconds_to_steps_at_least(min_ms, simulation_fs_hz)
    max_delay_steps = milliseconds_to_steps_at_most(max_ms, simulation_fs_hz)
    if max_delay_steps < min_delay_steps:
        raise ValueError(
            f"{layer_name}.latency_ms={layer.latency_ms} is inconsistent with Fs={simulation_fs_hz:g}; "
            "max delay step would be smaller than min delay step."
        )
    return ResolvedLayerConfig(
        min_delay_steps=min_delay_steps,
        max_delay_steps=max_delay_steps,
        command_interval_steps=fs // command_send_hz,
    )


def _resolve_reporting_layer_config(layer, simulation_fs_hz: float, layer_name: str) -> ResolvedReportingLayerConfig:
    resolved = _resolve_layer_config(layer, simulation_fs_hz, layer_name)
    fs = int(round(simulation_fs_hz))
    report_hz = int(layer.report_hz)
    if fs % report_hz != 0:
        raise ValueError(f"{layer_name}.report_hz={report_hz} must evenly divide Fs={fs}.")
    return ResolvedReportingLayerConfig(**asdict(resolved), report_interval_steps=fs // report_hz)


def _station_target_to_dict(target: StationTarget) -> dict[str, object]:
    return {
        "station_id": str(target.station_id),
        "p_target": target.p_target,
        "q_target": target.q_target,
        "v_target": target.v_target,
        # The scheduled per-device orders the station last received.
        "direct_device_commands": {
            device_id: {
                "p_ref": None if command.p_ref is None else float(command.p_ref),
                "q_ref": None if command.q_ref is None else float(command.q_ref),
                "v_ref": None if command.v_ref is None else float(command.v_ref),
                "enable": bool(command.enable),
                "curtailment": float(command.curtailment),
            }
            for device_id, command in target.direct_device_commands
        },
    }


def _resolved_layer_to_dict(config: ResolvedLayerConfig) -> dict[str, int]:
    return {name: int(value) for name, value in asdict(config).items()}
