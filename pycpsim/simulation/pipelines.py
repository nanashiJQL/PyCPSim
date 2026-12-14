from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from pycpsim.data.case import ResolvedInformationTopology
from pycpsim.device_types import ReactiveDispatchMode, device_capabilities_for_type
from pycpsim.models.base import DeviceCommand, MeasurementBundle
from pycpsim.simulation.command_arbiter import CommandArbiter
from pycpsim.simulation.dispatch_control import (
    DispatchController,
    StationTargetAllocationInputs,
    StationTargetAllocator,
    dispatch_reactive_mode,
    validate_dispatch_station_keys,
    voltage_controlled_stations,
)
from pycpsim.simulation.information_runtime import (
    AsyncInformationRuntime,
    DeviceReport,
    StationReport,
)
from pycpsim.simulation.scenario import ADCConfig, ScenarioConfig

from pycpsim.simulation.station_secondary import (
    StationSecondaryController,
    StationSecondaryInputs,
    compile_station_secondary_device_maps,
)
from pycpsim.simulation.time_grid import report_age_limit_steps


@dataclass(frozen=True)
class DeviceRuntimeInput:
    input_vector: np.ndarray
    effective_measurements: MeasurementBundle | None
    report_measurements: MeasurementBundle | None
    command: DeviceCommand | None


class InputPipeline:
    def prepare(self, model) -> dict[int, DeviceRuntimeInput]:
        return self.build_inputs(
            model,
            current_time=0.0,
            step=0,
            bus_voltages_ab=model.initial_bus_voltages_ab,
            preview_outputs=None,
        )

    def build_inputs(
        self,
        model,
        *,
        current_time: float,
        step: int,
        bus_voltages_ab: dict[int, np.ndarray],
        preview_outputs: dict[int, np.ndarray] | None,
    ) -> dict[int, DeviceRuntimeInput]:
        raise NotImplementedError


class DirectControlPipeline(InputPipeline):
    def build_inputs(
        self,
        model,
        *,
        current_time: float,
        step: int,
        bus_voltages_ab: dict[int, np.ndarray],
        preview_outputs: dict[int, np.ndarray] | None,
    ) -> dict[int, DeviceRuntimeInput]:
        inputs: dict[int, DeviceRuntimeInput] = {}
        cohorts = {}
        for device in model.devices:
            preview = None if preview_outputs is None else preview_outputs.get(device.bus_no)
            if device.control_enabled:
                if preview is None:
                    preview = device.block.preview_output()
                theta = device.block.output_frame_angle(preview)
                key = type(device.block).cohort_key(device.block)
                cohorts.setdefault(key, []).append((device, preview, theta))
            else:
                if preview is None:
                    preview = device.block.preview_output(device.block.u_e)
                theta = device.block.output_frame_angle(preview)
                local_voltage = _local_voltage(bus_voltages_ab[device.bus_no], theta)
                input_vector = device.block.build_input_vector(local_voltage)
                inputs[device.bus_no] = DeviceRuntimeInput(
                    input_vector=input_vector,
                    effective_measurements=None,
                    report_measurements=None,
                    command=None,
                )
        for cohort in cohorts.values():
            devices, previews, thetas = zip(*cohort)
            commands = [d.default_command for d in devices]
            result = type(devices[0].block).build_cohort_inputs(
                [d.block for d in devices], [bus_voltages_ab[d.bus_no] for d in devices],
                thetas, previews, commands, control_enabled=True,
            )
            for k, device in enumerate(devices):
                inputs[device.bus_no] = DeviceRuntimeInput(
                    input_vector=result.input_vectors[k],
                    effective_measurements=result.effective_measurements[k],
                    report_measurements=None,
                    command=commands[k],
                )
        return inputs


class _ADC:
    """One controller's ADC (``ADCConfig``): each sample is delayed, quantized
    and given noise, value by value in the order the device lists its local
    measurements."""

    def __init__(self, config: ADCConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.rng = rng
        # Only the sample delay_steps back is read.
        self.history: deque[np.ndarray] = deque(maxlen=config.delay_steps + 1)

    def sample(self, raw: np.ndarray) -> np.ndarray:
        steps = self.config.delay_steps
        # Until delay_steps samples have been taken, the oldest one is held.
        if steps == 0 or not self.history:
            value = raw
        else:
            value = self.history[-min(steps, len(self.history))]
        self.history.append(raw)
        if self.config.quantization_step > 0.0:
            value = np.round(value / self.config.quantization_step) * self.config.quantization_step
        if self.config.noise_std > 0.0:
            value = value + self.rng.normal(0.0, self.config.noise_std, size=value.shape)
        return value


class InformationControlPipeline(InputPipeline):
    def __init__(self, topology: ResolvedInformationTopology, scenario: ScenarioConfig) -> None:
        self.topology = topology
        self.scenario = scenario
        # With an ideal ADC sampling every step a cohort builds its inputs in
        # one call; otherwise each controller samples through its own ADC and
        # holds between samples (_sampled_input).
        self._ideal_adc = scenario.adc_default == ADCConfig()
        self._adc_by_bus: dict[int, _ADC] = {}
        self._held_by_bus: dict[int, tuple[MeasurementBundle, DeviceCommand]] = {}
        self._simulation_fs_hz = 0.0
        self._station_secondary_report_age_steps = -1
        # Per device node: the P and Q rating it adds to its station's
        # available capacity (0 for a channel dispatch does not share to it).
        self._capacity_by_device: dict[str, tuple[float, float]] = {}
        # Keyed by node_id (bus+type), not bus: two devices can share a bus
        # (e.g. a generator and a load), so a bus->node map would clobber one.
        self._device_node_by_id = {node.node_id: node for node in topology.device_nodes}
        self._runtime: AsyncInformationRuntime | None = None
        # The keys of station_secondary_control's device maps and of
        # control.dispatch's station maps are checked here, for run and
        # validate alike.
        self._station_secondary_device_maps = (
            compile_station_secondary_device_maps(
                topology,
                self.scenario.station_secondary_control,
            )
        )
        validate_dispatch_station_keys(topology, self.scenario.dispatch_control)
        # Scheduled per-device orders (see command_arbiter.py).
        self.command_arbiter = CommandArbiter(self.scenario.device_command_schedule)
        self._cohort_groups: list[tuple[type, bool, tuple]] = []

    def is_sampling_step(self, step: int) -> bool:
        """Whether the controllers sample at ``step``."""
        return step % self.scenario.adc_default.sample_every_n_steps == 0

    def prepare_time_grid(self, simulation_fs_hz: float) -> None:
        """Resolve authored command times before runtime."""
        self._simulation_fs_hz = float(simulation_fs_hz)
        if not math.isfinite(self._simulation_fs_hz) or self._simulation_fs_hz <= 0.0:
            raise ValueError("simulation_fs_hz must be finite and > 0.")
        self.command_arbiter.prepare_time_grid(self._simulation_fs_hz)
        self._station_secondary_report_age_steps = report_age_limit_steps(
            self.scenario.station_secondary_control.max_report_age_s,
            self._simulation_fs_hz,
        )

    def prepare(self, model) -> dict[int, DeviceRuntimeInput]:
        self.prepare_time_grid(float(model.case.basic.fs))
        initial_commands = model.direct_commands
        self._runtime = AsyncInformationRuntime(
            self.topology,
            self.scenario.information_network,
            simulation_fs_hz=model.case.basic.fs,
            seed=self.scenario.seed,
        )
        # A control without an f_ref_hz tracks the case's nominal frequency.
        nominal_hz = float(model.case.basic.fbase)
        self._station_secondary = StationSecondaryController(
            self.topology,
            self.scenario.station_secondary_control,
            nominal_hz=nominal_hz,
            device_maps=self._station_secondary_device_maps,
        )
        ratings = {
            self._node_id_for(device): _dispatch_rating(device)
            for device in model.controllable_devices
        }
        voltage_stations = voltage_controlled_stations(self.topology, ratings)
        # Reactive capacity is what dispatch can share Q out to: the Q-target
        # devices of the stations that take a Q target.
        self._capacity_by_device = {
            node.node_id: (
                ratings[node.node_id],
                ratings[node.node_id]
                if dispatch_reactive_mode(node) is ReactiveDispatchMode.Q and node.station_id not in voltage_stations
                else 0.0,
            )
            for node in self.topology.device_nodes
        }
        self._dispatch_controller = DispatchController(
            self.topology,
            self.scenario.dispatch_control,
            nominal_hz=nominal_hz,
            period_s=1.0 / self.scenario.information_network.dispatch.command_send_hz,
            voltage_stations=voltage_stations,
        )
        self._station_target_allocator = StationTargetAllocator(self.topology, self._station_secondary_device_maps)
        self._runtime.initialize(
            initial_device_reports=self._initial_device_reports(model),
            initial_station_reports=self._initial_station_reports(model),
            initial_device_commands={
                node.node_id: initial_commands[node.bus_no]
                for node in self.topology.device_nodes
            },
        )
        self._held_by_bus = {}
        if not self._ideal_adc:
            self._adc_by_bus = {
                device.bus_no: _ADC(self.scenario.adc_default, np.random.default_rng(self.scenario.seed + device.bus_no))
                for device in model.controllable_devices
            }
        self._build_cohort_groups(model)
        return super().prepare(model)

    def _node_id_for(self, device) -> str:
        return f"device.bus.{device.bus_no}.type{device.type_code}"

    def _build_cohort_groups(self, model) -> None:
        """Group devices into homogeneous cohorts (first-seen order), mirroring
        runner._build_cohort_plan, so each cohort builds its inputs in one call."""
        groups: dict[tuple, list] = {}
        group_cls: dict[tuple, type] = {}
        for device in model.devices:
            block = device.block
            if device.control_enabled:
                key = (True, *type(block).cohort_key(block))
            else:
                key = (False, type(block), getattr(block, "device_type", None))
            groups.setdefault(key, []).append(device)
            group_cls[key] = type(block)
        self._cohort_groups = [(group_cls[key], key[0], tuple(devs)) for key, devs in groups.items()]

    def build_inputs(
        self,
        model,
        *,
        current_time: float,
        step: int,
        bus_voltages_ab: dict[int, np.ndarray],
        preview_outputs: dict[int, np.ndarray] | None,
    ) -> dict[int, DeviceRuntimeInput]:
        if self._runtime is None:
            raise RuntimeError("InformationControlPipeline.prepare() must be called before build_inputs().")

        self._runtime.process_due_messages(step)
        due_dispatch_commands = self._runtime.due_dispatch_command_nodes(step)
        due_station_commands = self._runtime.due_station_command_nodes(step)
        # Keep report nodes in their deterministic emit order: _emit_async_messages
        # iterates them to schedule reports, and each schedule draws a random delay
        # from the shared RNG — a set's hash-randomized order made the per-message
        # delays (and thus the whole run) non-reproducible across processes. The
        # frozensets are only for membership tests.
        due_station_reports = self._runtime.due_station_report_nodes(step)
        due_station_reports_set = frozenset(due_station_reports)
        due_device_commands = self._runtime.due_device_command_nodes(step)
        due_device_reports = self._runtime.due_device_report_nodes(step)
        due_device_reports_set = frozenset(due_device_reports)
        inputs: dict[int, DeviceRuntimeInput] = {}
        device_reports: dict[str, DeviceReport] = {}
        station_voltage_measurements: dict[str, MeasurementBundle] = {}
        previews: dict[int, np.ndarray] = {}
        thetas: dict[int, float] = {}
        report_measurements_by_bus: dict[int, "MeasurementBundle | None"] = {}

        for device in model.devices:
            preview = None if preview_outputs is None else preview_outputs.get(device.bus_no)
            if preview is None:
                preview = device.block.preview_output() if device.control_enabled else device.block.preview_output(device.block.u_e)
            previews[device.bus_no] = preview
            thetas[device.bus_no] = device.block.output_frame_angle(preview)
            node_id = self._node_id_for(device)
            report_measurements = None
            if node_id in due_device_reports_set:
                report_measurements = device.block.make_report_measurements(bus_voltages_ab[device.bus_no], preview)
                device_reports[node_id] = self._build_device_report(
                    device_node=self._device_node_by_id[node_id],
                    frequency=device.block.port_time_frequency(),
                    report_measurements=report_measurements,
                    sample_step=step,
                )
            report_measurements_by_bus[device.bus_no] = report_measurements

        for cohort_cls, control_enabled, devices in self._cohort_groups:
            if control_enabled and not self._ideal_adc:
                for device in devices:
                    inputs[device.bus_no] = self._sampled_input(
                        device,
                        bus_voltages_ab[device.bus_no],
                        previews[device.bus_no],
                        thetas[device.bus_no],
                        step,
                        report_measurements_by_bus[device.bus_no],
                    )
                continue
            blocks = [d.block for d in devices]
            bus_list = [bus_voltages_ab[d.bus_no] for d in devices]
            cohort_thetas = [thetas[d.bus_no] for d in devices]
            cohort_previews = [previews[d.bus_no] for d in devices]
            commands = [
                self._runtime.command_for_device(self._node_id_for(d), default_command=d.default_command)
                if control_enabled else None
                for d in devices
            ]
            result = cohort_cls.build_cohort_inputs(
                blocks,
                bus_list,
                cohort_thetas,
                cohort_previews,
                commands,
                control_enabled=control_enabled,
            )
            for slot, device in enumerate(devices):
                inputs[device.bus_no] = DeviceRuntimeInput(
                    input_vector=result.input_vectors[slot],
                    effective_measurements=result.effective_measurements[slot],
                    report_measurements=report_measurements_by_bus.get(device.bus_no),
                    command=commands[slot],
                )

        for station in self.topology.station_nodes:
            if station.node_id not in due_station_reports_set:
                continue
            bus_voltage = np.asarray(bus_voltages_ab[station.bus_no], dtype=float).reshape(2)
            station_voltage_measurements[station.node_id] = MeasurementBundle(
                {
                    "v_alpha": float(bus_voltage[0]),
                    "v_beta": float(bus_voltage[1]),
                }
            )

        self._emit_async_messages(
            current_time=current_time,
            step=step,
            device_reports=device_reports,
            station_voltage_measurements=station_voltage_measurements,
            due_dispatch_commands=due_dispatch_commands,
            due_station_commands=due_station_commands,
            due_station_reports=due_station_reports,
            due_device_commands=due_device_commands,
            due_device_reports=due_device_reports,
        )
        return inputs

    def _sampled_input(
        self,
        device,
        bus_voltage_ab: np.ndarray,
        preview: np.ndarray,
        theta: float,
        step: int,
        report_measurements: MeasurementBundle | None,
    ) -> DeviceRuntimeInput:
        """A controller's input from its ADC's last sample of its local
        measurements and the command it held then; only the terminal voltage
        of the step is live."""
        assert self._runtime is not None
        if self.is_sampling_step(step):
            local = device.block.make_local_adc_measurements(bus_voltage_ab, preview).values
            sampled = self._adc_by_bus[device.bus_no].sample(np.array([float(value) for value in local.values()]))
            self._held_by_bus[device.bus_no] = (
                device.block.adc_to_control_measurements(MeasurementBundle(dict(zip(local, map(float, sampled)))), preview),
                self._runtime.command_for_device(self._node_id_for(device), default_command=device.default_command),
            )
        measurements, command = self._held_by_bus[device.bus_no]
        return DeviceRuntimeInput(
            input_vector=device.block.build_input_vector(_local_voltage(bus_voltage_ab, theta), measurements, command),
            effective_measurements=measurements,
            report_measurements=report_measurements,
            command=command,
        )

    def final_summary(self) -> dict[str, object]:
        if self._runtime is None:
            return {}
        return self._runtime.export_summary()

    def _emit_async_messages(
        self,
        *,
        current_time: float,
        step: int,
        device_reports: dict[str, DeviceReport],
        station_voltage_measurements: dict[str, MeasurementBundle],
        due_dispatch_commands: tuple[str, ...],
        due_station_commands: tuple[str, ...],
        due_station_reports: tuple[str, ...],
        due_device_commands: tuple[str, ...],
        due_device_reports: tuple[str, ...],
    ) -> None:
        assert self._runtime is not None
        for dispatch_id in due_dispatch_commands:
            targets = self._dispatch_controller.apply(dispatch_id, self._runtime.station_report_cache)
            # The schedule's standing orders are re-sent on EVERY dispatch
            # command round (piecewise state, not one-shot).
            direct_commands = self._direct_commands_by_station(step)
            for station_id in self._runtime.stations_by_dispatch[dispatch_id]:
                self._runtime.schedule_dispatch_target(
                    station_id=station_id,
                    station_target=replace(
                        targets[station_id],
                        direct_device_commands=tuple(sorted(direct_commands.get(station_id, {}).items())),
                    ),
                    step=step,
                )

        for station_id in due_station_commands:
            station_target = self._runtime.station_target_cache.get(station_id)
            allocated = self._station_target_allocator.apply(
                StationTargetAllocationInputs(
                    station_id=station_id,
                    base_command_map=self._runtime.station_command_cache.get(station_id, {}),
                    station_target=station_target,
                    device_reports=dict(self._runtime.station_child_device_reports.get(station_id, {})),
                    current_time=current_time,
                    current_step=step,
                    max_report_age_steps=self._station_secondary_report_age_steps,
                )
            )
            station_commands = self._build_station_command_map(
                station_id,
                allocated,
                current_time=current_time,
                step=step,
                direct_commands=(
                    dict(station_target.direct_device_commands) if station_target is not None else None
                ),
            )
            for device_id in self._runtime.local_devices_by_station.get(station_id, tuple()):
                if device_id not in station_commands:
                    continue
                command = station_commands[device_id]
                self._runtime.schedule_station_command_to_device(device_id=device_id, command=command, step=step)

        for device_id in due_device_commands:
            command = self._runtime.device_node_command_cache.get(device_id)
            if command is None:
                continue
            self._runtime.schedule_device_command_to_controller(device_id=device_id, command=command, step=step)

        for device_id in due_device_reports:
            node = self._runtime.device_by_id[device_id]
            self._runtime.schedule_device_report(
                station_id=node.station_id,
                device_report=device_reports[device_id],
                step=step,
            )

        for station_id in due_station_reports:
            station_report = self._build_station_report(
                station_id=station_id,
                station_voltage=station_voltage_measurements[station_id],
                step=step,
            )
            # The station owns this report immediately. The uplink delay
            # affects only the dispatch-owned delivery view.
            self._runtime.station_local_report_cache[station_id] = station_report
            self._runtime.schedule_station_report_to_dispatch(
                station_report=station_report,
                step=step,
            )

    def _build_device_report(
        self,
        *,
        device_node: object,
        frequency: float | None,
        report_measurements: MeasurementBundle,
        sample_step: int,
    ) -> DeviceReport:
        values = report_measurements.values
        return DeviceReport(
            device_id=device_node.node_id,
            bus_no=device_node.bus_no,
            sample_step=sample_step,
            # Devices with no physical frequency state must not report their
            # placeholder output as a real measurement: it would dilute the
            # station/dispatch average. The registry owns that distinction.
            frequency=(
                float(frequency)
                if device_capabilities_for_type(
                    int(getattr(device_node, "device_type", -1))
                ).reports_frequency
                else float("nan")
            ),
            terminal_voltage_ab=(float(values["v_alpha"]), float(values["v_beta"])),
            terminal_current_ab=(float(values["i_alpha"]), float(values["i_beta"])),
        )

    def _build_station_report(self, *, station_id: str, station_voltage: MeasurementBundle, step: int) -> StationReport:
        assert self._runtime is not None
        station = self._runtime.station_by_id[station_id]
        values = station_voltage.values
        device_reports = dict(self._runtime.station_child_device_reports[station_id])
        return StationReport(
            station_id=station_id,
            bus_no=station.bus_no,
            sample_step=step,
            station_voltage_ab=(float(values["v_alpha"]), float(values["v_beta"])),
            latest_device_reports=device_reports,
            **_aggregate_station_report_values(device_reports, self._capacity_by_device),
        )

    def _initial_device_reports(self, model) -> dict[str, DeviceReport]:
        reports: dict[str, DeviceReport] = {}
        for device in model.devices:
            node = self._device_node_by_id.get(
                f"device.bus.{device.bus_no}.type{device.type_code}"
            )
            if node is None:
                # Not part of the information layer (see the per-step loop):
                # no station assignment, no initial report.
                continue
            preview = device.block.preview_output() if device.control_enabled else device.block.preview_output(device.block.u_e)
            report_measurements = device.block.make_report_measurements(model.initial_bus_voltages_ab[device.bus_no], preview)
            reports[node.node_id] = DeviceReport(
                device_id=node.node_id,
                bus_no=device.bus_no,
                sample_step=0,
                # Apply the same registry declaration to initial and runtime
                # reports so neither path can fabricate a frequency.
                frequency=(
                    float(device.block.port_time_frequency())
                    if device_capabilities_for_type(
                        int(getattr(node, "device_type", -1))
                    ).reports_frequency
                    else float("nan")
                ),
                terminal_voltage_ab=(
                    float(report_measurements.values["v_alpha"]),
                    float(report_measurements.values["v_beta"]),
                ),
                terminal_current_ab=(
                    float(report_measurements.values["i_alpha"]),
                    float(report_measurements.values["i_beta"]),
                ),
            )
        return reports

    def _initial_station_reports(self, model) -> dict[str, StationReport]:
        device_reports = self._initial_device_reports(model)
        station_reports: dict[str, StationReport] = {}
        for station in self.topology.station_nodes:
            local_device_reports = {
                device_id: device_reports[device_id]
                for device_id, node in self._device_node_by_id.items()
                if node.station_id == station.node_id
            }
            bus_voltage = np.asarray(model.initial_bus_voltages_ab[station.bus_no], dtype=float).reshape(2)
            station_reports[station.node_id] = StationReport(
                station_id=station.node_id,
                bus_no=station.bus_no,
                sample_step=0,
                station_voltage_ab=(float(bus_voltage[0]), float(bus_voltage[1])),
                latest_device_reports=local_device_reports,
                **_aggregate_station_report_values(local_device_reports, self._capacity_by_device),
            )
        return station_reports

    def _build_station_command_map(
        self,
        station_id: str,
        base_commands: dict[str, DeviceCommand],
        *,
        current_time: float,
        step: int,
        direct_commands: dict[str, DeviceCommand] | None = None,
    ) -> dict[str, DeviceCommand]:
        assert self._runtime is not None
        device_ids = set(self._runtime.local_devices_by_station[station_id])
        filtered = {device_id: command for device_id, command in base_commands.items() if device_id in device_ids}
        station_report = self._runtime.station_local_report_cache.get(station_id)
        device_reports = dict(self._runtime.station_child_device_reports.get(station_id, {}))
        commands = self._station_secondary.apply(
            StationSecondaryInputs(
                station_id=station_id,
                command_map=filtered,
                device_reports=device_reports,
                station_report=station_report,
                current_time=current_time,
                current_step=step,
                max_report_age_steps=self._station_secondary_report_age_steps,
            )
        )
        if direct_commands:
            commands.update({device_id: command for device_id, command in direct_commands.items() if device_id in device_ids})
        return commands

    def _direct_commands_by_station(self, step: int) -> dict[str, dict[str, DeviceCommand]]:
        """The schedule's standing per-device orders at ``step``, by station."""
        assert self._runtime is not None
        by_station: dict[str, dict[str, DeviceCommand]] = {}
        for device_id, command in self.command_arbiter.current_commands_at_step(step).items():
            by_station.setdefault(self._runtime.device_by_id[device_id].station_id, {})[device_id] = command
        return by_station


def _dispatch_rating(device) -> float:
    """The rating of a device dispatch shares out to (0 for one it does not):
    its ``Device.S_rated`` when written, otherwise the apparent power of its
    power-flow operating point. It rates both channels: a station's available
    P capacity sums its devices' ratings, and its Q capacity the ratings of
    those that take a Q target."""
    if not device_capabilities_for_type(device.type_code).accepts_dispatch:
        return 0.0
    if device.s_rated is not None:
        return device.s_rated
    return float(math.hypot(device.block.power_flow[0], device.block.power_flow[1]))


def _aggregate_station_report_values(
    device_reports: dict[str, DeviceReport],
    capacity_by_device: dict[str, tuple[float, float]],
) -> dict[str, object]:
    total_p = 0.0
    total_q = 0.0
    available_p_capacity = 0.0
    available_q_capacity = 0.0
    frequencies_hz: list[float] = []

    for report in device_reports.values():
        p_meas, q_meas = report.generation_power()
        total_p += p_meas
        total_q += q_meas
        p_capacity, q_capacity = capacity_by_device[report.device_id]
        available_p_capacity += p_capacity
        available_q_capacity += q_capacity
        # Frequency-less devices report NaN: keep their power in the aggregate
        # but skip them for the frequency mean, so a mixed station tracks its
        # generator's frequency and a pure-load station reports NaN frequency
        # rather than a fabricated nominal value.
        if math.isfinite(report.frequency):
            frequencies_hz.append(float(report.frequency) / (2.0 * math.pi))

    frequency_hz = (
        float(sum(frequencies_hz) / len(frequencies_hz))
        if frequencies_hz
        else float("nan")
    )
    return {
        "total_p": float(total_p),
        "total_q": float(total_q),
        "frequency_hz": frequency_hz,
        "available_p_capacity": float(available_p_capacity),
        "available_q_capacity": float(available_q_capacity),
        "healthy": bool(device_reports),
    }


def _local_voltage(bus_voltage_ab: np.ndarray, theta: float) -> np.ndarray:
    from pycpsim.models.base import alphabeta_to_dq

    return alphabeta_to_dq(bus_voltage_ab, theta)
