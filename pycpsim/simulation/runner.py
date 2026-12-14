from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, Sequence

import numpy as np

from pycpsim.config_validation import validate_t_stop
import pandas as pd

from pycpsim.models.base import alphabeta_to_dq, dq_to_alphabeta
from pycpsim.simulation.errors import SimulationDivergenceError
from pycpsim.simulation.time_grid import step_time
from pycpsim.simulation.network_solver import branch_labels, dynamic_shunt_divergence_hint
from pycpsim.outputs import write_outputs
from pycpsim.recording import ScopeRecorder, all_bus_numbers
from pycpsim.simulation.pipelines import (
    DeviceRuntimeInput,
    DirectControlPipeline,
    InformationControlPipeline,
    InputPipeline,
)
from pycpsim.simulation.scenario import (
    DeviceSafetyConfig,
    ScenarioConfig,
    validate_information_scenario_runtime,
)

@dataclass(frozen=True)
class SimulationResult:
    traces: pd.DataFrame
    summary: dict[str, object]
    output_dir: Path | None


@dataclass(frozen=True)
class DeviceStepCache:
    bus_no: int
    device: object
    control_enabled: bool
    default_command: object | None
    preview_output: np.ndarray
    theta: float
    source_current_ab: np.ndarray
    # 2x2 Norton conductance block stamped at the bus (block.virtual_conductance()).
    conductance: np.ndarray


@dataclass(frozen=True, slots=True)
class DeviceStepPlan:
    bus_no: int
    device: object
    control_enabled: bool
    default_command: object | None


@dataclass(frozen=True, slots=True)
class NetBusCurrentPlan:
    branch_terms: tuple[tuple[int, float], ...]
    shunt_terms: tuple[tuple[np.ndarray, int], ...]


@dataclass(frozen=True, slots=True)
class CohortPlan:
    """A homogeneous group of devices whose inputs are built in one call
    (``build_cohort_inputs``).

    ``indices`` point into the per-step ``step_cache`` tuple (and equivalently
    ``device_step_plan``), in stable order. Fixed for the whole run.
    """

    device_cls: type
    indices: tuple[int, ...]
    control_enabled: bool


ProgressCallback = Callable[[dict[str, object]], None]


def run_simulation(
    model,
    t_stop: float = 1.0,
    out_dir: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    progress_every_steps: int | None = None,
    device_safety_config: DeviceSafetyConfig | None = None,
    write_traces: bool = True,
    write_plots: bool = True,
) -> SimulationResult:
    t_stop = validate_t_stop(t_stop)
    result = simulate_only(
        model,
        t_stop=t_stop,
        progress_callback=progress_callback,
        progress_every_steps=progress_every_steps,
        device_safety_config=device_safety_config,
    )
    if out_dir is not None:
        write_outputs(
            SimulationResult(traces=result.traces, summary=result.summary, output_dir=out_dir),
            out_dir,
            write_traces=write_traces,
            write_plots=write_plots,
        )
    return SimulationResult(traces=result.traces, summary=result.summary, output_dir=out_dir)


def run_information_simulation(
    model,
    *,
    topology,
    scenario: ScenarioConfig,
    out_dir: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    progress_every_steps: int | None = None,
    write_traces: bool = True,
    write_plots: bool = True,
) -> SimulationResult:
    result = simulate_with_information(
        model,
        topology=topology,
        scenario=scenario,
        progress_callback=progress_callback,
        progress_every_steps=progress_every_steps,
    )
    if out_dir is not None:
        write_outputs(
            SimulationResult(traces=result.traces, summary=result.summary, output_dir=out_dir),
            out_dir,
            write_traces=write_traces,
            write_plots=write_plots,
        )
    return SimulationResult(traces=result.traces, summary=result.summary, output_dir=out_dir)


def simulate_only(
    model,
    t_stop: float = 1.0,
    progress_callback: ProgressCallback | None = None,
    progress_every_steps: int | None = None,
    device_safety_config: DeviceSafetyConfig | None = None,
) -> SimulationResult:
    t_stop = validate_t_stop(t_stop)
    return _simulate(
        model,
        t_stop=t_stop,
        pipeline=DirectControlPipeline(),
        mode_name="direct",
        progress_callback=progress_callback,
        progress_every_steps=progress_every_steps,
        device_safety_config=device_safety_config,
    )


def simulate_with_information(
    model,
    *,
    topology,
    scenario: ScenarioConfig,
    progress_callback: ProgressCallback | None = None,
    progress_every_steps: int | None = None,
) -> SimulationResult:
    validate_information_scenario_runtime(model.case, topology, scenario)
    return _simulate(
        model,
        t_stop=scenario.t_stop,
        pipeline=InformationControlPipeline(topology, scenario),
        mode_name="information",
        device_safety_config=scenario.device_safety,
        progress_callback=progress_callback,
        progress_every_steps=progress_every_steps,
    )


def _model_theta(model) -> float:
    # build_model stores the resolved effective theta on the model itself;
    # fall back to a device block / the case default for older model objects.
    model_theta = getattr(model, "theta", None)
    if model_theta is not None:
        return float(model_theta)
    for device in model.devices:
        block_theta = getattr(device.block, "theta", None)
        if block_theta is not None:
            return float(block_theta)
    return float(getattr(model.case.advance, "discretization_theta", 0.5))


def _simulate(
    model,
    *,
    t_stop: float,
    pipeline: InputPipeline,
    mode_name: str,
    progress_callback: ProgressCallback | None = None,
    progress_every_steps: int | None = None,
    device_safety_config: DeviceSafetyConfig | None = None,
) -> SimulationResult:
    t_stop = validate_t_stop(t_stop)
    timings = {
        "reset_s": 0.0,
        "network_prepare_s": 0.0,
        "network_solve_s": 0.0,
        "pipeline_inputs_s": 0.0,
        "device_output_commit_s": 0.0,
        "trace_record_s": 0.0,
        "device_update_s": 0.0,
        "network_commit_s": 0.0,
        "dataframe_build_s": 0.0,
    }

    safety_config = DeviceSafetyConfig() if device_safety_config is None else device_safety_config
    _apply_saturation_setting(model, bool(safety_config.saturation_enabled))

    start = time.perf_counter()
    model.reset()
    timings["reset_s"] = time.perf_counter() - start
    steps = int(round(t_stop / model.ts))
    times = step_time(np.arange(steps + 1, dtype=float), model.ts)
    active_recorder = ScopeRecorder(
        model,
        steps,
        record_commands=isinstance(pipeline, InformationControlPipeline),
    )
    callback_stride = max(1, int(progress_every_steps or max(1, int(model.case.basic.fs // 10))))

    bus_voltages_ab = {bus_no: value.copy() for bus_no, value in model.initial_bus_voltages_ab.items()}
    runtime_inputs = pipeline.prepare(model)
    # Controllers sampled every h > 1 steps that hold anything between their
    # samples advance through update_sampled.
    control_ratio = (
        pipeline.scenario.adc_default.sample_every_n_steps
        if isinstance(pipeline, InformationControlPipeline)
        else 1
    )
    device_step_plan = _build_device_step_plan(model)
    direct_cohort_plan = _build_cohort_plan(device_step_plan)
    needs_preview_outputs = not isinstance(pipeline, DirectControlPipeline)
    branch_currents = tuple(value.copy() for value in model.initial_branch_currents_ab)
    reference_device = _reference_device(model)
    reference_internal_bus_no = getattr(model, "reference_internal_bus_no", None)
    reference_current_bus_no = None if reference_device is None else (reference_internal_bus_no if reference_internal_bus_no is not None else reference_device.bus_no)
    reference_current_plan = None if reference_current_bus_no is None else _net_bus_current_plan(model=model, bus_no=reference_current_bus_no)
    # Critical damping adjustment (CDA). On a bus that only connects inductive
    # elements the trapezoidal step leaves the node voltage free to alternate
    # sign from step to step (its z = -1 mode is undamped), and a switching
    # event -- a fault applied or cleared -- that interrupts an inductor current
    # starts that alternation at a size of L*di/ts. The step
    # that switches is taken as two backward-Euler half steps of the whole
    # system instead: network and devices share every implicit coefficient with
    # the theta step (network matrix, device port blocks), so nothing is
    # refactored and only the explicit history terms change. The devices lead in
    # with a half step at the end of the previous step, so both halves start
    # from states on the network's time grid. Two half steps cover a step only at
    # theta = 1/2; above it the theta step already damps the mode by
    # (1-theta)/theta per step and every step is left as it is.
    cda_fraction = _model_theta(model)
    cda_applies = cda_fraction == 0.5
    next_cda = False

    def device_data_at(step: int, time_s: float):
        """Device previews and Norton data, and the slack voltage, at ``time_s``."""
        stage_start = time.perf_counter()
        previews = [plan.device.block.preview_step() for plan in device_step_plan]
        # Checked before the outputs are used: a non-finite frame angle cannot
        # be rotated.
        for plan, preview in zip(device_step_plan, previews, strict=True):
            if not np.isfinite(preview).all():
                raise SimulationDivergenceError(
                    f"Device output became non-finite for bus {plan.bus_no} at step {step}."
                    + dynamic_shunt_divergence_hint(len(model.network.c_shunts), _model_theta(model))
                )
        step_cache = _build_device_step_cache(device_step_plan, previews)
        preview_outputs = (
            {cache.bus_no: cache.preview_output for cache in step_cache}
            if needs_preview_outputs
            else {}
        )
        reference_cache = None
        if reference_device is not None:
            reference_cache = _step_cache_for_device(step_cache, reference_device.bus_no)
        if reference_cache is not None:
            # Device-formed slack (B' voltage under the internal-EMF
            # decomposition). _reference_boundary_voltage_ab rotates the device's
            # formed voltage by output_frame_angle.
            slack_voltage = _reference_boundary_voltage_ab(
                model.boundary, reference_device, reference_cache.preview_output
            )
        else:
            slack_voltage = infinite_bus_voltage(time_s)
        timings["network_prepare_s"] += time.perf_counter() - stage_start
        return step_cache, preview_outputs, reference_cache, slack_voltage

    def infinite_bus_voltage(step_time: float) -> np.ndarray:
        voltage = model.boundary.voltage_alphabeta(step_time)
        return voltage

    def solve_network(step_cache, slack_voltage, *, backward_euler: bool):
        stage_start = time.perf_counter()
        solve = model.network.solve(
            slack_voltage_ab=slack_voltage,
            device_source_currents={cache.bus_no: cache.source_current_ab for cache in step_cache},
            device_conductances={cache.bus_no: cache.conductance for cache in step_cache},
            backward_euler=backward_euler,
        )
        timings["network_solve_s"] += time.perf_counter() - stage_start
        return solve

    def advance_devices(inputs: dict[int, np.ndarray], step: int, *, fraction: float, finish_step: bool) -> None:
        """Advance every device; ``finish_step`` also does the once-per-step bookkeeping."""
        stage_start = time.perf_counter()
        for device in model.devices:
            if control_ratio > 1 and device.control_enabled and device.block.spec.holds_control:
                device.block.update_sampled(
                    inputs[device.bus_no],
                    sampling_step=pipeline.is_sampling_step(step),
                    ratio=control_ratio,
                    fraction=fraction,
                    finish_step=finish_step,
                )
            elif finish_step:
                device.block.update(inputs[device.bus_no], fraction)
            else:
                device.block.advance(inputs[device.bus_no], fraction)
            if not np.all(np.isfinite(device.block.x)):
                raise SimulationDivergenceError(
                    f"State vector became non-finite for bus {device.bus_no} at step {step + 1}."
                    + dynamic_shunt_divergence_hint(len(model.network.c_shunts), _model_theta(model))
                )
        timings["device_update_s"] += time.perf_counter() - stage_start

    def commit_network(bus_voltages: dict[int, np.ndarray], *, backward_euler: bool) -> None:
        stage_start = time.perf_counter()
        model.network.commit(bus_voltages, backward_euler)
        timings["network_commit_s"] += time.perf_counter() - stage_start

    for index in range(steps + 1):
        current_time = float(times[index])
        cda = next_cda and index > 0
        if index > 0:
            if cda:
                # First half step, to t - (1 - theta)*ts, of network and devices
                # together. The devices led in with a theta step, so each half
                # starts from states on the network's grid; a device increment of
                # theta*W*f is exactly one backward-Euler step of theta*ts.
                substep_time = step_time(index - (1.0 - cda_fraction), model.ts)
                sub_cache, sub_previews, sub_ref_cache, sub_slack = device_data_at(
                    index, substep_time
                )
                sub_solve = solve_network(sub_cache, sub_slack, backward_euler=True)
                sub_voltages_ab = sub_solve.bus_voltages_ab
                sub_currents_ab = sub_solve.branch_currents_ab
                _correct_port_states(sub_cache, sub_voltages_ab)
                if reference_device is not None:
                    _sync_reference_device_to_network(
                        device=reference_device,
                        current_plan=reference_current_plan,
                        preview=sub_ref_cache.preview_output if sub_ref_cache is not None else None,
                        bus_voltages_ab=sub_voltages_ab,
                        branch_currents=sub_currents_ab,
                    )
                    sub_previews[reference_device.bus_no] = reference_device.block.preview_output()
                if isinstance(pipeline, DirectControlPipeline):
                    sub_inputs = _build_direct_runtime_inputs(sub_cache, sub_voltages_ab, direct_cohort_plan)
                    sub_input_vectors = {
                        bus_no: item.input_vector for bus_no, item in sub_inputs.items()
                    }
                else:
                    # The information layer samples once per step: hold the last
                    # step's inputs apart from the half step's terminal voltage.
                    sub_input_vectors = {}
                    for cache in sub_cache:
                        held = runtime_inputs[cache.bus_no].input_vector.copy()
                        held[:2] = _local_voltage(sub_voltages_ab[cache.bus_no], cache.theta)
                        sub_input_vectors[cache.bus_no] = held
                for cache in sub_cache:
                    cache.device.block.commit_input(sub_input_vectors[cache.bus_no])
                advance_devices(
                    sub_input_vectors,
                    index,
                    fraction=cda_fraction,
                    finish_step=False,
                )
                commit_network(sub_voltages_ab, backward_euler=True)

            step_cache, preview_outputs, reference_cache, slack_voltage = device_data_at(
                index, current_time
            )
            solve = solve_network(step_cache, slack_voltage, backward_euler=cda)
            bus_voltages_ab = solve.bus_voltages_ab
            branch_currents = solve.branch_currents_ab
            _correct_port_states(step_cache, bus_voltages_ab)
            if reference_device is not None:
                _sync_reference_device_to_network(
                    device=reference_device,
                    current_plan=reference_current_plan,
                    preview=reference_cache.preview_output if reference_cache is not None else None,
                    bus_voltages_ab=bus_voltages_ab,
                    branch_currents=branch_currents,
                )
                preview_outputs[reference_device.bus_no] = reference_device.block.preview_output()

            stage_start = time.perf_counter()
            if isinstance(pipeline, DirectControlPipeline):
                runtime_inputs = _build_direct_runtime_inputs(step_cache, bus_voltages_ab, direct_cohort_plan)
            else:
                runtime_inputs = pipeline.build_inputs(
                    model,
                    current_time=current_time,
                    step=index,
                    bus_voltages_ab=bus_voltages_ab,
                    preview_outputs=preview_outputs,
                )
            timings["pipeline_inputs_s"] += time.perf_counter() - stage_start

            stage_start = time.perf_counter()
            for cache in step_cache:
                cache.device.block.commit_input(runtime_inputs[cache.bus_no].input_vector)
            timings["device_output_commit_s"] += time.perf_counter() - stage_start

        next_cda = cda_applies and _switching_leaves_an_inductive_node(model)

        stage_start = time.perf_counter()
        active_recorder.record(
            step=index,
            current_time=current_time,
            bus_voltages_ab=bus_voltages_ab,
            runtime_inputs=runtime_inputs,
        )
        timings["trace_record_s"] += time.perf_counter() - stage_start

        if progress_callback is not None and (index == 0 or index == steps or index % callback_stride == 0):
            progress_callback(
                {
                    "step": int(index),
                    "total_steps": int(steps),
                    "time_s": current_time,
                    "progress": 1.0 if steps <= 0 else float(index / steps),
                    "mode": mode_name,
                }
            )

        if index < steps:
            # Before a switching step the devices advance only theta of the step,
            # onto the network's time grid, where its first half step starts.
            advance_devices(
                {bus_no: item.input_vector for bus_no, item in runtime_inputs.items()},
                index,
                fraction=cda_fraction if next_cda else 1.0,
                finish_step=True,
            )
            commit_network(bus_voltages_ab, backward_euler=cda)

    start = time.perf_counter()
    traces = active_recorder.to_dataframe()
    timings["dataframe_build_s"] = time.perf_counter() - start
    # Buses and branches of grid.json only, like the recorded columns: an
    # internal node a model adds (a grid-forming slack's internal EMF bus) is
    # not part of the case.
    grid_buses = set(all_bus_numbers(model.case))
    summary = {
        "mode": mode_name,
        "t_stop": float(t_stop),
        "ts": float(model.ts),
        "steps": steps,
        # Effective numerical configuration, for reproducibility of the result.
        "theta": _model_theta(model),
        "timings": {key: float(value) for key, value in timings.items()},
        "state_names": list(model.state_names),
        # Generation positive, like the devices' P/Q in grid.json and the recorded powers.
        "power_flow": {
            str(bus_no): {
                "p": -float(result.p_load_convention),
                "q": -float(result.q_load_convention),
                "voltage_mag": float(result.voltage_mag),
                "angle_rad": float(result.angle_rad),
                "frequency_hz": float(result.omega) / (2.0 * np.pi),
            }
            for bus_no, result in model.power_flow.items()
        },
        # The last row of traces.csv, column by column.
        "final_values": {} if traces.empty else _final_trace_values(traces),
        "final_device_states": {
            str(device.bus_no): {
                name: float(value)
                for name, value in zip(device.state_names, device.block.port_state, strict=True)
            }
            for device in model.devices
        },
        "final_bus_voltages_ab": {
            str(bus_no): [float(value) for value in bus_voltages_ab[bus_no]]
            for bus_no in sorted(bus_voltages_ab)
            if bus_no in grid_buses
        },
        "final_branch_currents_ab": {
            label: [float(value) for value in current]
            for label, branch, current in zip(
                branch_labels(model.network.branches), model.network.branches, branch_currents, strict=True
            )
            if branch.from_bus in grid_buses and branch.to_bus in grid_buses
        },
    }
    if isinstance(pipeline, InformationControlPipeline):
        summary.update(pipeline.final_summary())
    result = SimulationResult(traces=traces, summary=summary, output_dir=None)
    return result


def _final_trace_values(traces: pd.DataFrame) -> dict[str, object]:
    return {
        column: value if isinstance(value, str) else float(value)
        for column, value in traces.iloc[-1].items()
    }


def _apply_saturation_setting(model, enabled: bool) -> None:
    for device in model.devices:
        setter = getattr(device.block, "set_saturation_enabled", None)
        if callable(setter):
            setter(enabled)


def _reference_device(model):
    reference_bus_no = getattr(model, "reference_device_bus_no", None)
    if reference_bus_no is None:
        return None
    for device in model.devices:
        if device.bus_no == reference_bus_no:
            return device
    raise ValueError(f"Reference device bus {reference_bus_no} was not found in the dynamic device list.")


def _sync_reference_device_to_network(
    *,
    device,
    current_plan: NetBusCurrentPlan,
    preview: np.ndarray | None,
    bus_voltages_ab: dict[int, np.ndarray],
    branch_currents: Sequence[np.ndarray],
) -> None:
    preview = device.block.preview_output() if preview is None else preview
    theta = device.block.output_frame_angle(preview)
    port_current_ab = _net_bus_current_ab_from_plan(
        current_plan,
        bus_voltages_ab=bus_voltages_ab,
        branch_currents=branch_currents,
    )
    port_current_dq = alphabeta_to_dq(port_current_ab, theta)
    device.block.absorb_reference_port_current_dq(port_current_dq)


def _step_cache_for_device(step_cache: tuple[DeviceStepCache, ...], bus_no: int) -> DeviceStepCache | None:
    for cache in step_cache:
        if cache.bus_no == bus_no:
            return cache
    return None


def _reference_boundary_voltage_ab(boundary, device, preview: np.ndarray) -> np.ndarray:
    # Device-agnostic: each forming device builds its own reference voltage from
    # the cached preview. See models.infinite_bus.ReferenceForming.
    initial_voltage_mag = float(getattr(boundary, "initial_voltage_mag"))
    return device.block.formed_reference_voltage_ab(initial_voltage_mag, preview)


def _net_bus_current_plan(*, model, bus_no: int) -> NetBusCurrentPlan:
    branch_terms: list[tuple[int, float]] = []
    for branch_index, branch in enumerate(model.network.branches):
        if branch.from_bus == bus_no:
            branch_terms.append((branch_index, 1.0))
        elif branch.to_bus == bus_no:
            branch_terms.append((branch_index, -1.0))

    shunt_terms: list[tuple[np.ndarray, int]] = []
    for shunt in model.network.shunts:
        if shunt.bus_no == bus_no:
            shunt_terms.append((shunt.admittance_matrix, bus_no))

    return NetBusCurrentPlan(branch_terms=tuple(branch_terms), shunt_terms=tuple(shunt_terms))


def _net_bus_current_ab_from_plan(
    plan: NetBusCurrentPlan,
    *,
    bus_voltages_ab: dict[int, np.ndarray],
    branch_currents: Sequence[np.ndarray],
) -> np.ndarray:
    total_current = np.zeros(2, dtype=float)
    for branch_index, sign in plan.branch_terms:
        current = np.asarray(branch_currents[branch_index], dtype=float)
        if sign > 0.0:
            total_current += current
        else:
            total_current -= current
    for admittance_matrix, bus_no in plan.shunt_terms:
        total_current += admittance_matrix @ np.asarray(bus_voltages_ab[bus_no], dtype=float)
    return total_current


def _build_device_step_plan(model) -> tuple[DeviceStepPlan, ...]:
    plan: list[DeviceStepPlan] = []
    for device in model.devices:
        control_enabled = bool(device.control_enabled)
        default_command = device.default_command if control_enabled else None
        plan.append(
            DeviceStepPlan(
                bus_no=device.bus_no,
                device=device,
                control_enabled=control_enabled,
                default_command=default_command,
            )
        )
    return tuple(plan)


def _build_cohort_plan(device_step_plan: tuple[DeviceStepPlan, ...]) -> tuple[CohortPlan, ...]:
    """Group every device into homogeneous cohorts (computed once per run), in
    first-seen order: control devices by ``cohort_key``, passive devices by
    class and type."""
    groups: dict[tuple, list[int]] = {}
    group_cls: dict[tuple, type] = {}
    for index, plan in enumerate(device_step_plan):
        block = plan.device.block
        if plan.control_enabled:
            key = (True, *type(block).cohort_key(block))
        else:
            key = (False, type(block), getattr(block, "device_type", None))
        groups.setdefault(key, []).append(index)
        group_cls[key] = type(block)
    return tuple(
        CohortPlan(device_cls=group_cls[key], indices=tuple(indices), control_enabled=key[0])
        for key, indices in groups.items()
    )


def _correct_port_states(
    step_cache: tuple[DeviceStepCache, ...],
    bus_voltages_ab: dict[int, np.ndarray],
) -> None:
    """Bring every device's port_state to the step's solved terminal voltage."""
    for cache in step_cache:
        cache.device.block.correct_port_state(_local_voltage(bus_voltages_ab[cache.bus_no], cache.theta))


def _build_device_step_cache(
    device_step_plan: tuple[DeviceStepPlan, ...],
    previews: list[np.ndarray],
) -> tuple[DeviceStepCache, ...]:
    """Each device's Norton data at the step: its source current from the
    preview, and its conductance block read again (it may change each step)."""
    cache_entries: list[DeviceStepCache] = []
    for plan_index, plan in enumerate(device_step_plan):
        device = plan.device
        preview = previews[plan_index]
        theta = device.block.output_frame_angle(preview)
        source_current_ab = dq_to_alphabeta(device.block.output_current_local(preview), theta)
        conductance = device.block.virtual_conductance()
        cache_entries.append(
            DeviceStepCache(
                bus_no=plan.bus_no,
                device=device,
                control_enabled=plan.control_enabled,
                default_command=plan.default_command,
                preview_output=preview,
                theta=theta,
                source_current_ab=source_current_ab,
                conductance=conductance,
            )
        )
    return tuple(cache_entries)


def _build_direct_runtime_inputs(
    step_cache: tuple[DeviceStepCache, ...],
    bus_voltages_ab: dict[int, np.ndarray],
    cohort_plan: tuple[CohortPlan, ...],
) -> dict[int, DeviceRuntimeInput]:
    inputs: dict[int, DeviceRuntimeInput] = {}
    for cohort in cohort_plan:
        caches = [step_cache[i] for i in cohort.indices]
        blocks = [cache.device.block for cache in caches]
        # A passive cohort runs without commands.
        commands = [cache.default_command if cohort.control_enabled else None for cache in caches]
        result = cohort.device_cls.build_cohort_inputs(
            blocks, [bus_voltages_ab[cache.bus_no] for cache in caches], [cache.theta for cache in caches],
            [cache.preview_output for cache in caches], commands, control_enabled=cohort.control_enabled,
        )
        for slot, cache in enumerate(caches):
            inputs[cache.bus_no] = DeviceRuntimeInput(
                input_vector=result.input_vectors[slot],
                effective_measurements=result.effective_measurements[slot],
                report_measurements=None,
                command=commands[slot],
            )
    return inputs


def _local_voltage(bus_voltage_ab: np.ndarray, theta: float) -> np.ndarray:
    return alphabeta_to_dq(bus_voltage_ab, theta)


def _switching_leaves_an_inductive_node(model) -> bool:
    """Whether a switching event on the next step leaves a bus with only
    inductive paths: the one place that decides critical damping.

    The switching event is a switching element whose stamped conductance changes
    (a Type 40 fault applied or cleared, each zero-crossing latch per channel).

    A bus joined to the rest of the network by inductors only has an algebraic
    voltage, which the trapezoidal step maps to z = -1: interrupting an inductor
    current there starts an alternation nothing damps. A dynamic shunt capacitor
    on the bus makes that a physical LC oscillation, which the trapezoidal step
    should keep (a static susceptance is algebraic and does not), and the slack
    bus has no such mode. A conductance g damps the mode by (1 - r)/(1 + r) per
    step, r = g / y with y the bus's inductive companion conductance (lines and
    inductive device ports, ts/(2L) each), i.e. by a factor e within about
    1/(2r) steps. A
    conductance that does not do so within one fundamental period, Fs/f0 steps,
    leaves the alternation outliving the transient that started it, so the bus
    counts as inductive when r < f0*ts/2. (A fault's off-state conductance 1/Roff
    is such a leak.)
    """
    switched: list[tuple[int, tuple[int, ...], dict[int, np.ndarray]]] = []
    for device in model.devices:
        following = device.block.next_step_conductance()
        if following is None:
            continue
        present = device.block.virtual_conductance()
        channels = tuple(c for c in (0, 1) if following[c, c] != present[c, c])
        if channels:
            switched.append((device.bus_no, channels, {id(device): following}))
    return any(_bus_is_inductive(model, bus_no, channels, overrides) for bus_no, channels, overrides in switched)


def _bus_is_inductive(model, bus_no: int, channels: tuple[int, ...], overrides: dict[int, np.ndarray]) -> bool:
    """See _switching_leaves_an_inductive_node; ``overrides`` holds the next-step
    conductance of the switched device."""
    network = model.network
    if bus_no == network.slack_bus_no or any(c_shunt.bus_no == bus_no for c_shunt in network.c_shunts):
        return False
    # Inductive companion conductance of the bus at theta = 1/2: ts/(2L) per
    # line end (over tap^2 at the tapped from end, as it is stamped) -- the
    # first-order coefficient of the mode's decay.
    ts = float(model.ts)
    inductive = 0.0
    for branch in network.branches:
        if branch.from_bus == bus_no:
            inductive += ts / (2.0 * branch.inductance) / float(branch.tap_ratio) ** 2
        if branch.to_bus == bus_no:
            inductive += ts / (2.0 * branch.inductance)
    # Static shunts are algebraic: their conductance damps the mode, their
    # susceptance does not.
    conductance = np.zeros(2)
    for shunt in network.shunts:
        if shunt.bus_no == bus_no:
            conductance += shunt.conductance
    for device in model.devices:
        if device.bus_no != bus_no:
            continue
        block = device.block
        elec = list(block.elec_port_ios)
        if id(device) in overrides:
            conductance += np.diag(overrides[id(device)])
        elif getattr(block, "live_network_conductance", False):
            conductance += np.diag(block.virtual_conductance())
        elif elec:
            # A dynamic port: its block is the inductive companion of the port
            # inductance plus any direct feedthrough, which is a conductance.
            feedthrough = np.asarray(block.dk, dtype=float)[np.ix_(elec, elec)]
            conductance += np.diag(0.5 * (feedthrough + feedthrough.T))
            inductive += float(np.linalg.norm(np.asarray(block.gk)[np.ix_(elec, elec)] - feedthrough, 2))
    threshold = inductive * float(model.case.basic.fbase) * ts / 2.0
    return any(conductance[c] < threshold for c in channels)

