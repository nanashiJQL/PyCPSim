"""The scenario's per-device command schedule, resolved to simulation steps.

A ``device_command_schedule`` entry orders one device to a setpoint from a
given time on (piecewise-constant steps). The orders leave the dispatch node
through the ordinary dispatch -> station -> device message chain, so the
per-layer latencies apply. The standing orders are re-sent on EVERY dispatch
command round (piecewise state, not one-shot events). The simulation resolves
authored times once; ``current_commands_at_step(k)`` is then a pure function
of the integer step.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from pycpsim.models.base import DeviceCommand
from pycpsim.simulation.scenario import DeviceCommandScheduleEntry
from pycpsim.simulation.time_grid import first_step_at_or_after


def _entry_command(entry: DeviceCommandScheduleEntry) -> DeviceCommand:
    return DeviceCommand(
        p_ref=entry.p_ref,
        q_ref=entry.q_ref,
        v_ref=entry.v_ref,
        enable=entry.enable,
        curtailment=entry.curtailment,
    )


@dataclass(frozen=True)
class _DeviceSchedule:
    steps: tuple[int, ...]
    commands: tuple[DeviceCommand, ...]

    def current(self, step: int) -> DeviceCommand | None:
        index = bisect_right(self.steps, int(step))
        if index == 0:
            return None
        return self.commands[index - 1]


class CommandArbiter:
    """The standing scheduled command of each device.

    The scenario's device ids are checked against the information topology
    before a run (``scenario.validate_scenario_targets``).
    """

    def __init__(self, entries: tuple[DeviceCommandScheduleEntry, ...] = ()) -> None:
        per_device: dict[str, list[DeviceCommandScheduleEntry]] = {}
        for entry in entries:
            per_device.setdefault(entry.device_id, []).append(entry)
        self._entries = tuple(entries)
        self._schedule: dict[str, _DeviceSchedule] | None = None
        for device_id, device_entries in per_device.items():
            device_entries.sort(key=lambda item: item.t_s)
            times = tuple(item.t_s for item in device_entries)
            if len(set(times)) != len(times):
                raise ValueError(
                    f"device_command_schedule has duplicate t_s entries for {device_id!r}; "
                    "each (device, time) pair must be unique."
                )

    def prepare_time_grid(self, simulation_fs_hz: float) -> None:
        """Resolve every authored schedule time to an integer runtime step."""
        per_device: dict[str, list[DeviceCommandScheduleEntry]] = {}
        for entry in self._entries:
            per_device.setdefault(entry.device_id, []).append(entry)
        resolved: dict[str, _DeviceSchedule] = {}
        for device_id, entries in per_device.items():
            entries.sort(key=lambda item: item.t_s)
            steps: list[int] = []
            commands: list[DeviceCommand] = []
            for entry in entries:
                step = first_step_at_or_after(entry.t_s, simulation_fs_hz)
                command = _entry_command(entry)
                if steps and step == steps[-1]:
                    # Authored times are already sorted.  Preserve the baseline
                    # bisect-right behavior on a coarser runtime grid: the
                    # latest complete command in that step replaces the earlier
                    # one (commands are not field patches).
                    commands[-1] = command
                    continue
                steps.append(step)
                commands.append(command)
            resolved[device_id] = _DeviceSchedule(
                steps=tuple(steps),
                commands=tuple(commands),
            )
        self._schedule = resolved

    def current_commands_at_step(self, step: int) -> dict[str, DeviceCommand]:
        """Standing orders at an actual simulation step."""
        if self._schedule is None:
            if self._entries:
                raise RuntimeError("CommandArbiter.prepare_time_grid() must be called first.")
            return {}
        standing: dict[str, DeviceCommand] = {}
        for device_id, schedule in self._schedule.items():
            command = schedule.current(step)
            if command is not None:
                standing[device_id] = command
        return standing
