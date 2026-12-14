"""The traces every run records.

A run records four kinds of signal for its devices: frequency, terminal
voltage (phases a, b, c), active and reactive power, and -- in a run with an
information layer -- the command targets each device holds. The sampling
rate is the highest of 1000, 500, 250, 100, 50 and 10 Hz that divides the
simulation Fs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from pycpsim.data.case import simulation_fs_hz as normalize_simulation_fs_hz
from pycpsim.models.base import alphabeta_to_abc, alphabeta_to_dq, port_current_dq_names


_COMMAND_TARGET_FIELDS = ("p_ref", "q_ref", "v_ref")
_TWO_PI = 2.0 * math.pi
# Recording rates, highest first. A run records at the first one that evenly
# divides the simulation Fs (see scope_fs_hz).
_PREFERRED_SCOPE_FS_HZ = (1000, 500, 250, 100, 50, 10)


def scope_fs_hz(simulation_fs_hz: float) -> int:
    """Highest preferred recording rate that evenly divides ``simulation_fs_hz``.

    A fixed 1000 Hz rate cannot record a case whose Fs is not a multiple of
    1000 (Fs=12500, Fs=44100, ...). Falling back to the gcd keeps
    ``simulation_fs_hz % scope_fs_hz == 0`` for every possible Fs.
    """
    simulation_fs_hz = normalize_simulation_fs_hz(simulation_fs_hz)
    for candidate in _PREFERRED_SCOPE_FS_HZ:
        if simulation_fs_hz % candidate == 0:
            return candidate
    return math.gcd(simulation_fs_hz, _PREFERRED_SCOPE_FS_HZ[0])


def _command_names_for_type(type_code: int) -> tuple[str, ...]:
    """The recorded command targets a device type accepts."""
    from pycpsim.models.system import command_names_for_type

    commands = command_names_for_type(type_code)
    return tuple(name for name in _COMMAND_TARGET_FIELDS if name in commands)


def dynamic_device_buses(case) -> tuple[int, ...]:
    """Buses of every single-bus device that build_model makes a dynamic device.

    The device-type set comes from the device registry, so every registered
    device records its port signals; 40 (bus fault) records through the shared
    report chain as well (its port current is G(t)*V, the fault current).
    """
    from pycpsim.models.system import device_type_codes

    device_types = device_type_codes()
    return tuple(
        sorted(
            device.bus_no[0]
            for device in case.devices
            if len(device.bus_no) == 1 and device.type_code in device_types
        )
    )


def frequency_device_buses(case) -> tuple[int, ...]:
    """Dynamic devices that own a physical frequency state named ``w``."""
    from pycpsim.models.system import frequency_state_type_codes

    frequency_types = frequency_state_type_codes()
    return tuple(
        sorted(
            device.bus_no[0]
            for device in case.devices
            if len(device.bus_no) == 1 and device.type_code in frequency_types
        )
    )


def all_bus_numbers(case) -> tuple[int, ...]:
    return tuple(sorted(int(value) for value in case.bus_numbers()))


@dataclass(frozen=True)
class _FrequencyChannel:
    bus_no: int
    state_index: int
    column_name: str


@dataclass(frozen=True)
class _CommandChannel:
    bus_no: int
    name: str
    column_name: str


class ScopeRecorder:
    """Records the fixed signals of one run at ``scope_fs_hz`` of its Fs.

    Columns: ``time``, then per device ``frequency_hz``, ``v_a``/``v_b``/``v_c``,
    ``p``/``q`` and, with ``record_commands`` (information mode), one
    ``cmd_<name>`` column per command target the device accepts.
    """

    def __init__(self, model, steps: int, *, record_commands: bool) -> None:
        case = model.case
        self.scope_fs_hz = scope_fs_hz(case.basic.fs)
        stride = normalize_simulation_fs_hz(case.basic.fs) // self.scope_fs_hz
        self.sample_steps = list(range(0, steps + 1, stride))
        if not self.sample_steps or self.sample_steps[-1] != steps:
            self.sample_steps.append(steps)
        self._sample_step_set = set(self.sample_steps)
        self._write_index = 0
        self._device_by_bus = {device.bus_no: device for device in model.devices}
        self.device_buses = dynamic_device_buses(case)
        self.frequency_channels = tuple(
            _FrequencyChannel(
                bus_no,
                self._device_by_bus[bus_no].block.signal_list()[0].index("w"),
                f"device.bus{bus_no}.frequency_hz",
            )
            for bus_no in frequency_device_buses(case)
        )
        self.command_channels = (
            tuple(
                _CommandChannel(bus_no, name, f"device.bus{bus_no}.cmd_{name}")
                for bus_no in self.device_buses
                for name in _command_names_for_type(self._device_by_bus[bus_no].type_code)
            )
            if record_commands
            else ()
        )
        rows = len(self.sample_steps)
        self.times = np.zeros(rows, dtype=float)
        self.frequency_data = np.zeros((rows, len(self.frequency_channels)), dtype=float)
        self.voltage_ab_data = np.zeros((rows, len(self.device_buses), 2), dtype=float)
        self.power_data = np.zeros((rows, len(self.device_buses), 2), dtype=float)
        self.command_data = np.zeros((rows, len(self.command_channels)), dtype=float)

    def record(
        self,
        *,
        step: int,
        current_time: float,
        bus_voltages_ab: dict[int, np.ndarray],
        runtime_inputs: dict[int, object],
    ) -> None:
        """Record one step if it is a sample step."""
        if step not in self._sample_step_set:
            return
        row_index = self._write_index
        self.times[row_index] = float(current_time)
        for channel_index, channel in enumerate(self.frequency_channels):
            device = self._device_by_bus[channel.bus_no]
            # The model state w is in rad/s; the recorded frequency is in Hz.
            self.frequency_data[row_index, channel_index] = float(device.block.port_state[channel.state_index]) / _TWO_PI
        for index, bus_no in enumerate(self.device_buses):
            self.voltage_ab_data[row_index, index, :] = np.asarray(bus_voltages_ab[bus_no], dtype=float).reshape(2)
            self.power_data[row_index, index, :] = _device_pq(
                self._device_by_bus[bus_no],
                bus_voltages_ab[bus_no],
                runtime_inputs.get(bus_no),
            )
        for channel_index, channel in enumerate(self.command_channels):
            runtime_input = runtime_inputs.get(channel.bus_no)
            command = None if runtime_input is None else runtime_input.command
            if command is None:
                command = self._device_by_bus[channel.bus_no].default_command
            self.command_data[row_index, channel_index] = _optional_command_value(command, channel.name)
        self._write_index += 1

    def to_dataframe(self) -> pd.DataFrame:
        rows = self._write_index
        data: dict[str, object] = {"time": self.times[:rows]}
        for channel_index, channel in enumerate(self.frequency_channels):
            data[channel.column_name] = self.frequency_data[:rows, channel_index]
        for index, bus_no in enumerate(self.device_buses):
            abc = np.array([alphabeta_to_abc(values) for values in self.voltage_ab_data[:rows, index, :]], dtype=float)
            data[f"device.bus{bus_no}.v_a"] = abc[:, 0]
            data[f"device.bus{bus_no}.v_b"] = abc[:, 1]
            data[f"device.bus{bus_no}.v_c"] = abc[:, 2]
        for index, bus_no in enumerate(self.device_buses):
            data[f"device.bus{bus_no}.p"] = self.power_data[:rows, index, 0]
            data[f"device.bus{bus_no}.q"] = self.power_data[:rows, index, 1]
        for channel_index, channel in enumerate(self.command_channels):
            data[channel.column_name] = self.command_data[:rows, channel_index]
        return pd.DataFrame(data)


def _device_pq(device, bus_voltage_ab: np.ndarray, runtime_input: object | None) -> tuple[float, float]:
    """Generation-positive P and Q at the device's grid port.

    Voltage and port current are read in the device's dq frame: from the
    control measurements when the device has them, else from the bus voltage
    and the report port current. A GFM's filter-inductor current is not the
    port current (the two differ by the filter-capacitor current, about
    wCf*V^2 in Q), so the port current is read through the device's declared
    names (``port_current_dq_names``).
    """
    preview = _preview_output(device)
    report_values = _report_measurements(device, bus_voltage_ab, preview, runtime_input)
    effective_values = _effective_measurements(device, bus_voltage_ab, preview, runtime_input)
    theta = _output_frame_angle(device, preview)
    voltage_dq = alphabeta_to_dq(np.asarray(bus_voltage_ab, dtype=float).reshape(2), theta)
    v_d = _float_value(effective_values.get("v_d", voltage_dq[0]))
    v_q = _float_value(effective_values.get("v_q", voltage_dq[1]))
    current_ab = np.array(
        [
            _float_value(report_values.get("i_alpha", 0.0)),
            _float_value(report_values.get("i_beta", 0.0)),
        ],
        dtype=float,
    )
    current_dq = alphabeta_to_dq(current_ab, theta)
    i_d_name, i_q_name = port_current_dq_names(device.block)
    measured_current_dq = np.array(
        [
            _float_value(effective_values.get(i_d_name, current_dq[0])),
            _float_value(effective_values.get(i_q_name, current_dq[1])),
        ],
        dtype=float,
    )
    # The device's current convention is consumption-positive; the recorded
    # current, and so the power, flows out of the device into the grid.
    i_d = -_float_value(measured_current_dq[0])
    i_q = -_float_value(measured_current_dq[1])
    return v_d * i_d + v_q * i_q, v_q * i_d - v_d * i_q


def _preview_output(device) -> np.ndarray:
    if device.control_enabled:
        return np.asarray(device.block.preview_output(), dtype=float)
    return np.asarray(device.block.preview_output(device.block.u_e), dtype=float)


def _output_frame_angle(device, preview: np.ndarray) -> float:
    try:
        return float(device.block.output_frame_angle(preview))
    except Exception:
        return 0.0


def _report_measurements(
    device,
    bus_voltage_ab: np.ndarray,
    preview: np.ndarray,
    runtime_input: object | None,
) -> dict[str, float]:
    bundle = None if runtime_input is None else runtime_input.report_measurements
    if bundle is None:
        try:
            bundle = device.block.make_report_measurements(bus_voltage_ab, preview)
        except Exception:
            bundle = None
    values = bundle.values if bundle is not None else {}
    return dict(values) if isinstance(values, dict) else {}


def _effective_measurements(
    device,
    bus_voltage_ab: np.ndarray,
    preview: np.ndarray,
    runtime_input: object | None,
) -> dict[str, float]:
    bundle = None if runtime_input is None else runtime_input.effective_measurements
    if bundle is None:
        try:
            adc_bundle = device.block.make_local_adc_measurements(bus_voltage_ab, preview)
            bundle = device.block.adc_to_control_measurements(adc_bundle, preview)
        except Exception:
            bundle = None
    values = bundle.values if bundle is not None else {}
    return dict(values) if isinstance(values, dict) else {}


def _optional_command_value(command: object | None, field_name: str) -> float:
    if command is None:
        return 0.0
    value = getattr(command, field_name)
    return 0.0 if value is None else _float_value(value)


def _float_value(value: object) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if np.isfinite(result) else 0.0
