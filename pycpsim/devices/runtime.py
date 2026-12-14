"""Run a contract device inside a ``ModelAdvanceBlock``.

``ContractDevice.state_space_equ(x, u, call_flag)`` is the thin adapter every
caller uses (the runner, the linearization, the port models, the
information-layer loop). It calls the type's device functions as written, on
named views of the arrays.
"""

from __future__ import annotations

from functools import cache
import math
from operator import attrgetter
from typing import ClassVar

import numpy as np

from pycpsim.devices.compiler import device_program
from pycpsim.devices.contract import (
    FIXED_COMMAND_FIELDS, ROLE_ARGUMENTS, VIEW_NAMES, WRITABLE_VIEWS,
    DeviceContractError, DeviceSpec, _view_class, named_view,
)
from pycpsim.models.base import CohortInputResult, DeviceCommand, MeasurementBundle, alphabeta_to_dq, dq_to_alphabeta


# Shared empty command row for a type without commands.
_NO_VALUES = np.zeros(0)


@cache
def command_expander(spec: DeviceSpec):
    """``spec``'s command expansion as one generated function, in declaration
    order with a presence flag after each nullable field: a runner usually
    builds a new default command every step, so it is expanded every step.
    Fields the type does not declare are not read: each command source is
    checked against ``spec.commands`` where it is configured
    (``models.system.reject_undeclared_commands``)."""
    unknown = [name for name in spec.commands if name not in DeviceCommand.__dataclass_fields__]
    if unknown:
        raise DeviceContractError(f"Type {spec.type_code}: commands {unknown} are not DeviceCommand fields.")
    lines, values = ["def expand(command):"], []
    for k, name in enumerate(spec.commands):
        read = f"command.{name}"
        if name == "enable":
            values.append(f"1.0 if {read} else 0.0")
        elif name in FIXED_COMMAND_FIELDS:
            values.append(f"float({read})")
        else:
            lines.append(f"    value{k} = {read}")
            values += [f"0.0 if value{k} is None else float(value{k})", f"0.0 if value{k} is None else 1.0"]
    lines.append(f"    return np.array(({''.join(value + ', ' for value in values)}), dtype=float)")
    namespace = {"np": np}
    exec(compile("\n".join(lines), f"<commands of device type {spec.type_code}>", "exec"), namespace)
    return namespace["expand"]


class ContractDevice:
    """Mixin for a block whose equations are a ``DeviceSpec`` and its device functions.

    The concrete class lists its declarations in ``SPECS`` (type code ->
    spec) and calls ``_init_contract`` from ``__init__``; runtime constants are
    attributes of the block named as in ``spec.runtime_consts``.
    """

    SPECS: ClassVar[dict[int, DeviceSpec]] = {}

    @classmethod
    def spec_for(cls, device_type: int) -> DeviceSpec:
        try:
            return cls.SPECS[int(device_type)]
        except KeyError:
            raise ValueError(f"{cls.__name__} does not implement device type {device_type}.") from None

    @property
    def control_input_names(self) -> tuple[str, ...]:
        return self.spec.inputs

    def _init_contract(self) -> None:
        spec = self.spec_for(self.device_type)
        if len(self.para) != len(spec.params):
            raise ValueError(
                f"Type {spec.type_code} takes {len(spec.params)} parameters, got {len(self.para)}."
            )
        # A mixin that changes how the block advances is there exactly when the
        # declaration asks for it, and ahead of ContractDevice so it takes effect.
        mro = type(self).__mro__
        for mixin, declared in ((DiscreteDevice, spec.discrete), (ReferenceFormingDevice, spec.forms_reference)):
            if (mixin in mro) != declared:
                raise DeviceContractError(
                    f"Type {spec.type_code} {'declares' if declared else 'does not declare'} what "
                    f"{mixin.__name__} implements, but {type(self).__name__} "
                    f"{'does not include' if declared else 'includes'} it."
                )
            if declared and mro.index(mixin) > mro.index(ContractDevice):
                raise DeviceContractError(f"{type(self).__name__} must list {mixin.__name__} ahead of ContractDevice.")
        self.spec = spec
        self._p_key = None
        # The held control outputs of the last sampling step (update_sampled).
        self._held_control_outputs: np.ndarray | None = None
        self._bind_program()

    def _bind_program(self) -> None:
        spec = self.spec
        self._program = device_program(spec)
        self._views = tuple(
            _view_class(spec.view_names(view), view in WRITABLE_VIEWS, f"T{spec.type_code}_{view}")
            for view in VIEW_NAMES
        )
        self._input_views = tuple(self._views[VIEW_NAMES.index(name)] for name in ROLE_ARGUMENTS["inputs"])
        self._expand_command = command_expander(spec)
        first, second = spec.indices("y", spec.port_current_outputs)
        self._port_outputs = slice(first, first + 2) if second == first + 1 else [first, second]
        self._frame_output = None if spec.frame_angle_output is None else spec.index("y", spec.frame_angle_output)
        self._report_current = ("conductance" if spec.report_current == ("conductance",) else
                                spec.indices("x", spec.report_current) if spec.report_current is not None else None)
        self._report_frequency = None if spec.report_frequency is None else spec.index("x", spec.report_frequency)
        names = spec.runtime_consts
        self._read_consts = attrgetter(*names) if len(names) > 1 else lambda block: tuple(getattr(block, name) for name in names)
        self._control_state_indices = list(spec.indices("x", spec.control_states))
        self._held_link_indices = list(spec.indices("m", spec.held_control_outputs))

    # -- the parameter array p --------------------------------------------
    def contract_parameters(self) -> list[float]:
        """``p`` for the current parameters and runtime constants (rebuilt when either changes)."""
        consts = self._read_consts(self)
        key = (self.para.tobytes(), consts)
        if key != self._p_key:
            spec = self.spec
            values = [*(float(value) for value in self.para), *(0.0,) * len(spec.derived), *(float(value) for value in consts)]
            derive = self._program.functions.get("derive")
            if derive is not None:
                derive(named_view(spec, "p", values, writable=True))
            self._p_list = values
            self._p_key = key
        return self._p_list

    @property
    def params(self):
        """Read-only named view of ``p``: user parameters, derived constants, runtime constants."""
        return self._views[2](self.contract_parameters())

    # -- declaration-driven block protocol ----------------------------------------------
    def signal_list(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        # By type, so it also answers for a block that is not set up yet.
        spec = self.spec_for(self.device_type)
        return spec.states, spec.inputs, spec.outputs

    def output_current_local(self, output: np.ndarray) -> np.ndarray:
        return np.asarray(output, dtype=float)[self._port_outputs]

    def output_frame_angle(self, output: np.ndarray) -> float:
        return float(output[self._frame_output])

    def port_time_frequency(self) -> float | None:
        """Read the declared frequency at the port time; None selects the base frequency."""
        return None if self._report_frequency is None else float(self.port_state[self._report_frequency])

    def _port_vi_ab(self, bus_voltage_ab, preview_output) -> tuple[float, float, float, float]:
        """Report voltage and current from the same declaration as the generated loop."""
        source = self._report_current
        if source is None:
            return super()._port_vi_ab(bus_voltage_ab, preview_output)
        if source == "conductance":
            voltage = np.asarray(bus_voltage_ab, dtype=float).reshape(2)
            current = self.virtual_conductance() @ voltage
        else:
            theta = self.output_frame_angle(preview_output)
            d, q = source
            current_dq = np.array([float(self.port_state[d]), float(self.port_state[q])], dtype=float)
            current = dq_to_alphabeta(current_dq, theta)
            voltage = bus_voltage_ab
        return float(voltage[0]), float(voltage[1]), float(current[0]), float(current[1])

    def make_report_measurements(self, bus_voltage_ab, preview_output) -> MeasurementBundle:
        if self._report_current is None:
            return super().make_report_measurements(bus_voltage_ab, preview_output)
        values = self._port_vi_ab(bus_voltage_ab, preview_output)
        return MeasurementBundle(dict(zip(("v_alpha", "v_beta", "i_alpha", "i_beta"), values)))

    def set_saturation_enabled(self, enabled: bool) -> None:
        self.saturation_enabled = bool(enabled)

    def absorb_reference_port_current_dq(self, current_dq: np.ndarray) -> None:
        """Network port current (generation positive) written into the declared port-current states."""
        signs = self.spec.port_current_state_signs
        self.absorb_network_states(
            tuple(index for index, _ in signs),
            tuple(sign * float(current_dq[k]) for k, (_, sign) in enumerate(signs)),
        )

    # -- input assembly -------------------------------------------------------
    def check_command(self, command: DeviceCommand) -> None:
        """Observe a validated command (for device-owned warnings)."""

    def _command_vector(self, command: DeviceCommand | None) -> np.ndarray:
        if not self.spec.commands and command is None:
            return _NO_VALUES
        if command is None:
            command = self.device_command
        # DeviceCommand is frozen. The runner commonly holds the same command
        # for many steps.
        if command is not getattr(self, "_last_command", None):
            vector = self._expand_command(command)
            self.check_command(command)
            self._last_command_vector = vector
            self._last_command = command
        else:
            self.check_command(command)
        return self._last_command_vector

    def _input_state(self) -> np.ndarray:
        return self.port_state if hasattr(self, "port_state") else self.x_e

    def build_input_vector(self, bus_voltage_local, measurements=None, command=None) -> np.ndarray:
        """Assemble inputs from processed measurements and the current command.

        Measurement processing stays in the ADC/control chain. Live values
        are read on every call; operating-point constants belong to ``p``.
        """
        return self._build_inputs(bus_voltage_local, measurements, command, self._input_state())

    def _build_inputs(self, bus_voltage_local, measurements, command, x) -> np.ndarray:
        spec = self.spec
        v = np.ascontiguousarray(bus_voltage_local, dtype=float).reshape(2)
        meas = [float(measurements.values[name]) for name in spec.measurements]
        cmd = self._command_vector(command)
        d = [float(getattr(self, name)) for name in spec.live_values]
        un = np.zeros(len(spec.inputs))
        # Python floats preserve the scalar arithmetic, including signed zero.
        values = (v.tolist(), meas, x.tolist(), cmd.tolist(), d, self.contract_parameters())
        self._program.functions["inputs"](
            *(view(value) for view, value in zip(self._input_views, values)),
            self._input_views[-1](un),
        )
        return un

    @classmethod
    def build_cohort_inputs(cls, blocks, bus_voltages_ab, thetas, previews, commands, *, control_enabled) -> CohortInputResult:
        """Measurements and inputs of a homogeneous cohort, aligned to ``blocks``.

        A device that declares its rotations is measured by the generated
        ``_pc_measure`` (``compiler.measurement_source``). A port that
        measures a network current instead keeps its ADC chain; a passive
        cohort (``control_enabled=False``) reads only its local voltage.
        """
        n = len(blocks)
        if not n:
            return CohortInputResult([], [])
        first = blocks[0]
        spec = first.spec
        bus = np.ascontiguousarray(bus_voltages_ab, dtype=float).reshape(n, 2)
        X = np.array([b._input_state() for b in blocks])
        if control_enabled and spec.measured_voltage:
            CS = np.array([(math.cos(theta), math.sin(theta)) for theta in thetas])
            MEAS = np.empty((n, len(spec.measurements)))
            V = np.empty((n, 2))
            for k in range(n):
                v, meas = [0.0, 0.0], [0.0] * MEAS.shape[1]
                first._program.measure(*CS[k].tolist(), bus[k].tolist(), X[k].tolist(), v, meas)
                V[k], MEAS[k] = v, meas
            effective = [MeasurementBundle(dict(zip(spec.measurements, row))) for row in MEAS.tolist()]
        else:
            if control_enabled:
                effective = [
                    b.adc_to_control_measurements(b.make_local_adc_measurements(ab, preview), preview)
                    for b, ab, preview in zip(blocks, bus, previews)
                ]
            else:
                effective = [None] * n
            V = [alphabeta_to_dq(ab, theta) for ab, theta in zip(bus, thetas)]
        return CohortInputResult(
            [b._build_inputs(V[k], effective[k], c, X[k]) for k, (b, c) in enumerate(zip(blocks, commands))],
            effective,
        )

    # -- the adapter ------------------------------------------------------------
    def _check_layout(self, n_states: int, n_inputs: int, where: str) -> None:
        # A vector of the wrong length fails here, with the layout named, not
        # as an IndexError inside a device function or with values ignored.
        spec = self.spec
        if n_states != len(spec.states) or n_inputs != len(spec.inputs):
            raise ValueError(
                f"Type {spec.type_code} takes {len(spec.states)} states and {len(spec.inputs)} inputs; "
                f"{where} has {n_states} and {n_inputs}."
            )

    def setup(self) -> None:
        # Every setup, first or on a reused model, takes the operating point
        # from the power flow again and linearizes there.
        super().setup()
        self._equilibrium_live_values = {name: float(getattr(self, name)) for name in self.spec.live_values
                                         if name not in self.spec.live_from_states}

    def reset(self) -> None:
        for name, value in self._equilibrium_live_values.items():
            setattr(self, name, value)
        self._held_control_outputs = None
        super().reset()

    def update_sampled(self, u: np.ndarray, *, sampling_step: bool, ratio: int, fraction: float, finish_step: bool) -> None:
        """``update`` (``advance`` when not ``finish_step``) of a block whose
        controller samples every ``ratio`` > 1 steps (``spec.holds_control``).

        On a sampling step the control states take the increment of the whole
        period, ``ratio`` steps; off it they keep their values and the held
        control outputs keep those of the last sampling step (zero-order
        hold). A critical-damping substep (``finish_step`` False) is never a
        sampling step, and a sampling step that leads into one (``fraction``
        < 1) still gives the control states a whole period.
        """
        sampling_step = sampling_step and finish_step
        before = self.x.copy()
        self.advance_by(self._sampled_derivatives(self.x, u, sampling_step=sampling_step, ratio=float(ratio)), fraction)
        if finish_step:
            self.end_step()
        for index in self._control_state_indices:
            if not sampling_step:
                self.x[index] = before[index]
            elif fraction != 1.0:
                self.x[index] = before[index] + (self.x[index] - before[index]) / fraction

    def state_space_equ(self, x: np.ndarray, u: np.ndarray, call_flag: int) -> np.ndarray:
        # The common float64 case skips asarray.
        x = x.ravel() if type(x) is np.ndarray and x.dtype == np.float64 else np.asarray(x, dtype=float).ravel()
        u = u.ravel() if type(u) is np.ndarray and u.dtype == np.float64 else np.asarray(u, dtype=float).ravel()
        self._check_layout(x.shape[0], u.shape[0], "the call")
        p = self.contract_parameters()
        if call_flag == 2:
            views = self._views
            y = [0.0] * len(self.spec.outputs)
            self._program.functions["outputs"](views[0](x.tolist()), views[1](u.tolist()), views[2](p), views[5](y))
            return np.array(y, dtype=float)
        if call_flag != 1:
            raise ValueError("call_flag must be 1 or 2.")
        views = self._views
        xs, us, ps = views[0](x.tolist()), views[1](u.tolist()), views[2](p)
        dx = [0.0] * len(self.spec.states)
        functions = self._program.functions
        if not self.spec.stages:
            functions["derivatives"](xs, us, ps, views[4](dx))
        else:
            m = views[3]([0.0] * len(self.spec.link))
            dxs = views[4](dx)
            for role in self.spec.stages:
                functions[role](xs, us, ps, m, dxs)
        return np.array(dx, dtype=float)

    def _sampled_derivatives(self, x: np.ndarray, u: np.ndarray, *, sampling_step: bool, ratio: float) -> np.ndarray:
        """Derivatives under update_sampled, stage by stage: the held control
        outputs are taken on a sampling step and replace the control stage's
        writes off it; the control states' derivatives are scaled by h on a
        sampling step and zero off it."""
        x = np.asarray(x, dtype=float).ravel()
        u = np.asarray(u, dtype=float).ravel()
        self._check_layout(x.shape[0], u.shape[0], "the call")
        p = self.contract_parameters()
        spec, views = self.spec, self._views
        dx = np.zeros(len(spec.states))
        m = np.zeros(len(spec.link))
        xs, us, ps = views[0](x.tolist()), views[1](u.tolist()), views[2](p)
        held = self._held_link_indices
        for role in spec.stages:
            self._program.functions[role](xs, us, ps, views[3](m), views[4](dx))
            if role == "control":
                if sampling_step:
                    self._held_control_outputs = m[held]
                else:
                    m[held] = self._held_control_outputs
        if sampling_step:
            dx[self._control_state_indices] *= ratio
        else:
            dx[self._control_state_indices] = 0.0
        return dx


class DiscreteDevice:
    """Mixin (ahead of ``ContractDevice``) for a ``discrete`` device: no
    continuous dynamics; ``discrete_update`` maps the state once at the end of
    each step (a critical-damping substep leaves it), and ``conductance`` gives
    the full alpha/beta port admittance the network stamps."""


    def state_space_equ(self, x: np.ndarray, u: np.ndarray, call_flag: int) -> np.ndarray:
        if call_flag == 1:
            self._check_layout(np.size(x), np.size(u), "the call")
            return np.zeros(len(self.spec.states))
        return super().state_space_equ(x, u, call_flag)

    def advance(self, u: np.ndarray, fraction: float = 1.0) -> None:
        del u, fraction

    def update(self, u: np.ndarray, fraction: float = 1.0) -> None:
        del fraction  # the step's map, whatever substep finishes it
        u = np.asarray(u, dtype=float).ravel()
        self._check_layout(self.x.size, u.size, "the update")
        xn = self._discrete_next_state(u)
        self.x[:] = xn
        self.timer += self.ts

    def _discrete_next_state(self, u: np.ndarray) -> np.ndarray:
        xn = self.x.copy()
        views = self._views
        self._program.functions["discrete_update"](views[0](self.x), views[1](u), views[2](self.contract_parameters()), views[6](xn))
        return xn

    def next_step_conductance(self) -> np.ndarray | None:
        """Preview a declared switch using committed input, without changing runtime state."""
        if not self.spec.switching:
            return None
        u = np.asarray(self.uk, dtype=float).ravel()
        self._check_layout(self.x.size, u.size, "the conductance preview")
        return self._discrete_conductance(self._discrete_next_state(u))

    def virtual_conductance(self) -> np.ndarray:
        return self._discrete_conductance(self.x)

    def _discrete_conductance(self, x: np.ndarray) -> np.ndarray:
        g = np.zeros(4)
        views = self._views
        self._program.functions["conductance"](views[0](x), views[2](self.contract_parameters()), views[7](g))
        return g.reshape(2, 2)


class ReferenceFormingDevice:
    """Mixin for a type that can form the network reference (``forms_reference``):
    the ``ReferenceForming`` capability, from its ``reference_emf``. List it
    ahead of ``ContractDevice``."""

    def reference_emf_dq(self, x, y, initial_voltage_mag: float = 0.0) -> np.ndarray:
        """``reference_emf`` of a forming device at state ``x`` and outputs ``y``,
        its EMF seeded at (``initial_voltage_mag``, 0)."""
        x = np.ascontiguousarray(x, dtype=float).ravel()
        y = np.ascontiguousarray(y, dtype=float).ravel()
        e_list = [float(initial_voltage_mag), 0.0]
        views = self._views
        self._program.functions["reference_emf"](
            views[0](x.tolist()), views[2](self.contract_parameters()), views[5](y.tolist()), views[VIEW_NAMES.index("e")](e_list),
        )
        return np.array(e_list)

    def formed_reference_voltage_ab(self, initial_voltage_mag: float, preview=None) -> np.ndarray:
        """The slack voltage a forming device imposes as the network reference:
        its ``reference_emf`` from the integrator state at the frame angle (see
        ``DeviceSpec.forms_reference``)."""
        preview = self.preview_output() if preview is None else preview
        e = self.reference_emf_dq(self.x, preview, initial_voltage_mag)
        return dq_to_alphabeta(e, self.output_frame_angle(preview))
