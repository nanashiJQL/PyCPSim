"""A device type defined outside PyCPSim: a PLL-synchronised current source.

Register it, and grid.json devices can use ``"Type": 9001`` (parameters
``Kp``, ``Ki`` and ``Tc``, all optional)::

    from pycpsim.examples import custom_device

    custom_device.register()

The port current (i_d, i_q) follows the power-flow current with the time
constant ``Tc``, in the frame of a PLL (frequency ``w``, angle ``theta``)
that locks onto the port voltage. Currents are load convention, as in the
built-in types.
"""

from __future__ import annotations

import numpy as np

from pycpsim.extension import ContractDevice, DeviceSpec, ModelAdvanceBlock, device_function, register_device_type

TYPE_CODE = 9001

# The declaration: the names of the states, inputs, outputs and parameters,
# in array order. ``runtime_consts`` are set by the block from the operating
# point; ``report_current`` and ``report_frequency`` name the states a run
# records as the device's port current and frequency.
SPEC = DeviceSpec(
    type_code=TYPE_CODE,
    states=("i_d", "i_q", "w", "theta"),
    inputs=("v_d", "v_q"),
    outputs=("i_d", "i_q", "w", "theta"),
    params=("Kp", "Ki", "Tc"),
    runtime_consts=("i_d0", "i_q0"),
    report_current=("i_d", "i_q"),
    report_frequency="w",
)


@device_function(SPEC)
def inputs(v, meas, x, cmd, d, p, un):
    # The port voltage in the device frame.
    un.v_d = v.v_d
    un.v_q = v.v_q


@device_function(SPEC)
def derivatives(x, u, p, dx):
    dx.i_d = (p.i_d0 - x.i_d) / p.Tc
    dx.i_q = (p.i_q0 - x.i_q) / p.Tc
    # The frame locks onto the port voltage: v_q > 0 means the voltage leads.
    dx.w = p.Ki * u.v_q
    dx.theta = x.w + p.Kp * u.v_q


@device_function(SPEC)
def outputs(x, u, p, y):
    y.i_d = x.i_d
    y.i_q = x.i_q
    y.w = x.w
    y.theta = x.theta


class PllCurrentSource(ContractDevice, ModelAdvanceBlock):
    """The block ``build_model`` creates for a Type 9001 device."""

    SPECS = {TYPE_CODE: SPEC}
    # Not a node of the information layer.
    control_enabled = False

    def __init__(self, *, bus_no, ts, para, power_flow, device_type=TYPE_CODE) -> None:
        super().__init__(
            ts=ts,
            para=np.asarray(para, dtype=float).reshape(-1),
            device_type=device_type,
            power_flow=np.asarray(power_flow, dtype=float).reshape(-1),
        )
        self.bus_no = int(bus_no)
        self.i_d0 = 0.0
        self.i_q0 = 0.0
        self._init_contract()

    def equilibrium(self):
        """States, inputs and frame angle at the power-flow operating point
        ``power_flow`` = (P, Q load convention, |V|, angle, w)."""
        p, q, v, xi, w = (float(value) for value in self.power_flow[:5])
        # The frame starts on the port voltage.
        self.i_d0 = p / v
        self.i_q0 = -q / v
        return np.array([self.i_d0, self.i_q0, w, xi]), np.array([v, 0.0]), xi


def parameters(raw, wbase, type_code):
    """The parameter vector, in ``SPEC.params`` order, from a device's ``Para``."""
    values = {"Kp": 88.0, "Ki": 3950.0, "Tc": 0.02, **raw}
    return np.array([float(values[name]) for name in SPEC.params])


def register() -> None:
    register_device_type(TYPE_CODE, PllCurrentSource, parameters, parameter_names=SPEC.params)
