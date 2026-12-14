"""Grid-following inverter, Type 11: declaration and equations.

Two stages, control first: the PLL and the current loop turn the
operating-point current p0 / v0, injected open loop, into the bridge voltage
(e_d, e_q) that drives the L filter in the electrical stage. The port current
is the filter current (i_d, i_q); all internal quantities are load convention.
"""

from __future__ import annotations

import math

from pycpsim.devices.contract import DeviceSpec, device_function
from pycpsim.models.base import (
    CONVERTER_CONTROL_LIMIT_PU,
    FREQ_ANTIWINDUP_HIGH_PU,
    FREQ_ANTIWINDUP_LOW_PU,
    clamp,
    conditional_antiwindup_derivative,
)

GFL11 = DeviceSpec(
    type_code=11,
    report_current=("i_d", "i_q"),
    report_frequency="w",
    states=("i_d", "i_q", "i_d_i", "i_q_i", "w_pll_i", "w", "theta"),
    inputs=("v_d", "v_q", "v_port_q_delta", "i_port_d_delta", "i_port_q_delta"),
    outputs=("i_d", "i_q", "w", "theta"),
    params=("f_pll", "zeta_pll", "f_tau_pll", "f_i_dq", "wLf", "R", "w0"),
    derived=("lf", "kp_pll", "ki_pll", "tau_pll", "w_i_dq", "kp_i_dq", "ki_i_dq"),
    runtime_consts=("p0", "v0", "base_i_q_ref", "saturation_enabled"),
    measurements=("v_d", "v_q", "i_d", "i_q"),
    measured_voltage=("v_d", "v_q"),
    measured_states=((("i_d", "i_q"), ("i_d", "i_q")),),
    stages=("control", "electrical"),
    link=("e_d", "e_q"),
    control_states=("i_d_i", "i_q_i", "w_pll_i", "w"),
    held_control_outputs=("e_d", "e_q"),
)


@device_function(GFL11)
def inputs(v, meas, x, cmd, d, p, un):
    un.v_d = v.v_d
    un.v_q = v.v_q
    un.v_port_q_delta = meas.v_q - v.v_q
    un.i_port_d_delta = meas.i_d - x.i_d
    un.i_port_q_delta = meas.i_q - x.i_q


@device_function(GFL11)
def derive(p):
    # The PLL by natural frequency and damping, the current loop by bandwidth.
    p.lf = p.wLf / p.w0
    wn_pll = p.f_pll * 2.0 * math.pi
    p.kp_pll = 2.0 * p.zeta_pll * wn_pll
    p.ki_pll = wn_pll * wn_pll
    p.tau_pll = 1.0 / (p.f_tau_pll * 2.0 * math.pi)
    p.w_i_dq = p.f_i_dq * 2.0 * math.pi
    p.kp_i_dq = p.lf * p.w_i_dq
    p.ki_i_dq = p.lf * (p.w_i_dq * p.w_i_dq) / 4.0


@device_function(GFL11)
def control(x, u, p, m, dx):
    """PLL and current loop; the current reference is the operating-point
    current, clamped here when saturation is on."""
    i_d_r = p.p0 / p.v0
    i_q_r = p.base_i_q_ref
    if p.saturation_enabled:
        i_d_r = clamp(i_d_r, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)
        i_q_r = clamp(i_q_r, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)

    e_ang = u.v_q + u.v_port_q_delta
    dw_pll_i = e_ang * p.ki_pll
    dw = (x.w_pll_i + e_ang * p.kp_pll - x.w) / p.tau_pll
    if p.saturation_enabled:
        # Both judged on the loop output w (the PLL frequency).
        dw_pll_i = conditional_antiwindup_derivative(x.w, dw_pll_i, p.w0 * FREQ_ANTIWINDUP_LOW_PU, p.w0 * FREQ_ANTIWINDUP_HIGH_PU, 1.0)
        dw = conditional_antiwindup_derivative(x.w, dw, p.w0 * FREQ_ANTIWINDUP_LOW_PU, p.w0 * FREQ_ANTIWINDUP_HIGH_PU, 1.0)

    i_d_meas = x.i_d + u.i_port_d_delta
    i_q_meas = x.i_q + u.i_port_q_delta
    di_d_i = -(i_d_r - i_d_meas) * p.ki_i_dq
    di_q_i = -(i_q_r - i_q_meas) * p.ki_i_dq
    e_d = -(i_d_r - i_d_meas) * p.kp_i_dq + x.i_d_i
    e_q = -(i_q_r - i_q_meas) * p.kp_i_dq + x.i_q_i
    if p.saturation_enabled:
        di_d_i = conditional_antiwindup_derivative(e_d, di_d_i, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU, 1.0)
        di_q_i = conditional_antiwindup_derivative(e_q, di_q_i, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU, 1.0)
        e_d = clamp(e_d, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)
        e_q = clamp(e_q, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)

    dx.i_d_i = di_d_i
    dx.i_q_i = di_q_i
    dx.w_pll_i = dw_pll_i
    dx.w = dw
    dx.theta = x.w
    m.e_d = e_d
    m.e_q = e_q


@device_function(GFL11)
def electrical(x, u, p, m, dx):
    dx.i_d = (u.v_d - p.R * x.i_d + x.w * p.lf * x.i_q - m.e_d) / p.lf
    dx.i_q = (u.v_q - p.R * x.i_q - x.w * p.lf * x.i_d - m.e_q) / p.lf


@device_function(GFL11)
def outputs(x, u, p, y):
    y.i_d = x.i_d
    y.i_q = x.i_q
    y.w = x.w
    y.theta = x.theta
