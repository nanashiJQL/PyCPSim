"""Grid-forming inverter, Type 21: declaration and equations.

Two stages, control first: the P-f droop, the voltage reference and the
voltage and current loops give the bridge voltage (e_d, e_q) that drives the
LC filter in the electrical stage. The voltage reference is a virtual EMF
behind the virtual reactance Xov, its magnitude set by a Q-V droop. The port
current is the filter output current (i_od, i_oq); all internal quantities
are load convention.
"""

from __future__ import annotations

import math

from pycpsim.devices.contract import DeviceSpec, device_function, device_helper
from pycpsim.models.base import (
    CONVERTER_CONTROL_LIMIT_PU,
    FREQ_ANTIWINDUP_HIGH_PU,
    FREQ_ANTIWINDUP_LOW_PU,
    KI_V_ODQ_LEGACY_BOOST,
    clamp,
    conditional_antiwindup_derivative,
)

GFM21 = DeviceSpec(
    type_code=21,
    states=("i_ld", "i_lq", "i_ld_i", "i_lq_i", "v_od", "v_oq", "v_od_i", "v_oq_i", "i_od", "i_oq", "v_mag_r", "w", "theta"),
    inputs=(
        "v_d", "v_q", "v_port_d_delta", "v_port_q_delta", "v_cap_d_delta", "v_cap_q_delta",
        "i_ld_delta", "i_lq_delta", "i_port_d_delta", "i_port_q_delta", "p_ref", "q_ref",
    ),
    params=("wLf", "Rf", "wCf", "wLc", "Rc", "Xov", "Dw", "f_droop", "f_v_dq", "f_i_dq", "Dv", "f_qdroop", "w0"),
    derived=("lf", "cf", "lc", "d_w", "wf", "kp_i_ldq", "ki_i_ldq", "kp_v_odq", "ki_v_odq", "w_qdroop"),
    runtime_consts=("v_mag_base", "saturation_enabled", "p0", "base_q_ref"),
    commands=("p_ref", "enable", "curtailment", "q_ref"),
    report_current=("i_od", "i_oq"),
    report_frequency="w",
    forms_reference=True,
    measurements=("v_d", "v_q", "v_cap_d", "v_cap_q", "i_ld", "i_lq", "i_port_d", "i_port_q"),
    measured_voltage=("v_d", "v_q"),
    measured_states=(
        (("v_cap_d", "v_cap_q"), ("v_od", "v_oq")),
        (("i_ld", "i_lq"), ("i_ld", "i_lq")),
        (("i_port_d", "i_port_q"), ("i_od", "i_oq")),
    ),
    outputs=("i_d", "i_q", "w", "theta"),
    stages=("control", "electrical"),
    link=("e_d", "e_q"),
    control_states=("i_ld_i", "i_lq_i", "v_od_i", "v_oq_i", "v_mag_r", "w"),
    held_control_outputs=("e_d", "e_q"),
    port_current_states=("-i_od", "-i_oq"),
)


@device_function(GFM21)
def inputs(v, meas, x, cmd, d, p, un):
    un.v_d = v.v_d
    un.v_q = v.v_q
    un.v_port_d_delta = meas.v_d - v.v_d
    un.v_port_q_delta = meas.v_q - v.v_q
    un.v_cap_d_delta = meas.v_cap_d - x.v_od
    un.v_cap_q_delta = meas.v_cap_q - x.v_oq
    un.i_ld_delta = meas.i_ld - x.i_ld
    un.i_lq_delta = meas.i_lq - x.i_lq
    un.i_port_d_delta = meas.i_port_d - x.i_od
    un.i_port_q_delta = meas.i_port_q - x.i_oq
    p_ref = cmd.p_ref if cmd.has_p_ref else p.p0
    if not cmd.enable:
        p_ref = 0.0
    else:
        p_ref *= max(0.0, 1.0 - cmd.curtailment)
    un.p_ref = p_ref
    q_ref = -cmd.q_ref if cmd.has_q_ref else p.base_q_ref
    if not cmd.enable:
        q_ref = 0.0
    un.q_ref = q_ref


@device_function(GFM21)
def derive(p):
    p.lf = p.wLf / p.w0
    p.cf = p.wCf / p.w0
    p.lc = p.wLc / p.w0
    p.d_w = p.Dw * p.w0
    p.wf = p.f_droop * 2.0 * math.pi
    w_v_odq = p.f_v_dq * 2.0 * math.pi
    w_i_ldq = p.f_i_dq * 2.0 * math.pi
    p.kp_i_ldq = w_i_ldq * p.lf
    p.ki_i_ldq = w_i_ldq * w_i_ldq * p.lf / 4.0
    p.kp_v_odq = w_v_odq * p.cf
    # Voltage-loop integral gain with the x50 boost of the reference
    # grid-forming design (KI_V_ODQ_LEGACY_BOOST keeps its historical name).
    p.ki_v_odq = w_v_odq * w_v_odq * p.cf / 4.0 * KI_V_ODQ_LEGACY_BOOST
    p.w_qdroop = p.f_qdroop * 2.0 * math.pi


@device_helper
def _inner_loops(x, u, p, m, dx, emf_d_ref, emf_q_ref):
    """Voltage and current loops and the P-f droop, from the virtual-EMF reference."""
    # The capacitor-voltage reference is the virtual EMF less the drop of the
    # whole port current across the inductive virtual reactance j*Xov:
    # v_o = emf - j*Xov*i_out = emf + j*Xov*i_o with the load-positive i_o.
    v_d_ref = emf_d_ref - p.Xov * (x.i_oq + u.i_port_q_delta)
    v_q_ref = emf_q_ref + p.Xov * (x.i_od + u.i_port_d_delta)
    if p.saturation_enabled:
        v_d_ref = clamp(v_d_ref, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)
        v_q_ref = clamp(v_q_ref, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)
    error_v_od = v_d_ref - (x.v_od + u.v_cap_d_delta)
    error_v_oq = v_q_ref - (x.v_oq + u.v_cap_q_delta)
    i_ld_r = -(error_v_od * p.kp_v_odq + x.v_od_i)
    i_lq_r = -(error_v_oq * p.kp_v_odq + x.v_oq_i)
    dv_od_i = error_v_od * p.ki_v_odq
    dv_oq_i = error_v_oq * p.ki_v_odq
    if p.saturation_enabled:
        # Conditional integration judged on the unsaturated current reference;
        # v_od_i enters i_ld_r negated (sensitivity -1).
        dv_od_i = conditional_antiwindup_derivative(i_ld_r, dv_od_i, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU, -1.0)
        dv_oq_i = conditional_antiwindup_derivative(i_lq_r, dv_oq_i, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU, -1.0)
        i_ld_r = clamp(i_ld_r, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)
        i_lq_r = clamp(i_lq_r, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)

    error_i_ld = i_ld_r - (x.i_ld + u.i_ld_delta)
    error_i_lq = i_lq_r - (x.i_lq + u.i_lq_delta)
    e_d = -error_i_ld * p.kp_i_ldq + x.i_ld_i
    e_q = -error_i_lq * p.kp_i_ldq + x.i_lq_i
    di_ld_i = -error_i_ld * p.ki_i_ldq
    di_lq_i = -error_i_lq * p.ki_i_ldq
    if p.saturation_enabled:
        di_ld_i = conditional_antiwindup_derivative(e_d, di_ld_i, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU, 1.0)
        di_lq_i = conditional_antiwindup_derivative(e_q, di_lq_i, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU, 1.0)
        e_d = clamp(e_d, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)
        e_q = clamp(e_q, -CONVERTER_CONTROL_LIMIT_PU, CONVERTER_CONTROL_LIMIT_PU)

    p_meas = -((u.v_d + u.v_port_d_delta) * (x.i_od + u.i_port_d_delta) + (u.v_q + u.v_port_q_delta) * (x.i_oq + u.i_port_q_delta))
    dw = (p.w0 + p.d_w * (u.p_ref - p_meas) - x.w) * p.wf
    if p.saturation_enabled:
        dw = conditional_antiwindup_derivative(x.w, dw, p.w0 * FREQ_ANTIWINDUP_LOW_PU, p.w0 * FREQ_ANTIWINDUP_HIGH_PU, 1.0)

    dx.i_ld_i = di_ld_i
    dx.i_lq_i = di_lq_i
    dx.v_od_i = dv_od_i
    dx.v_oq_i = dv_oq_i
    dx.w = dw
    dx.theta = x.w
    m.e_d = e_d
    m.e_q = e_q


@device_function(GFM21)
def control(x, u, p, m, dx):
    i_port_d = x.i_od + u.i_port_d_delta
    i_port_q = x.i_oq + u.i_port_q_delta
    q_meas = (u.v_q + u.v_port_q_delta) * i_port_d - (u.v_d + u.v_port_d_delta) * i_port_q
    # q_ref and q_meas are both load positive: a more negative reference asks
    # for more generated Q and raises the voltage target through q_meas - q_ref.
    v_mag_target = p.v_mag_base + p.Dv * (q_meas - u.q_ref)
    if p.saturation_enabled:
        v_mag_target = clamp(v_mag_target, 0.0, CONVERTER_CONTROL_LIMIT_PU)
    dv_mag_r = (v_mag_target - x.v_mag_r) * p.w_qdroop
    if p.saturation_enabled:
        # v_mag_r is the loop's output state (first-order tracking).
        dv_mag_r = conditional_antiwindup_derivative(x.v_mag_r, dv_mag_r, 0.0, CONVERTER_CONTROL_LIMIT_PU, 1.0)
    dx.v_mag_r = dv_mag_r
    # The frame is aligned with the virtual EMF, so its q-axis reference is 0.
    _inner_loops(x, u, p, m, dx, x.v_mag_r, 0.0)


@device_function(GFM21)
def electrical(x, u, p, m, dx):
    w = x.w
    dx.i_ld = (x.v_od - m.e_d - p.Rf * x.i_ld + w * p.lf * x.i_lq) / p.lf
    dx.i_lq = (x.v_oq - m.e_q - p.Rf * x.i_lq - w * p.lf * x.i_ld) / p.lf
    dx.v_od = (-(x.i_ld - x.i_od) + w * p.cf * x.v_oq) / p.cf
    dx.v_oq = (-(x.i_lq - x.i_oq) - w * p.cf * x.v_od) / p.cf
    dx.i_od = (u.v_d - x.v_od - p.Rc * x.i_od + w * p.lc * x.i_oq) / p.lc
    dx.i_oq = (u.v_q - x.v_oq - p.Rc * x.i_oq - w * p.lc * x.i_od) / p.lc


@device_function(GFM21)
def outputs(x, u, p, y):
    y.i_d = x.i_od
    y.i_q = x.i_oq
    y.w = x.w
    y.theta = x.theta


@device_function(GFM21)
def reference_emf(x, p, y, e):
    """The filter-capacitor voltage behind the connection impedance (the
    integrator state: an explicit source of the network solve). A non-finite
    one keeps the seed; a finite zero is a valid collapsed state."""
    if math.isfinite(x.v_od) and math.isfinite(x.v_oq):
        e.e_d = x.v_od
        e.e_q = x.v_oq
