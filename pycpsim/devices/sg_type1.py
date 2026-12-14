"""Detailed synchronous machine, Type 1.

Two stages, electrical first: the sixth-order stator and rotor flux equations
give the air-gap torque t_e, which the control stage needs for the swing
equation ahead of the IEEE-DC1-style AVR with PID and the speed governor.
Internal quantities are load convention; the port current is (i_d, i_q).
"""

from __future__ import annotations

import math

import numpy as np

from pycpsim.devices.contract import DeviceSpec, device_function
from pycpsim.models.base import clamp

_AVR = ("Efd", "Vr", "Rf", "Va", "Vx1", "Vx2")
_GOVERNOR = ("G2", "G3", "T_m")

SG1 = DeviceSpec(
    type_code=1,
    report_current=("i_d", "i_q"),
    report_frequency="w",
    forms_reference=True,
    states=("i_d", "i_q", "w", "theta", "Ed1", "Eq1", "Psi1d", "Psi2q", *_AVR, *_GOVERNOR),
    inputs=("v_d", "v_q", "v_port_d_delta", "v_port_q_delta", "p_ref", "v_ref"),
    outputs=("i_d", "i_q", "w", "theta"),
    params=(
        "X", "R", "Xd", "Xd1", "Xd2", "Td1", "Td2", "Xq", "Xq1", "Xq2", "Tq1", "Tq2", "H", "D",
        "TR", "KA", "TA", "VRmax", "VRmin", "KE", "TE", "E1", "SE1", "E2", "SE2", "KF", "TF",
        "KP", "KI", "KD", "TD",
        "Rgov", "T1gov", "T2gov", "T3gov", "Dtgov",
    ),
    derived=("a_ex", "b_ex"),
    runtime_consts=("ws", "saturation_enabled", "base_p_ref", "base_v_ref"),
    measurements=("v_d", "v_q", "i_d", "i_q"),
    measured_voltage=("v_d", "v_q"),
    measured_states=((("i_d", "i_q"), ("i_d", "i_q")),),
    stages=("electrical", "control"),
    link=("t_e",),
    control_states=(*_AVR, *_GOVERNOR),
    port_current_states=("-i_d", "-i_q"),
    commands=("p_ref", "v_ref", "enable", "curtailment"),
)


@device_function(SG1)
def inputs(v, meas, x, cmd, d, p, un):
    un.v_d = v.v_d
    un.v_q = v.v_q
    un.v_port_d_delta = meas.v_d - v.v_d
    un.v_port_q_delta = meas.v_q - v.v_q
    p_ref = -cmd.p_ref if cmd.has_p_ref else p.base_p_ref
    v_ref = cmd.v_ref if cmd.has_v_ref else p.base_v_ref
    if not cmd.enable:
        p_ref = 0.0
    else:
        p_ref *= max(0.0, 1.0 - cmd.curtailment)
    un.p_ref = p_ref
    un.v_ref = v_ref


@device_function(SG1)
def derive(p):
    # SE1 = 0 turns exciter saturation off; the parameter rules then leave E1,
    # E2 and SE2 unconstrained, so the curve is not fitted.
    if p.SE1 == 0.0:
        p.b_ex = 0.0
        p.a_ex = 0.0
    else:
        p.b_ex = math.log(p.SE1 / p.SE2) / (p.E1 - p.E2)
        p.a_ex = p.SE1 * math.exp(-p.b_ex * p.E1)


@device_function(SG1)
def electrical(x, u, p, m, dx):
    """Stator and rotor flux equations at the field voltage ``Efd``; they give the air-gap torque."""
    ws = p.ws
    xd1_minus_x = p.Xd1 - p.X
    xq1_minus_x = p.Xq1 - p.X
    psi_d = p.Xd2 * x.i_d + (p.Xd2 - p.X) / xd1_minus_x * x.Eq1 + (p.Xd1 - p.Xd2) / xd1_minus_x * x.Psi1d
    psi_q = p.Xq2 * x.i_q - (p.Xq2 - p.X) / xq1_minus_x * x.Ed1 + (p.Xq1 - p.Xq2) / xq1_minus_x * x.Psi2q

    d_ed1 = (
        -x.Ed1
        + (p.Xq - p.Xq1)
        * (-x.i_q + (p.Xq1 - p.Xq2) / (xq1_minus_x * xq1_minus_x) * (-x.Psi2q + (p.Xq1 - p.X) * x.i_q - x.Ed1))
    ) / p.Tq1
    d_eq1 = (
        x.Efd
        - x.Eq1
        + (p.Xd - p.Xd1)
        * (x.i_d + (p.Xd1 - p.Xd2) / (xd1_minus_x * xd1_minus_x) * (x.Psi1d - (p.Xd1 - p.X) * x.i_d - x.Eq1))
    ) / p.Td1
    d_psi1d = (-x.Psi1d + x.Eq1 + (p.Xd1 - p.X) * x.i_d) / p.Td2
    d_psi2q = (-x.Psi2q - x.Ed1 + (p.Xq1 - p.X) * x.i_q) / p.Tq2
    dx.i_d = (
        ws * (u.v_d - p.R * x.i_d + (x.w / ws) * psi_q)
        - (p.Xd2 - p.X) / xd1_minus_x * d_eq1
        - (p.Xd1 - p.Xd2) / xd1_minus_x * d_psi1d
    ) / p.Xd2
    dx.i_q = (
        ws * (u.v_q - p.R * x.i_q - (x.w / ws) * psi_d)
        + (p.Xq2 - p.X) / xq1_minus_x * d_ed1
        - (p.Xq1 - p.Xq2) / xq1_minus_x * d_psi2q
    ) / p.Xq2
    dx.Ed1 = d_ed1
    dx.Eq1 = d_eq1
    dx.Psi1d = d_psi1d
    dx.Psi2q = d_psi2q
    m.t_e = psi_d * x.i_q - psi_q * x.i_d


@device_function(SG1)
def control(x, u, p, m, dx):
    """Swing equation, then the AVR with PID exciter and the speed governor."""
    ws = p.ws
    dw = ws * (m.t_e - x.T_m - (p.D / ws) * (x.w - ws)) / (2.0 * p.H)
    dx.w = dw
    dx.theta = x.w

    v_t = np.hypot(u.v_d + u.v_port_d_delta, u.v_q + u.v_port_q_delta)
    vf = x.Rf + p.KF / p.TF * x.Efd
    # TR = 0 and TA = 0 remove their first-order lags: the transducer passes
    # the terminal voltage and the amplifier passes KA * v_pid straight
    # through, and the bypassed states Vr / Va keep their initial values.
    vx = u.v_ref - (v_t if p.TR == 0.0 else x.Vr) - vf
    v_pid = x.Vx1 + x.Vx2 + (p.KP + p.KD / p.TD) * vx
    if p.saturation_enabled:
        v_pid = clamp(v_pid, p.VRmin, p.VRmax)
    va = p.KA * v_pid if p.TA == 0.0 else x.Va
    if p.saturation_enabled:
        va = clamp(va, v_t * p.VRmin, v_t * p.VRmax)
    dx.Efd = (va - (p.KE * x.Efd + x.Efd * p.a_ex * math.exp(p.b_ex * x.Efd))) / p.TE
    dx.Vr = 0.0 if p.TR == 0.0 else (v_t - x.Vr) / p.TR
    dx.Rf = (-x.Rf - p.KF / p.TF * x.Efd) / p.TF
    dx.Va = 0.0 if p.TA == 0.0 else (-x.Va + p.KA * v_pid) / p.TA
    dx.Vx1 = p.KI * vx
    dx.Vx2 = (-x.Vx2 - p.KD / p.TD * vx) / p.TD

    # Droop acts on the PER-UNIT speed deviation: Rgov is the nameplate
    # per-unit droop (~0.05 = 5%). On the raw rad/s deviation it would be
    # wbase times stiffer -- an effectively isochronous governor (a p_ref step
    # crawling with tau = 1/(Rgov*Ks) ~ 21 s, and in an island the machine
    # absorbing the whole imbalance while the frequency barely moves).
    t_ref = p.Rgov * u.p_ref
    delta_w = -(x.w - ws) / ws
    g1 = (t_ref - delta_w) / p.Rgov
    d_g2 = (g1 - x.G2) / p.T1gov
    d_g3 = (x.G2 + p.T2gov * d_g2 - x.G3) / p.T3gov
    dx.G2 = d_g2
    dx.G3 = d_g3
    # Turbine damping Dtgov multiplies the per-unit speed deviation (TGOV1).
    dx.T_m = d_g3 + (dw / ws) * p.Dtgov


@device_function(SG1)
def outputs(x, u, p, y):
    y.i_d = x.i_d
    y.i_q = x.i_q
    y.w = x.w
    y.theta = x.theta


@device_function(SG1)
def reference_emf(x, p, y, e):
    """The subtransient EMF behind x'': ``E''_d = -(w/ws) psi_q''``, ``E''_q = (w/ws) psi_d''``,
    from the flux states only (the part of psi_d, psi_q independent of the stator current)."""
    xd1_minus_x = p.Xd1 - p.X
    xq1_minus_x = p.Xq1 - p.X
    psi_d_pp = (p.Xd2 - p.X) / xd1_minus_x * x.Eq1 + (p.Xd1 - p.Xd2) / xd1_minus_x * x.Psi1d
    psi_q_pp = -(p.Xq2 - p.X) / xq1_minus_x * x.Ed1 + (p.Xq1 - p.Xq2) / xq1_minus_x * x.Psi2q
    e.e_d = -(y.w / p.ws) * psi_q_pp
    e.e_q = (y.w / p.ws) * psi_d_pp
