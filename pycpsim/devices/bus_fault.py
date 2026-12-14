"""Type 40: a step-grid bus fault with independent alpha/beta clearing latches."""

import math

from pycpsim.devices.contract import DeviceSpec, device_function, device_helper
from pycpsim.simulation.time_grid import first_step_at_or_after, seconds_to_steps_at_least


BF40 = DeviceSpec(
    report_current=("conductance",),
    report_frequency=None,
    type_code=40,
    states=(
        "step", "open_alpha", "open_beta", "prev_alpha", "prev_beta", "has_previous",
        "open_step_alpha", "open_step_beta", "break_abs_alpha", "break_abs_beta",
    ),
    inputs=("v_d", "v_q"),
    outputs=("i_d", "i_q", "w", "theta"),
    params=("Ron", "Roff", "t_fault", "t_clear", "ClearMode"),
    derived=("k_fault", "k_clear", "zc_deadline_step"),
    runtime_consts=("ts", "w0"),
    discrete=True,
    switching=True,
    virtual_resistor=False,
    has_frequency_state=False,
    elec_port_ios=(),
    void_jacob_states=(),
    void_feedthrough=(),
)


@device_function(BF40)
def derive(p):
    p.k_fault = first_step_at_or_after(p.t_fault, 1.0 / p.ts)
    p.k_clear = first_step_at_or_after(p.t_clear, 1.0 / p.ts)
    if p.ClearMode == 1.0:
        if not math.isfinite(p.w0) or p.w0 <= 0.0:
            raise ValueError(
                "BusFault ClearMode=1 (zero-crossing) needs a positive finite fundamental "
                f"frequency w0 from the power-flow vector to size its fallback deadline, got {p.w0!r}."
            )
        p.zc_deadline_step = p.k_clear + max(
            1, seconds_to_steps_at_least(2.0 * math.pi / p.w0, 1.0 / p.ts),
        )
    else:
        p.zc_deadline_step = 0.0


@device_function(BF40)
def inputs(v, meas, x, cmd, d, p, un):
    # The caller supplies the same angle-zero rotated terminal voltage as before.
    un.v_d = v.v_d
    un.v_q = v.v_q


@device_helper
def latch(step, opened, previous, has_previous, value, clear_step, deadline_step):
    if opened or step < clear_step:
        return bool(opened)
    crossed_exact = value == 0.0
    crossed_pair = step > clear_step and has_previous and previous * value <= 0.0
    return bool(crossed_exact or crossed_pair or step >= deadline_step)


@device_function(BF40)
def discrete_update(x, u, p, xn):
    step = int(x.step)
    xn.step = float(step + 1)
    xn.open_alpha = x.open_alpha
    xn.open_beta = x.open_beta
    xn.prev_alpha = x.prev_alpha
    xn.prev_beta = x.prev_beta
    xn.has_previous = x.has_previous
    xn.open_step_alpha = x.open_step_alpha
    xn.open_step_beta = x.open_step_beta
    xn.break_abs_alpha = x.break_abs_alpha
    xn.break_abs_beta = x.break_abs_beta
    if p.ClearMode == 1.0:
        alpha = latch(step, x.open_alpha, x.prev_alpha, x.has_previous, u.v_d, p.k_clear, p.zc_deadline_step)
        beta = latch(step, x.open_beta, x.prev_beta, x.has_previous, u.v_q, p.k_clear, p.zc_deadline_step)
        if alpha and not x.open_alpha:
            xn.open_alpha = 1.0
            xn.open_step_alpha = float(step)
            xn.break_abs_alpha = abs(u.v_d)
        if beta and not x.open_beta:
            xn.open_beta = 1.0
            xn.open_step_beta = float(step)
            xn.break_abs_beta = abs(u.v_q)
        xn.prev_alpha = u.v_d
        xn.prev_beta = u.v_q
        xn.has_previous = 1.0


@device_function(BF40)
def conductance(x, p, g):
    g_on = 1.0 / p.Ron
    g_off = 1.0 / p.Roff
    if x.step < p.k_fault:
        alpha = g_off
        beta = g_off
    elif x.step < p.k_clear:
        alpha = g_on
        beta = g_on
    elif p.ClearMode == 1.0:
        alpha = g_off if x.open_alpha else g_on
        beta = g_off if x.open_beta else g_on
    else:
        alpha = g_off
        beta = g_off
    g.g_aa = alpha
    g.g_ab = 0.0
    g.g_ba = 0.0
    g.g_bb = beta


@device_function(BF40)
def outputs(x, u, p, y):
    y.i_d = 0.0
    y.i_q = 0.0
    y.w = p.w0
    y.theta = 0.0
