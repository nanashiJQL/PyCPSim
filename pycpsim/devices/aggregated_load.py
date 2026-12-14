"""Type 33 aggregated constant-impedance load: a once-per-step demand map."""

from pycpsim.devices.contract import DeviceSpec, device_function, device_helper


AL33 = DeviceSpec(
    report_current=("conductance",),
    report_frequency=None,
    type_code=33,
    states=("p_load",),
    inputs=("v_d", "v_q", "p_target"),
    outputs=("i_d", "i_q", "w", "theta"),
    runtime_consts=("v0", "w0"),
    live_values=("p_load",),
    live_from_states=("p_load",),
    discrete=True,
    virtual_resistor=False,
    has_frequency_state=False,
    elec_port_ios=(),
    void_jacob_states=(),
    void_feedthrough=(),
    port_current_outputs=("i_d", "i_q"),
    frame_angle_output="theta",
    commands=("p_ref", "enable", "curtailment"),
)


@device_helper
def command_target(p_ref, has_p_ref, p_load, enable, curtailment):
    """Unclamped target, also used by the validated command warning."""
    p_target = -p_ref if has_p_ref else p_load
    if not enable:
        p_target = 0.0
    return p_target * (1.0 - curtailment)


@device_function(AL33)
def inputs(v, meas, x, cmd, d, p, un):
    un.v_d = v.v_d
    un.v_q = v.v_q
    p_target = command_target(cmd.p_ref, cmd.has_p_ref, d.p_load, cmd.enable, cmd.curtailment)
    if p_target < 0.0:
        p_target = 0.0
    un.p_target = p_target


@device_function(AL33)
def discrete_update(x, u, p, xn):
    xn.p_load = u.p_target


@device_function(AL33)
def conductance(x, p, g):
    g.g_aa = x.p_load / (p.v0 * p.v0)
    g.g_ab = 0.0
    g.g_ba = 0.0
    g.g_bb = x.p_load / (p.v0 * p.v0)


@device_function(AL33)
def outputs(x, u, p, y):
    y.i_d = 0.0
    y.i_q = 0.0
    y.w = p.w0
    y.theta = 0.0
