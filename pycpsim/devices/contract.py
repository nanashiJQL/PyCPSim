"""The device contract: one declaration plus a few scalar functions per type.

A device type is a ``DeviceSpec`` (the names of its states, inputs, outputs,
parameters and the quantities passed between its two stages) and plain Python
functions that read and write those quantities by name::

    @device_function(SPEC)
    def derivatives(x, u, p, dx):
        dx.w = (u.T_m - p.D * x.w) / p.H

The function is called as written, with the arguments bound to the light
named views below. ``pycpsim.devices.compiler`` first checks it against the
declaration: every name it reads or writes is declared, and every declared
output is written.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Callable

STAGE_ROLES = ("control", "electrical")
# Roles of the functions a type registers. ``derive`` is ordinary Python run
# once per parameter set; every other role is a per-step function.
SETUP_ROLES = frozenset({"derive"})
# Argument names of each per-step role: what every view argument means.
ROLE_ARGUMENTS = {
    "inputs": ("v", "meas", "x", "cmd", "d", "p", "un"),
    "derivatives": ("x", "u", "p", "dx"),
    "discrete_update": ("x", "u", "p", "xn"),
    "conductance": ("x", "p", "g"),
    "outputs": ("x", "u", "p", "y"),
    "control": ("x", "u", "p", "m", "dx"),
    "electrical": ("x", "u", "p", "m", "dx"),
    "reference_emf": ("x", "p", "y", "e"),
}
FUNCTION_ROLES = (*SETUP_ROLES, *ROLE_ARGUMENTS)
VIEW_NAMES = ("x", "u", "p", "m", "dx", "y", "xn", "g", "v", "meas", "cmd", "d", "un", "e")
WRITABLE_VIEWS = frozenset({"m", "dx", "y", "xn", "g", "un", "e"})

# Non-nullable DeviceCommand fields; other command names carry a presence flag.
FIXED_COMMAND_FIELDS = ("enable", "curtailment")


class DeviceContractError(ValueError):
    """A declaration or a device function breaks the contract."""


def _names(owner: str, label: str, values) -> tuple[str, ...]:
    try:
        values = tuple(values)
    except TypeError:
        raise DeviceContractError(f"{owner}: {label} must be an iterable of names.") from None
    for name in values:
        if not isinstance(name, str) or not name.isidentifier():
            raise DeviceContractError(f"{owner}: {label} entry {name!r} is not a Python identifier.")
    duplicates = sorted({name for name in values if values.count(name) > 1})
    if duplicates:
        raise DeviceContractError(f"{owner}: {label} repeats {duplicates}.")
    return values


def _subset(owner: str, label: str, values, universe, universe_label: str) -> None:
    unknown = [name for name in values if name not in universe]
    if unknown:
        raise DeviceContractError(f"{owner}: {label} {unknown} are not in {universe_label}.")


@dataclass(frozen=True)
class DeviceSpec:
    """Declaration of one device type; the order of every name tuple is its array layout.

    ``params`` are the user parameters (the ``Para`` keys, in vector order),
    ``derived`` the constants ``derive`` computes from them and
    ``runtime_consts`` the operating-point constants (and run switches such as
    ``saturation_enabled``) the block sets before a run. The three are packed,
    in that order, into the read-only array ``p``. Anything that changes during
    a run is an input, never part of ``p``.

    ``stages`` names the two stages of a device with a controller, in the
    order they run ("control" then "electrical" for converters, the reverse for
    a synchronous machine whose swing equation needs the electrical torque);
    ``link`` names the quantities the stages pass to each other. A device
    without a controller leaves both empty and writes one ``derivatives``.

    ``control_states`` are the controller's states and ``held_control_outputs``
    the control-stage writes to ``link`` that the electrical stage reads. A
    controller sampled every h steps (information.json
    ``measurement.adc_default.sample_every_n_steps``) updates on its sampling
    step only: its ``control_states`` take the increment of the whole period
    there and keep their values in between, and its ``held_control_outputs``
    keep the value of the sampling step (zero-order hold).

    ``port_current_states`` are the states a reference device takes from the
    network current, each optionally prefixed with ``-`` for a sign flip.

    ``has_frequency_state`` says the type has a physical frequency state, the
    state ``w`` (rad/s): runs record it as the device frequency. A type
    without one declares False.

    ``discrete`` replaces derivatives with a ``discrete_update`` map into
    ``xn`` and a live ``conductance`` into ``g`` (g_aa, g_ab, g_ba, g_bb). These devices have no
    controller stages or virtual resistor and update only at step end.
    ``switching`` marks discrete admittance jumps that rebuild the factorization
    reference and require a CDA decision; only discrete devices can declare it.

    Every type writes ``inputs(v, meas, x, cmd, d, p, un)``. ``measurements``
    names processed control measurements; ``measured_voltage`` and
    ``measured_states`` describe their direct-mode rotations. ``live_values``
    names changing block attributes read into ``d`` on every call. ``command_fields`` expands
    ``commands`` (``DeviceCommand`` field names) into values and presence
    flags for the read-only ``cmd``.
    """

    type_code: int
    states: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    params: tuple[str, ...] = ()
    derived: tuple[str, ...] = ()
    runtime_consts: tuple[str, ...] = ()
    port_current_states: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    measurements: tuple[str, ...] = ()
    measured_voltage: tuple = ()
    measured_states: tuple = ()
    live_values: tuple[str, ...] = ()
    live_from_states: tuple[str, ...] = ()
    port_current_outputs: tuple[str, ...] = ("i_d", "i_q")
    frame_angle_output: str | None = "theta"
    stages: tuple[str, ...] = ()
    link: tuple[str, ...] = ()
    control_states: tuple[str, ...] = ()
    held_control_outputs: tuple[str, ...] = ()
    void_jacob_states: tuple[str, ...] = ("theta",)
    void_feedthrough: tuple[int, ...] = (0,)
    elec_port_ios: tuple[int, ...] = (0, 1)
    virtual_resistor: bool = True
    has_frequency_state: bool = True
    # Report-boundary current: a dq pair in port_state, or the declared
    # conductance role applied to the stationary bus voltage. None is unknown.
    report_current: tuple[str, ...] | None = None
    # Port-time frequency state; None explicitly means the base frequency.
    report_frequency: str | None = None
    discrete: bool = False
    switching: bool = False
    # A forming device that can be the network reference writes
    # ``reference_emf(x, p, y, e)``: its internal EMF (dq) behind the internal
    # impedance, ``e`` starting at the seed (initial voltage magnitude, 0).
    forms_reference: bool = False

    def __post_init__(self) -> None:
        owner = f"DeviceSpec(type {self.type_code})"
        if isinstance(self.type_code, bool) or not isinstance(self.type_code, int):
            raise DeviceContractError(f"{owner}: type_code must be an int.")
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, list):
                object.__setattr__(self, field.name, tuple(value))
        if self.switching and not self.discrete:
            raise DeviceContractError(f"{owner}: switching=True requires discrete=True.")
        if self.discrete:
            if self.forms_reference:
                raise DeviceContractError(f"{owner}: discrete devices cannot declare forms_reference=True.")
            if self.stages or self.link or self.control_states or self.held_control_outputs:
                raise DeviceContractError(
                    f"{owner}: discrete devices cannot declare stages, link, control_states or held_control_outputs."
                )
            if self.virtual_resistor:
                raise DeviceContractError(f"{owner}: discrete devices require virtual_resistor=False.")
        states = _names(owner, "states", self.states)
        inputs = _names(owner, "inputs", self.inputs)
        outputs = _names(owner, "outputs", self.outputs)
        if self.has_frequency_state and "w" not in states:
            raise DeviceContractError(
                f"{owner}: has_frequency_state=True needs the frequency state 'w' in states; "
                "a type without one declares has_frequency_state=False."
            )
        if self.report_current is not None:
            current = _names(owner, "report_current", self.report_current)
            object.__setattr__(self, "report_current", current)
            if current == ("conductance",):
                if "conductance" not in self.roles:
                    raise DeviceContractError(f"{owner}: report_current conductance needs a live conductance role.")
            else:
                if len(current) != 2:
                    raise DeviceContractError(f"{owner}: report_current requires a state pair or ('conductance',).")
                _subset(owner, "report_current", current, states, "states")
        if self.report_frequency is not None:
            frequency = _names(owner, "report_frequency", (self.report_frequency,))
            _subset(owner, "report_frequency", frequency, states, "states")
        _names(owner, "params + derived + runtime_consts", self.parameter_names)
        _names(owner, "link", self.link)
        _names(owner, "commands", self.commands)
        _names(owner, "command_fields", self.command_fields)
        _names(owner, "measurements", self.measurements)
        _names(owner, "live_values", self.live_values)
        _names(owner, "live_from_states", self.live_from_states)
        _subset(owner, "live_from_states", self.live_from_states, self.live_values, "live_values")
        _subset(owner, "live_from_states", self.live_from_states, states, "states")
        _subset(owner, "state-named live_values", tuple(name for name in self.live_values if name in states),
                self.live_from_states, "live_from_states")
        # Normalize and validate the rotation declarations once, at construction.
        if self.measured_voltage:
            voltage = _names(owner, "measured_voltage", self.measured_voltage)
            if len(voltage) != 2:
                raise DeviceContractError(f"{owner}: measured_voltage names a (d, q) pair.")
            _subset(owner, "measured_voltage", voltage, self.measurements, "measurements")
            object.__setattr__(self, "measured_voltage", voltage)
        normalized = []
        for group in self.measured_states:
            if len(group) != 2 or any(len(pair) != 2 for pair in group):
                raise DeviceContractError(f"{owner}: measured_states requires 2 name pairs.")
            pairs = tuple(_names(owner, "measured_states", pair) for pair in group)
            for pair, layout in zip(pairs, (self.measurements, states)):
                _subset(owner, "measured_states", pair, layout, "measurements or states")
            normalized.append(pairs)
        object.__setattr__(self, "measured_states", tuple(normalized))
        if self.measured_voltage:
            # The generated measurement writes every measurement exactly once.
            produced = [*self.measured_voltage, *(name for dq, _ in self.measured_states for name in dq)]
            if sorted(produced) != sorted(self.measurements):
                raise DeviceContractError(f"{owner}: the declared rotations measure {produced}, not {list(self.measurements)}.")
        elif self.measured_states:
            raise DeviceContractError(f"{owner}: measured_states needs measured_voltage.")
        _subset(owner, "void_jacob_states", _names(owner, "void_jacob_states", self.void_jacob_states), states, "states")
        port_states = tuple(name.removeprefix("-") for name in self.port_current_states)
        if len(port_states) not in (0, 2):
            raise DeviceContractError(f"{owner}: port_current_states names a (d, q) pair or nothing.")
        _subset(owner, "port_current_states", _names(owner, "port_current_states", port_states), states, "states")
        if len(self.port_current_outputs) != 2:
            raise DeviceContractError(f"{owner}: port_current_outputs names the (d, q) port current.")
        _subset(owner, "port_current_outputs", _names(owner, "port_current_outputs", self.port_current_outputs), outputs, "outputs")
        if self.frame_angle_output is not None:
            _subset(owner, "frame_angle_output", (self.frame_angle_output,), outputs, "outputs")
        if self.stages:
            if sorted(self.stages) != sorted(STAGE_ROLES):
                raise DeviceContractError(f"{owner}: stages orders exactly {STAGE_ROLES}, got {self.stages}.")
        elif self.link or self.control_states or self.held_control_outputs:
            raise DeviceContractError(f"{owner}: link, control_states and held_control_outputs need the two stages.")
        _subset(owner, "control_states", _names(owner, "control_states", self.control_states), states, "states")
        _subset(
            owner, "held_control_outputs", _names(owner, "held_control_outputs", self.held_control_outputs), self.link, "link"
        )
        for index in self.elec_port_ios:
            if not 0 <= index < min(len(inputs), len(outputs)):
                raise DeviceContractError(f"{owner}: elec_port_ios index {index} is out of range.")
        if any(index < -1 for index in self.void_feedthrough):
            raise DeviceContractError(f"{owner}: void_feedthrough takes indices from the last output, or -1.")

    @property
    def holds_control(self) -> bool:
        """Whether a controller of this type sampled every h > 1 steps holds
        anything between its samples (``control_states`` or ``held_control_outputs``)."""
        return bool(self.control_states or self.held_control_outputs)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Layout of ``p``: user parameters, then derived, then runtime constants."""
        return (*self.params, *self.derived, *self.runtime_consts)

    @property
    def command_fields(self) -> tuple[str, ...]:
        """Command layout, with presence flags for nullable fields."""
        return tuple(field for name in self.commands for field in (
            (name,) if name in FIXED_COMMAND_FIELDS else (name, "has_" + name)
        ))

    def view_names(self, view: str) -> tuple[str, ...]:
        return {
            "x": self.states,
            "dx": self.states,
            "xn": self.states,
            "g": ("g_aa", "g_ab", "g_ba", "g_bb"),
            "u": self.inputs,
            "p": self.parameter_names,
            "m": self.link,
            "y": self.outputs,
            "v": ("v_d", "v_q"),
            "meas": self.measurements,
            "cmd": self.command_fields,
            "d": self.live_values,
            "un": self.inputs,
            "e": ("e_d", "e_q"),
        }[view]

    def index(self, view: str, name: str) -> int:
        return self.view_names(view).index(name)

    def indices(self, view: str, names) -> tuple[int, ...]:
        return tuple(self.index(view, name) for name in names)

    @property
    def port_current_state_signs(self) -> tuple[tuple[int, float], ...]:
        return tuple(
            (self.states.index(name.removeprefix("-")), -1.0 if name.startswith("-") else 1.0)
            for name in self.port_current_states
        )

    @property
    def roles(self) -> tuple[str, ...]:
        """The per-step roles this type must register."""
        if self.discrete:
            return ("inputs", "discrete_update", "conductance", "outputs")
        return ("inputs", *(self.stages or ("derivatives",)), "outputs", *(("reference_emf",) if self.forms_reference else ()))


# --- registration -------------------------------------------------------------

_SPECS: dict[int, DeviceSpec] = {}
_FUNCTIONS: dict[int, dict[str, Callable]] = {}


def _register_spec(spec: DeviceSpec) -> None:
    known = _SPECS.get(spec.type_code)
    if known is not None and known != spec:
        raise DeviceContractError(f"Device type {spec.type_code} is already declared by another DeviceSpec.")
    _SPECS[spec.type_code] = spec


def device_function(*specs: DeviceSpec, role: str | None = None):
    """Register the decorated function as ``role`` (default: its name) of each spec.

    The function is returned unchanged: python mode calls it as written.
    """
    if not specs or not all(isinstance(spec, DeviceSpec) for spec in specs):
        raise DeviceContractError("device_function takes one or more DeviceSpec.")

    def register(fn: Callable) -> Callable:
        name = role or fn.__name__
        if name not in FUNCTION_ROLES:
            raise DeviceContractError(f"{fn.__qualname__}: role {name!r} is not one of {FUNCTION_ROLES}.")
        for spec in specs:
            if name not in SETUP_ROLES and name not in spec.roles:
                raise DeviceContractError(
                    f"{fn.__qualname__}: type {spec.type_code} supports roles {spec.roles}, not {name!r}."
                )
            _register_spec(spec)
            table = _FUNCTIONS.setdefault(spec.type_code, {})
            known = table.get(name)
            if known is not None and known.__qualname__ != fn.__qualname__:
                raise DeviceContractError(
                    f"Type {spec.type_code} already registered {known.__qualname__} as {name!r}."
                )
            table[name] = fn
        return fn

    return register


def device_helper(fn: Callable) -> Callable:
    """Mark ``fn`` as callable from device functions. It must keep to the same
    restricted subset; a parameter named like a view (see ``VIEW_NAMES``) takes
    the caller's view and is resolved with the caller's declaration."""
    fn.__pycpsim_device_helper__ = True
    return fn


def is_device_helper(value) -> bool:
    return bool(getattr(value, "__pycpsim_device_helper__", False))


def device_functions(spec: DeviceSpec) -> dict[str, Callable]:
    """The functions registered for ``spec``, checked for completeness."""
    table = _FUNCTIONS.get(spec.type_code, {})
    if _SPECS.get(spec.type_code) != spec:
        raise DeviceContractError(f"Type {spec.type_code} has no registered device functions.")
    missing = [role for role in spec.roles if role not in table]
    if spec.derived and "derive" not in table:
        missing.append("derive")
    if missing:
        raise DeviceContractError(f"Type {spec.type_code} is missing device function(s) {missing}.")
    return dict(table)


# --- named views ------------------------------------------------------------------

_VIEW_CLASSES: dict[tuple[tuple[str, ...], bool, str], type] = {}


def _view_class(names: tuple[str, ...], writable: bool, label: str) -> type:
    key = (names, writable, label)
    cls = _VIEW_CLASSES.get(key)
    if cls is not None:
        return cls

    def read_only(self, value, _label=label):
        raise AttributeError(f"{_label} is read-only in a device function.")

    namespace: dict[str, object] = {"__slots__": ("_v",)}
    for index, name in enumerate(names):
        getter = lambda self, _i=index: self._v[_i]  # noqa: E731
        if writable:
            def setter(self, value, _i=index):
                self._v[_i] = value
        else:
            setter = read_only
        namespace[name] = property(getter, setter)

    def __init__(self, values):
        self._v = values

    def __repr__(self):
        body = ", ".join(f"{name}={float(self._v[i])!r}" for i, name in enumerate(names))
        return f"{label}({body})"

    namespace.update(__init__=__init__, __repr__=__repr__, __dir__=lambda self: list(names))
    cls = type(f"{label}View", (), namespace)
    _VIEW_CLASSES[key] = cls
    return cls


def named_view(spec: DeviceSpec, view: str, values, *, writable: bool | None = None):
    """Name-indexed view of one device array (see ``VIEW_NAMES``).

    Debugging aid and the python-mode argument type: ``named_view(spec, "x",
    block.x).w`` reads the state ``w``. Writes go straight into ``values``.
    """
    if view not in VIEW_NAMES:
        raise DeviceContractError(f"Unknown view {view!r}; use one of {VIEW_NAMES}.")
    names = spec.view_names(view)
    if len(values) != len(names):
        raise DeviceContractError(
            f"Type {spec.type_code} view {view!r} has {len(names)} names but {len(values)} values."
        )
    writable = view in WRITABLE_VIEWS if writable is None else writable
    return _view_class(names, writable, f"T{spec.type_code}_{view}")(values)
