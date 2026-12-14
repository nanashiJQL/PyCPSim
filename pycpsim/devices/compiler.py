"""Check device functions against their declarations.

``device_program(spec)`` checks every function registered for ``spec``: it
keeps to a small scalar subset of Python, reads and writes only the names the
declaration lists, and together the functions set every declared input,
derivative and output. The functions then run as written.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass, field
import inspect
import math
import textwrap

import numpy as np

from pycpsim.devices.contract import (
    ROLE_ARGUMENTS,
    VIEW_NAMES,
    WRITABLE_VIEWS,
    DeviceContractError,
    DeviceSpec,
    device_functions,
    is_device_helper,
)

# math.hypot is left out: device functions use numpy.hypot.
ALLOWED_MATH = frozenset(
    {
        "pi", "e", "tau", "inf",
        "sqrt", "exp", "log", "log10", "pow", "fabs", "copysign",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
        "isfinite", "isnan",
    }
)
ALLOWED_NUMPY = frozenset({"hypot"})
ALLOWED_BUILTINS = frozenset({"abs", "min", "max", "float", "int", "bool"})
_BINARY_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_UNARY_OPS = (ast.USub, ast.UAdd, ast.Not)
_COMPARE_OPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


@dataclass
class _Source:
    fn: object
    node: ast.FunctionDef
    filename: str
    first_line: int

    def where(self, node: ast.AST) -> str:
        return f"{self.filename}:{self.first_line + getattr(node, 'lineno', 1) - 1}"


def _source(fn) -> _Source:
    try:
        lines, first_line = inspect.getsourcelines(fn)
    except (OSError, TypeError) as exc:
        raise DeviceContractError(f"{getattr(fn, '__qualname__', fn)!r}: source is not available ({exc}).") from None
    module = ast.parse(textwrap.dedent("".join(lines)))
    node = module.body[0]
    if not isinstance(node, ast.FunctionDef):
        raise DeviceContractError(f"{fn!r} is not a plain function definition.")
    return _Source(fn, node, inspect.getsourcefile(fn) or "<unknown>", first_line)


@dataclass
class _Usage:
    reads: dict[str, set[str]] = field(default_factory=lambda: {view: set() for view in VIEW_NAMES})
    writes: dict[str, set[str]] = field(default_factory=lambda: {view: set() for view in VIEW_NAMES})

    def merge(self, other: "_Usage") -> None:
        for view in other.reads:
            self.reads[view] |= other.reads[view]
            self.writes[view] |= other.writes[view]


class _Checker(ast.NodeVisitor):
    """Checks one function against the subset and records the names it reads and writes."""

    def __init__(self, program: "_Builder", source: _Source, view_params: dict[str, str]) -> None:
        self.program = program
        self.spec = program.spec
        self.source = source
        self.view_params = view_params  # parameter name -> view name
        self.usage = _Usage()
        self.locals: set[str] = set()

    def fail(self, node: ast.AST, message: str):
        raise DeviceContractError(f"{self.source.where(node)}: {message}")

    # -- entry -------------------------------------------------------------
    def check(self) -> _Usage:
        node = self.source.node
        arguments = node.args
        if arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.posonlyargs:
            self.fail(node, f"{node.name}() takes plain positional parameters only.")
        for default in arguments.defaults:
            if not (isinstance(default, ast.Constant) and _is_number(default.value)):
                self.fail(default, f"{node.name}(): a default value must be a number.")
        names = [argument.arg for argument in arguments.args]
        for name in names:
            self._check_local_name(node, name)
        self.locals = set(names) - set(self.view_params) | _assigned_names(node)
        for name in self.locals:
            self._check_local_name(node, name)
            if name in self.view_params:
                self.fail(node, f"{node.name}(): view {name!r} cannot be reassigned.")
        for statement in node.body:
            if not _is_docstring(statement):
                self.visit(statement)
        return self.usage

    def _check_local_name(self, node: ast.AST, name: str) -> None:
        if name in _RESERVED_NAMES:
            self.fail(node, f"the name {name!r} is reserved.")

    # -- statements --------------------------------------------------------
    def visit_Assign(self, node: ast.Assign):
        for target in node.targets:
            self._check_target(target)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign):
        self._check_target(node.target)
        if isinstance(node.target, ast.Attribute):
            self._attribute_view(node.target, read=True)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        if node.value is None or not isinstance(node.target, ast.Name):
            self.fail(node, "an annotated assignment needs a plain name and a value.")
        self.visit(node.value)

    def _check_target(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            return
        if isinstance(target, ast.Tuple):
            for element in target.elts:
                if not isinstance(element, ast.Name):
                    self.fail(element, "tuple unpacking assigns plain names only.")
            return
        if isinstance(target, ast.Attribute):
            view = self._attribute_view(target, read=False)
            if view not in WRITABLE_VIEWS:
                self.fail(target, f"{ast.unparse(target)}: view {view!r} is read-only.")
            return
        self.fail(target, f"cannot assign to {ast.unparse(target)!r}.")

    def visit_For(self, node: ast.For):
        if node.orelse:
            self.fail(node, "for/else is not supported.")
        if not isinstance(node.target, ast.Name):
            self.fail(node, "a for loop binds one plain name.")
        call = node.iter
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "range" and not call.keywords):
            self.fail(node, "a for loop iterates over range(...) only.")
        for arg in call.args:
            self.visit(arg)
        for statement in node.body:
            self.visit(statement)

    def visit_Return(self, node: ast.Return):
        if self.program.current_role is not None and node.value is not None:
            self.fail(node, "a device function writes its results into its views and returns nothing.")
        self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr):
        if not isinstance(node.value, ast.Call):
            self.fail(node, "an expression statement must be a helper call.")
        self.generic_visit(node)

    # -- expressions -------------------------------------------------------
    def visit_BinOp(self, node: ast.BinOp):
        if not isinstance(node.op, _BINARY_OPS):
            self.fail(node, f"operator {type(node.op).__name__} is not supported.")
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp):
        if not isinstance(node.op, _UNARY_OPS):
            self.fail(node, f"operator {type(node.op).__name__} is not supported.")
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare):
        for op in node.ops:
            if not isinstance(op, _COMPARE_OPS):
                self.fail(node, f"comparison {type(op).__name__} is not supported.")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant):
        if not _is_number(node.value):
            self.fail(node, f"constant {node.value!r} is not a number.")

    def visit_Attribute(self, node: ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in self.view_params:
            self._attribute_view(node, read=isinstance(node.ctx, ast.Load))
            return
        module = self._module_of(node)
        if module is math:
            if node.attr not in ALLOWED_MATH:
                self.fail(node, f"math.{node.attr} is not allowed in a device function.")
            return
        if module is np:
            if node.attr not in ALLOWED_NUMPY:
                self.fail(node, f"numpy.{node.attr} is not allowed in a device function.")
            return
        self.fail(node, f"{ast.unparse(node)!r} is neither a declared name nor an allowed function.")

    def _attribute_view(self, node: ast.Attribute, *, read: bool) -> str:
        if not (isinstance(node.value, ast.Name) and node.value.id in self.view_params):
            self.fail(node, f"cannot use {ast.unparse(node)!r} here.")
        view = self.view_params[node.value.id]
        if node.attr not in self.spec.view_names(view):
            self.fail(
                node,
                f"{ast.unparse(node)}: {node.attr!r} is not declared in the {view!r} names of {self.program.owner}.",
            )
        (self.usage.reads if read else self.usage.writes)[view].add(node.attr)
        return view

    def _module_of(self, node: ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id not in self.locals:
            return self.source.fn.__globals__.get(node.value.id)
        return None

    def visit_Name(self, node: ast.Name):
        name = node.id
        if name in self.view_params:
            self.fail(node, f"view {name!r} is used by attribute only (e.g. {name}.<name>).")
        if name in self.locals or not isinstance(node.ctx, ast.Load):
            return
        if name in ALLOWED_BUILTINS:
            self.fail(node, f"{name}() can only be called.")
        if _is_number(self.source.fn.__globals__.get(name, _MISSING)):
            return
        self.fail(node, f"unknown name {name!r} (not a local, a declared view or a numeric module constant).")

    def visit_Call(self, node: ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id not in ALLOWED_BUILTINS:
            helper = self.source.fn.__globals__.get(func.id)
            if func.id in self.locals or not is_device_helper(helper):
                self.fail(node, f"{func.id}() is not a builtin, a math function or a @device_helper.")
            if any(keyword.arg is None for keyword in node.keywords):
                self.fail(node, "**kwargs calls are not supported.")
            self._helper_call(node, helper)
            return
        if node.keywords:
            self.fail(node, "keyword arguments are for @device_helper calls only.")
        if isinstance(func, ast.Attribute):
            self.visit_Attribute(func)
        elif not isinstance(func, ast.Name):
            self.fail(node, "only named functions can be called.")
        for arg in node.args:
            self.visit(arg)

    def _helper_call(self, node: ast.Call, helper) -> None:
        signature = inspect.signature(helper)
        try:
            bound = signature.bind(*node.args, **{kw.arg: kw.value for kw in node.keywords})
        except TypeError as exc:
            self.fail(node, f"{helper.__name__}(): {exc}")
        helper_views: dict[str, str] = {}
        for name, value in bound.arguments.items():
            if name in VIEW_NAMES:
                if not (isinstance(value, ast.Name) and self.view_params.get(value.id) == name):
                    self.fail(node, f"{helper.__name__}(): parameter {name!r} takes the view {name!r} itself.")
                helper_views[name] = name
            else:
                if isinstance(value, ast.Name) and value.id in self.view_params:
                    self.fail(node, f"{helper.__name__}(): view {value.id!r} passed to scalar parameter {name!r}.")
                self.visit(value)
        self.usage.merge(self.program.helper(helper, helper_views))

    def generic_visit(self, node):
        allowed = (
            ast.Assign, ast.AugAssign, ast.If, ast.Return, ast.Expr, ast.Pass, ast.Break, ast.Continue,
            ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Tuple, ast.Name, ast.Load,
            ast.Store, ast.And, ast.Or,
            *_BINARY_OPS, *_UNARY_OPS, *_COMPARE_OPS,
        )
        if not isinstance(node, allowed):
            self.fail(node, f"{type(node).__name__} is not allowed in a device function.")
        super().generic_visit(node)


_MISSING = object()
_RESERVED_NAMES = frozenset({"self", "range", "math", "np", *ALLOWED_BUILTINS})


def _is_number(value) -> bool:
    return isinstance(value, (bool, int, float)) and not isinstance(value, complex)


def _is_docstring(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)


def _assigned_names(node: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
        elif isinstance(child, ast.For) and isinstance(child.target, ast.Name):
            names.add(child.target.id)
    return names


class _Builder:
    """Checks the functions and helpers of one device type."""

    def __init__(self, spec: DeviceSpec) -> None:
        self.spec = spec
        self.owner = f"type {spec.type_code}"
        self.helpers: dict[tuple[int, tuple[tuple[str, str], ...]], _Usage] = {}
        self.current_role: str | None = None
        self._stack: list = []

    def helper(self, fn, views: dict[str, str]) -> _Usage:
        key = (id(fn), tuple(sorted(views.items())))
        known = self.helpers.get(key)
        if known is not None:
            return known
        if any(fn is entry_fn for entry_fn in self._stack):
            raise DeviceContractError(f"{fn.__qualname__}: recursive helpers are not supported.")
        self._stack.append(fn)
        role, self.current_role = self.current_role, None
        try:
            usage = _Checker(self, _source(fn), views).check()
        finally:
            self.current_role = role
            self._stack.pop()
        self.helpers[key] = usage
        return usage

    def function(self, role: str, fn) -> _Usage:
        source = _source(fn)
        expected = ROLE_ARGUMENTS[role]
        names = tuple(argument.arg for argument in source.node.args.args)
        if names != expected:
            raise DeviceContractError(
                f"{source.where(source.node)}: {fn.__name__}() as {role!r} takes ({', '.join(expected)}), got ({', '.join(names)})."
            )
        self.current_role = role
        try:
            return _Checker(self, source, {name: name for name in expected}).check()
        finally:
            self.current_role = None


@dataclass(frozen=True)
class DeviceProgram:
    """A checked device type: its functions and the generated measurement."""

    spec: DeviceSpec
    functions: dict
    measure: Callable | None = None


def _scan_derive(spec: DeviceSpec, fn, position: int, writes: set, seen: set) -> None:
    """Check the ``p.<name>`` uses in ``fn`` and in the module functions it
    passes ``p`` to, and record the names written."""
    if fn in seen:
        return
    seen.add(fn)
    source = _source(fn)
    arguments = [argument.arg for argument in source.node.args.args]
    if position >= len(arguments):
        return
    argument = arguments[position]
    for node in ast.walk(source.node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == argument:
            if node.attr not in spec.parameter_names:
                raise DeviceContractError(f"{source.where(node)}: {node.attr!r} is not a declared parameter of type {spec.type_code}.")
            if not isinstance(node.ctx, ast.Load):
                writes.add(node.attr)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            callee = fn.__globals__.get(node.func.id)
            if inspect.isfunction(callee):
                for index, value in enumerate(node.args):
                    if isinstance(value, ast.Name) and value.id == argument:
                        _scan_derive(spec, callee, index, writes, seen)


def _check_derive(spec: DeviceSpec, fn) -> None:
    """A derive function (ordinary Python) sets every derived name and nothing else."""
    source = _source(fn)
    writes: set[str] = set()
    _scan_derive(spec, fn, 0, writes, set())
    missing = [name for name in spec.derived if name not in writes]
    if missing:
        raise DeviceContractError(f"{source.where(source.node)}: derive() does not set derived {missing}.")
    stray = sorted(writes - set(spec.derived))
    if stray:
        raise DeviceContractError(f"{source.where(source.node)}: derive() may set derived names only, not {stray}.")


def _check_flow(spec: DeviceSpec, usage: dict) -> None:
    owner = f"type {spec.type_code}"
    missing = [name for name in spec.inputs if name not in usage["inputs"].writes["un"]]
    if missing:
        raise DeviceContractError(f"{owner}: inputs() does not set {missing}.")
    outputs = usage["outputs"].writes["y"]
    missing = [name for name in spec.outputs if name not in outputs]
    if missing:
        raise DeviceContractError(f"{owner}: outputs() does not set {missing}.")
    if spec.discrete:
        for role, view in (("discrete_update", "xn"), ("conductance", "g")):
            missing = [name for name in spec.view_names(view) if name not in usage[role].writes[view]]
            if missing:
                raise DeviceContractError(f"{owner}: {role}() does not set {missing}.")
        return
    roles = spec.stages or ("derivatives",)
    written: dict[str, str] = {}
    for role in roles:
        for name in usage[role].writes["dx"]:
            if name in written:
                raise DeviceContractError(f"{owner}: dx.{name} is written by both {written[name]} and {role}.")
            written[name] = role
    missing = [name for name in spec.states if name not in written]
    if missing:
        raise DeviceContractError(f"{owner}: no function sets the derivative of {missing}.")
    if spec.stages:
        stray = [name for name in spec.control_states if written[name] != "control"]
        if stray:
            raise DeviceContractError(f"{owner}: control_states {stray} are not written by the control stage.")
        link_writer: dict[str, int] = {}
        for position, role in enumerate(roles):
            for name in usage[role].writes["m"]:
                if name in link_writer:
                    raise DeviceContractError(f"{owner}: m.{name} is written by both stages.")
                link_writer[name] = position
        for position, role in enumerate(roles):
            late = [name for name in usage[role].reads["m"] if link_writer.get(name, position + 1) > position]
            if late:
                raise DeviceContractError(f"{owner}: {role} reads m.{late[0]} before any stage writes it.")
        control = roles.index("control")
        stray = [name for name in spec.held_control_outputs if link_writer.get(name) != control]
        if stray:
            raise DeviceContractError(f"{owner}: held_control_outputs {stray} are not written by the control stage.")


def build_program(spec: DeviceSpec) -> DeviceProgram:
    """Check every registered function of ``spec`` (no caching)."""
    functions = device_functions(spec)
    builder = _Builder(spec)
    _check_flow(spec, {role: builder.function(role, functions[role]) for role in spec.roles})
    if "derive" in functions:
        _check_derive(spec, functions["derive"])
    return DeviceProgram(spec=spec, functions=functions, measure=_python_measurement(spec))


# The local port voltage: the bus voltage rotated into the device frame (the
# rotation alphabeta_to_dq makes), from the cosine and sine of the device angle.
_PORT_VOLTAGE = (
    "_pc_v[0] = _pc_c * _pc_b[0] + _pc_s * _pc_b[1]",
    "_pc_v[1] = -_pc_s * _pc_b[0] + _pc_c * _pc_b[1]",
)


def measurement_source(spec: DeviceSpec) -> str | None:
    """``_pc_measure``: one device's direct-mode measurement, from its rotation declarations.

    The port voltage and each measured state pair are rotated by the device
    angle (its cosine ``_pc_c`` and sine ``_pc_s``); a state pair round-trips
    through alpha/beta, as the ADC samples it.
    """
    if not spec.measured_voltage:
        return None
    meas = spec.measurements.index
    vd, vq = map(meas, spec.measured_voltage)
    lines = [
        "def _pc_measure(_pc_c, _pc_s, _pc_b, _pc_x, _pc_v, _pc_meas):",
        *(f"    {line}" for line in _PORT_VOLTAGE),
        f"    _pc_meas[{vd}] = _pc_v[0]",
        f"    _pc_meas[{vq}] = _pc_v[1]",
    ]
    for dq, states in spec.measured_states:
        (md, mq), (xd, xq) = map(meas, dq), spec.indices("x", states)
        lines += [
            f"    _pc_a = _pc_c * _pc_x[{xd}] - _pc_s * _pc_x[{xq}]",
            f"    _pc_bt = _pc_s * _pc_x[{xd}] + _pc_c * _pc_x[{xq}]",
            f"    _pc_meas[{md}] = _pc_c * _pc_a + _pc_s * _pc_bt",
            f"    _pc_meas[{mq}] = -_pc_s * _pc_a + _pc_c * _pc_bt",
        ]
    return "\n".join(lines)


def _python_measurement(spec: DeviceSpec) -> Callable | None:
    source = measurement_source(spec)
    if source is None:
        return None
    namespace = {"math": math}
    exec(compile(source, f"<measurement of device type {spec.type_code}>", "exec"), namespace)
    return namespace["_pc_measure"]


_PROGRAMS: dict[int, tuple[tuple, DeviceProgram]] = {}


def device_program(spec: DeviceSpec) -> DeviceProgram:
    """The checked program of ``spec``; rebuilt when a function is registered again."""
    functions = device_functions(spec)
    identity = (spec, tuple(sorted((role, id(fn)) for role, fn in functions.items())))
    known = _PROGRAMS.get(spec.type_code)
    if known is not None and known[0] == identity:
        return known[1]
    program = build_program(spec)
    _PROGRAMS[spec.type_code] = (identity, program)
    return program


