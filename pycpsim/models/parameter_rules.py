"""The values each device parameter may take, declared once.

Every parameter vector a device is built with passes ``check_parameters``
through the parameter builders, and so through ``load_case``, ``validate`` and
``run``.

A parameter without a rule takes any finite number. A parameter that divides
is positive, so a 0 is an error rather than a silently substituted small
number. The one exception is the time constant of a first-order lag: 0 there
means the lag is absent and its input passes straight through, which the
model equations implement explicitly. A loop tuned by a natural frequency
``f_*`` and a damping ratio ``zeta_*`` takes both positive as well: a PI loop
tuned with zero or negative values does not settle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

from pycpsim.config_validation import parse_finite_number


@dataclass(frozen=True)
class ParameterRule:
    """Bounds one parameter's value must satisfy."""

    minimum: float | None = None
    minimum_exclusive: bool = False

    def check(self, value: float, field: str) -> None:
        parse_finite_number(value, field, minimum=self.minimum, minimum_exclusive=self.minimum_exclusive)


@dataclass(frozen=True)
class ParameterRelation:
    """A condition between parameters, such as two values that must differ."""

    names: tuple[str, ...]
    holds: Callable[..., bool]
    en: str

    def check(self, values: Mapping[str, float], where: str) -> None:
        if all(name in values for name in self.names) and not self.holds(
            *(float(values[name]) for name in self.names)
        ):
            got = ", ".join(f"{name}={values[name]!r}" for name in self.names)
            raise ValueError(f"{where} must satisfy {self.en}; got {got}.")


POSITIVE = ParameterRule(minimum=0.0, minimum_exclusive=True)
NONNEGATIVE = ParameterRule(minimum=0.0)


@dataclass(frozen=True)
class ParameterRules:
    """The rules of one device type: per parameter, and between parameters."""

    values: Mapping[str, ParameterRule]
    relations: tuple[ParameterRelation, ...] = ()

    def check(self, type_code: int, values: Mapping[str, float]) -> None:
        """Check the parameters present in ``values``; a relation is checked
        once every parameter it names is present."""

        for name, value in values.items():
            field = f"device type {type_code} parameter {name}"
            rule = self.values.get(name)
            if rule is None:
                parse_finite_number(value, field)
            else:
                rule.check(value, field)
        for relation in self.relations:
            relation.check(values, f"device type {type_code} parameters")


def _positive(*names: str) -> dict[str, ParameterRule]:
    return {name: POSITIVE for name in names}


def _differ(a: float, b: float) -> bool:
    return a != b


def _saturation_curve(e1: float, se1: float, e2: float, se2: float) -> bool:
    # SE1 = 0 turns exciter saturation off; otherwise A*exp(B*E) passes through
    # (E1, SE1) and (E2, SE2), which needs SE2 > 0 and E1 != E2.
    return se1 == 0.0 or (se2 > 0.0 and e1 != e2)


_SG_MACHINE_RULES = _positive("Xd2", "Xq2", "Td1", "Td2", "Tq1", "Tq2", "H")
_SG_MACHINE_RELATIONS = (
    ParameterRelation(("Xd1", "X"), _differ, "Xd1 != X"),
    ParameterRelation(("Xq1", "X"), _differ, "Xq1 != X"),
)
_SG_CONTROL_RULES = {
    **_positive("KA", "TE", "TF", "TD", "Rgov", "T1gov", "T3gov"),
    # TR = 0 or TA = 0: no lag, the input passes straight through.
    "TR": NONNEGATIVE,
    "TA": NONNEGATIVE,
    "SE1": NONNEGATIVE,
    "SE2": NONNEGATIVE,
}
_SG_CONTROL_RELATIONS = (
    ParameterRelation(
        ("E1", "SE1", "E2", "SE2"),
        _saturation_curve,
        "SE1 = 0 (no saturation) or SE2 > 0 and E1 != E2",
    ),
)


def _increasing(*values: float) -> bool:
    return all(a < b for a, b in zip(values, values[1:]))


_FAULT_RULES = ParameterRules(
    {"Ron": POSITIVE, "Roff": ParameterRule(minimum=1.0e3), "t_fault": POSITIVE},
    (
        # A subnormal Ron is > 0, but its conductance overflows to inf.
        ParameterRelation(
            ("Ron",), lambda ron: math.isfinite(1.0 / ron), "a finite 1/Ron"
        ),
        ParameterRelation(("Ron", "Roff"), _increasing, "Ron < Roff"),
        ParameterRelation(("t_fault", "t_clear"), _increasing, "t_fault < t_clear"),
        ParameterRelation(
            ("ClearMode",),
            lambda mode: mode in (0.0, 1.0),
            "ClearMode = 0 (instant) or 1 (zero crossing)",
        ),
    ),
)


DEVICE_PARAMETER_RULES: dict[int, ParameterRules] = {
    1: ParameterRules(
        {**_SG_MACHINE_RULES, **_SG_CONTROL_RULES},
        _SG_MACHINE_RELATIONS + _SG_CONTROL_RELATIONS,
    ),
    11: ParameterRules({
        **_positive("f_pll", "zeta_pll", "f_tau_pll", "f_i_dq", "wLf", "w0"),
        # The filter resistance does not divide: R = 0 is an ideal inductive filter.
        "R": NONNEGATIVE,
    }),
    21: ParameterRules(_positive("wLf", "wCf", "wLc", "w0")),
    40: _FAULT_RULES,
}


def parameter_rules(type_code: int) -> ParameterRules:
    return DEVICE_PARAMETER_RULES.get(int(type_code), ParameterRules({}))


def check_parameters(type_code: int, values: Mapping[str, float]) -> None:
    """Raise ValueError naming the first parameter of ``type_code`` out of its rule."""

    parameter_rules(type_code).check(int(type_code), values)
