from __future__ import annotations

import difflib
import json
import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field as dataclass_field, fields
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Collection, TypeVar

_EnumValue = TypeVar("_EnumValue", bound=str)
_Config = TypeVar("_Config")


GRID_KEYS = frozenset(("Basic", "Advance", "Bus", "NetworkLine", "Device"))
SIMULATION_KEYS = frozenset(
    ("t_stop", "seed", "theta")
)
INFORMATION_KEYS = frozenset({"topology", "network", "measurement", "control", "protection"})
SCENARIO_KEYS = frozenset({"description", "device_command_schedule", "information", "simulation"})

FILE_KEY_OWNERS: dict[str, str] = {
    **{key: "grid.json" for key in GRID_KEYS},
    **{key: "simulation.json" for key in SIMULATION_KEYS},
    **{key: "information.json" for key in INFORMATION_KEYS},
    **{key: "scenario JSON" for key in SCENARIO_KEYS},
}


def read_json_file(path: Path) -> Any:
    """The parsed content of a JSON file; a syntax error names the file."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from None


def _suggestion(value: str, choices: set[str] | frozenset[str]) -> str:
    exact_casefold = [choice for choice in choices if choice.casefold() == value.casefold()]
    if exact_casefold:
        return f" Did you mean {exact_casefold[0]!r}?"
    token_signature = tuple(sorted(value.casefold().split("_")))
    reordered = [
        choice
        for choice in choices
        if tuple(sorted(choice.casefold().split("_"))) == token_signature
    ]
    if reordered:
        return f" Did you mean {sorted(reordered)[0]!r}?"
    matches = difflib.get_close_matches(value, sorted(choices), n=1, cutoff=0.55)
    return "" if not matches else f" Did you mean {matches[0]!r}?"


def reject_unknown_keys(
    raw: Mapping[str, Any],
    legal: set[str] | frozenset[str],
    field: str,
    *,
    owners: Mapping[str, str] | None = None,
) -> None:
    """Reject unknown mapping keys with ownership and spelling guidance."""

    unknown = sorted(set(raw) - set(legal))
    if not unknown:
        return
    details: list[str] = []
    for key in unknown:
        owner = None if owners is None else owners.get(key)
        if owner is not None:
            details.append(f"{key!r} belongs in {owner}")
        else:
            suggestion = _suggestion(key, legal)
            details.append(f"{key!r}.{suggestion}" if suggestion else f"{key!r}")
    raise ValueError(
        f"{field} contains unknown keys: {'; '.join(details)} "
        f"Legal keys are {sorted(legal)}. Remove the key or correct its spelling."
    )


def require_mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object, got {value!r}.")
    return value


def require_list(value: object, field: str) -> list[Any] | tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a list, got {value!r}.")
    return value


def require_key(raw: Mapping[str, Any], key: str, field: str) -> Any:
    if key not in raw:
        raise ValueError(f"{field}.{key} is required. Add the missing {key!r} key.")
    return raw[key]


def parse_bool(value: object, field: str) -> bool:
    """Parse a boolean, also accepting the legacy numeric forms 0/1."""

    if isinstance(value, bool):
        return value
    if isinstance(value, Real):
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            number = math.nan
        if math.isfinite(number) and number in {0.0, 1.0}:
            return bool(int(number))
    raise ValueError(
        f"{field} must be true or false (legacy numeric 0 or 1 is also accepted), got {value!r}. "
        "Use a JSON boolean, not a string."
    )


def parse_nonempty_string(value: object, field: str) -> str:
    """Parse a non-empty string without coercing other JSON scalar types."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}.")
    return value.strip()


def parse_enum(
    value: object,
    field: str,
    choices: Collection[_EnumValue],
    *,
    normalize_case: bool = False,
) -> _EnumValue:
    """Parse a closed string enum with the standard spelling hint."""

    if not isinstance(value, str):
        raise ValueError(f"{field} must be one of {sorted(choices)!r}, got {value!r}; use a JSON string.")
    candidate = value.strip()
    if normalize_case:
        by_normalized = {choice.casefold(): choice for choice in choices}
        resolved = by_normalized.get(candidate.casefold())
        if resolved is not None:
            return resolved
    elif candidate in choices:
        return candidate  # type: ignore[return-value]
    suggestion = _suggestion(candidate, frozenset(choices))
    raise ValueError(f"{field} must be one of {sorted(choices)!r}, got {value!r}.{suggestion}")


def parse_integer(
    value: object,
    field: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Parse an integer-valued JSON number without truncation."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be an integer number, got {value!r}.")
    if isinstance(value, Integral):
        result = int(value)
    else:
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(f"{field} must be an integer number, got {value!r}.") from None
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError(f"{field} must be an integer number, got {value!r}.")
        result = int(number)
    try:
        finite = math.isfinite(float(result))
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{field} must be a finite integer number, got {value!r}.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}.")
    if maximum is not None and result > maximum:
        raise ValueError(f"{field} must be <= {maximum}, got {value!r}.")
    return result


def parse_finite_number(
    value: object,
    field: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_exclusive: bool = False,
    maximum_exclusive: bool = False,
) -> float:
    """Parse a finite JSON number and optional bounds without string coercion."""

    error_message = f"{field} must be a finite number, got {value!r}."
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(error_message)
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(error_message) from None
    if not math.isfinite(number):
        raise ValueError(error_message)
    if minimum is not None:
        invalid = number <= minimum if minimum_exclusive else number < minimum
        if invalid:
            operator = ">" if minimum_exclusive else ">="
            raise ValueError(f"{field} must be finite and {operator} {minimum}, got {value!r}.")
    if maximum is not None:
        invalid = number >= maximum if maximum_exclusive else number > maximum
        if invalid:
            operator = "<" if maximum_exclusive else "<="
            raise ValueError(f"{field} must be finite and {operator} {maximum}, got {value!r}.")
    return number


THETA_RANGE = (0.5, 1.0)


def validate_t_stop(value: object, field: str = "t_stop") -> float:
    """Return a finite, non-negative simulation horizon."""

    try:
        return parse_finite_number(value, field, minimum=T_STOP_RULE.minimum)
    except ValueError:
        raise ValueError(f"{field} must be finite and >= {T_STOP_RULE.minimum:g}.") from None


def validate_theta(value: object, field: str = "theta") -> float:
    """Return a finite theta-method coefficient in the supported interval."""

    try:
        return parse_finite_number(value, field, minimum=THETA_RANGE[0], maximum=THETA_RANGE[1])
    except ValueError:
        raise ValueError(
            f"{field} must be finite and within [0.5, 1.0], got {value!r} "
            "(0.5 = trapezoidal, > 0.5 adds numerical damping, "
            "1.0 = backward Euler)."
        ) from None


DECLARATION_OMIT = object()
DECLARATION_REQUIRED = object()


@dataclass(frozen=True)
class FieldRule:
    """The declaration a field's value is parsed against."""

    data_type: str
    default: object = DECLARATION_OMIT
    minimum: float | None = None
    maximum: float | None = None
    allow_none: bool = False
    minimum_exclusive: bool = False
    parser: Callable[[object, str], object] | None = dataclass_field(
        default=None,
        compare=False,
        repr=False,
    )
    # Declaration of an ``object`` or of each ``objects`` entry: a declared
    # dataclass, or a mapping of rules parsed into a plain dict.
    item: type | Mapping[str, "FieldRule"] | None = dataclass_field(default=None, compare=False, repr=False)


T_STOP_RULE = FieldRule("number", default=1.0, minimum=0.0, parser=validate_t_stop)
SEED_RULE = FieldRule("integer", default=0, minimum=0)
THETA_RULE = FieldRule(
    "number",
    default=None,
    minimum=THETA_RANGE[0],
    maximum=THETA_RANGE[1],
    allow_none=True,
    parser=validate_theta,
)


def parse_declared_value(value: object, rule: FieldRule, field: str) -> object:
    """Parse one value according to its declaration."""

    if value is None and rule.allow_none:
        return None
    if rule.parser is not None:
        return rule.parser(value, field)
    if rule.data_type in {"string", "device"}:
        return parse_nonempty_string(value, field)
    if rule.data_type == "bool":
        return parse_bool(value, field)
    if rule.data_type == "integer":
        return parse_integer(
            value,
            field,
            minimum=None if rule.minimum is None else int(rule.minimum),
            maximum=None if rule.maximum is None else int(rule.maximum),
        )
    if rule.data_type == "number":
        return parse_finite_number(
            value,
            field,
            minimum=rule.minimum,
            maximum=rule.maximum,
            minimum_exclusive=rule.minimum_exclusive,
        )
    if rule.data_type == "integers":
        return tuple(
            parse_integer(item, f"{field}[{index}]")
            for index, item in enumerate(require_list(value, field))
        )
    if rule.data_type == "object":
        return _declared_object(value, rule.item, field)
    if rule.data_type == "objects":
        return tuple(
            _declared_object(item, rule.item, f"{field}[{index}]")
            for index, item in enumerate(require_list(value, field))
        )
    if rule.data_type == "string_mapping":
        return {
            parse_nonempty_string(key, f"{field} key"): parse_nonempty_string(item, f"{field}[{key!r}]")
            for key, item in require_mapping(value, field).items()
        }
    raise AssertionError(f"Unknown declared field type {rule.data_type!r}.")


def _declared_object(value: object, declaration: type | Mapping[str, FieldRule], field: str) -> object:
    if isinstance(declaration, Mapping):
        return parse_declared_mapping(value, declaration, field)
    return value if isinstance(value, declaration) else dataclass_from_mapping(declaration, value, field)


def normalize_declared_dataclass(
    instance: object,
    *,
    field_prefix: str = "",
) -> None:
    """Normalize every dataclass field carrying shared ``schema`` metadata.

    A ``None`` that is also the field's default marks an omitted value whose
    meaning the owner resolves later (for example, a rate derived from Fs).
    """

    for declared in fields(instance):
        rule = declared.metadata.get("schema")
        if not isinstance(rule, FieldRule):
            continue
        if getattr(instance, declared.name) is None and declared.default is None:
            continue
        name = declared.name
        qualified = f"{field_prefix} {name}" if field_prefix else name
        object.__setattr__(
            instance,
            name,
            parse_declared_value(getattr(instance, name), rule, qualified),
        )


def parse_declared_mapping(
    value: object,
    declarations: Mapping[str, FieldRule],
    field: str,
) -> dict[str, object]:
    """Parse a closed mapping against its declarations.

    Unknown keys and missing required keys are rejected before any value is
    parsed; an omitted key with a declared default takes that default.
    """

    supplied = dict(require_mapping(value, field))
    reject_unknown_keys(supplied, set(declarations), field)
    values: dict[str, object] = {}
    for name, rule in declarations.items():
        if name in supplied:
            values[name] = supplied[name]
        elif rule.default is DECLARATION_REQUIRED:
            raise ValueError(
                f"{field}.{name} is required. Add the missing {name!r} key."
            )
        elif rule.default is not DECLARATION_OMIT:
            values[name] = rule.default
    return {
        name: parse_declared_value(candidate, declarations[name], f"{field}.{name}")
        for name, candidate in values.items()
    }


def dataclass_from_mapping(cls: type[_Config], value: object, field: str) -> _Config:
    """Construct a self-validating dataclass from a closed mapping schema.

    For a field with a ``schema`` rule, an omitted key takes the rule's
    declared default when it has one, and an explicit null is checked against
    the rule, so null is never mistaken for omission.
    """

    raw = dict(require_mapping(value, field))
    declared = {
        item.name: item
        for item in fields(cls)
        if item.init and not item.name.startswith("_")
    }
    reject_unknown_keys(raw, set(declared), field)
    for name, item in declared.items():
        rule = item.metadata.get("schema")
        if not isinstance(rule, FieldRule):
            continue
        if name not in raw:
            if rule.default is not DECLARATION_OMIT and rule.default is not DECLARATION_REQUIRED:
                raw[name] = rule.default
        elif raw[name] is None and not rule.allow_none:
            parse_declared_value(None, rule, f"{field}.{name}")
    missing = [
        name
        for name, item in declared.items()
        if name not in raw and item.default is MISSING and item.default_factory is MISSING
    ]
    if missing:
        name = missing[0]
        raise ValueError(f"{field}.{name} is required. Add the missing {name!r} key.")
    return dataclass_with_context(cls, field, **{name: raw[name] for name in declared if name in raw})


def dataclass_with_context(cls: type[_Config], field: str, **values: object) -> _Config:
    """Construct a dataclass and qualify its field-local validation error."""

    declared = {item.name for item in fields(cls) if item.init and not item.name.startswith("_")}
    try:
        return cls(**values)
    except ValueError as exc:
        message = str(exc)
        separator = (
            "."
            if any(
                message.startswith((f"{name} ", f"{name}.", f"{name}["))
                for name in declared
            )
            else ": "
        )
        raise ValueError(f"{field}{separator}{message}") from exc
