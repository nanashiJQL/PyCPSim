from __future__ import annotations

import math
import warnings


def step_time(k, ts: float):
    """Return the time ``k * ts`` of step ``k``.

    ``ts`` is model.ts (case.basic.ts = 1.0 / case.basic.fs). k may also be an
    array of step indices or a fractional index for a CDA substep; the
    requested duration never enters this formula.
    """
    return k * ts


_GRID_BOUNDARY_ULPS = 8


def _snap_to_grid_boundary(value: float) -> float:
    """Snap only floating-point roundoff adjacent to an integer step."""

    value = float(value)
    nearest = float(round(value))
    tolerance = _GRID_BOUNDARY_ULPS * max(math.ulp(value), math.ulp(nearest))
    return nearest if abs(value - nearest) <= tolerance else value


def step_count_at_least(value: float) -> int:
    """Round a non-integral step count upward with grid-boundary tolerance."""
    return int(math.ceil(_snap_to_grid_boundary(value)))


def step_count_at_most(value: float) -> int:
    """Round a non-integral step count downward with grid-boundary tolerance."""
    return int(math.floor(_snap_to_grid_boundary(value)))


def first_step_at_or_after(time_s: float, fs_hz: float) -> int:
    """Return the first step whose grid time is at or after ``time_s``."""
    ratio = float(time_s) * float(fs_hz)
    return max(0, step_count_at_least(ratio))


def milliseconds_to_steps_at_least(milliseconds: float, fs_hz: float) -> int:
    """Convert a duration to the smallest covering number of simulation steps."""
    ratio = float(milliseconds) * float(fs_hz) / 1000.0
    return step_count_at_least(ratio)


def milliseconds_to_steps_at_most(milliseconds: float, fs_hz: float) -> int:
    """Convert a duration to the largest contained number of simulation steps."""
    ratio = float(milliseconds) * float(fs_hz) / 1000.0
    return step_count_at_most(ratio)


def seconds_to_steps_at_least(seconds: float, fs_hz: float) -> int:
    """Convert a duration to the smallest covering number of simulation steps."""
    return step_count_at_least(float(seconds) * float(fs_hz))


def seconds_to_steps_at_most(seconds: float, fs_hz: float) -> int:
    """Convert a duration to the largest contained number of simulation steps."""
    return step_count_at_most(float(seconds) * float(fs_hz))


def report_age_limit_steps(seconds: float, fs_hz: float) -> int:
    """Resolve a strict maximum report age on the grid.

    A report must never be accepted when its grid age exceeds the configured
    number of seconds, so a fractional step is rounded downward. Negative
    values and infinity disable the freshness check.
    """
    seconds = float(seconds)
    if math.isnan(seconds):
        raise ValueError("Report age limit must not be NaN.")
    if seconds < 0.0 or math.isinf(seconds):
        return -1
    return seconds_to_steps_at_most(seconds, fs_hz)


def validate_report_age_limit(seconds: float, field_name: str) -> None:
    """Validate and warn for the shared report-age configuration semantics."""
    seconds = float(seconds)
    if math.isnan(seconds):
        raise ValueError(f"{field_name} must not be NaN.")
    if seconds < 0.0 or math.isinf(seconds):
        warnings.warn(
            f"{field_name}={seconds!r} disables report-age checking.",
            RuntimeWarning,
            stacklevel=3,
        )
