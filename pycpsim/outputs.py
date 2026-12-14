from __future__ import annotations

import json
import math
from pathlib import Path


def _json_sanitize(value):
    """Recursively replace non-finite floats (NaN/Inf) with None.

    A frequency-less station legitimately reports NaN frequency; json.dumps would
    otherwise emit the non-standard `NaN` token, which strict JSON parsers reject.
    None serializes as `null` and reads as "no value" everywhere downstream.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(item) for item in value]
    return value

import matplotlib

matplotlib.use("Agg")
# ASCII hyphen instead of U+2212: fonts without that glyph (common on headless
# Linux deployments) render the unicode minus as an empty box in the PNGs.
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt


# The plots write_outputs draws: file name, column suffix, title, unit.
_PLOTS = (
    ("frequencies.png", "_hz", "Frequency", "Hz"),
    ("voltage_a.png", ".v_a", "Phase A voltage", "pu"),
    ("voltage_b.png", ".v_b", "Phase B voltage", "pu"),
    ("voltage_c.png", ".v_c", "Phase C voltage", "pu"),
)
# Every file write_outputs may write. A new write first removes these from the
# directory, so no file of an earlier run is left among the new results; any
# other file in the directory is kept.
_OUTPUT_FILES = ("summary.json", "traces.csv", *(name for name, *_ in _PLOTS))


def write_outputs(
    result,
    out_dir: Path,
    *,
    write_traces: bool = True,
    write_summary: bool = True,
    write_plots: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in _OUTPUT_FILES:
        (out_dir / name).unlink(missing_ok=True)
    if write_traces:
        result.traces.to_csv(out_dir / "traces.csv", index=False)
    if write_summary:
        (out_dir / "summary.json").write_text(
            json.dumps(_json_sanitize(result.summary), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    if write_plots:
        _plot_series(result, out_dir)


def _plot_series(result, out_dir: Path) -> None:
    traces = result.traces
    if len(traces) < 2:  # a single sample draws no line
        return
    for name, suffix, title, unit in _PLOTS:
        _plot_matching(traces, out_dir / name, suffix, title, unit)


def _plot_matching(traces, path: Path, suffix: str, title: str, ylabel: str) -> None:
    columns = [column for column in traces.columns if column.endswith(suffix)]
    if not columns:
        return
    time = traces["time"]
    figure, axis = plt.subplots(figsize=(10, 5))
    for column in columns:
        axis.plot(time, traces[column], label=column, linewidth=1.0)
    axis.set_title(title)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel(ylabel)
    # Plain tick values: an offset such as "+6e1" hides how far a frequency moved.
    axis.ticklabel_format(axis="y", useOffset=False)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
