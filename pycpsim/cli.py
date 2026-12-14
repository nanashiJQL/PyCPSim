from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from . import case_package
from .progress_bar import ProgressBar
from .simulation.errors import NetworkInitializationError, PowerFlowError, SimulationDivergenceError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pycpsim", description="PyCPSim pure-Python EMT simulator.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run a case package or a grid .json file.")
    run.add_argument("case", type=Path, help="Case package directory, or a single grid .json file.")
    run.add_argument(
        "--scenario", default=None,
        help="Scenario to run (a file name in scenarios/ without .json). Default: the only "
        "scenario, or the one named baseline.",
    )
    run.add_argument(
        "--t-stop", type=float, default=None,
        help="Run length in seconds. Default: t_stop of the scenario or simulation.json (1 s if neither sets it).",
    )
    run.add_argument(
        "--out-dir", type=Path, default=Path("outputs") / "run",
        help="Directory for traces.csv, summary.json and the plots (default: outputs/run).",
    )
    run.add_argument("--no-traces", action="store_true", help="Do not write traces.csv.")
    run.add_argument("--no-plots", action="store_true", help="Do not draw the PNG plots.")
    run.add_argument("--no-progress", action="store_true", help="Disable the terminal progress bar.")
    val = sub.add_parser("validate", help="Validate a case and solve its power flow.")
    val.add_argument("case", type=Path, help="Case package directory, or a single grid .json file.")
    ex = sub.add_parser("examples", help="List the bundled examples, or copy one.")
    ex.add_argument("name", nargs="?", default=None, help="Example to copy; without it, list the examples.")
    ex.add_argument(
        "-o", "--out", type=Path, default=None,
        help="Directory to copy the example into (default: ./NAME); it must not exist.",
    )
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    progress = ProgressBar(sys.stderr, enabled=not args.no_progress)
    try:
        result = case_package.run_case(
            args.case,
            scenario=args.scenario,
            out_dir=args.out_dir,
            t_stop=args.t_stop,
            write_traces=not args.no_traces,
            write_plots=not args.no_plots,
            progress_callback=progress if progress.enabled else None,
        )
    finally:
        progress.close()
    print(f"Simulation completed: {result.summary['steps']} steps")
    print(f"Outputs written to: {result.output_dir.resolve()}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    issues = case_package.validate_case(args.case)
    for issue in issues:
        print(f"{issue.level.upper():7s} {issue.where}: {issue.message}")
    errors = sum(issue.level == "error" for issue in issues)
    print(f"{args.case}: {errors} error(s), {len(issues)-errors} warning(s)")
    return 1 if errors else 0


def _cmd_examples(args: argparse.Namespace) -> int:
    if args.name is None:
        print("\n".join(case_package.list_examples()))
        return 0
    source = case_package.example_path(args.name)
    out = args.out or Path(args.name)
    if out.exists():
        raise FileExistsError(f"Destination already exists: {out.resolve()}")
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"Copied example {args.name} to {out.resolve()}")
    return 0


_COMMANDS = {"run": _cmd_run, "validate": _cmd_validate, "examples": _cmd_examples}
_USER_ERRORS = (ValueError, OSError, PowerFlowError, SimulationDivergenceError, NetworkInitializationError)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except _USER_ERRORS as exc:
        print(f"pycpsim {args.command}: error: {exc}", file=sys.stderr)
        return 1
