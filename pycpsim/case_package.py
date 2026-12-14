from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pycpsim.config_validation import (
    read_json_file,
    FILE_KEY_OWNERS,
    DECLARATION_REQUIRED,
    SCENARIO_KEYS,
    SEED_RULE,
    T_STOP_RULE,
    THETA_RULE,
    FieldRule,
    parse_declared_value,
    reject_unknown_keys,
    validate_t_stop,
)
from pycpsim.data.case import CPPSCase, InformationTopologySpec
from pycpsim.data.loaders import load_case, parse_json_case
from pycpsim.data.topology import TOPOLOGY_FIELDS, parse_information_topology
from pycpsim.information.builder import resolve_information_topology
from pycpsim.models.system import build_model
from pycpsim.outputs import write_outputs
from pycpsim.simulation.runner import (
    SimulationResult,
    simulate_only,
    simulate_with_information,
)
from pycpsim.simulation.scenario import (
    ADCConfig,
    DeviceSafetyConfig,
    DispatchControlConfig,
    InformationNetworkConfig,
    ScenarioConfig,
    StationSecondaryControlConfig,
    parse_scenario,
    validate_information_scenario_runtime,
)

# Sections a scenario may override, relative to information.json / simulation.json.
_SCENARIO_MISPLACED_KEYS = {
    "t_stop": 'simulation.json (or this scenario\'s "simulation" override)',
    "seed": 'simulation.json (or this scenario\'s "simulation" override)',
    "adc_default": 'information.json measurement.adc_default (or this scenario\'s "information" override)',
    "information_network": 'information.json network (or this scenario\'s "information" override)',
    "device_safety": 'information.json protection (or this scenario\'s "information" override)',
    "station_secondary_control": (
        'information.json control.station_secondary (or this scenario\'s '
        '"information" override)'
    ),
    "dispatch_control": 'information.json control.dispatch (or this scenario\'s "information" override)',
}
_SCENARIOS_NEED_INFORMATION = (
    "Scenarios require information.json; a package without it runs grid.json alone, "
    "so remove scenarios/*.json or add information.json."
)
# What a case package holds, the one rule validate and run follow: these files
# at the top level and these directories.
_PACKAGE_FILES = frozenset({"grid.json", "information.json", "simulation.json", "README.md"})
_SCENARIOS_DIR = "scenarios"
_PACKAGE_DIRS = frozenset({_SCENARIOS_DIR})
# Left by tools anywhere in a directory; never part of a package, never reported.
_TOOL_LITTER = frozenset({"__pycache__", ".DS_Store"})
_EMPTY_TOPOLOGY = {
    "dispatch_nodes": [],
    "station_nodes": [],
    "device_station_assignment": {},
}
_ATOMIC_DATA_MAPPING_KEYS = frozenset(
    {
        "participation_factors",
        "p_limits",
        "q_limits",
        "v_limits",
        "ramp_limits",
        "station_participation_factors",
        "station_p_limits",
        "station_q_limits",
        "station_ramp_limits",
    }
)


# information.json: the information topology and the blocks that configure the
# communication network, measurement, station and dispatch control and protection.
INFORMATION_FIELDS: dict[str, FieldRule] = {
    "topology": FieldRule("object", DECLARATION_REQUIRED, item=TOPOLOGY_FIELDS),
    "network": FieldRule("object", item=InformationNetworkConfig),
    "measurement": FieldRule("object", item={"adc_default": FieldRule("object", item=ADCConfig)}),
    "control": FieldRule(
        "object",
        item={
            "station_secondary": FieldRule("object", item=StationSecondaryControlConfig),
            "dispatch": FieldRule("object", item=DispatchControlConfig),
        },
    ),
    "protection": FieldRule("object", item=DeviceSafetyConfig),
}

# simulation.json: every accepted key and its JSON rule.
SIMULATION_FIELDS: dict[str, FieldRule] = {
    "t_stop": T_STOP_RULE,
    "seed": SEED_RULE,
    "theta": THETA_RULE,
}
_SIMULATION_SCALARS = ("t_stop", "seed", "theta")

# A scenario file: a description, scheduled device commands and per-scenario
# overrides of information.json blocks and simulation.json run settings.
SCENARIO_INFORMATION_OVERRIDES = ("network", "measurement", "control", "protection")
SCENARIO_SIMULATION_OVERRIDES = ("t_stop", "seed")


@dataclass(frozen=True)
class SimulationSettings:
    t_stop: float
    seed: int
    theta: float | None


@dataclass(frozen=True)
class CaseIssue:
    level: Literal["error", "warning"]
    where: str
    message: str


class CasePackage:
    """An opened case package: its grid, information topology, run settings and scenarios."""

    source: Path
    root: Path
    case: object
    topology: InformationTopologySpec | None
    simulation: SimulationSettings
    scenario_names: tuple[str, ...]

    def __init__(
        self,
        *,
        source: Path,
        root: Path,
        case: object,
        topology: InformationTopologySpec | None,
        simulation: SimulationSettings,
        scenario_documents: dict[str, tuple[Path, dict]],
        information: dict | None,
    ) -> None:
        self.source = source
        self.root = root
        self.case = case
        self.topology = topology
        self.simulation = simulation
        self._scenario_documents = scenario_documents
        self.scenario_names = tuple(sorted(scenario_documents))
        self._information = information

    def _selected_scenario(self, name: str | None) -> tuple[str | None, Path, dict]:
        if name is not None:
            try:
                path, raw = self._scenario_documents[name]
            except KeyError as exc:
                choices = ", ".join(self.scenario_names) or "<none>"
                raise ValueError(f"Unknown scenario {name!r}; available scenarios: {choices}.") from exc
            return name, path, raw

        if len(self.scenario_names) == 1:
            selected = self.scenario_names[0]
        elif "baseline" in self._scenario_documents:
            selected = "baseline"
        elif not self.scenario_names:
            return None, self.root / _SCENARIOS_DIR / "baseline.json", {}
        else:
            choices = ", ".join(self.scenario_names)
            raise ValueError(
                f"Multiple scenarios are available and none is named 'baseline'; choose one with --scenario: {choices}."
            )
        path, raw = self._scenario_documents[selected]
        return selected, path, raw

    def scenario(self, name: str | None = None, *, t_stop: float | None = None) -> ScenarioConfig | None:
        if self.topology is None:
            self._selected_scenario(name)
            return None
        _, source_path, scenario_raw = self._selected_scenario(name)
        _validate_scenario_document(scenario_raw, source_path)
        assembled = _assemble_scenario(
            scenario_raw,
            information=self._information or {},
            simulation=self.simulation,
        )
        return parse_scenario(
            assembled,
            source_path=source_path,
            t_stop=t_stop,
        )


def open_case(path: str | Path) -> CasePackage:
    """Open a case package directory, or a single grid ``.json`` file.

    Returns a ``CasePackage``: ``case`` is the grid, ``topology`` the
    information topology (None without information.json), ``simulation`` the
    run settings and ``scenario(name)`` a scenario's ``ScenarioConfig``. A
    package that does not load raises ``ValueError``.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"{source}: {_missing_case_message(source)}")
    if source.is_dir():
        return _open_package_directory(source)
    if source.suffix.lower() == ".json":
        case = load_case(source)
        return CasePackage(
            source=source,
            root=source.parent,
            case=case,
            topology=None,
            simulation=_default_simulation_settings(),
            scenario_documents={},
            information=None,
        )
    raise ValueError(
        f"Unsupported case input {source}; expected a package directory or grid .json file."
    )


def run_case(
    path_or_pkg: str | Path | CasePackage,
    *,
    scenario: str | None = None,
    out_dir: str | Path | None = None,
    t_stop: float | None = None,
    write_traces: bool = True,
    write_plots: bool = True,
    progress_callback=None,
) -> SimulationResult:
    """Run a case package (or a grid file, or an opened ``CasePackage``).

    ``scenario`` names the scenario to run; without it a package with one
    scenario, or one named ``baseline``, runs that one. ``t_stop`` overrides
    the run length. ``out_dir``, when given, receives traces.csv,
    summary.json and the plots (``write_traces``/``write_plots`` leave files
    out); ``progress_callback`` is called with a progress dict as the run
    goes. Returns a ``SimulationResult`` with ``traces`` (a DataFrame),
    ``summary`` (a dict) and ``output_dir``.
    """
    start = time.perf_counter()
    opened = path_or_pkg if isinstance(path_or_pkg, CasePackage) else open_case(path_or_pkg)
    scenario_name = opened._selected_scenario(scenario)[0]
    selected_scenario = opened.scenario(scenario, t_stop=t_stop)

    effective_t_stop = (
        validate_t_stop(opened.simulation.t_stop if t_stop is None else t_stop)
        if selected_scenario is None
        else selected_scenario.t_stop
    )
    model = build_model(
        opened.case,
        theta=opened.simulation.theta,
    )
    if opened.topology is None:
        result = simulate_only(
            model,
            t_stop=effective_t_stop,
            progress_callback=progress_callback,
        )
    else:
        assert selected_scenario is not None
        result = simulate_with_information(
            model,
            topology=resolve_information_topology(opened.case, opened.topology),
            scenario=selected_scenario,
            progress_callback=progress_callback,
        )
    # What this run was: the case as given, the scenario and the seed its
    # random draws used (null without information.json, which has none).
    summary = {
        "case": str(opened.source),
        "scenario": scenario_name,
        "seed": None if selected_scenario is None else selected_scenario.seed,
        **result.summary,
    }
    summary["timings"] = {**summary["timings"], "total_s": time.perf_counter() - start}
    output_path = None if out_dir is None else Path(out_dir)
    result = SimulationResult(traces=result.traces, summary=summary, output_dir=output_path)
    if output_path is not None:
        write_outputs(result, output_path, write_traces=write_traces, write_plots=write_plots)
    return result


def validate_case(path: str | Path) -> list[CaseIssue]:
    """Check a case package directory or a single grid file without running it.

    Errors are problems that stop the case from loading or running: missing or
    unreadable files, misplaced keys, broken cross-references, and anything a
    run raises before its first step -- each run the package can make applies
    the run's entry checks here, with the same calls, and the model they all
    build from the one grid is built once.
    Warnings are build_model's RuntimeWarnings (a PV bus solved as PQ because
    nothing on it injects reactive power, a slack bus that falls back to an
    implicit infinite bus) and unexpected package entries.
    """
    source = Path(path)
    issues: list[CaseIssue] = []
    if not source.exists():
        return [CaseIssue("error", str(source), _missing_case_message(source))]
    if source.is_file() and source.suffix.lower() == ".json":
        try:
            case = load_case(source)
        except Exception as exc:
            return [CaseIssue("error", source.name, str(exc))]
        return _model_issues(case, _default_simulation_settings(), source.name)
    if source.is_file() and source.suffix.lower() != ".json":
        return [CaseIssue("error", str(source), "Unsupported case input format.")]

    root = source
    issues.extend(_validate_package_directory(root))
    return issues


def _open_package_directory(root: Path) -> CasePackage:
    _unexpected_entries(root)  # rejects symbolic links and misnamed entries, as validate does
    grid_path = root / "grid.json"
    if not grid_path.is_file():
        raise ValueError(f"Case package {root} has no grid.json.")
    case = _load_package_grid(grid_path)

    information_path = root / "information.json"
    if information_path.is_file():
        information = _read_json_object(information_path)
        _validate_information_document(information, information_path)
        topology = parse_information_topology(information["topology"], source_path=information_path)
    else:
        information = None
        topology = None

    simulation_path = root / "simulation.json"
    simulation = (
        _parse_simulation_document(
            _read_json_object(simulation_path),
            simulation_path,
            has_information=information_path.is_file(),
        )
        if simulation_path.is_file()
        else _default_simulation_settings()
    )
    if information is not None:
        parse_scenario(
            _assemble_scenario({}, information=information, simulation=simulation),
            source_path=information_path,
        )
    scenario_paths = _scenario_paths(root)
    if scenario_paths and information is None:
        raise ValueError(f"{root / _SCENARIOS_DIR}: {_SCENARIOS_NEED_INFORMATION}")
    scenario_documents: dict[str, tuple[Path, dict]] = {}
    for path in scenario_paths:
        raw = _read_json_object(path)
        _validate_scenario_document(raw, path)
        scenario_documents[path.stem] = (path, raw)

    return CasePackage(
        source=root,
        root=root,
        case=case,
        topology=topology,
        simulation=simulation,
        scenario_documents=scenario_documents,
        information=information,
    )


def _default_simulation_settings() -> SimulationSettings:
    return _parse_simulation_document({}, Path("simulation.json"), has_information=False)


def _parse_simulation_document(raw: dict, source_path: Path, *, has_information: bool) -> SimulationSettings:
    _reject_unknown_keys(raw, set(SIMULATION_FIELDS), source_path)
    if "seed" in raw and not has_information:
        raise ValueError(
            f"{source_path}: seed sets the information layer's random draws, and a package "
            "without information.json has none; remove the key."
        )
    scalars = {
        name: parse_declared_value(
            raw.get(name, SIMULATION_FIELDS[name].default),
            SIMULATION_FIELDS[name],
            f"{source_path}: {name}",
        )
        for name in _SIMULATION_SCALARS
    }
    return SimulationSettings(
        t_stop=scalars["t_stop"],
        seed=scalars["seed"],
        theta=scalars["theta"],
    )


def _validate_information_document(raw: dict, source_path: Path) -> None:
    """Check every block against its declaration; the topology is parsed on its own."""

    _reject_unknown_keys(raw, set(INFORMATION_FIELDS), source_path)
    if "topology" not in raw:
        raise ValueError(f"{source_path}: missing required key 'topology'.")
    for key, rule in INFORMATION_FIELDS.items():
        if key != "topology" and key in raw:
            parse_declared_value(raw[key], rule, f"{source_path}: {key}")


def _validate_scenario_document(raw: dict, source_path: Path) -> None:
    misplaced = sorted(set(raw) & set(_SCENARIO_MISPLACED_KEYS))
    if misplaced:
        details = ", ".join(
            f"{key!r} belongs in {_SCENARIO_MISPLACED_KEYS[key]}" for key in misplaced
        )
        raise ValueError(f"{source_path}: scenario configuration has misplaced keys: {details}.")
    _reject_unknown_keys(raw, SCENARIO_KEYS, source_path)
    if "description" in raw and not isinstance(raw["description"], str):
        raise ValueError(f"{source_path}: description must be a string.")
    for block, legal in (
        ("information", set(SCENARIO_INFORMATION_OVERRIDES)),
        ("simulation", set(SCENARIO_SIMULATION_OVERRIDES)),
    ):
        if block in raw:
            if not isinstance(raw[block], dict):
                raise ValueError(f"{source_path}: {block} override must be an object.")
            _reject_unknown_keys(raw[block], legal, source_path, section=block)


def _load_package_grid(grid_path: Path) -> CPPSCase:
    """A package's grid.json."""
    raw = _read_json_object(grid_path)
    return parse_json_case(raw, path=grid_path)


def _unexpected_entries(root: Path) -> list[str]:
    """The top-level entries of case package directory ``root`` that are not part of it.

    A package holds no symbolic links and names its entries exactly: an entry
    that differs from a package name only in case (``Scenarios/``, ``Grid.json``)
    is an error, since a case-insensitive file system would read it while a
    case-sensitive one would not.
    """
    by_lowercase = {name.lower(): name for name in (*_PACKAGE_FILES, *_PACKAGE_DIRS)}
    unexpected: list[str] = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        name = by_lowercase.get(entry.name.lower())
        if entry.name in _TOOL_LITTER:
            continue
        if name is None:
            unexpected.append(entry.name)
            continue
        if name != entry.name:
            raise ValueError(f"{entry.name}: a case package names this entry {name}; rename it.")
        if entry.is_symlink():
            raise ValueError(f"Case packages cannot contain symbolic links: {name}")
        if entry.is_dir() != (name in _PACKAGE_DIRS):
            kind = "directory" if name in _PACKAGE_DIRS else "file"
            raise ValueError(f"{name}: in a case package this is a {kind}.")
        for path in sorted(entry.rglob("*")) if entry.is_dir() else ():
            relative = path.relative_to(root)
            if _TOOL_LITTER.intersection(relative.parts):
                continue
            if path.is_symlink():
                raise ValueError(f"Case packages cannot contain symbolic links: {relative.as_posix()}")
    return unexpected


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key in _ATOMIC_DATA_MAPPING_KEYS and isinstance(value, dict):
            merged[key] = dict(value)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _assemble_scenario(
    scenario_raw: dict,
    *,
    information: dict,
    simulation: SimulationSettings,
) -> dict:
    information = _deep_merge(information, scenario_raw.get("information", {}))
    if scenario_raw.get("information"):
        _validate_information_document(
            {
                "topology": _EMPTY_TOPOLOGY,
                **{k: v for k, v in information.items() if k != "topology"},
            },
            Path("<scenario override>"),
        )
    simulation_override = scenario_raw.get("simulation", {})
    measurement = information.get("measurement", {})
    control = information.get("control", {})
    return {
        "t_stop": simulation_override.get("t_stop", simulation.t_stop),
        "seed": simulation_override.get("seed", simulation.seed),
        "adc_default": measurement.get("adc_default", {}),
        "information_network": information.get("network", {}),
        "device_safety": information.get("protection", {}),
        "station_secondary_control": control.get("station_secondary", {}),
        "dispatch_control": control.get("dispatch", {}),
        "device_command_schedule": scenario_raw.get("device_command_schedule", []),
    }


def _read_json_object(path: Path) -> dict:
    raw = read_json_file(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object.")
    return raw


def _reject_unknown_keys(
    raw: dict,
    legal: set[str] | frozenset[str],
    source_path: Path,
    *,
    section: str | None = None,
) -> None:
    location = str(source_path) if section is None else f"{source_path}:{section}"
    reject_unknown_keys(
        raw,
        legal,
        location,
        owners=FILE_KEY_OWNERS if section is None else None,
    )


def _scenario_paths(root: Path) -> list[Path]:
    scenario_dir = root / _SCENARIOS_DIR
    if not scenario_dir.is_dir():
        return []
    return sorted(scenario_dir.glob("*.json"), key=lambda item: item.name)


def _model_issues(
    case: CPPSCase,
    simulation: SimulationSettings,
    where: str,
) -> list[CaseIssue]:
    """Build the model a run builds and apply the checks a run applies before stepping.

    What the run would raise is an error; build_model's RuntimeWarnings are warnings.
    """
    issues = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        try:
            build_model(
                case,
                theta=simulation.theta,
            )
        except Exception as exc:
            message = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
            issues.append(CaseIssue("error", where, message))
    warned = [
        CaseIssue("warning", where, str(item.message))
        for item in caught
        if issubclass(item.category, RuntimeWarning)
    ]
    return [*warned, *issues]


def _validate_package_directory(root: Path) -> list[CaseIssue]:
    issues: list[CaseIssue] = []
    try:
        issues.extend(
            CaseIssue("warning", name, "Not part of a case package: run does not read it.")
            for name in _unexpected_entries(root)
        )
    except ValueError as exc:
        issues.append(CaseIssue("error", str(root), str(exc)))

    grid_path = root / "grid.json"
    case = None
    if not grid_path.is_file():
        issues.append(CaseIssue("error", str(root), "Package has no grid.json."))
    else:
        try:
            case = _load_package_grid(grid_path)
        except Exception as exc:
            issues.append(CaseIssue("error", grid_path.name, str(exc)))

    information = None
    topology = None
    information_path = root / "information.json"
    if information_path.is_file():
        try:
            information = _read_json_object(information_path)
            _validate_information_document(information, information_path)
            topology = parse_information_topology(information["topology"], source_path=information_path)
        except Exception as exc:
            issues.append(CaseIssue("error", "information.json", str(exc)))

    resolved = None
    if case is not None and topology is not None:
        try:
            resolved = resolve_information_topology(case, topology)
        except Exception as exc:
            issues.append(CaseIssue("error", "information.json:topology", str(exc)))

    simulation = _default_simulation_settings()
    simulation_path = root / "simulation.json"
    if simulation_path.is_file():
        try:
            simulation = _parse_simulation_document(
                _read_json_object(simulation_path),
                simulation_path,
                has_information=information_path.is_file(),
            )
        except Exception as exc:
            issues.append(CaseIssue("error", "simulation.json", str(exc)))
            simulation = None

    # Every run the package can make -- the information.json defaults and each
    # scenario -- is prepared as run prepares it. All of them run the one grid.
    scenario_paths = _scenario_paths(root)
    if not information_path.is_file():
        if scenario_paths:
            issues.append(CaseIssue("error", "scenarios", _SCENARIOS_NEED_INFORMATION))
            scenario_paths = []
    elif information is not None and simulation is not None:
        try:
            base_scenario = parse_scenario(
                _assemble_scenario({}, information=information, simulation=simulation),
                source_path=information_path,
            )
            if resolved is not None:
                validate_information_scenario_runtime(case, resolved, base_scenario)
        except Exception as exc:
            issues.append(CaseIssue("error", "information.json", str(exc)))

    for scenario_path in scenario_paths:
        try:
            raw = _read_json_object(scenario_path)
            _validate_scenario_document(raw, scenario_path)
            if information is not None and simulation is not None:
                assembled = _assemble_scenario(
                    raw, information=information, simulation=simulation
                )
                scenario = parse_scenario(
                    assembled, source_path=scenario_path
                )
                if resolved is not None:
                    validate_information_scenario_runtime(case, resolved, scenario)
        except Exception as exc:
            issues.append(CaseIssue("error", f"scenarios/{scenario_path.name}", str(exc)))

    if case is not None and simulation is not None:
        # The model every run builds, built once.
        issues.extend(_model_issues(case, simulation, grid_path.name))
    return issues


_EXAMPLES_ROOT = Path(__file__).resolve().parent / "examples"


def list_examples() -> tuple[str, ...]:
    """Names of the case packages bundled with PyCPSim."""
    if not _EXAMPLES_ROOT.is_dir():
        return ()
    return tuple(sorted(path.name for path in _EXAMPLES_ROOT.iterdir() if (path / "grid.json").is_file()))


def _missing_case_message(source: Path) -> str:
    message = "Case path does not exist."
    if source.name in list_examples():
        message += (
            f" {source.name!r} is a bundled example: copy it with `pycpsim examples {source.name}`"
            f" or use pycpsim.example_path({source.name!r})."
        )
    return message


def example_path(name: str) -> Path:
    """Directory of a bundled example case package (read-only; copy it to modify)."""
    path = _EXAMPLES_ROOT / name
    if not (path / "grid.json").is_file():
        choices = ", ".join(list_examples()) or "<none>"
        raise ValueError(f"Unknown example {name!r}; available examples: {choices}.")
    return path
