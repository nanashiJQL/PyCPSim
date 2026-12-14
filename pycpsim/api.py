from __future__ import annotations

from pathlib import Path

from .data.loaders import load_case as _load_case
from .information.builder import resolve_information_topology as _resolve_information_topology
from .models.system import PowerSystemModel, build_model as _build_model
from .simulation.runner import SimulationResult, run_information_simulation as _run_information_simulation, run_simulation as _run_simulation
from .simulation.scenario import DeviceSafetyConfig


def load_case(path: str | Path):
    """Read a grid file (the ``grid.json`` of a case package).

    ``path`` is the file. Returns the parsed ``CPPSCase``; an invalid file
    raises ``ValueError``.
    """
    return _load_case(Path(path))


def resolve_information_topology(case, topology):
    """Join an information topology to the devices of a grid.

    ``case`` is a ``CPPSCase`` and ``topology`` the parsed ``topology`` block
    of information.json (``CasePackage.topology``). Returns the resolved
    topology ``run_information_simulation`` takes, with one device node per
    grid device that reports to the information layer.
    """
    return _resolve_information_topology(case, topology)


def build_model(case, *, theta: float | None = None) -> PowerSystemModel:
    """Solve the power flow of ``case`` and build its simulation model.

    ``theta`` is the discretisation coefficient in [0.5, 1.0]; None takes the
    case's ``Advance.DiscretizationTheta``. Returns a ``PowerSystemModel``
    seeded at the power-flow operating point.
    """
    return _build_model(case, theta=theta)


def run_simulation(model: PowerSystemModel, t_stop: float = 1.0, out_dir: str | Path | None = None,
                   progress_callback=None, progress_every_steps: int | None = None,
                   saturation_enabled: bool = False, write_traces: bool = True, write_plots: bool = True) -> SimulationResult:
    """Run ``model`` without an information layer for ``t_stop`` seconds.

    ``out_dir``, when given, receives traces.csv, summary.json and the plots
    (``write_traces``/``write_plots`` leave files out). ``progress_callback``
    is called with a progress dict every ``progress_every_steps`` steps
    (default: Fs/10). ``saturation_enabled`` turns on the controller limiters
    of Types 1, 11 and 21. Returns a ``SimulationResult`` with ``traces`` (a
    DataFrame), ``summary`` (a dict) and ``output_dir``.
    """
    return _run_simulation(model, t_stop=t_stop, out_dir=None if out_dir is None else Path(out_dir),
        progress_callback=progress_callback,
        progress_every_steps=progress_every_steps,
        device_safety_config=DeviceSafetyConfig(saturation_enabled=saturation_enabled),
        write_traces=write_traces, write_plots=write_plots)


def run_information_simulation(model: PowerSystemModel, *, topology, scenario,
                               out_dir: str | Path | None = None,
                               progress_callback=None, progress_every_steps: int | None = None,
                               write_traces: bool = True, write_plots: bool = True) -> SimulationResult:
    """Run ``model`` with an information layer.

    ``topology`` is the output of ``resolve_information_topology`` and
    ``scenario`` a ``ScenarioConfig`` (``CasePackage.scenario(name)``), which
    also sets the run length. The other arguments are those of
    ``run_simulation``. Returns a ``SimulationResult`` whose summary adds the
    information layer's final reports.
    """
    return _run_information_simulation(model, topology=topology, scenario=scenario,
        out_dir=None if out_dir is None else Path(out_dir),
        progress_callback=progress_callback, progress_every_steps=progress_every_steps,
        write_traces=write_traces, write_plots=write_plots)
