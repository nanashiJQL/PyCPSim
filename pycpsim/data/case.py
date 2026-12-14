from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from pycpsim.config_validation import validate_theta


BUS_TYPE_MEANINGS = {
    1: "Slack",
    2: "PV",
    3: "PQ",
}


def simulation_fs_hz(value: float) -> int:
    """Return the integer-Hz simulation rate used by sampling logic.

    PyCPSim rounds ``Basic.Fs`` to the nearest hertz wherever a discrete
    sampling ratio is required.  The rounded rate must remain positive; in
    particular, silently turning a sub-0.5 Hz positive Fs into zero would make
    recorder strides invalid.
    """
    fs = float(value)
    if not math.isfinite(fs):
        raise ValueError(f"Fs must be finite before rounding to integer Hz, got {value!r}.")
    rounded = int(round(fs))
    if rounded <= 0:
        raise ValueError(
            f"Fs={fs!r} rounds to {rounded} Hz; recording and sampling require "
            "Fs to round to a positive integer number of Hz."
        )
    return rounded


@dataclass(frozen=True)
class BasicSettings:
    fs: float
    fbase: float

    def __post_init__(self) -> None:
        # fs/fbase must be finite and strictly positive. fs feeds
        # ts = 1/fs (a zero would ZeroDivisionError at build; a negative/inf/nan
        # would silently run a diverging simulation), and fs is also rounded for
        # integer-Hz sampling ratios. Validating here covers every construction
        # path (a case file or direct construction) at a single point.
        external_names = {"fs": "Fs", "fbase": "Fbase"}
        for name, external_name in external_names.items():
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"BasicSettings.{external_name} must be a finite positive number, got {value!r}."
                )
        simulation_fs_hz(self.fs)

    @property
    def ts(self) -> float:
        return 1.0 / self.fs

    @property
    def wbase(self) -> float:
        return self.fbase * 2.0 * 3.141592653589793


@dataclass(frozen=True)
class AdvanceSettings:
    discretization_theta: float = 0.5

    def __post_init__(self) -> None:
        validate_theta(self.discretization_theta, "Advance.DiscretizationTheta")


@dataclass(frozen=True)
class BusSpec:
    bus_no: int
    bus_type: int
    voltage: float = 1.0
    theta: float = 0.0
    p_l: float = 0.0
    q_l: float = 0.0
    # Reactive limits of a PV bus; infinite means no limit.
    qmin: float = -math.inf
    qmax: float = math.inf

    def __post_init__(self) -> None:
        if self.bus_type not in BUS_TYPE_MEANINGS:
            raise ValueError(
                f"Bus {self.bus_no}: BusType must be one of 1 (slack), 2 (PV), "
                f"or 3 (PQ), got {self.bus_type!r}."
            )
        finite_fields = {
            "Voltage": self.voltage,
            "Theta": self.theta,
            "PLi": self.p_l,
            "QLi": self.q_l,
        }
        for name, value in finite_fields.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"Bus {self.bus_no}: {name} must be finite, got {value!r}.")
        if self.bus_type in {1, 2} and self.voltage <= 0.0:
            raise ValueError(
                f"Bus {self.bus_no}: Voltage must be finite and > 0 for a slack/PV bus, "
                f"got {self.voltage!r}; use a positive per-unit voltage setpoint."
            )
        if math.isnan(float(self.qmin)) or math.isnan(float(self.qmax)):
            raise ValueError(f"Bus {self.bus_no}: Qmin and Qmax must not be NaN.")
        if self.qmin == math.inf or self.qmax == -math.inf:
            raise ValueError(f"Bus {self.bus_no}: Qmin must be below +inf and Qmax above -inf.")
        if self.bus_type != 2 and (self.qmin != -math.inf or self.qmax != math.inf):
            raise ValueError(
                f"Bus {self.bus_no}: Qmin and Qmax limit a PV bus (BusType 2) only; "
                "remove them from this bus."
            )
        if self.qmin > self.qmax:
            raise ValueError(f"Bus {self.bus_no}: PV limits must satisfy Qmin <= Qmax.")


@dataclass(frozen=True)
class LineSpec:
    from_bus: int
    to_bus: int
    r: float
    x: float
    b: float
    g: float
    turns_ratio: float


@dataclass(frozen=True)
class DeviceSpec:
    bus_no: tuple[int, ...]
    type_code: int
    parameters: dict[str, float]
    # Initial port power, per unit, generation positive (``Device.P``/``Q``).
    p: float | None = None
    q: float | None = None
    # Rated capacity, system per unit (``Device.S_rated``), of a type that
    # takes part in dispatch AGC/AVC; None: its initial operating point.
    s_rated: float | None = None


@dataclass(frozen=True)
class CPPSCase:
    source_path: Path
    basic: BasicSettings
    advance: AdvanceSettings
    buses: tuple[BusSpec, ...]
    lines: tuple[LineSpec, ...]
    devices: tuple[DeviceSpec, ...]

    @property
    def bus_by_number(self) -> dict[int, BusSpec]:
        return {bus.bus_no: bus for bus in self.buses}

    @property
    def devices_by_bus(self) -> dict[int, tuple[DeviceSpec, ...]]:
        result: dict[int, list[DeviceSpec]] = {}
        for device in self.devices:
            for bus_no in device.bus_no:
                result.setdefault(bus_no, []).append(device)
        return {bus_no: tuple(items) for bus_no, items in result.items()}

    def device_at_bus(self, bus_no: int) -> tuple[DeviceSpec, ...]:
        return self.devices_by_bus.get(bus_no, tuple())

    def bus_numbers(self) -> tuple[int, ...]:
        return tuple(bus.bus_no for bus in self.buses)


@dataclass(frozen=True)
class DispatchNodeSpec:
    node_id: str
    bus_no: int


@dataclass(frozen=True)
class StationNodeSpec:
    node_id: str
    bus_no: int
    dispatch_id: str


@dataclass(frozen=True)
class InformationTopologySpec:
    source_path: Path
    dispatch_nodes: tuple[DispatchNodeSpec, ...]
    station_nodes: tuple[StationNodeSpec, ...]
    device_station_assignment: dict[str, str]

    @property
    def dispatch_ids(self) -> tuple[str, ...]:
        return tuple(node.node_id for node in self.dispatch_nodes)

    @property
    def station_ids(self) -> tuple[str, ...]:
        return tuple(node.node_id for node in self.station_nodes)

    @property
    def dispatch_by_id(self) -> dict[str, DispatchNodeSpec]:
        return {node.node_id: node for node in self.dispatch_nodes}


@dataclass(frozen=True)
class DeviceNodeSpec:
    node_id: str
    bus_no: int
    device_type: int
    station_id: str


@dataclass(frozen=True)
class ResolvedInformationTopology:
    source_path: Path
    dispatch_nodes: tuple[DispatchNodeSpec, ...]
    station_nodes: tuple[StationNodeSpec, ...]
    station_dispatch: dict[str, str]
    stations_by_dispatch: dict[str, tuple[str, ...]]
    device_station_assignment: dict[str, str]
    device_nodes: tuple[DeviceNodeSpec, ...]
