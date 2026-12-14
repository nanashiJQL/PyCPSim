from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, hstack, vstack
from scipy.sparse.linalg import spsolve

from pycpsim.data.case import CPPSCase, LineSpec
from pycpsim.simulation.errors import PowerFlowError


@dataclass(frozen=True)
class PowerFlowBusResult:
    bus_no: int
    p_load_convention: float
    q_load_convention: float
    voltage_mag: float
    angle_rad: float
    omega: float


def solve_power_flow(case: CPPSCase) -> dict[int, PowerFlowBusResult]:
    """Solve the case power flow from its device port powers."""
    from pycpsim.models.system import device_power_sources
    return _solve_power_flow_newton_raphson(case, device_power_sources(case))


def _injections(buses, generation: dict[int, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Net bus injections: device port power less the static load, generation positive."""
    p = np.array([generation.get(bus.bus_no, (0.0, 0.0))[0] - bus.p_l for bus in buses], dtype=float)
    q = np.array([generation.get(bus.bus_no, (0.0, 0.0))[1] - bus.q_l for bus in buses], dtype=float)
    return p, q


def _solve_power_flow_newton_raphson(
    case: CPPSCase, generation: dict[int, tuple[float, float]]
) -> dict[int, PowerFlowBusResult]:
    buses = sorted(case.buses, key=lambda item: item.bus_no)
    bus_numbers = [bus.bus_no for bus in buses]
    bus_index = {bus_no: idx for idx, bus_no in enumerate(bus_numbers)}
    n_bus = len(buses)
    devices_by_bus = case.devices_by_bus

    ybus = _build_ybus_sparse(case, bus_index, n_bus).tocsr()

    p, q = _injections(buses, generation)
    q_load = np.array([bus.q_l for bus in buses], dtype=float)
    qmin = np.array([bus.qmin for bus in buses], dtype=float)
    qmax = np.array([bus.qmax for bus in buses], dtype=float)
    bus_type = np.array(
        [resolved_bus_type(bus.bus_no, bus.bus_type, devices_by_bus)[0] for bus in buses],
        dtype=int,
    )
    if len(np.where(bus_type == 1)[0]) != 1:
        raise ValueError("Power flow requires exactly one slack bus.")

    voltage_mag = np.array([bus.voltage if bus.voltage > 0.0 else 1.0 for bus in buses], dtype=float)
    angle = np.array([bus.theta for bus in buses], dtype=float)

    tolerance_max = 1e-10
    max_iterations = 50
    max_pv_limit_passes = max(1, n_bus)
    # PV reactive limits are checked on a CONVERGED solution only: enforcing them
    # on the flat-start Q estimate could flip a PV bus to PQ permanently (there is
    # no PQ->PV switch-back) based on a meaningless pre-iteration value.
    for _ in range(max_pv_limit_passes):
        angle, voltage_mag, apparent_power, converged = _newton_raphson_pass(
            ybus,
            p,
            q,
            bus_type,
            angle,
            voltage_mag,
            tolerance_max=tolerance_max,
            max_iterations=max_iterations,
        )
        if not converged:
            raise PowerFlowError("Sparse Newton-Raphson power flow did not converge.")

        if not _enforce_pv_reactive_limits(bus_type, q, q_load, qmin, qmax, apparent_power):
            return _power_flow_result(buses, ybus, voltage_mag, angle, case.basic.wbase)

    raise PowerFlowError("Sparse Newton-Raphson power flow did not converge after enforcing PV reactive limits.")


def _violated_reactive_limit(q_net: float, q_load: float, qmin: float, qmax: float) -> float | None:
    """The reactive limit a PV bus's generation violates, or None inside the limits.

    ``Qmin``/``Qmax`` bound the reactive output of the generating device on
    the bus, not the bus's net injection: the generation also supplies the
    local static load, so its output is the net injection plus ``QLi``.
    """
    q_generation = q_net + q_load
    if q_generation > qmax:
        return qmax
    if q_generation < qmin:
        return qmin
    return None


def _enforce_pv_reactive_limits(
    bus_type: np.ndarray,
    q: np.ndarray,
    q_load: np.ndarray,
    qmin: np.ndarray,
    qmax: np.ndarray,
    apparent_power: np.ndarray,
) -> bool:
    """Switch every PV bus whose generation leaves [Qmin, Qmax] to PQ.

    A switched bus holds its generation at the violated limit, so its PQ
    target -- the net injection -- becomes the limit minus the local ``QLi``.
    """
    limited = False
    for index in np.where(bus_type == 2)[0]:
        limit = _violated_reactive_limit(
            float(np.imag(apparent_power[index])), q_load[index], qmin[index], qmax[index]
        )
        if limit is not None:
            q[index] = limit - q_load[index]
            bus_type[index] = 3
            limited = True
    return limited


def _newton_raphson_pass(
    ybus: csr_matrix,
    p: np.ndarray,
    q: np.ndarray,
    bus_type: np.ndarray,
    angle: np.ndarray,
    voltage_mag: np.ndarray,
    *,
    tolerance_max: float,
    max_iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    angle = angle.copy()
    voltage_mag = voltage_mag.copy()

    angle_buses = np.flatnonzero(bus_type != 1)
    voltage_buses = np.flatnonzero(bus_type == 3)
    for _ in range(max_iterations):
        voltage = voltage_mag * np.exp(1j * angle)
        current = ybus @ voltage
        apparent_power = voltage * np.conj(current)
        mismatch = np.concatenate(
            (
                p[angle_buses] - np.real(apparent_power[angle_buses]),
                q[voltage_buses] - np.imag(apparent_power[voltage_buses]),
            )
        )
        if float(np.max(np.abs(mismatch), initial=0.0)) <= tolerance_max:
            return angle, voltage_mag, apparent_power, True

        jacobian = _build_sparse_jacobian(
            ybus,
            angle=angle,
            voltage_mag=voltage_mag,
            apparent_power=apparent_power,
            angle_buses=angle_buses,
            voltage_buses=voltage_buses,
        )
        correction = spsolve(jacobian, mismatch)
        if not np.all(np.isfinite(correction)):
            return angle, voltage_mag, apparent_power, False
        angle[angle_buses] += correction[: len(angle_buses)]
        voltage_mag[voltage_buses] += correction[len(angle_buses) :]
        if np.any(voltage_mag <= 0.0):
            return angle, voltage_mag, apparent_power, False

    voltage = voltage_mag * np.exp(1j * angle)
    apparent_power = voltage * np.conj(ybus @ voltage)
    return angle, voltage_mag, apparent_power, False


def _build_sparse_jacobian(
    ybus: csr_matrix,
    *,
    angle: np.ndarray,
    voltage_mag: np.ndarray,
    apparent_power: np.ndarray,
    angle_buses: np.ndarray,
    voltage_buses: np.ndarray,
) -> csc_matrix:
    angle_position = {int(bus_index): index for index, bus_index in enumerate(angle_buses)}
    voltage_position = {int(bus_index): index for index, bus_index in enumerate(voltage_buses)}
    h = _jacobian_block(
        ybus,
        row_buses=angle_buses,
        column_buses=angle_buses,
        column_position=angle_position,
        angle=angle,
        voltage_mag=voltage_mag,
        apparent_power=apparent_power,
        block="h",
    )
    n = _jacobian_block(
        ybus,
        row_buses=angle_buses,
        column_buses=voltage_buses,
        column_position=voltage_position,
        angle=angle,
        voltage_mag=voltage_mag,
        apparent_power=apparent_power,
        block="n",
    )
    m = _jacobian_block(
        ybus,
        row_buses=voltage_buses,
        column_buses=angle_buses,
        column_position=angle_position,
        angle=angle,
        voltage_mag=voltage_mag,
        apparent_power=apparent_power,
        block="m",
    )
    l = _jacobian_block(
        ybus,
        row_buses=voltage_buses,
        column_buses=voltage_buses,
        column_position=voltage_position,
        angle=angle,
        voltage_mag=voltage_mag,
        apparent_power=apparent_power,
        block="l",
    )
    return vstack((hstack((h, n), format="csc"), hstack((m, l), format="csc")), format="csc")


def _jacobian_block(
    ybus: csr_matrix,
    *,
    row_buses: np.ndarray,
    column_buses: np.ndarray,
    column_position: dict[int, int],
    angle: np.ndarray,
    voltage_mag: np.ndarray,
    apparent_power: np.ndarray,
    block: str,
) -> csc_matrix:
    if len(row_buses) == 0 or len(column_buses) == 0:
        return csc_matrix((len(row_buses), len(column_buses)), dtype=float)

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    diagonal = ybus.diagonal()
    p_calc = np.real(apparent_power)
    q_calc = np.imag(apparent_power)

    for row_position, i in enumerate(row_buses):
        i = int(i)
        vi = float(voltage_mag[i])
        start = ybus.indptr[i]
        end = ybus.indptr[i + 1]
        for data_index in range(start, end):
            j = int(ybus.indices[data_index])
            if j == i or j not in column_position:
                continue
            yij = ybus.data[data_index]
            gij = float(np.real(yij))
            bij = float(np.imag(yij))
            theta_ij = float(angle[i] - angle[j])
            vj = float(voltage_mag[j])
            if block == "h":
                value = vi * vj * (gij * np.sin(theta_ij) - bij * np.cos(theta_ij))
            elif block == "n":
                value = vi * (gij * np.cos(theta_ij) + bij * np.sin(theta_ij))
            elif block == "m":
                value = -vi * vj * (gij * np.cos(theta_ij) + bij * np.sin(theta_ij))
            elif block == "l":
                value = vi * (gij * np.sin(theta_ij) - bij * np.cos(theta_ij))
            else:
                raise ValueError(f"Unsupported Jacobian block: {block}")
            rows.append(row_position)
            columns.append(column_position[j])
            values.append(float(value))

        if i in column_position:
            yii = diagonal[i]
            gii = float(np.real(yii))
            bii = float(np.imag(yii))
            if block == "h":
                value = -q_calc[i] - bii * vi * vi
            elif block == "n":
                value = p_calc[i] / vi + gii * vi
            elif block == "m":
                value = p_calc[i] - gii * vi * vi
            elif block == "l":
                value = q_calc[i] / vi - bii * vi
            else:
                raise ValueError(f"Unsupported Jacobian block: {block}")
            rows.append(row_position)
            columns.append(column_position[i])
            values.append(float(value))

    return coo_matrix((values, (rows, columns)), shape=(len(row_buses), len(column_buses)), dtype=float).tocsc()


def _power_flow_result(
    buses,
    ybus: csr_matrix,
    voltage_mag: np.ndarray,
    angle: np.ndarray,
    wbase: float,
) -> dict[int, PowerFlowBusResult]:
    voltage = voltage_mag * np.exp(1j * angle)
    current = ybus @ voltage
    apparent_power = voltage * np.conj(current)
    result: dict[int, PowerFlowBusResult] = {}
    for index, bus in enumerate(buses):
        result[bus.bus_no] = PowerFlowBusResult(
            bus_no=bus.bus_no,
            p_load_convention=float(-np.real(apparent_power[index])),
            q_load_convention=float(-np.imag(apparent_power[index])),
            voltage_mag=float(voltage_mag[index]),
            angle_rad=float(angle[index]),
            omega=wbase,
        )
    return result


def _build_ybus_sparse(case: CPPSCase, bus_index: dict[int, int], n_bus: int) -> csr_matrix:
    rows: list[int] = []
    columns: list[int] = []
    values: list[complex] = []

    def add(row: int, column: int, value: complex) -> None:
        if value != 0.0:
            rows.append(row)
            columns.append(column)
            values.append(value)

    for line in case.lines:
        i = bus_index[line.from_bus]
        j = bus_index[line.to_bus]
        if line.from_bus == line.to_bus:
            add(i, i, _self_branch_admittance(line))
            continue
        series = line.r + 1j * line.x
        if series == 0:
            raise ValueError("Encountered a short-circuit branch, which is unsupported.")
        tap = float(line.turns_ratio)
        if tap <= 0.0:
            raise ValueError(f"Line {line.from_bus}->{line.to_bus} must define a positive tap ratio.")
        series_admittance = 1.0 / series
        shunt_admittance = 0.5 * complex(float(line.g), float(line.b))
        add(i, j, -series_admittance / tap)
        add(j, i, -series_admittance / tap)
        add(i, i, (series_admittance + shunt_admittance) / (tap**2))
        add(j, j, series_admittance + shunt_admittance)

    return coo_matrix((values, (rows, columns)), shape=(n_bus, n_bus), dtype=complex).tocsr()


def resolved_bus_type(
    bus_no: int,
    configured_bus_type: int,
    devices_by_bus: dict[int, tuple],
) -> tuple[int, bool]:
    """The solved bus type and whether a missing reactive carrier demoted a PV bus.

    A PV bus (``BusType = 2``) holds its voltage with reactive generation,
    so it is solved as PQ with no reactive injection when no device on it injects
    reactive power in the EMT network
    (e.g. no device, or only Type 40 or Type 33; see
    models.system.carried_port_power): the power flow would otherwise solve
    a reactive output the simulation has no source for.
    """
    # The device registry lives in models.system, which imports this module.
    from pycpsim.models.system import carried_port_power

    devices = devices_by_bus.get(bus_no, tuple())
    if configured_bus_type == 2 and not carried_port_power(devices)[1]:
        return (3, True)
    return (configured_bus_type, False)


def _self_branch_admittance(line: LineSpec) -> complex:
    admittance = complex(float(line.g), float(line.b))
    impedance = complex(float(line.r), float(line.x))
    if impedance != 0.0 and np.isfinite(impedance.real) and np.isfinite(impedance.imag):
        admittance += 1.0 / impedance
    return admittance
