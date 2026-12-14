from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse import coo_matrix, csc_matrix, issparse
from scipy.sparse.linalg import splu

from pycpsim.models.base import complex_to_alphabeta
from pycpsim.simulation.errors import NetworkInitializationError, SimulationDivergenceError


SPARSE_LU_DIMENSION_THRESHOLD = 128


def branch_labels(branches) -> tuple[str, ...]:
    """Return one stable, unique display label for every branch.

    A unique ``(from_bus, to_bus)`` pair keeps the historical ``"f->t"``
    spelling. Parallel circuits use ``"f->t#k"``, where ``k`` is their
    zero-based position within that pair.
    """
    pairs = tuple((branch.from_bus, branch.to_bus) for branch in branches)
    totals: dict[tuple[int, int], int] = {}
    for pair in pairs:
        totals[pair] = totals.get(pair, 0) + 1
    occurrences: dict[tuple[int, int], int] = {}
    labels: list[str] = []
    for pair in pairs:
        from_bus, to_bus = pair
        base = f"{from_bus}->{to_bus}"
        if totals[pair] == 1:
            labels.append(base)
            continue
        occurrence = occurrences.get(pair, 0)
        labels.append(f"{base}#{occurrence}")
        occurrences[pair] = occurrence + 1
    return tuple(labels)


class BranchValueSequence(Sequence[np.ndarray]):
    """Position-indexed branch values with unambiguous legacy read access.

    Values are stored only in branch order. A ``(from_bus, to_bus)`` lookup is
    accepted for compatibility when that pair identifies exactly one branch;
    parallel pairs must always be accessed by position.
    """

    def __init__(self, branches, values) -> None:
        self._values = tuple(values)
        if len(self._values) != len(branches):
            raise ValueError(
                f"Branch value count {len(self._values)} does not match branch count {len(branches)}."
            )
        index_by_pair: dict[tuple[int, int], int] = {}
        duplicate_pairs: set[tuple[int, int]] = set()
        for index, branch in enumerate(branches):
            pair = (branch.from_bus, branch.to_bus)
            if pair in index_by_pair:
                duplicate_pairs.add(pair)
            else:
                index_by_pair[pair] = index
        for pair in duplicate_pairs:
            del index_by_pair[pair]
        self._unique_index_by_pair = index_by_pair

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self._values)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            try:
                index = self._unique_index_by_pair[index]
            except KeyError as exc:
                raise KeyError(
                    f"Branch pair {index!r} is absent or parallel; use its position in network.branches."
                ) from exc
        return self._values[index]


@dataclass
class DiscreteRLBranch:
    from_bus: int
    to_bus: int
    resistance: float
    inductance: float
    ts: float
    tap_ratio: float = 1.0
    # theta-method damping (0.5 = trapezoidal, unchanged; >0.5 damps the |z|=1
    # fundamental mode). Splits the trapezoidal companion into distinct new/old
    # voltage gains; at 0.5 the two coincide and the maths is bit-identical.
    theta: float = 0.5
    current_ab: np.ndarray = field(init=False, repr=False)
    voltage_ab: np.ndarray = field(init=False, repr=False)
    history_gain: float = field(init=False)
    voltage_gain: float = field(init=False)  # new-voltage gain g_new (v_{k+1})
    voltage_gain_old: float = field(init=False)  # old-voltage gain g_old (v_k)
    theta_split: bool = field(init=False, repr=False)  # True when g_new != g_old
    # The new-voltage gain as the 2x2 block the network matrix stamps.
    voltage_gain_block: np.ndarray = field(init=False, repr=False)
    # Current-history gain of one backward-Euler substep of length theta*ts
    # (the critical-damping substep, see runner): that substep has the same
    # new-voltage gain as the theta step, no old-voltage term, and this gain on
    # the old current.
    be_history_gain: float = field(init=False)

    def __post_init__(self) -> None:
        if self.inductance <= 0.0:
            raise ValueError("Branch inductance must be positive for the RL companion model.")
        if self.tap_ratio <= 0.0:
            raise ValueError("Branch tap ratio must be positive.")
        self.current_ab = np.zeros(2, dtype=float)
        self.voltage_ab = np.zeros(2, dtype=float)
        self.set_discretization_theta(self.theta)

    def set_discretization_theta(self, theta: float) -> None:
        """Rebuild companion gains without disturbing committed branch state."""
        theta = float(theta)
        if not 0.0 < theta <= 1.0:
            raise ValueError("theta must lie in (0, 1] for the RL companion model.")
        self.theta = theta
        self.theta_split = theta != 0.5
        # Scalar trapezoidal gains, kept bit-exact at theta=0.5.
        alpha = self.resistance * self.ts / (2.0 * self.inductance)
        self.history_gain = (1.0 - alpha) / (1.0 + alpha)
        self.voltage_gain = (self.ts / (2.0 * self.inductance)) / (1.0 + alpha)
        self.voltage_gain_old = self.voltage_gain
        g0 = self.inductance / self.ts
        self.be_history_gain = g0 / (g0 + theta * self.resistance)
        if self.theta_split:
            den = g0 + theta * self.resistance
            self.voltage_gain = theta / den
            self.voltage_gain_old = (1.0 - theta) / den
            self.history_gain = (g0 - (1.0 - theta) * self.resistance) / den
        self.voltage_gain_block = self.voltage_gain * np.eye(2, dtype=float)

    def reset(self, current_ab: np.ndarray, voltage_ab: np.ndarray) -> None:
        self.current_ab = np.asarray(current_ab, dtype=float).reshape(2)
        self.voltage_ab = np.asarray(voltage_ab, dtype=float).reshape(2)

    def history_vector(self, backward_euler: bool = False) -> np.ndarray:
        # The stored voltage_ab is the old-step voltage v_k, so it takes the
        # old-voltage gain g_old (== g_new at theta=0.5). A backward-Euler
        # substep keeps only the old current.
        if backward_euler:
            return self.be_history_gain * self.current_ab
        return self.history_gain * self.current_ab + self.voltage_gain_old * self.voltage_ab

    def series_current_from_voltages(
        self, from_voltage_ab: np.ndarray, to_voltage_ab: np.ndarray, backward_euler: bool = False
    ) -> np.ndarray:
        tapped_from_voltage = np.asarray(from_voltage_ab, dtype=float) / float(self.tap_ratio)
        v_new = tapped_from_voltage - np.asarray(to_voltage_ab, dtype=float)
        if backward_euler:
            return self.be_history_gain * self.current_ab + self.voltage_gain * v_new
        if self.theta_split:
            # i_{k+1} = hist*i_k + g_old*v_k + g_new*v_{k+1}
            return (
                self.history_gain * self.current_ab
                + self.voltage_gain_old * self.voltage_ab
                + self.voltage_gain * v_new
            )
        # theta = 0.5: g_old == g_new, so keep the single-gain delta form (bit-exact).
        delta = self.voltage_ab + v_new
        return self.history_gain * self.current_ab + self.voltage_gain * delta

    def commit_with_current(
        self, from_voltage_ab: np.ndarray, to_voltage_ab: np.ndarray, series_current_ab: np.ndarray
    ) -> None:
        # Fast path: the solve() that produced these bus voltages already computed
        # the series current for this branch (same un-committed branch state), so
        # reuse it instead of recomputing series_current_from_voltages.
        self.current_ab = np.asarray(series_current_ab, dtype=float).reshape(2)
        self.voltage_ab = np.asarray(from_voltage_ab, dtype=float) / float(self.tap_ratio) - np.asarray(
            to_voltage_ab,
            dtype=float,
        )

    def commit(
        self, from_voltage_ab: np.ndarray, to_voltage_ab: np.ndarray, backward_euler: bool = False
    ) -> None:
        self.current_ab = self.series_current_from_voltages(from_voltage_ab, to_voltage_ab, backward_euler)
        self.voltage_ab = np.asarray(from_voltage_ab, dtype=float) / float(self.tap_ratio) - np.asarray(
            to_voltage_ab,
            dtype=float,
        )


@dataclass
class DiscreteCShuntBranch:
    """theta-method companion of a shunt capacitor ``C dv/dt = i`` at one bus.

    Instantaneous alpha-beta: ``i_k = Gc v_k - hist_k`` with
    ``Gc = C/(theta*ts)`` and ``hist_k = Gc v_{k-1} + ((1-theta)/theta) i_{k-1}``
    (trapezoidal at theta=0.5: ``Gc = 2C/ts``, ``hist = Gc v_{k-1} + i_{k-1}`` --
    the classic EMTP capacitor companion).

    A static ``jw0C`` admittance stamp is NOT an acceptable substitute: it drops
    the ``C dv/dt`` term entirely. Measured consequence: the single-SG
    infinite-bus cases with a terminal wC=0.02 shunt are numerically unstable
    at their default Fs/theta under the static stamp (a narrow unstable band
    wC in ~[0.019, 0.031]).
    """

    bus_no: int
    capacitance: float
    ts: float
    theta: float = 0.5
    current_ab: np.ndarray = field(init=False, repr=False)
    voltage_ab: np.ndarray = field(init=False, repr=False)
    seed_current_ab: np.ndarray = field(init=False, repr=False)
    seed_voltage_ab: np.ndarray = field(init=False, repr=False)
    history_carry: float = field(init=False)
    admittance_block: np.ndarray = field(init=False, repr=False)
    history_voltage_block: np.ndarray = field(init=False, repr=False)
    # Old-voltage gain of one backward-Euler substep of length theta*ts (the
    # critical-damping substep, see runner): same admittance as the theta step,
    # history C/(theta*ts) * v_old and no carried current.
    be_history_voltage_gain: float = field(init=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.capacitance) or self.capacitance <= 0.0:
            raise ValueError("Shunt capacitance must be a positive finite value for the C companion model.")
        self.current_ab = np.zeros(2, dtype=float)
        self.voltage_ab = np.zeros(2, dtype=float)
        self.seed_current_ab = np.zeros(2, dtype=float)
        self.seed_voltage_ab = np.zeros(2, dtype=float)
        self.set_discretization_theta(self.theta)

    def set_discretization_theta(self, theta: float) -> None:
        """Rebuild companion gains without disturbing committed shunt state."""
        theta = float(theta)
        if not 0.0 < theta <= 1.0:
            raise ValueError("theta must lie in (0, 1] for the C companion model.")
        self.theta = theta
        g0 = self.capacitance / (theta * self.ts)
        self.history_carry = (1.0 - theta) / theta
        self.be_history_voltage_gain = g0
        identity = np.eye(2, dtype=float)
        self.admittance_block = g0 * identity
        self.history_voltage_block = g0 * identity

    def set_seed(self, current_ab: np.ndarray, voltage_ab: np.ndarray) -> None:
        self.seed_current_ab = np.asarray(current_ab, dtype=float).reshape(2).copy()
        self.seed_voltage_ab = np.asarray(voltage_ab, dtype=float).reshape(2).copy()
        self.reset_to_seed()

    def reset_to_seed(self) -> None:
        self.current_ab = self.seed_current_ab.copy()
        self.voltage_ab = self.seed_voltage_ab.copy()

    def reset(self, current_ab: np.ndarray, voltage_ab: np.ndarray) -> None:
        self.current_ab = np.asarray(current_ab, dtype=float).reshape(2)
        self.voltage_ab = np.asarray(voltage_ab, dtype=float).reshape(2)

    def history_vector(self, backward_euler: bool = False) -> np.ndarray:
        if backward_euler:
            return self.be_history_voltage_gain * self.voltage_ab
        return self.history_voltage_block @ self.voltage_ab + self.history_carry * self.current_ab

    def commit(self, voltage_ab: np.ndarray, backward_euler: bool = False) -> None:
        v_new = np.asarray(voltage_ab, dtype=float).reshape(2).copy()
        self.current_ab = self.admittance_block @ v_new - self.history_vector(backward_euler)
        self.voltage_ab = v_new


@dataclass(frozen=True)
class StaticBusShunt:
    bus_no: int
    conductance: float
    susceptance: float

    @property
    def admittance_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.conductance, -self.susceptance],
                [self.susceptance, self.conductance],
            ],
            dtype=float,
        )


@dataclass(slots=True)
class NetworkSolveResult:
    bus_voltages_ab: dict[int, np.ndarray]
    branch_currents_ab: BranchValueSequence


def network_admittance_template(
    *,
    dimension: int,
    use_sparse_lu: bool,
    shunt_entries,
    branch_entries,
):
    """Assemble the constant admittance template from 2x2 block stamps.

    ``shunt_entries`` yields ``(row_start, block)``;
    ``branch_entries`` yields ``(from_start | None, to_start | None,
    inv_tap_ratio, gain_block)`` with ``gain_block`` = ``voltage_gain * I2``.
    Returns a dense ndarray or a CSC matrix.
    """
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    dense = None if use_sparse_lu else np.zeros((dimension, dimension), dtype=float)

    def add_block(row_start: int, column_start: int, block: np.ndarray) -> None:
        if dense is not None:
            dense[row_start : row_start + 2, column_start : column_start + 2] += block
            return
        for row_offset in range(2):
            for column_offset in range(2):
                value = float(block[row_offset, column_offset])
                if value != 0.0:
                    rows.append(row_start + row_offset)
                    columns.append(column_start + column_offset)
                    values.append(value)

    for row_start, block in shunt_entries:
        add_block(int(row_start), int(row_start), block)

    for from_start, to_start, inv_tap_ratio, gain_block in branch_entries:
        if from_start is not None:
            add_block(int(from_start), int(from_start), gain_block * (inv_tap_ratio**2))
        if to_start is not None:
            add_block(int(to_start), int(to_start), gain_block)
        if from_start is not None and to_start is not None:
            coupling = gain_block * inv_tap_ratio
            add_block(int(from_start), int(to_start), -coupling)
            add_block(int(to_start), int(from_start), -coupling)

    if dense is not None:
        return dense
    return coo_matrix((values, (rows, columns)), shape=(dimension, dimension), dtype=float).tocsc()


NO_CONDUCTANCE = (0.0, 0.0, 0.0, 0.0)


def conductance_entries(block) -> tuple[float, float, float, float]:
    """Row-major entries of a device's 2x2 Norton conductance block.

    The flattened block is the Python solver's factorization-signature
    currency: equal signatures reuse the LU factors, a changed block triggers
    one new factorization.
    """
    values = np.asarray(block, dtype=float).reshape(4)
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def validate_norton_inputs(
    source_currents: Iterable[tuple[int, object]],
    conductances: Iterable[tuple[int, object]],
    *,
    divergence_hint: str = "",
) -> None:
    """Reject raw non-finite device Norton data before topology filtering."""
    for label, values in (
        ("source current", source_currents),
        ("conductance", conductances),
    ):
        for bus_no, value in values:
            if not np.isfinite(np.asarray(value, dtype=float)).all():
                raise SimulationDivergenceError(
                    f"Device output became non-finite for bus {bus_no}: Norton {label} "
                    "contains NaN/Inf; the run has diverged."
                    + divergence_hint
                )


def factorize_network_matrix(
    *,
    matrix_template,
    factored_matrix,
    conductance_signature: tuple[tuple[float, float, float, float], ...],
    use_sparse_lu: bool,
    divergence_hint: str = "",
    initializing: bool = False,
):
    """LU-factor the admittance template plus the per-bus Norton conductance blocks.

    ``conductance_signature`` carries one row-major 2x2 block per unknown bus
    (see ``conductance_entries``), stamped on that bus's 2x2 diagonal block.
    ``factored_matrix`` is the caller's dense scratch (ignored for sparse).
    """
    if use_sparse_lu:
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for item_index, entries in enumerate(conductance_signature):
            for offset, value in enumerate(entries):
                if value != 0.0:
                    rows.append(2 * item_index + offset // 2)
                    columns.append(2 * item_index + offset % 2)
                    values.append(value)
        matrix = matrix_template
        if values:
            matrix = matrix + coo_matrix(
                (values, (rows, columns)), shape=matrix.shape, dtype=float
            ).tocsc()
    else:
        matrix = factored_matrix
        matrix[:, :] = matrix_template
        for item_index, entries in enumerate(conductance_signature):
            if entries != NO_CONDUCTANCE:
                bus_slice = slice(2 * item_index, 2 * item_index + 2)
                matrix[bus_slice, bus_slice] += np.reshape(entries, (2, 2))
    return lu_factor_network_matrix(
        matrix,
        conductance_signature,
        divergence_hint=divergence_hint,
        initializing=initializing,
    )


def lu_factor_network_matrix(
    matrix,
    conductances,
    *,
    divergence_hint: str = "",
    initializing: bool = False,
):
    """LU-factor an assembled network matrix: SuperLU for CSC, LAPACK for dense.

    Single source of the factorization error contract. ``conductances`` are the device stamps in the
    matrix; SuperLU / LAPACK do not validate finiteness, and a non-finite
    conductance (from a diverged device state) would segfault or propagate.
    """
    if not np.isfinite(np.asarray(conductances, dtype=float)).all():
        raise SimulationDivergenceError(
            "Non-finite device conductance reached the network factorisation; the run has diverged "
            "(a device state became NaN/Inf)." + divergence_hint
        )
    try:
        if issparse(matrix):
            return splu(matrix)
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            return lu_factor(matrix)
    except (np.linalg.LinAlgError, LinAlgWarning, RuntimeError) as exc:
        error_type = NetworkInitializationError if initializing else SimulationDivergenceError
        message = (
            "Network matrix factorisation failed before any finite trajectory was produced; "
            "the configured topology is singular."
            if initializing
            else "Network matrix factorisation failed during the run; the numerical network is singular."
        )
        raise error_type(message + divergence_hint) from exc


def non_finite_rhs_error(divergence_hint: str = "") -> SimulationDivergenceError:
    return SimulationDivergenceError(
        "Non-finite injection reached the network solve (a device source current became "
        "NaN/Inf); the run has diverged." + divergence_hint
    )


def non_finite_solution_error(divergence_hint: str = "") -> SimulationDivergenceError:
    return SimulationDivergenceError(
        "The network solve produced a non-finite solution; the run has diverged."
        + divergence_hint
    )


def solve_factored_network_matrix(
    *,
    factored_matrix,
    rhs: np.ndarray,
    use_sparse_lu: bool,
    dense_solve,
    initializing: bool,
    divergence_hint: str = "",
) -> np.ndarray:
    """Solve one factored network matrix with the shared finite/error contract."""
    if not np.isfinite(rhs).all():
        raise non_finite_rhs_error(divergence_hint)
    try:
        solution = (
            factored_matrix.solve(rhs)
            if use_sparse_lu
            else dense_solve(factored_matrix, rhs)
        )
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        error_type = NetworkInitializationError if initializing else SimulationDivergenceError
        message = (
            "Network matrix solve failed before any finite trajectory was produced; "
            "check the configured topology: the initial network is singular."
            if initializing
            else "Network matrix solve failed during the run; the numerical network is singular."
        )
        raise error_type(message + divergence_hint) from exc
    if not np.isfinite(solution).all():
        raise non_finite_solution_error(divergence_hint)
    return solution


def dynamic_shunt_divergence_hint(n_c_shunts: int, theta: float | None) -> str:
    """Actionable context appended to divergence errors when the system carries
    dynamic shunt-capacitor branches.

    Deliberately neutral: a divergence with dynamic C-shunts present may be real
    physical instability OR an undamped discretisation mode (the theta=0.5
    trapezoidal companion leaves the capacitor parasitic modes on the unit
    circle). There is no universal theta threshold -- measured on one 68-bus
    system the threshold was ~0.57 while another case with the same total
    charging ran fine at 0.5 -- so this hint only points at the verification
    path instead of prescribing a value.
    """
    if n_c_shunts <= 0:
        return ""
    theta_txt = "unknown" if theta is None else f"{float(theta):g}"
    head = (
        f" The system carries {n_c_shunts} dynamic shunt-capacitor branch(es) (theta={theta_txt})."
        " This may be real physical instability OR an undamped discretisation mode:"
        " verify the operating point and case data before changing numerical settings."
    )
    if theta is not None and float(theta) >= 1.0:
        # Backward Euler already carries maximum numerical damping -- suggesting
        # a larger theta would be un-actionable; only the attribution path remains.
        return head + (
            " theta is already at the backward-Euler end of the window, so a"
            " numerically-undamped discretisation mode is unlikely -- if the"
            " operating point is stable in the continuous domain, check the case"
            " data and the operating point instead."
        )
    return head + (
        " If the operating point is stable there, retry with a larger"
        " Advance.DiscretizationTheta (theta > 0.5 adds numerical damping) and check"
        " fidelity against a trusted reference. No universal theta threshold exists."
    )


@dataclass(frozen=True, slots=True)
class _BranchSolveTerm:
    branch: DiscreteRLBranch
    from_slice: slice | None
    to_slice: slice | None
    from_known: bool
    to_known: bool
    inv_tap_ratio: float


class ACNetworkSolver:
    def __init__(
        self,
        *,
        bus_numbers: tuple[int, ...],
        slack_bus_no: int,
        branches: tuple[DiscreteRLBranch, ...],
        shunts: tuple[StaticBusShunt, ...],
        c_shunts: tuple[DiscreteCShuntBranch, ...] = (),
    ) -> None:
        self.bus_numbers = tuple(sorted(bus_numbers))
        self.slack_bus_no = int(slack_bus_no)
        self.branches = branches
        self.shunts = shunts
        self.c_shunts = c_shunts
        # Terminal bus of a reference device whose injection must be skipped in the
        # solve: under the SG internal-EMF decomposition the machine is represented
        # by the internal-EMF slack + the internal branch, so its terminal-bus
        # Norton source/conductance must NOT be stamped (else it is double-counted).
        # None (the default) means no bus is skipped -- every existing path is
        # unaffected and bit-identical. Set by build_model for the decomposed SG.
        self.reference_skip_bus_no: int | None = None
        self.unknown_buses = tuple(bus_no for bus_no in self.bus_numbers if bus_no != self.slack_bus_no)
        self._bus_slices = {bus_no: slice(2 * idx, 2 * idx + 2) for idx, bus_no in enumerate(self.unknown_buses)}
        self._unknown_bus_slices = tuple(self._bus_slices[bus_no] for bus_no in self.unknown_buses)
        self._branch_terms = tuple(self._build_branch_solve_term(branch) for branch in self.branches)
        # (branch, slice) pairs; slice is None for a shunt on the slack bus (no
        # equation there -- the slack absorbs it -- but commit still updates state).
        self._c_shunt_terms = tuple(
            (c_shunt, None if c_shunt.bus_no == self.slack_bus_no else self._bus_slices[c_shunt.bus_no])
            for c_shunt in self.c_shunts
        )
        self._dimension = 2 * len(self.unknown_buses)
        self._zero_2 = np.zeros(2, dtype=float)
        self._rhs = np.zeros(self._dimension, dtype=float)
        self._use_sparse_lu = self._dimension >= SPARSE_LU_DIMENSION_THRESHOLD
        self._matrix_template = (
            csc_matrix((self._dimension, self._dimension), dtype=float)
            if self._use_sparse_lu
            else np.zeros((self._dimension, self._dimension), dtype=float)
        )
        self._conductance_signature: tuple[tuple[float, float, float, float], ...] | None = None
        self._committed_voltages: dict[int, np.ndarray] | None = None
        self._committed_branch_currents: list[np.ndarray] | None = None
        self._lu_factor = None
        self._successful_solves = 0
        self._factored_matrix = (
            None
            if self._use_sparse_lu
            else np.zeros((self._dimension, self._dimension), dtype=float)
        )
        self._build_matrix_template()

    def solve(
        self,
        *,
        slack_voltage_ab: np.ndarray,
        device_source_currents: dict[int, np.ndarray],
        device_conductances: dict[int, np.ndarray],
        backward_euler: bool = False,
    ) -> NetworkSolveResult:
        """Solve one step, or with ``backward_euler`` one critical-damping substep.

        The backward-Euler substep (length theta*ts) shares the matrix with the
        theta step; only the companion histories differ (see runner).
        """
        rhs = self._rhs
        rhs.fill(0.0)
        slack_voltage = np.asarray(slack_voltage_ab, dtype=float).reshape(2)
        hint = dynamic_shunt_divergence_hint(
            len(self.c_shunts), self.c_shunts[0].theta if self.c_shunts else None
        )
        validate_norton_inputs(
            device_source_currents.items(),
            device_conductances.items(),
            divergence_hint=hint,
        )
        if not np.isfinite(slack_voltage).all():
            raise SimulationDivergenceError(
                "The slack voltage became non-finite during the run; the run has diverged."
                + hint
            )
        conductance_signature = tuple(
            conductance_entries(device_conductances[bus_no])
            if bus_no in device_conductances
            and bus_no != self.reference_skip_bus_no
            else NO_CONDUCTANCE
            for bus_no in self.unknown_buses
        )
        self._ensure_factorization(conductance_signature)

        for bus_no, bus_slice in zip(self.unknown_buses, self._unknown_bus_slices, strict=True):
            if bus_no == self.reference_skip_bus_no:
                continue
            source = np.asarray(device_source_currents.get(bus_no, self._zero_2), dtype=float)
            rhs[bus_slice] -= source

        for term in self._branch_terms:
            branch = term.branch
            history = branch.history_vector(backward_euler)
            inv_tap_ratio = term.inv_tap_ratio

            if term.from_slice is not None:
                rhs[term.from_slice] -= history * inv_tap_ratio
            if term.to_slice is not None:
                rhs[term.to_slice] += history
            if term.from_known and term.to_slice is not None:
                rhs[term.to_slice] += branch.voltage_gain * inv_tap_ratio * slack_voltage
            elif term.to_known and term.from_slice is not None:
                rhs[term.from_slice] += branch.voltage_gain * inv_tap_ratio * slack_voltage

        for c_shunt, c_slice in self._c_shunt_terms:
            if c_slice is not None:
                rhs[c_slice] += c_shunt.history_vector(backward_euler)

        if not self._dimension:
            solution = rhs
        else:
            solution = solve_factored_network_matrix(
                factored_matrix=self._lu_factor,
                rhs=rhs,
                use_sparse_lu=self._use_sparse_lu,
                dense_solve=lu_solve,
                initializing=self._successful_solves == 0,
                divergence_hint=hint,
            )
        bus_voltages = {self.slack_bus_no: slack_voltage}
        for bus_no, bus_slice in zip(self.unknown_buses, self._unknown_bus_slices, strict=True):
            bus_voltages[bus_no] = solution[bus_slice].reshape(2)

        branch_currents: list[np.ndarray] = []
        for branch in self.branches:
            current = branch.series_current_from_voltages(
                bus_voltages[branch.from_bus], bus_voltages[branch.to_bus], backward_euler
            )
            branch_currents.append(current)
        # Cache positionally, by branch order, so a following commit() with the
        # same voltage object can reuse the current computed for each branch.
        self._committed_voltages = bus_voltages
        self._committed_branch_currents = branch_currents
        self._successful_solves += 1
        return NetworkSolveResult(
            bus_voltages_ab=bus_voltages,
            branch_currents_ab=BranchValueSequence(self.branches, branch_currents),
        )

    def commit(self, bus_voltages_ab: dict[int, np.ndarray], backward_euler: bool = False) -> None:
        """Advance the companion states; ``backward_euler`` must match the solve."""
        cached = (
            self._committed_branch_currents
            if bus_voltages_ab is getattr(self, "_committed_voltages", None)
            else None
        )
        for index, branch in enumerate(self.branches):
            from_v = bus_voltages_ab[branch.from_bus]
            to_v = bus_voltages_ab[branch.to_bus]
            if cached is not None:
                branch.commit_with_current(from_v, to_v, cached[index])
            else:
                branch.commit(from_v, to_v, backward_euler)
        for c_shunt in self.c_shunts:
            c_shunt.commit(bus_voltages_ab[c_shunt.bus_no], backward_euler)
        self._committed_voltages = None
        self._committed_branch_currents = None

    def _slice(self, bus_no: int) -> slice:
        return self._bus_slices[bus_no]

    def _build_branch_solve_term(self, branch: DiscreteRLBranch) -> _BranchSolveTerm:
        from_known = branch.from_bus == self.slack_bus_no
        to_known = branch.to_bus == self.slack_bus_no
        return _BranchSolveTerm(
            branch=branch,
            from_slice=None if from_known else self._slice(branch.from_bus),
            to_slice=None if to_known else self._slice(branch.to_bus),
            from_known=from_known,
            to_known=to_known,
            inv_tap_ratio=1.0 / float(branch.tap_ratio),
        )

    def _build_matrix_template(self) -> None:
        if self._dimension == 0:
            return
        self._matrix_template = network_admittance_template(
            dimension=self._dimension,
            use_sparse_lu=self._use_sparse_lu,
            shunt_entries=(
                *(
                    (self._slice(shunt.bus_no).start, shunt.admittance_matrix)
                    for shunt in self.shunts
                    if shunt.bus_no != self.slack_bus_no
                ),
                *(
                    (c_slice.start, c_shunt.admittance_block)
                    for c_shunt, c_slice in self._c_shunt_terms
                    if c_slice is not None
                ),
            ),
            branch_entries=(
                (
                    None if term.from_slice is None else term.from_slice.start,
                    None if term.to_slice is None else term.to_slice.start,
                    term.inv_tap_ratio,
                    term.branch.voltage_gain_block,
                )
                for term in self._branch_terms
            ),
        )

    def _ensure_factorization(
        self, conductance_signature: tuple[tuple[float, float, float, float], ...]
    ) -> None:
        if self._dimension == 0:
            return
        if self._conductance_signature == conductance_signature and self._lu_factor is not None:
            return
        self._lu_factor = factorize_network_matrix(
            matrix_template=self._matrix_template,
            factored_matrix=self._factored_matrix,
            conductance_signature=conductance_signature,
            use_sparse_lu=self._use_sparse_lu,
            divergence_hint=dynamic_shunt_divergence_hint(
                len(self.c_shunts), self.c_shunts[0].theta if self.c_shunts else None
            ),
            initializing=self._successful_solves == 0,
        )
        self._conductance_signature = conductance_signature


def initial_branch_current_ab(
    from_voltage: complex,
    to_voltage: complex,
    resistance: float,
    reactance: float,
    *,
    tap_ratio: float = 1.0,
) -> np.ndarray:
    impedance = complex(resistance, reactance)
    current = (from_voltage / float(tap_ratio) - to_voltage) / impedance
    return complex_to_alphabeta(current)


def initial_branch_voltage_ab(from_voltage: complex, to_voltage: complex, *, tap_ratio: float = 1.0) -> np.ndarray:
    return complex_to_alphabeta(from_voltage / float(tap_ratio) - to_voltage)
