from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


def _as_column(vector: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    return values.reshape(-1)


def rotation_invariant_port_block(port: np.ndarray) -> np.ndarray:
    """Constant 2x2 Norton block a device stamps into the network matrix.

    ``port`` is the device's implicit port admittance F (dq frame, 2x2) of one
    step. The network matrix is built in the stationary frame and is
    factorized once, so the stamped block must not depend on the
    rotor angle: it has to commute with every rotation, i.e. take the form
    ``a*I + b*J``. The block chosen here is ``lambda_max(sym(F))*I + skew(F)``:

    - ``skew(F)`` is the rotational (speed-voltage) coupling and is already
      rotation invariant, so it is stamped exactly;
    - ``lambda_max(sym(F))*I`` is the smallest isotropic conductance that
      dominates the symmetric part, so the residual ``F - block`` that the
      device injects with a one-step delay is symmetric negative
      semidefinite. A delayed residual of that sign adds conductance at the
      Nyquist frequency instead of removing it; a residual of the other sign
      (a salient machine under the former diagonal-mean stamp, or any skew
      part left out) makes the trapezoidal interface diverge.

    For an isotropic device ``sym(F)`` is already a multiple of I and the block
    equals F: the device and the network are solved simultaneously.
    """
    port = np.asarray(port, dtype=float)
    if port.shape != (2, 2):
        raise ValueError(f"A device electrical port must be 2x2 (d, q); got shape {port.shape}.")
    symmetric = 0.5 * (port + port.T)
    skew = 0.5 * (port - port.T)
    return float(np.linalg.eigvalsh(symmetric)[-1]) * np.eye(2, dtype=float) + skew


@dataclass
class ModelAdvanceBlock(ABC):
    DYNAMIC_SS_ATTRIBUTES: ClassVar[tuple[str, ...]] = (
        "ak",
        "bk",
        "ck",
        "dk",
        "wk",
        "qk",
        "gk",
        "fk",
        "_half_ck_wk",
    )

    ts: float
    para: np.ndarray
    device_type: int
    power_flow: np.ndarray
    virtual_resistor: bool = True
    elec_port_ios: tuple[int, ...] = (0, 1)
    # State names whose ak columns (and bk rows) are zeroed before the implicit
    # discretisation. This targets free frame-angle integrators (dtheta = w):
    # those entries are analytically zero for frame-local device equations, so
    # zeroing only strips numerical-differencing noise. The ck column is kept:
    # the angle OUTPUT is the angle state, and that unit dependence is what lets
    # the theta-method output correction carry the frame angle to the port time
    # like every other output. Names not present in ``signal_list()[0]`` are
    # ignored.
    void_jacob_state_names: tuple[str, ...] = ("theta",)
    # Backward indices (from the last OUTPUT row) whose feedthrough rows are
    # zeroed; (0,) is the trailing angle output on every current device. -1
    # zeroes the whole feedthrough matrix.
    void_feedthrough: tuple[int, ...] = (0,)
    x: np.ndarray = field(init=False, repr=False)
    # The state at the step's port time t_k, refreshed by preview_step(): what
    # every observer of the step samples (ADC and report measurements, the
    # controller's measurement deltas, the recorder). ``x`` is the
    # integrator's state, theta*ts behind it.
    port_state: np.ndarray = field(init=False, repr=False)
    x_e: np.ndarray = field(init=False, repr=False)
    u_e: np.ndarray = field(init=False, repr=False)
    y_e: np.ndarray = field(init=False, repr=False)
    xi: float = field(init=False, repr=False)
    ak: np.ndarray = field(init=False, repr=False)
    bk: np.ndarray = field(init=False, repr=False)
    ck: np.ndarray = field(init=False, repr=False)
    dk: np.ndarray = field(init=False, repr=False)
    wk: np.ndarray = field(init=False, repr=False)
    qk: np.ndarray = field(init=False, repr=False)
    gk: np.ndarray = field(init=False, repr=False)
    fk: np.ndarray = field(init=False, repr=False)
    uk: np.ndarray = field(init=False, repr=False)
    timer: float = field(init=False, repr=False, default=0.0)
    # Discretisation damping for the linearized-implicit theta method: 0.5 =
    # trapezoidal (unchanged), >0.5 adds numerical damping to the |z|=1 modes.
    # Set by build_model before setup(); only rescales precomputed gains, so the
    # per-step physics kernel (state_space_equ) is theta-agnostic.
    theta: float = field(init=False, repr=False, default=0.5)

    @abstractmethod
    def signal_list(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        raise NotImplementedError

    @abstractmethod
    def equilibrium(self) -> tuple[np.ndarray, np.ndarray, float]:
        raise NotImplementedError

    @abstractmethod
    def state_space_equ(self, x: np.ndarray, u: np.ndarray, call_flag: int) -> np.ndarray:
        raise NotImplementedError

    def setup(self) -> None:
        self.set_equilibrium()
        self.uk = self.u_e.copy()
        # The implicit step is linearized once, at the power-flow operating point.
        self.set_dynamic_ss(self.x_e, self.u_e)

        self.timer = 0.0

    def reset(self) -> None:
        x0, u0 = self.x_e, self.u_e
        self.x = x0.copy()
        self.port_state = x0.copy()
        names = self.signal_list()[0]
        angles = [names.index(name) for name in self.void_jacob_state_names if name in names]
        if angles:
            # The integrator state lags the port time by theta*ts (see
            # preview_step). At the operating point only the free frame angles
            # move; store them that far back, so the first preview -- frame angle
            # included -- is the t=0 point itself.
            shift = self.theta * (self.wk @ _as_column(self.state_space_equ(x0, u0, 1)))
            self.x[angles] -= shift[angles]

    def set_equilibrium(self) -> None:
        self.x_e, self.u_e, self.xi = self.equilibrium()
        self.x_e = _as_column(self.x_e)
        self.u_e = _as_column(self.u_e)
        self.y_e = _as_column(self.state_space_equ(self.x_e, self.u_e, 2))

    def linearization(self, x_e: np.ndarray, u_e: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_e = _as_column(x_e)
        u_e = _as_column(u_e)
        dx_e = _as_column(self.state_space_equ(x_e, u_e, 1))
        y_e = _as_column(self.state_space_equ(x_e, u_e, 2))

        lx = len(x_e)
        lu = len(u_e)
        ly = len(y_e)
        a = np.zeros((lx, lx), dtype=float)
        b = np.zeros((lx, lu), dtype=float)
        c = np.zeros((ly, lx), dtype=float)
        d = np.zeros((ly, lu), dtype=float)
        perturb_factor = 1e-6

        for index in range(lx):
            xp = x_e.copy()
            perturb_x = perturb_factor * abs(1.0 + abs(x_e[index]))
            xp[index] = x_e[index] + perturb_x
            dx_p = _as_column(self.state_space_equ(xp, u_e, 1))
            y_p = _as_column(self.state_space_equ(xp, u_e, 2))
            delta = xp[index] - x_e[index]
            a[:, index] = (dx_p - dx_e) / delta
            c[:, index] = (y_p - y_e) / delta

        for index in range(lu):
            up = u_e.copy()
            perturb_u = perturb_factor * abs(1.0 + abs(u_e[index]))
            up[index] = u_e[index] + perturb_u
            dx_p = _as_column(self.state_space_equ(x_e, up, 1))
            y_p = _as_column(self.state_space_equ(x_e, up, 2))
            delta = up[index] - u_e[index]
            b[:, index] = (dx_p - dx_e) / delta
            d[:, index] = (y_p - y_e) / delta

        return a, b, c, d

    def set_dynamic_ss(self, xk: np.ndarray, uk: np.ndarray) -> None:
        values = self.calc_dynamic_ss(xk, uk)
        # Precompute the constant theta-method output-correction gain (theta*ck*wk;
        # 0.5 = trapezoidal). It only changes when the linearization changes (i.e.
        # here), but _output_impl evaluates it on every preview/output call, so fold
        # the matmul once.
        values = (
            *values,
            self.theta
            * values[self.DYNAMIC_SS_ATTRIBUTES.index("ck")]
            @ values[self.DYNAMIC_SS_ATTRIBUTES.index("wk")],
        )
        for name, value in zip(self.DYNAMIC_SS_ATTRIBUTES, values, strict=True):
            setattr(self, name, value)

    def calc_dynamic_ss(
        self,
        xk: np.ndarray,
        uk: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ak, bk, ck, dk = self.linearization(xk, uk)
        lx = ak.shape[0]

        if lx:
            state_names = self.signal_list()[0]
            for name in self.void_jacob_state_names:
                if name not in state_names:
                    continue
                index = state_names.index(name)
                ak[:, index] = 0.0
                bk[index, :] = 0.0

        if lx:
            lhs = np.eye(lx, dtype=float) / self.ts - self.theta * ak
            wk = np.linalg.solve(lhs, np.eye(lx, dtype=float))
            qk = dk + self.theta * ck @ wk @ bk
        else:
            wk = np.zeros((0, 0), dtype=float)
            qk = dk.copy()

        fk = qk.copy()
        gk = np.zeros_like(fk)
        if self.virtual_resistor and self.elec_port_ios:
            elec = list(self.elec_port_ios)
            gk[np.ix_(elec, elec)] = rotation_invariant_port_block(fk[np.ix_(elec, elec)])
            fk[np.ix_(elec, elec)] = 0.0

        if self.void_feedthrough:
            if self.void_feedthrough[0] == -1:
                fk = np.zeros_like(fk)
            else:
                ly = fk.shape[0]
                for backward_index in self.void_feedthrough:
                    row_index = ly - 1 - backward_index
                    if 0 <= row_index < ly:
                        fk[row_index, :] = 0.0

        return ak, bk, ck, dk, wk, qk, gk, fk

    def port_time_frequency(self) -> float | None:
        """The frequency state ``w`` at the port time (see ``port_state``); None
        for a block without one."""
        names = self.signal_list()[0]
        return float(self.port_state[names.index("w")]) if "w" in names else None

    def absorb_network_states(self, indices: tuple[int, ...], values) -> None:
        """Set states the network fixes (a reference device's network-slaved port
        current). They are algebraic -- overwritten every step, with no
        dynamics to lag -- so the integrator state and the port-time state both
        take the network value."""
        for index, value in zip(indices, values, strict=True):
            self.x[index] = float(value)
            self.port_state[index] = float(value)

    def preview_output(self, u: np.ndarray | None = None) -> np.ndarray:
        effective_u = self.uk if u is None else _as_column(u)
        return self._output_impl(effective_u)

    def preview_step(self) -> np.ndarray:
        """The runner's once-per-step evaluation at the port time t_k.

        Returns ``preview_output()`` and refreshes ``port_state``. A theta step
        from x_k is centred on t_k, so the state there is
        x_k + theta*W*f(x_k, u_k-1): the same correction the preview applies to
        the output, applied to the state. ``correct_port_state`` then brings in
        the step's solved terminal voltage.
        """
        return self._output_impl(self.uk, refresh_port_state=True)

    def correct_port_state(self, terminal_voltage_local: np.ndarray) -> None:
        """Move ``port_state`` from the previous step's terminal voltage, which
        the preview used, to this step's solved one: theta*W*B over the change,
        the linearization the Norton block already applies to the port current.
        Without it a state the step does not resolve (a fast filter or current
        loop, where W*B is no longer O(ts)) is sampled a first-order error off."""
        elec = list(self.elec_port_ios)
        if not elec or not self.x.size:
            return
        change = _as_column(terminal_voltage_local) - self.uk[elec]
        self.port_state += self.theta * (self.wk @ (self.bk[:, elec] @ change))

    def commit_input(self, u: np.ndarray) -> None:
        self.uk = _as_column(u).copy()

    def _output_impl(self, u: np.ndarray, refresh_port_state: bool = False) -> np.ndarray:
        # The output uses the previous step's input plus a linear correction,
        # which keeps the network solve linear.
        base_u = self.uk
        y_base = _as_column(self.state_space_equ(self.x, base_u, 2))
        f_base = _as_column(self.state_space_equ(self.x, base_u, 1))
        y = y_base + self._half_ck_wk @ f_base
        # The correction term fk @ (u - base_u) is identically zero in the
        # preview/output path where u is base_u (self.uk); skip that matmul.
        if u is not base_u:
            y = y + self.fk @ (u - base_u)
        if self.virtual_resistor:
            y = y - self.gk @ base_u

        if refresh_port_state:
            self.port_state[:] = self.x
            if self.x.size:
                self.port_state += self.theta * (self.wk @ f_base).reshape(self.x.shape)
        return y

    def next_step_conductance(self) -> np.ndarray | None:
        """The conductance a switching element stamps on the next step, or None
        for a block that does not switch (see runner, critical damping). Queried
        after the step's input is committed, before the block advances."""
        return None

    def advance(self, u: np.ndarray, fraction: float = 1.0) -> None:
        """Advance the continuous state by ``fraction`` of one step's increment.

        ``fraction`` < 1 is a critical-damping substep (see runner): with the
        linearized theta method the increment ``fraction * W f(x, u)`` at
        ``fraction = theta`` is exactly one backward-Euler step of length
        ``theta * ts``, which shares every implicit coefficient (and so the port
        block) with the theta step. Step bookkeeping is left to ``update``.
        """
        self.advance_by(self.state_space_equ(self.x, _as_column(u), 1), fraction)

    def advance_by(self, f: np.ndarray, fraction: float = 1.0) -> None:
        """Advance the state by ``fraction`` of the linearized implicit theta
        step whose derivative at the present state is ``f``:
        x += fraction * (I/ts - theta*A)^-1 f."""
        delta_x = self.wk @ _as_column(f)
        self.x += (fraction * delta_x).reshape(self.x.shape)

    def update(self, u: np.ndarray, fraction: float = 1.0) -> None:
        """Finish a step: advance by ``fraction`` of the increment, then the
        once-per-step bookkeeping."""
        self.advance(u, fraction)
        self.end_step()

    def end_step(self) -> None:
        """The once-per-step bookkeeping: the timer."""
        self.timer += self.ts

    def virtual_conductance(self) -> np.ndarray:
        """2x2 Norton conductance block the network stamps at the device's bus.

        The block is in the network frame (stationary alpha-beta). A rotating
        device's block is the rotation-invariant
        ``gk`` port block (see ``rotation_invariant_port_block``), identical in
        its dq frame and in the network frame; ``_output_impl`` subtracts the
        same block times the previous-step input. Devices whose conductance is
        defined directly in the network frame (bus fault, aggregated load)
        override this. All zeros means the device stamps nothing.
        """
        if self.gk.size == 0 or len(self.elec_port_ios) == 0:
            return np.zeros((2, 2), dtype=float)
        elec = list(self.elec_port_ios)
        return self.gk[np.ix_(elec, elec)].copy()
