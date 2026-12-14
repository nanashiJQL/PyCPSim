"""Three-phase symmetric bus-to-ground fault (device type 40).

The fault is a time-varying shunt conductance at its bus:

``G(t) = 1/Ron`` while ``t_fault <= t < t_clear`` (fault window) and
``G(t) = 1/Roff`` everywhere else (equivalent open circuit, permanently
stamped so the network matrix template keeps a stable sparsity pattern).
Switching is aligned to the simulation step grid using the block's own
``timer``: the first step with ``timer >= t_fault`` applies the fault, the
first step with ``timer >= t_clear`` removes it; there is no sub-step
interpolation.  Clearing removes the fault conductance only -- no line or
breaker is tripped.

Clearing itself has two modes (optional 5th Para key ``ClearMode``):

- ``ClearMode = 0`` (instant, the default): both alpha-beta channels switch
  to ``1/Roff`` in the same step.  The fault branch (and the network
  inductance feeding it) still carries current at that instant, and breaking
  it in one step leaves a numerical clearing transient of magnitude roughly
  (broken current) x 2L/dt, i.e. several pu for milliseconds at typical Fs.
- ``ClearMode = 1`` (zero-crossing): from the clearing step on, each channel
  keeps ``1/Ron`` until its OWN bus voltage crosses zero (the fault branch is
  resistive, so its current is in phase with the voltage), then latches to
  ``1/Roff`` permanently -- no restrike.  Each channel therefore breaks a
  (near-)zero current and the numerical clearing transient disappears; the
  two crossings sit ~90 deg apart, so full clearing completes within half a
  fundamental period of ``t_clear`` -- the same order as a real breaker's
  wait-for-current-zero behaviour.  Fallback: a channel still conducting one
  full period past ``t_clear`` (numerically impossible for a sinusoid,
  guarded anyway) is force-opened without an error.

  HONEST SCOPE: this is NOT per-phase (a-b-c) sequential breaker opening
  (DSDI-style).  The alpha-beta model is three-phase symmetric by
  construction and still cannot represent unbalanced conditions; the
  staggered window (at most half a period) where one channel conducts and
  the other does not is a fictitious symmetric-model transition state -- a
  bounded-amplitude analogue of per-pole clearing, not a simulation of it.

The element is passive end to end: its Norton source current is identically
zero, it exposes no control channel (it never joins station secondary
control and accepts no ``DeviceCommand``), and it has no dynamic state.  The
time-varying conductance rides the existing ``live_network_conductance``
channel (see :class:`~pycpsim.models.aggregated_load.AggregatedVariableLoad`):
the network re-reads the ``virtual_conductance()`` block
``diag(g_alpha, g_beta)`` from this block every step, and the
factorization-signature compare turns each conductance flip into exactly one
new LU factorization.

Only the three-phase SYMMETRIC fault is representable: the alpha-beta
network model has no negative/zero-sequence path, so unbalanced faults are
out of scope by construction.

Power-flow side the element takes no P or Q.  The permanent ``1/Roff``
conductance (about 1e-6 pu for the default ``Roff = 1e6``) therefore makes
the seeded power-flow operating point mismatch the stamped network by a
current of order ``1/Roff * |V|``; the resulting steady-state offset is of
order 1e-6 pu and is deliberately treated as negligible rather than folded
into the power flow.
"""

from __future__ import annotations

import numpy as np

from pycpsim.devices.bus_fault import BF40
from pycpsim.devices.runtime import ContractDevice, DiscreteDevice
from pycpsim.models.base import PortCurrentReportMixin
from pycpsim.models.parameter_rules import check_parameters
from pycpsim.simulation.model_advance import ModelAdvanceBlock


BUS_FAULT_DEVICE_TYPE = 40


class BusFault(DiscreteDevice, ContractDevice, ModelAdvanceBlock, PortCurrentReportMixin):
    """Passive bus shunt; scheduling and latches live in the discrete contract.

    The declared states are bookkeeping; the diagnostic properties below are
    views of that single state array.
    """

    SPECS = {40: BF40}
    control_enabled = False
    # Its conductance switches during the run; critical damping reads the
    # present value (runner._bus_is_inductive).
    live_network_conductance = True
    carries_port_power = (False, False)

    def __init__(
        self, *, bus_no: int, ts: float, para: np.ndarray,
        power_flow: np.ndarray, device_type: int = BUS_FAULT_DEVICE_TYPE,
    ) -> None:
        spec = self.spec_for(device_type)
        para_values = np.asarray(para, dtype=float).reshape(-1)
        if para_values.size not in (len(spec.params) - 1, len(spec.params)):
            raise ValueError(
                "BusFault parameter vector must be (Ron, Roff, t_fault, t_clear[, ClearMode]); "
                f"got {para_values.size} values."
            )
        check_parameters(spec.type_code, dict(zip(spec.params, para_values)))
        if para_values.size == len(spec.params) - 1:
            para_values = np.append(para_values, 0.0)
        power_flow_values = np.asarray(power_flow, dtype=float).reshape(-1)
        if power_flow_values.size < 5:
            raise ValueError("BusFault requires the five-value power-flow residual vector.")
        super().__init__(
            ts=ts, para=para_values, device_type=device_type, power_flow=power_flow_values,
            virtual_resistor=spec.virtual_resistor,
            elec_port_ios=spec.elec_port_ios, void_jacob_state_names=spec.void_jacob_states,
            void_feedthrough=spec.void_feedthrough,
        )
        self.bus_no = int(bus_no)
        self.w0 = float(power_flow_values[4])
        self._init_contract()
        self.contract_parameters()  # derive also validates the zero-crossing deadline seed

    @property
    def t_fault(self) -> float:
        return float(self.params.t_fault)

    @property
    def t_clear(self) -> float:
        return float(self.params.t_clear)

    @property
    def clear_mode(self) -> int:
        return int(self.params.ClearMode)

    @property
    def _k_fault(self) -> int:
        return int(self.params.k_fault)

    @property
    def _k_clear(self) -> int:
        return int(self.params.k_clear)

    def _fault_state(self):
        # Construction-time diagnostics may be read before setup creates x.
        values = self.x if hasattr(self, "x") else self.equilibrium()[0]
        return self._views[0](values)

    @property
    def _runtime_step(self) -> int:
        return int(self._fault_state().step)

    @property
    def _zc_deadline_step(self) -> int:
        return int(self.params.zc_deadline_step)

    @property
    def _zc_open(self) -> list[bool]:
        x = self._fault_state()
        return [bool(x.open_alpha), bool(x.open_beta)]

    @property
    def zc_open_steps(self) -> list[int | None]:
        x = self._fault_state()
        return [None if value < 0.0 else int(value) for value in (x.open_step_alpha, x.open_step_beta)]

    @property
    def zc_break_voltage_abs(self) -> list[float | None]:
        x = self._fault_state()
        return [None if value < 0.0 else float(value) for value in (x.break_abs_alpha, x.break_abs_beta)]

    def equilibrium(self) -> tuple[np.ndarray, np.ndarray, float]:
        state = np.array([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            -1.0, -1.0, -1.0, -1.0,
        ])
        return state, np.array([float(self.power_flow[2]), 0.0]), float(self.power_flow[3])

