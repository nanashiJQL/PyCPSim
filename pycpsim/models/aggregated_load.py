"""Controllable aggregated constant-impedance load (device type 33).

The single state ``p_load`` is the commanded nominal active-power demand in pu
(consumption positive).  Its Norton equivalent has no source current and a real
conductance ``p_load / v0**2``, where ``v0`` is the power-flow voltage magnitude
captured when the model is built.  Consequently, the actual absorbed power is
``G * |V|**2`` and varies with the square of the live terminal voltage: this is
deliberately a textbook Z-type load, not a constant-power load.

Commands advance the state by a deadbeat discrete map, ``p_load[k+1] =
p_target[k]``.  There is intentionally no artificial continuous-time lag: each
setpoint change therefore changes the network conductance once rather than
forcing a new network factorization for thousands of settling steps.
"""

from __future__ import annotations

import warnings

import numpy as np

from pycpsim.devices.aggregated_load import AL33, command_target
from pycpsim.devices.runtime import ContractDevice, DiscreteDevice
from pycpsim.models.base import (
    ControlCapableDevice,
    DeviceCommand,
    PortCurrentLocalAdcMixin,
    PortCurrentReportMixin,
)
from pycpsim.simulation.model_advance import ModelAdvanceBlock


AGGREGATED_LOAD_DEVICE_TYPE = 33


class AggregatedVariableLoad(
    DiscreteDevice,
    ContractDevice,
    ModelAdvanceBlock,
    PortCurrentReportMixin,
    PortCurrentLocalAdcMixin,
    ControlCapableDevice,
):
    """Aggregated variable Z-load controlled through generation-positive commands.

    ``DeviceCommand.p_ref`` follows the repository-wide generation-positive
    convention, so a negative command requests positive consumption.  A command
    that would make the load generate is clamped to zero because a negative
    Norton conductance can invalidate the network solve.
    """

    SPECS = {33: AL33}

    control_enabled = True
    # The Norton conductance follows the commanded p_load state, so the network
    # must re-read it every step (and re-factorize when it changes).
    live_network_conductance = True
    # (P, Q): the real Norton conductance carries the device's active power
    # (the initial demand, a negative P) but has no reactive part, so the
    # device takes no Q (see models.system.carried_port_power).
    carries_port_power = (True, False)

    def __init__(
        self,
        *,
        bus_no: int,
        ts: float,
        para: np.ndarray,
        power_flow: np.ndarray,
        device_type: int = AGGREGATED_LOAD_DEVICE_TYPE,
    ) -> None:
        spec = self.spec_for(device_type)
        power_flow_values = np.asarray(power_flow, dtype=float).reshape(-1)
        if power_flow_values.shape[0] < 5:
            raise ValueError("AggregatedVariableLoad requires the five-value power-flow residual vector.")
        if float(power_flow_values[2]) <= 0.0:
            raise ValueError("AggregatedVariableLoad requires a positive power-flow voltage magnitude v0.")

        super().__init__(
            ts=ts,
            para=np.asarray(para, dtype=float).reshape(-1),
            device_type=device_type,
            power_flow=power_flow_values,
            virtual_resistor=spec.virtual_resistor,
            elec_port_ios=spec.elec_port_ios,
            void_jacob_state_names=spec.void_jacob_states,
            void_feedthrough=spec.void_feedthrough,
        )
        self.bus_no = int(bus_no)
        self.v0 = float(power_flow_values[2])
        self.w0 = float(power_flow_values[4])
        self._negative_target_warned = False
        self._init_contract()

    @property
    def p_load(self) -> float:
        """Current nominal power demand in pu, consumption positive."""

        return float(self.x[0])

    @property
    def device_command(self) -> DeviceCommand:
        return DeviceCommand(p_ref=-self.p_load, enable=True)

    def equilibrium(self) -> tuple[np.ndarray, np.ndarray, float]:
        p_load = float(self.power_flow[0])
        if p_load < 0.0:
            raise ValueError(
                "AggregatedVariableLoad power-flow seed must consume non-negative active power; "
                "write the initial load as a negative P on its Device entry."
            )
        v0 = float(self.power_flow[2])
        return (
            np.array([p_load], dtype=float),
            np.array([v0, 0.0, p_load], dtype=float),
            float(self.power_flow[3]),
        )

    def check_command(self, command: DeviceCommand) -> None:
        # Only warn when p_ref requests generation and the target is clamped;
        # numerical clamping belongs to the declared inputs function.
        p_ref = 0.0 if command.p_ref is None else float(command.p_ref)
        if p_ref <= 0.0:
            return
        if command_target(p_ref, True, self.p_load, command.enable, float(command.curtailment)) < 0.0:
            self._warn_negative_target()

    def _warn_negative_target(self) -> None:
        if not self._negative_target_warned:
            warnings.warn(
                "AggregatedVariableLoad cannot generate power; clamping the negative load target to zero.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._negative_target_warned = True
