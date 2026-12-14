from __future__ import annotations

import numpy as np

from pycpsim.devices.gfl import GFL11
from pycpsim.devices.runtime import ContractDevice
from pycpsim.models.base import (
    ControlCapableDevice,
    DeviceCommand,
    PortCurrentLocalAdcMixin,
    PortCurrentReportMixin,
)
from pycpsim.simulation.model_advance import ModelAdvanceBlock


class GridFollowingVSI(
    ContractDevice,
    ModelAdvanceBlock,
    PortCurrentReportMixin,
    PortCurrentLocalAdcMixin,
    ControlCapableDevice,
):
    """Type 11; declaration and equations in ``pycpsim.devices.gfl``."""

    control_enabled = True
    SPECS = {11: GFL11}

    def __init__(
        self,
        *,
        bus_no: int,
        ts: float,
        para: np.ndarray,
        power_flow: np.ndarray,
        device_type: int = 11,
    ) -> None:
        spec = self.spec_for(device_type)
        super().__init__(
            ts=ts,
            para=np.asarray(para, dtype=float).reshape(-1),
            device_type=device_type,
            power_flow=np.asarray(power_flow, dtype=float).reshape(-1),
            virtual_resistor=spec.virtual_resistor,
            elec_port_ios=spec.elec_port_ios,
            void_jacob_state_names=spec.void_jacob_states,
            void_feedthrough=spec.void_feedthrough,
        )
        self.bus_no = int(bus_no)
        self.base_i_q_ref = 0.0
        self.saturation_enabled = False
        self._init_contract()

    # Operating-point power and voltage magnitude, read by the equations
    # (the open-loop current reference i_d_r = p0 / v0).
    @property
    def p0(self) -> float:
        return float(self.power_flow[0])

    @property
    def v0(self) -> float:
        return float(self.power_flow[2])

    @property
    def device_command(self) -> DeviceCommand:
        # An open-loop constant-power current source: its physics reads the
        # power-flow operating point directly (i_d_r = p0/v0), so it takes no
        # setpoint. It still measures and reports like the other devices.
        return DeviceCommand(enable=True)

    def equilibrium(self) -> tuple[np.ndarray, np.ndarray, float]:
        p = float(self.power_flow[0])
        q = float(self.power_flow[1])
        v = float(self.power_flow[2])
        xi = float(self.power_flow[3])
        w = float(self.power_flow[4])
        params = self.params

        i_d = p / v
        i_q = -q / v
        v_d = v
        v_q = 0.0
        i_dq = i_d + 1j * i_q
        v_dq = v_d + 1j * v_q
        e_dq = v_dq - i_dq * (params.R + 1j * params.lf * w)
        e_d = float(np.real(e_dq))
        e_q = float(np.imag(e_dq))
        i_d_i = e_d
        i_q_i = e_q
        w_pll_i = w
        theta = xi

        self.base_i_q_ref = i_q

        x_e = np.array([i_d, i_q, i_d_i, i_q_i, w_pll_i, w, theta], dtype=float)
        u_e = np.array([v_d, v_q, 0.0, 0.0, 0.0], dtype=float)
        return x_e, u_e, xi
