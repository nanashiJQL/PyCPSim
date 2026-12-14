from __future__ import annotations

import numpy as np

from pycpsim.devices.gfm import GFM21
from pycpsim.devices.runtime import ContractDevice, ReferenceFormingDevice
from pycpsim.models.base import (
    ControlCapableDevice,
    DeviceCommand,
    MeasurementBundle,
    alphabeta_to_dq,
    dq_to_alphabeta,
)
from pycpsim.simulation.model_advance import ModelAdvanceBlock


class GridFormingVSI(ReferenceFormingDevice, ContractDevice, ModelAdvanceBlock, ControlCapableDevice):
    """Type 21; declaration and equations in ``pycpsim.devices.gfm``."""

    SPECS = {21: GFM21}

    CONTROL_MEASUREMENT_NAMES = GFM21.measurements

    control_enabled = True

    def __init__(
        self,
        *,
        bus_no: int,
        ts: float,
        para: np.ndarray,
        power_flow: np.ndarray,
        device_type: int = 21,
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
        self.p0 = 0.0
        self.base_q_ref = 0.0
        self.v_mag_base = 0.0
        self.saturation_enabled = False
        self._init_contract()

    # The port current is the LC filter's output (x[8:10]); i_ld/i_lq is the
    # converter-side filter-inductor current, which also carries the filter-
    # capacitor current.
    port_current_dq_names = ("i_port_d", "i_port_q")

    @property
    def control_measurement_names(self) -> tuple[str, ...]:
        return self.CONTROL_MEASUREMENT_NAMES

    @property
    def device_command(self) -> DeviceCommand:
        # DeviceCommand is generation-positive (base.DeviceCommand contract);
        # the internal Q loop (base_q_ref / q_meas) is load-positive, so the
        # boundary flips the sign here and in the inputs function — never
        # inside the physics.
        return DeviceCommand(
            p_ref=float(self.p0),
            q_ref=float(-self.base_q_ref),
            enable=True,
        )

    def equilibrium(self) -> tuple[np.ndarray, np.ndarray, float]:
        p = float(self.power_flow[0])
        q = float(self.power_flow[1])
        v = float(self.power_flow[2])
        xi = float(self.power_flow[3])
        w = float(self.power_flow[4])
        params = self.params

        v_gd = v
        v_gq = 0.0
        i_od = p / v
        i_oq = -q / v

        v_gdq = v_gd + 1j * v_gq
        i_odq = i_od + 1j * i_oq
        v_odq = v_gdq - i_odq * (params.Rc + 1j * w * params.lc)
        # The control sets only the magnitude of the virtual EMF
        # v_o - j*x_ov*i_o (its q-axis reference is 0), so the frame is aligned
        # with it. Start in that frame so the operating point is an
        # equilibrium of the control law (the terminal-voltage frame leaves
        # the voltage loop with a q-axis error from the r_c + j*w*lc drop).
        frame_offset = float(np.angle(v_odq - 1j * params.Xov * i_odq))
        rotation = np.exp(-1j * frame_offset)
        v_gdq, i_odq, v_odq = v_gdq * rotation, i_odq * rotation, v_odq * rotation
        v_gd, v_gq = float(np.real(v_gdq)), float(np.imag(v_gdq))
        theta = xi + frame_offset
        i_cdq = v_odq * (1j * w * params.cf)
        i_ldq = i_odq - i_cdq
        e_dq = v_odq - i_ldq * (params.Rf + 1j * w * params.lf)

        i_ld = float(np.real(i_ldq))
        i_lq = float(np.imag(i_ldq))
        i_ld_i = float(np.real(e_dq))
        i_lq_i = float(np.imag(e_dq))
        v_od = float(np.real(v_odq))
        v_oq = float(np.imag(v_odq))
        v_od_i = -i_ld
        v_oq_i = -i_lq
        i_od = float(np.real(i_odq))
        i_oq = float(np.imag(i_odq))

        self.p0 = p * (-1.0)
        self.base_q_ref = q
        # The voltage reference is the virtual EMF v_o - j*x_ov*i_o at the
        # operating point (devices/gfm.py subtracts the x_ov drop of the live
        # port current), so the voltage-loop error starts at 0 for any Xov.
        self.v_mag_base = float(v_od + params.Xov * i_oq)

        x_e = np.array(
            [
                i_ld,
                i_lq,
                i_ld_i,
                i_lq_i,
                v_od,
                v_oq,
                v_od_i,
                v_oq_i,
                i_od,
                i_oq,
                self.v_mag_base,
                w,
                theta,
            ],
            dtype=float,
        )
        u_e = np.array([v_gd, v_gq, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.p0, self.base_q_ref], dtype=float)
        return x_e, u_e, theta

    def make_local_adc_measurements(self, bus_voltage_ab: np.ndarray, preview_output: np.ndarray) -> MeasurementBundle:
        theta = self.output_frame_angle(preview_output)
        filter_current_dq = np.array([float(self.port_state[0]), float(self.port_state[1])], dtype=float)
        cap_voltage_dq = np.array([float(self.port_state[4]), float(self.port_state[5])], dtype=float)
        port_current_dq = np.array([float(self.port_state[8]), float(self.port_state[9])], dtype=float)
        filter_current_ab = dq_to_alphabeta(filter_current_dq, theta)
        cap_voltage_ab = dq_to_alphabeta(cap_voltage_dq, theta)
        port_current_ab = dq_to_alphabeta(port_current_dq, theta)
        return MeasurementBundle(
            {
                "v_port_alpha": float(bus_voltage_ab[0]),
                "v_port_beta": float(bus_voltage_ab[1]),
                "v_cap_alpha": float(cap_voltage_ab[0]),
                "v_cap_beta": float(cap_voltage_ab[1]),
                "i_filter_alpha": float(filter_current_ab[0]),
                "i_filter_beta": float(filter_current_ab[1]),
                "i_port_alpha": float(port_current_ab[0]),
                "i_port_beta": float(port_current_ab[1]),
            }
        )

    def adc_to_control_measurements(self, adc_measurements: MeasurementBundle, preview_output: np.ndarray) -> MeasurementBundle:
        theta = self.output_frame_angle(preview_output)
        values = adc_measurements.values
        voltage_dq = alphabeta_to_dq(np.array([values["v_port_alpha"], values["v_port_beta"]], dtype=float), theta)
        cap_voltage_dq = alphabeta_to_dq(np.array([values["v_cap_alpha"], values["v_cap_beta"]], dtype=float), theta)
        filter_current_dq = alphabeta_to_dq(np.array([values["i_filter_alpha"], values["i_filter_beta"]], dtype=float), theta)
        port_current_dq = alphabeta_to_dq(np.array([values["i_port_alpha"], values["i_port_beta"]], dtype=float), theta)
        return MeasurementBundle(
            {
                "v_d": float(voltage_dq[0]),
                "v_q": float(voltage_dq[1]),
                "v_cap_d": float(cap_voltage_dq[0]),
                "v_cap_q": float(cap_voltage_dq[1]),
                "i_ld": float(filter_current_dq[0]),
                "i_lq": float(filter_current_dq[1]),
                "i_port_d": float(port_current_dq[0]),
                "i_port_q": float(port_current_dq[1]),
            }
        )

    def emf_decomposition(self, wbase: float) -> tuple[complex, float, float, float]:
        """Seed for the internal-EMF slack decomposition, from the operating point.

        Same contract as the SG implementations: ``(E0_global, R, L, X)`` -- the
        initial internal EMF as a complex alpha-beta space vector in the global
        frame plus the internal impedance for the ``DiscreteRLBranch`` companion.
        For the GFM the internal node is the LC-filter capacitor, so E is the
        capacitor voltage and the internal impedance is the connection branch
        ``R = r_c``, ``L = lc``, ``X = wbase * lc``. Load convention:
        ``E = V_terminal - I_load * (R + jX)`` (mirrors ``equilibrium()``'s
        ``v_odq = v_gdq - i_odq * (r_c + j w lc)``)."""
        p, q, v, xi, _w = (float(self.power_flow[i]) for i in range(5))
        params = self.params
        i_dq_global = (p / v) + 1j * (-q / v)
        # Same frequency as the branch companion's X = wbase*lc (as in sg_type1.py).
        impedance = complex(params.Rc, params.lc * float(wbase))
        e0_global = (v - i_dq_global * impedance) * np.exp(1j * xi)
        return e0_global, params.Rc, params.lc, float(wbase) * params.lc
