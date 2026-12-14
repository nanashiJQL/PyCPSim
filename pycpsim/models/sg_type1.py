from __future__ import annotations

import warnings

import numpy as np

from pycpsim.devices.runtime import ContractDevice, ReferenceFormingDevice
from pycpsim.devices.sg_type1 import SG1
from pycpsim.models.base import (
    ControlCapableDevice,
    DeviceCommand,
    PortCurrentLocalAdcMixin,
    PortCurrentReportMixin,
    clamp,
)
from pycpsim.simulation.model_advance import ModelAdvanceBlock


class SynchronousMachineType1(
    ReferenceFormingDevice,
    ContractDevice,
    ModelAdvanceBlock,
    PortCurrentReportMixin,
    PortCurrentLocalAdcMixin,
    ControlCapableDevice,
):
    """Type 1 SG; declaration and equations in ``pycpsim.devices.sg_type1``."""

    SPECS = {1: SG1}
    CONTROL_MEASUREMENT_NAMES = SG1.measurements
    control_enabled = True

    def __init__(
        self,
        *,
        bus_no: int,
        ts: float,
        para: np.ndarray,
        power_flow: np.ndarray,
        device_type: int = 1,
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
        self.ws = 0.0
        self.base_p_ref = 0.0
        self.base_v_ref = 1.0
        self.saturation_enabled = False
        self._init_contract()

    @property
    def control_measurement_names(self) -> tuple[str, ...]:
        return self.CONTROL_MEASUREMENT_NAMES

    @property
    def device_command(self) -> DeviceCommand:
        # DeviceCommand carries GENERATION-POSITIVE power setpoints (see
        # DeviceCommand's docstring); the internal equations stay in load
        # convention, so the boundary flips the sign both ways.
        return DeviceCommand(
            p_ref=-float(self.base_p_ref),
            v_ref=float(self.base_v_ref),
            enable=True,
        )

    def equilibrium(self) -> tuple[np.ndarray, np.ndarray, float]:
        p = float(self.power_flow[0])
        q = float(self.power_flow[1])
        v = float(self.power_flow[2])
        xi = float(self.power_flow[3])
        w = float(self.power_flow[4])
        params = self.params

        i_dq_global = np.conj(p + 1j * q) / max(v, 1e-9)
        e_internal = v - i_dq_global * (params.R + 1j * params.Xq)
        sigma = float(np.angle(e_internal))
        i_dq = i_dq_global * np.exp(1j * (-sigma + np.pi / 2.0))
        i_d = float(np.real(i_dq))
        i_q = float(np.imag(i_dq))
        v_dq = v * np.exp(1j * (-sigma + np.pi / 2.0))
        v_d = float(np.real(v_dq))
        v_q = float(np.imag(v_dq))
        efd = float(np.abs(e_internal) + (params.Xq - params.Xd) * i_d)
        eq1 = float(efd + (params.Xd - params.Xd1) * i_d)
        ed1 = float(-(params.Xq - params.Xq1) * i_q)
        psi1d = float(eq1 + (params.Xd1 - params.X) * i_d)
        psi2q = float(-ed1 + (params.Xq1 - params.X) * i_q)

        self.ws = w
        psi_q = params.R * i_d - v_d
        psi_d = -params.R * i_q + v_q
        t_e = float(psi_d * i_q - psi_q * i_d)
        t_m = t_e
        v_t = float(abs(v_d + 1j * v_q))
        v_ref = v_t
        vr = v_t
        # An operating point beyond the AVR limits is NOT an equilibrium of the
        # (default, unsaturated) dynamics: clamping here seeds a state that
        # drifts from t=0, so the clamp warns.
        va = float(params.KE * efd + efd * params.a_ex * np.exp(params.b_ex * efd))
        if not (v_t * params.VRmin <= va <= v_t * params.VRmax):
            warnings.warn(
                f"SG type {self.device_type} at bus {self.bus_no}: the power-flow operating point "
                f"requires exciter output Va={va:.4f} outside the AVR limits "
                f"[{v_t * params.VRmin:.4f}, {v_t * params.VRmax:.4f}] (Vt x VRmin/VRmax). Clamping - "
                "the seeded state is not an equilibrium and the run will drift from t=0; fix the "
                "operating point or widen VRmin/VRmax.",
                stacklevel=2,
            )
        va = clamp(va, v_t * params.VRmin, v_t * params.VRmax)
        rf = float(-params.KF / params.TF * efd)
        v_pid = va / params.KA
        if not (params.VRmin <= v_pid <= params.VRmax):
            warnings.warn(
                f"SG type {self.device_type} at bus {self.bus_no}: the power-flow operating point "
                f"requires PID output {v_pid:.4f} outside [{params.VRmin:.4f}, {params.VRmax:.4f}] "
                "(VRmin/VRmax). Clamping - the seeded state is not an equilibrium; fix the operating "
                "point or widen VRmin/VRmax.",
                stacklevel=2,
            )
        v_pid = clamp(v_pid, params.VRmin, params.VRmax)
        vx1 = float(v_pid)
        vx2 = 0.0
        # The governor chain rests at its own reference, not at t_m. Mirror the
        # run-time expression for G1 at synchronous speed (t_ref = Rgov*p_ref,
        # G1 = (t_ref - delta_w)/Rgov, delta_w = 0) so the seed is that
        # expression's value to the last bit; it is p_ref, the power-flow
        # TERMINAL power.
        #
        # G2 = G3 = G1 together with T_m = t_e IS an equilibrium: T_m only
        # integrates d_G3, so T_m - G3 - Dtgov*(w - ws)/ws is a conserved offset,
        # and it holds the stator copper loss t_e - p = -R*|I|^2 (t_e is the
        # air-gap torque; in this load convention it sits BELOW the terminal
        # power p for a generator). Seeding G2/G3 at t_m instead leaves
        # d_G2 = (p_ref - t_e)/T1gov = R*|I|^2/T1gov != 0 at t=0, and because
        # nothing restores T_m's level that residual ramps rather than decaying,
        # at a rate that does not shrink when Fs is raised.
        g2 = g3 = float(params.Rgov * p) / params.Rgov
        theta = float(xi + sigma - np.pi / 2.0)

        self.base_p_ref = float(p)
        self.base_v_ref = float(v_ref)
        x_e = np.array(
            [i_d, i_q, w, theta, ed1, eq1, psi1d, psi2q, efd, vr, rf, va, vx1, vx2, g2, g3, t_m],
            dtype=float,
        )
        u_e = np.array([v_d, v_q, 0.0, 0.0, self.base_p_ref, self.base_v_ref], dtype=float)
        return x_e, u_e, theta

    # -- ReferenceForming capability (internal-EMF decomposition) ---------------
    def _require_isotropic_subtransient(self) -> None:
        params = self.params
        if abs(params.Xd2 - params.Xq2) > 1e-6 * max(abs(params.Xd2), 1e-9):
            raise NotImplementedError(
                "Internal-EMF slack decomposition currently requires isotropic subtransient "
                f"reactance (x_d2 == x_q2); got x_d2={params.Xd2}, x_q2={params.Xq2}. A single "
                "RL branch cannot represent subtransient saliency."
            )

    def emf_decomposition(self, wbase: float) -> tuple[complex, float, float, float]:
        """Seed for the internal-EMF slack decomposition, from the operating point.

        Returns ``(E0_global, R, L, X'')``: the initial subtransient EMF as a complex
        alpha-beta space vector in the global frame, the stator resistance R, the
        stator inductance ``L = x''/wbase`` (for the DiscreteRLBranch companion), and
        the subtransient reactance ``X'' = x_d2`` (for the branch initial current).
        Requires isotropic subtransient reactance (x_d2 == x_q2)."""
        self._require_isotropic_subtransient()
        params = self.params
        theta = float(self.x_e[3])
        epp_d, epp_q = self.reference_emf_dq(self.x_e, self.y_e)
        e0_global = complex(epp_d, epp_q) * np.exp(1j * theta)
        return e0_global, params.R, params.Xd2 / float(wbase), params.Xd2
