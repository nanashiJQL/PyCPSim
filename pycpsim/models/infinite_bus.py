from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from pycpsim.models.base import dq_to_alphabeta
from pycpsim.simulation.model_advance import ModelAdvanceBlock


class SlackVoltageProvider(Protocol):
    def setup(self) -> None: ...

    def reset(self) -> None: ...

    def voltage_alphabeta(self, time_s: float) -> np.ndarray: ...


@runtime_checkable
class ReferenceForming(Protocol):
    """Capability: a device that can serve as the network voltage reference (slack).

    Eligibility is decided by this capability, not by device type code -- any
    device that implements both methods can be the slack reference. Physically
    only *voltage-forming* devices qualify (grid-forming inverters, synchronous
    machines): they can produce a terminal voltage from their own state. A
    grid-following / current-source device (GFL, load) cannot -- it needs an
    existing grid voltage to follow -- so it simply does not implement this
    protocol. Adding a new voltage-forming device requires only implementing these
    two methods; the resolver and the network solver never change.

    - ``formed_reference_voltage_ab`` returns the slack bus voltage (alpha-beta)
      that the device imposes this step, from its own state.
    - ``absorb_reference_port_current_dq`` receives the reference node's net
      OUTFLOW current in dq (generation-positive; under the internal-EMF
      decomposition this is the current through the internal branch B'->B),
      rotated into the device frame. The device converts it to its own
      current-state sign convention -- both built-in families (SG and GFM)
      store LOAD-convention current states, so both negate -- so its
      port-current state tracks its actual loading (the slack device's current
      is network-determined, not integrated).
    """

    def formed_reference_voltage_ab(
        self, initial_voltage_mag: float, preview: np.ndarray | None = ...
    ) -> np.ndarray: ...

    def absorb_reference_port_current_dq(self, current_dq: np.ndarray) -> None: ...


class InfiniteBusAc(ModelAdvanceBlock):
    def __init__(self, ts: float, power_flow: np.ndarray) -> None:
        super().__init__(
            ts=ts,
            para=np.array([], dtype=float),
            device_type=90,
            power_flow=np.asarray(power_flow, dtype=float).reshape(-1),
            virtual_resistor=False,
            elec_port_ios=(0, 1),
            void_jacob_state_names=(),
            void_feedthrough=(0,),
        )

    def signal_list(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        return tuple(), ("i_d", "i_q"), ("v_d", "v_q", "w")

    def equilibrium(self) -> tuple[np.ndarray, np.ndarray, float]:
        p = float(self.power_flow[0])
        q = float(self.power_flow[1])
        v = float(self.power_flow[2])
        xi = float(self.power_flow[3])
        i_d = p / v
        i_q = -q / v
        return np.array([], dtype=float), np.array([i_d, i_q], dtype=float), xi

    def state_space_equ(self, x: np.ndarray, u: np.ndarray, call_flag: int) -> np.ndarray:
        if call_flag == 1:
            return np.array([], dtype=float)
        if call_flag == 2:
            v = float(self.power_flow[2])
            w = float(self.power_flow[4])
            return np.array([v, 0.0, w], dtype=float)
        raise ValueError("call_flag must be 1 or 2.")

    @property
    def voltage_mag(self) -> float:
        return float(self.power_flow[2])

    @property
    def theta0(self) -> float:
        return float(self.power_flow[3])

    @property
    def omega(self) -> float:
        return float(self.power_flow[4])

    def voltage_alphabeta(self, time_s: float) -> np.ndarray:
        angle = self.theta0 + self.omega * time_s
        return dq_to_alphabeta(np.array([self.voltage_mag, 0.0], dtype=float), angle)


class DeviceReferenceBoundary:
    def __init__(self, *, device: object, initial_voltage_mag: float) -> None:
        self.device = device
        self.initial_voltage_mag = float(initial_voltage_mag)

    def setup(self) -> None:
        return

    def reset(self) -> None:
        return

    def voltage_alphabeta(self, time_s: float) -> np.ndarray:
        # Delegate to the device's capability -- each forming device knows how to
        # build its own reference voltage (GFM from its voltage state, SG from its
        # EMF, ...). The boundary stays device-agnostic.
        return self.device.formed_reference_voltage_ab(self.initial_voltage_mag)
