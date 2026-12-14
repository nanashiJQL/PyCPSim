from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

import numpy as np

from pycpsim.devices.contract import device_helper


_SQRT3_OVER_2 = float(math.sqrt(3.0) / 2.0)

# Converter control-saturation bounds (per-unit), shared by every converter
# control loop: the +/-limit clamps current/voltage references, loop
# integrators and bridge voltages; the low/high band brackets the frequency
# anti-windup around w0. Device functions read them directly.
CONVERTER_CONTROL_LIMIT_PU = 1.5
FREQ_ANTIWINDUP_LOW_PU = 0.9
FREQ_ANTIWINDUP_HIGH_PU = 1.1

# GFM voltage-loop integral-gain boost (x50 of the reference grid-forming
# design; the inherited constant name is kept). Read by devices/gfm.py.
KI_V_ODQ_LEGACY_BOOST = 50.0


@device_helper
def clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


@device_helper
def conditional_antiwindup_derivative(
    output_unsat: float,
    integrator_derivative: float,
    lower: float,
    upper: float,
    sensitivity: float,
) -> float:
    """Conditional integration: zero the integrator derivative while the
    loop's UNSATURATED output sits beyond a limit and integrating would push
    it further in. ``sensitivity`` is the sign of d(output)/d(integrator
    state) (-1.0 for loops whose integrator enters the output negated).
    For output STATES with their own dynamics (PLL frequency, droop reference)
    pass the state itself as ``output_unsat`` with sensitivity 1.0.
    """
    pushing = sensitivity * integrator_derivative
    if output_unsat >= upper and pushing > 0.0:
        return 0.0
    if output_unsat <= lower and pushing < 0.0:
        return 0.0
    return float(integrator_derivative)


@dataclass(frozen=True)
class DeviceCommand:
    """Setpoint bundle exchanged between the control hierarchy and devices.

    SIGN CONVENTION (uniform across ALL device families): ``p_ref`` / ``q_ref``
    are GENERATION-POSITIVE — positive means power injected INTO the grid, so a
    generator's setpoint is positive and a load's is negative.
    ``curtailment`` in [0, 1] scales the power magnitude down. Device internals
    may keep their own (load) convention; each device flips signs at this
    command boundary, never inside the physics. Mixing conventions here is what
    used to push GFM and GFL/SG devices in OPPOSITE directions under one
    station-level delta_p.
    """

    p_ref: float | None = None
    q_ref: float | None = None
    v_ref: float | None = None
    enable: bool = True
    curtailment: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.curtailment) or not 0.0 <= self.curtailment <= 1.0:
            raise ValueError(f"curtailment={self.curtailment!r} must be finite and in [0, 1].")


@dataclass(frozen=True)
class MeasurementBundle:
    values: dict[str, float]


@dataclass(frozen=True)
class CohortInputResult:
    """Per-device control inputs produced for a homogeneous device cohort.

    Each list is aligned to the cohort's device order. ``effective_measurements``
    entries are ``None`` for non-control devices.
    """

    input_vectors: list[np.ndarray]
    effective_measurements: list["MeasurementBundle | None"]


def rotate_dq(vector: np.ndarray, angle_rad: float) -> np.ndarray:
    values = np.asarray(vector, dtype=float).reshape(2)
    x = float(values[0])
    y = float(values[1])
    cos_angle = float(math.cos(angle_rad))
    sin_angle = float(math.sin(angle_rad))
    return np.array(
        [
            cos_angle * x - sin_angle * y,
            sin_angle * x + cos_angle * y,
        ],
        dtype=float,
    )


def dq_to_alphabeta(vector: np.ndarray, angle_rad: float) -> np.ndarray:
    return rotate_dq(vector, angle_rad)


def alphabeta_to_dq(vector: np.ndarray, angle_rad: float) -> np.ndarray:
    return rotate_dq(vector, -angle_rad)


def alphabeta_to_abc(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    alpha = float(values[0])
    beta = float(values[1])
    return np.array(
        [
            alpha,
            -0.5 * alpha + _SQRT3_OVER_2 * beta,
            -0.5 * alpha - _SQRT3_OVER_2 * beta,
        ],
        dtype=float,
    )


def complex_to_alphabeta(value: complex) -> np.ndarray:
    return np.array([float(np.real(value)), float(np.imag(value))], dtype=float)


def alphabeta_to_complex(vector: np.ndarray) -> complex:
    values = np.asarray(vector, dtype=float)
    return complex(float(values[0]), float(values[1]))


class _PortCurrentMeasurementBase:
    """Measurement helpers for single-port devices whose grid-port current is
    states ``x[0:2]`` (device dq frame) and whose port voltage is the bus
    voltage. The Type 1 SG and the Type 11 GFL share this shape; the GFM keeps
    its own chain (three internal sensor pairs). The chain is split into a
    report and a local-ADC mixin, so a device pulls in only the measurements
    it has.
    """

    def _port_vi_ab(self, bus_voltage_ab: np.ndarray, preview_output: np.ndarray) -> tuple[float, float, float, float]:
        theta = self.output_frame_angle(preview_output)
        current_dq = np.array([float(self.port_state[0]), float(self.port_state[1])], dtype=float)
        current_ab = dq_to_alphabeta(current_dq, theta)
        return (
            float(bus_voltage_ab[0]),
            float(bus_voltage_ab[1]),
            float(current_ab[0]),
            float(current_ab[1]),
        )


class PortCurrentReportMixin(_PortCurrentMeasurementBase):
    def make_report_measurements(self, bus_voltage_ab: np.ndarray, preview_output: np.ndarray) -> "MeasurementBundle":
        v_alpha, v_beta, i_alpha, i_beta = self._port_vi_ab(bus_voltage_ab, preview_output)
        return MeasurementBundle(
            {
                "v_alpha": v_alpha,
                "v_beta": v_beta,
                "i_alpha": i_alpha,
                "i_beta": i_beta,
            }
        )


class PortCurrentLocalAdcMixin(_PortCurrentMeasurementBase):
    CONTROL_MEASUREMENT_NAMES = ("v_d", "v_q", "i_d", "i_q")

    @property
    def control_measurement_names(self) -> tuple[str, ...]:
        return self.CONTROL_MEASUREMENT_NAMES

    def make_local_adc_measurements(self, bus_voltage_ab: np.ndarray, preview_output: np.ndarray) -> "MeasurementBundle":
        v_alpha, v_beta, i_alpha, i_beta = self._port_vi_ab(bus_voltage_ab, preview_output)
        return MeasurementBundle(
            {
                "v_alpha": v_alpha,
                "v_beta": v_beta,
                "i_alpha": i_alpha,
                "i_beta": i_beta,
            }
        )

    def adc_to_control_measurements(
        self, adc_measurements: "MeasurementBundle", preview_output: np.ndarray
    ) -> "MeasurementBundle":
        theta = self.output_frame_angle(preview_output)
        values = adc_measurements.values
        voltage_dq = alphabeta_to_dq(np.array([values["v_alpha"], values["v_beta"]], dtype=float), theta)
        current_dq = alphabeta_to_dq(np.array([values["i_alpha"], values["i_beta"]], dtype=float), theta)
        return MeasurementBundle(
            {
                "v_d": float(voltage_dq[0]),
                "v_q": float(voltage_dq[1]),
                "i_d": float(current_dq[0]),
                "i_q": float(current_dq[1]),
            }
        )


DEFAULT_PORT_CURRENT_DQ_NAMES = ("i_d", "i_q")


def port_current_dq_names(block) -> tuple[str, str]:
    """Control-measurement names holding ``block``'s grid-port current (device dq frame).

    Readers of the port current (recorded device.current_dq / device.pq) go
    through this declaration instead of guessing measurement names per device
    family. Blocks without a declaration use the common ``("i_d", "i_q")`` pair.
    """
    names = getattr(block, "port_current_dq_names", DEFAULT_PORT_CURRENT_DQ_NAMES)
    return str(names[0]), str(names[1])


class ControlCapableDevice(ABC):
    # Names in control_measurement_names that carry the grid-PORT current in the
    # device dq frame (see port_current_dq_names). A device whose control chain
    # measures several currents names its port pair explicitly.
    port_current_dq_names: tuple[str, str] = DEFAULT_PORT_CURRENT_DQ_NAMES

    @property
    @abstractmethod
    def control_input_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    @abstractmethod
    def control_measurement_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    @abstractmethod
    def device_command(self) -> DeviceCommand:
        raise NotImplementedError

    @abstractmethod
    def make_local_adc_measurements(self, bus_voltage_ab: np.ndarray, preview_output: np.ndarray) -> MeasurementBundle:
        raise NotImplementedError

    @abstractmethod
    def make_report_measurements(self, bus_voltage_ab: np.ndarray, preview_output: np.ndarray) -> MeasurementBundle:
        raise NotImplementedError

    @abstractmethod
    def adc_to_control_measurements(self, adc_measurements: MeasurementBundle, preview_output: np.ndarray) -> MeasurementBundle:
        raise NotImplementedError

    @abstractmethod
    def build_input_vector(
        self,
        bus_voltage_local: np.ndarray,
        measurements: MeasurementBundle,
        command: DeviceCommand,
    ) -> np.ndarray:
        raise NotImplementedError

    @classmethod
    def cohort_key(cls, block: "ControlCapableDevice") -> tuple:
        """Key identifying devices that share input-vector layout and rotation set.

        Devices with the same key are processed together by ``build_cohort_inputs``.
        Default groups by concrete class and device type so every member shares
        the same declared input layout.
        """
        return (cls, getattr(block, "device_type", None))
