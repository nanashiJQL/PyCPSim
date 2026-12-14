"""Structured device capabilities shared by registry consumers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class ReactiveDispatchMode(str, Enum):
    """The reactive command that station secondary control and the dispatch
    allocation adjust on a device."""

    NONE = "none"
    Q = "q"
    VOLTAGE = "v"


@dataclass(frozen=True)
class DeviceCapabilities:
    """Information-layer semantics for one registry type entry.

    The device registry owns one instance per type code.
    ``reports_to_information_layer`` makes a device of the type a node of the
    information topology: it reports to its station and receives commands.
    ``accepts_station_secondary_p_control`` describes a station controller
    writing an active-power ``p_ref`` setpoint; ``reactive_dispatch_mode``
    the reactive channel it adjusts with it.

    ``accepts_dispatch`` makes the device take part in dispatch AGC/AVC, which
    governs three things together: the device may be rated
    (``Device.S_rated``); its rating counts toward its station's available P
    capacity, and Q capacity in ``Q`` mode; and its station shares the
    dispatch P target and, by ``reactive_dispatch_mode``, the Q target or
    voltage reference out to it. A type that accepts dispatch declares the
    commands these write.
    """

    reactive_dispatch_mode: ReactiveDispatchMode = ReactiveDispatchMode.NONE
    reports_frequency: bool = True
    accepts_station_secondary_p_control: bool = False
    accepts_dispatch: bool = False
    reports_to_information_layer: bool = False

    @property
    def dispatch_reactive_mode(self) -> ReactiveDispatchMode:
        """The reactive channel dispatch sets on the device: its
        ``reactive_dispatch_mode`` if it accepts dispatch, else none. Every
        dispatch reader (reactive capacity, the fixed part of a station's Q,
        the station's Q-or-voltage target, the share-out) takes it from here."""
        return self.reactive_dispatch_mode if self.accepts_dispatch else ReactiveDispatchMode.NONE


_UNREGISTERED_CAPABILITIES = DeviceCapabilities(reports_frequency=False)


def station_controls(capabilities: DeviceCapabilities) -> tuple[str, ...]:
    """The information-layer controls that may write a device's commands."""
    return tuple(
        name
        for name, accepted in (
            ("station secondary control", capabilities.accepts_station_secondary_p_control),
            ("dispatch", capabilities.accepts_dispatch),
        )
        if accepted
    )
_CAPABILITIES_BY_TYPE: dict[int, DeviceCapabilities] = {}


def register_device_capabilities(
    capabilities_by_type: Mapping[int, DeviceCapabilities],
) -> None:
    """Install the capabilities declared by the device registry."""

    for type_code, capabilities in capabilities_by_type.items():
        controls = station_controls(capabilities)
        if controls and not capabilities.reports_to_information_layer:
            raise ValueError(
                f"Invalid device capabilities for type {int(type_code)}: "
                f"{' and '.join(controls)} require{'s' if len(controls) == 1 else ''} information-layer reporting."
            )

    _CAPABILITIES_BY_TYPE.clear()
    _CAPABILITIES_BY_TYPE.update(
        {
            int(type_code): capabilities
            for type_code, capabilities in capabilities_by_type.items()
        }
    )


def device_capabilities_for_type(type_code: int) -> DeviceCapabilities:
    """Return registry capabilities, or inert semantics for an unknown type."""

    return _CAPABILITIES_BY_TYPE.get(int(type_code), _UNREGISTERED_CAPABILITIES)
