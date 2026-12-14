"""Everything a new device type needs.

A device type is a ``DeviceSpec`` and the device functions that read and
write its names (``device_function``), run by a block class built on
``ContractDevice`` and ``ModelAdvanceBlock``; ``register_device_type`` makes
its ``Type`` usable in grid.json. ``pycpsim/examples/custom_device.py`` is a
complete example.

A type joins the information layer when its class sets ``control_enabled``:
it then also derives from ``ControlCapableDevice`` and
``PortCurrentLocalAdcMixin`` (which measures its port voltage and current for
its controller) and gives its default ``DeviceCommand`` as ``device_command``.
"""

from pycpsim.device_types import ReactiveDispatchMode
from pycpsim.devices import DeviceContractError, DeviceSpec, device_function, device_helper, named_view
from pycpsim.devices.runtime import ContractDevice, DiscreteDevice, ReferenceFormingDevice
from pycpsim.models.base import ControlCapableDevice, DeviceCommand, PortCurrentLocalAdcMixin
from pycpsim.models.system import register_device_type
from pycpsim.simulation.model_advance import ModelAdvanceBlock

__all__ = [
    "ContractDevice",
    "ControlCapableDevice",
    "DeviceCommand",
    "DeviceContractError",
    "DeviceSpec",
    "DiscreteDevice",
    "ModelAdvanceBlock",
    "PortCurrentLocalAdcMixin",
    "ReactiveDispatchMode",
    "ReferenceFormingDevice",
    "device_function",
    "device_helper",
    "named_view",
    "register_device_type",
]
