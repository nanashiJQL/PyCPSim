from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Generic, TypeVar

from pycpsim.data.case import DeviceNodeSpec, ResolvedInformationTopology


_Value = TypeVar("_Value")
_MISSING = object()


@dataclass(frozen=True)
class DeviceKeyDiagnostic:
    key: str
    matching_node_ids: tuple[str, ...]
    explicit_targets: tuple[DeviceNodeSpec, ...]
    typed_target: tuple[int, int] | None


@dataclass(frozen=True)
class CompiledDeviceMap(Generic[_Value]):
    values_by_node_id: dict[str, _Value]
    namespace_values: dict[str, _Value]
    diagnostics: tuple[DeviceKeyDiagnostic, ...]


class DeviceKeyResolver:
    """Compile configured device aliases in their runtime priority order."""

    def __init__(self, topology: ResolvedInformationTopology) -> None:
        self.nodes = tuple(topology.device_nodes)
        self._keys_by_id = {
            node.node_id: self._device_keys(node)
            for node in self.nodes
        }

    def compile(
        self,
        values: Mapping[str, _Value],
        *,
        diagnostic_nodes: tuple[DeviceNodeSpec, ...] | None = None,
        namespace_keys: tuple[str, ...] = (),
    ) -> CompiledDeviceMap[_Value]:
        namespace_values = {
            key: values[key]
            for key in namespace_keys
            if key in values
        }
        values_by_node_id: dict[str, _Value] = {}
        for node in self.nodes:
            value = self._lookup(values, node)
            if value is not _MISSING:
                values_by_node_id[node.node_id] = value

        eligible_nodes = self.nodes if diagnostic_nodes is None else diagnostic_nodes
        diagnostics = tuple(
            self._diagnostic(key, eligible_nodes, namespace_values)
            for key in values
            if isinstance(key, str)
        )
        return CompiledDeviceMap(
            values_by_node_id=values_by_node_id,
            namespace_values=namespace_values,
            diagnostics=diagnostics,
        )

    def _lookup(
        self,
        values: Mapping[str, _Value],
        node: DeviceNodeSpec,
    ) -> _Value | object:
        for key in self._keys_by_id[node.node_id]:
            if key in values:
                return values[key]
        return _MISSING

    def _diagnostic(
        self,
        key: str,
        eligible_nodes: tuple[DeviceNodeSpec, ...],
        namespace_values: Mapping[str, _Value],
    ) -> DeviceKeyDiagnostic:
        if key in namespace_values:
            matching_node_ids = tuple(node.node_id for node in eligible_nodes)
        else:
            matching_node_ids = tuple(
                node.node_id
                for node in eligible_nodes
                if key in self._keys_by_id[node.node_id]
            )
        typed_target = self._parse_typed_alias(key)
        explicit_targets = tuple(
            node
            for node in self.nodes
            if node.node_id == key
            or typed_target == (int(node.bus_no), int(node.device_type))
        )
        return DeviceKeyDiagnostic(
            key=key,
            matching_node_ids=matching_node_ids,
            explicit_targets=explicit_targets,
            typed_target=typed_target,
        )

    @classmethod
    def _parse_typed_alias(cls, key: str) -> tuple[int, int] | None:
        prefix = "device.bus"
        if not key.startswith(prefix):
            return None
        bus_token, separator, type_token = key[len(prefix) :].partition(".type")
        if not separator:
            return None
        if bus_token.startswith("."):
            bus_token = bus_token[1:]
        try:
            target = int(bus_token), int(type_token)
        except ValueError:
            return None
        bus_no, type_code = target
        return target if key in cls.aliases(bus_no, type_code)[:2] else None

    @staticmethod
    def aliases(bus_no: int, device_type: int) -> tuple[str, ...]:
        bus_no = int(bus_no)
        type_code = int(device_type)
        return (
            f"device.bus.{bus_no}.type{type_code}",
            f"device.bus{bus_no}.type{type_code}",
            f"device.bus.{bus_no}",
            f"device.bus{bus_no}",
            f"bus.{bus_no}",
            f"bus{bus_no}",
            str(bus_no),
            "default",
        )

    @classmethod
    def _device_keys(cls, node: DeviceNodeSpec) -> tuple[str, ...]:
        return (node.node_id, *cls.aliases(node.bus_no, node.device_type))
