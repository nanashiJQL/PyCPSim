from __future__ import annotations

from pathlib import Path

from pycpsim.config_validation import DECLARATION_REQUIRED, FieldRule, parse_declared_mapping

from .case import DispatchNodeSpec, InformationTopologySpec, StationNodeSpec

DISPATCH_NODE_FIELDS = {
    "id": FieldRule("string", DECLARATION_REQUIRED),
    "bus_no": FieldRule("integer", DECLARATION_REQUIRED),
}
STATION_NODE_FIELDS = {
    "id": FieldRule("string", DECLARATION_REQUIRED),
    "bus_no": FieldRule("integer", DECLARATION_REQUIRED),
    "dispatch_id": FieldRule("string", DECLARATION_REQUIRED),
}
# information.json "topology": the dispatch and station nodes, and the station
# each device reports to. Device nodes are derived from the grid's devices.
TOPOLOGY_FIELDS = {
    "dispatch_nodes": FieldRule("objects", DECLARATION_REQUIRED, item=DISPATCH_NODE_FIELDS),
    "station_nodes": FieldRule("objects", DECLARATION_REQUIRED, item=STATION_NODE_FIELDS),
    "device_station_assignment": FieldRule("string_mapping", DECLARATION_REQUIRED),
}


def parse_information_topology(raw: dict, *, source_path: Path) -> InformationTopologySpec:
    values = parse_declared_mapping(raw, TOPOLOGY_FIELDS, str(source_path))
    return InformationTopologySpec(
        source_path=source_path,
        dispatch_nodes=tuple(
            DispatchNodeSpec(node_id=node["id"], bus_no=node["bus_no"])
            for node in values["dispatch_nodes"]
        ),
        station_nodes=tuple(
            StationNodeSpec(
                node_id=node["id"],
                bus_no=node["bus_no"],
                dispatch_id=node["dispatch_id"],
            )
            for node in values["station_nodes"]
        ),
        device_station_assignment=values["device_station_assignment"],
    )
