from __future__ import annotations

from collections import defaultdict

from pycpsim.data.case import DeviceNodeSpec, InformationTopologySpec, ResolvedInformationTopology, CPPSCase
from pycpsim.device_types import device_capabilities_for_type


def resolve_information_topology(case: CPPSCase, topology: InformationTopologySpec) -> ResolvedInformationTopology:
    dispatch_ids = topology.dispatch_ids
    station_ids = topology.station_ids
    if len(set(dispatch_ids)) != len(dispatch_ids):
        raise ValueError("Duplicate dispatch node IDs are not allowed.")
    if len(set(station_ids)) != len(station_ids):
        raise ValueError("Duplicate station node IDs are not allowed.")

    case_buses = set(case.bus_numbers())
    dispatch_bus_seen: dict[int, str] = {}
    for dispatch in topology.dispatch_nodes:
        if dispatch.bus_no not in case_buses:
            raise ValueError(f"Dispatch node {dispatch.node_id!r} references unknown bus {dispatch.bus_no}.")
        if dispatch.bus_no in dispatch_bus_seen:
            raise ValueError(
                f"Only one dispatch node is allowed on bus {dispatch.bus_no}; "
                f"got {dispatch_bus_seen[dispatch.bus_no]!r} and {dispatch.node_id!r}."
            )
        dispatch_bus_seen[dispatch.bus_no] = dispatch.node_id

    station_bus_seen: dict[int, str] = {}
    station_dispatch: dict[str, str] = {}
    stations_by_dispatch_raw: dict[str, list[str]] = defaultdict(list)
    for station in topology.station_nodes:
        if station.bus_no not in case_buses:
            raise ValueError(f"Station node {station.node_id!r} references unknown bus {station.bus_no}.")
        if station.bus_no in station_bus_seen:
            raise ValueError(
                f"Only one station node is allowed on bus {station.bus_no}; "
                f"got {station_bus_seen[station.bus_no]!r} and {station.node_id!r}."
            )
        if station.dispatch_id not in topology.dispatch_by_id:
            raise ValueError(f"Station {station.node_id!r} references unknown dispatch node {station.dispatch_id!r}.")
        station_bus_seen[station.bus_no] = station.node_id
        station_dispatch[station.node_id] = station.dispatch_id
        stations_by_dispatch_raw[station.dispatch_id].append(station.node_id)

    stations_by_dispatch = {
        dispatch.node_id: tuple(stations_by_dispatch_raw.get(dispatch.node_id, []))
        for dispatch in topology.dispatch_nodes
    }

    station_id_set = set(station_ids)
    expected_device_ids: set[str] = set()
    device_nodes: list[DeviceNodeSpec] = []
    for device in case.devices:
        # The registry decides, at the time of the call, so a type registered
        # after import takes part; a physical-only element (Type 40) does not.
        if len(device.bus_no) != 1 or not device_capabilities_for_type(device.type_code).reports_to_information_layer:
            continue
        bus_no = device.bus_no[0]
        device_id = f"device.bus.{bus_no}.type{device.type_code}"
        if device_id in expected_device_ids:
            # Two devices on the same bus with the same type collapse to one
            # node_id; the report/command routing could not tell them apart.
            raise ValueError(
                f"Two information-layer devices map to the same device node {device_id!r} "
                f"(same bus {bus_no} and type {device.type_code}); node IDs must be unique."
            )
        expected_device_ids.add(device_id)
        station_id = topology.device_station_assignment.get(device_id)
        if station_id is None:
            raise ValueError(f"Information-layer device {device_id!r} must be assigned to a station.")
        if station_id not in station_id_set:
            raise ValueError(f"Device assignment for {device_id!r} references unknown station {station_id!r}.")
        device_nodes.append(
            DeviceNodeSpec(
                node_id=device_id,
                bus_no=bus_no,
                device_type=device.type_code,
                station_id=station_id,
            )
        )

    unknown_assignments = sorted(set(topology.device_station_assignment) - expected_device_ids)
    if unknown_assignments:
        raise ValueError(f"Device assignments reference unknown information-layer devices: {unknown_assignments}.")

    return ResolvedInformationTopology(
        source_path=topology.source_path,
        dispatch_nodes=topology.dispatch_nodes,
        station_nodes=topology.station_nodes,
        station_dispatch=station_dispatch,
        stations_by_dispatch=stations_by_dispatch,
        device_station_assignment=dict(topology.device_station_assignment),
        device_nodes=tuple(device_nodes),
    )
