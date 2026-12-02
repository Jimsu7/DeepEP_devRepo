"""Select a Buffer backend once, before SHMEM configuration or allocation.

Match RootInfo endpoints to the driver's link inventory. SHMEM validates the
usable routes. Physical device IDs are independent of EP ranks.
"""

import ctypes
import hashlib
import inspect
import ipaddress
import json
import os
import subprocess
from pathlib import Path
import re
import sys

if __package__:
    from ._backend_lock import LOCK
else:
    # scripts/check_machine.py loads this module without importing the package.
    from threading import RLock

    LOCK = RLock()

KINDS = ("auto", "mesh_clos", "global_clos", "mesh_pcie")
# Input-only aliases preserve existing applications; results use canonical names.
_ALIASES = {"pod": "mesh_clos", "clos_only": "global_clos", "card_4pmesh": "mesh_pcie"}


def normalize_machine_type(value):
    if not isinstance(value, str):
        raise ValueError(f"machine_type must be one of {KINDS}")
    return _ALIASES.get(value, value)


# Only the migrated implementation takes an engine argument internally. Mesh+Clos
# retains its own initialization contract and mixed-engine configuration.
_TRANSPORT_BY_MACHINE = {"global_clos": "udma", "mesh_pcie": "mte", "mesh_only": "mte"}


def read_json(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("topology exceeds 16 MiB")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _rank_ports(root, physical):
    ranks = root.get("rank_list", [])
    if "rank_count" in root and str(root["rank_count"]) != str(len(ranks)):
        raise ValueError("rootinfo rank_count does not match rank_list")
    matches = [r for r in ranks if str(r.get("device_id")) == str(physical)]
    if len(matches) != 1:
        raise ValueError("rootinfo must contain exactly one current physical device")
    rank = matches[0]
    local_id = str(rank["local_id"])
    levels = rank.get("level_list", [])
    if not levels or any(not level.get("rank_addr_list") for level in levels):
        raise ValueError("rootinfo has no usable endpoint records")
    endpoints_by_level = {}
    mesh_instance_ids = set()
    for level in levels:
        kind = level.get("net_type")
        if kind not in ("MESH", "CLOS", "TOPO_FILE_DESC"):
            raise ValueError("unsupported rootinfo network type")
        for endpoint in level["rank_addr_list"]:
            ports = endpoint.get("ports")
            if endpoint.get("plane_id") == "plane_uboe":
                # SHMEM publishes a scale-out IP here. Only EIDs establish kernel routes.
                address = endpoint.get("addr")
                if (
                    kind != "CLOS"
                    or not isinstance(address, str)
                    or endpoint.get("addr_type") != f"IPV{ipaddress.ip_address(address).version}"
                    or not isinstance(ports, list)
                    or not ports
                    or not all(isinstance(p, str) and re.fullmatch(r"[0-9]+/[0-9]+", p) for p in ports)
                ):
                    raise ValueError("invalid UBOE IP endpoint in rootinfo")
                continue
            # Card rootinfo can also describe a host NIC with an IP/d2h port.
            # It is not evidence of an NPU Clos link or MTE reachability.
            if ports == ["d2h"]:
                continue
            addr = endpoint.get("addr", "")
            if endpoint.get("addr_type") != "EID" or len(addr) != 32 or len(bytes.fromhex(addr)) != 16:
                raise ValueError("rootinfo endpoint must contain a 128-bit EID")
            if not isinstance(ports, list) or not ports or not all(isinstance(p, str) and p for p in ports):
                raise ValueError("rootinfo endpoint has no ports")
            key = (kind, None if kind == "TOPO_FILE_DESC" else level.get("net_layer"))
            endpoints_by_level.setdefault(key, {}).setdefault(addr.lower(), set()).update(ports)
            if kind in ("MESH", "TOPO_FILE_DESC"):
                instance = level.get("net_instance_id")
                mesh_instance_ids.add(instance if isinstance(instance, str) else None)
    if not endpoints_by_level:
        raise ValueError("rootinfo has no usable NPU endpoint records")
    mesh_instance = next(iter(mesh_instance_ids)) if len(mesh_instance_ids) == 1 else None
    return local_id, endpoints_by_level, mesh_instance


def _driver_edge(edge, peers):
    """Decode each link independently of which end carries the current NPU."""
    a = str(edge.get("local_a", ""))
    b = str(edge["local_b"]) if "local_b" in edge else None
    link = edge.get("link_type")
    if a not in peers or link not in ("PEER2NET", "PEER2PEER"):
        raise ValueError("invalid driver topology edge")
    if (link == "PEER2NET" and b is not None) or (link == "PEER2PEER" and (b not in peers or a == b)):
        raise ValueError("invalid driver topology peer")
    protocols = edge.get("protocols")
    if not isinstance(protocols, list) or not protocols or not all(isinstance(p, str) for p in protocols):
        raise ValueError("driver link has no valid protocols")
    position = edge.get("position", "DEVICE")
    if position == "HOST":
        return a, b, None
    if position != "DEVICE":
        raise ValueError("unknown driver topology edge position")
    shape = edge.get("topo_type", "CLOS")
    if link == "PEER2NET" and shape == "CLOS" and set(protocols) <= {"PCIE", "ROCE", "TCP"}:
        return a, b, "EGRESS"
    fields = ("local_a_ports", "local_b_ports") if b is not None else ("local_a_ports",)
    for field in fields:
        ports = edge.get(field)
        if not isinstance(ports, list) or not ports or not all(isinstance(p, str) and "/" in p for p in ports):
            raise ValueError("driver NPU link has no device ports")
    # Some driver inventories list an untyped UB_TP network exit. Neither it
    # nor a UBOE-only exit proves a usable EID Clos route.
    if link == "PEER2NET" and (
        (shape == "" and set(protocols) == {"UB_TP"}) or (shape in ("", "CLOS") and set(protocols) == {"UBOE"})
    ):
        return a, b, None
    if link == "PEER2PEER" and shape == "1DMESH" and {"UB_CTP", "UB_TP", "UB_MEM"}.intersection(protocols):
        return a, b, "MESH"
    if link == "PEER2NET" and shape == "CLOS" and {"UB_CTP", "UB_TP"}.intersection(protocols):
        return a, b, "CLOS"
    raise ValueError("unsupported driver NPU fabric or protocol")


def _active_link_ports(endpoints_by_level, link_ports):
    """Mirror SHMEM's whole-EID fabric lookup on the current NPU's ports."""
    fabric_ports = {
        fabric: set().union(*(ports for (kind, _), ports in link_ports.items() if kind == fabric))
        for fabric in ("MESH", "CLOS")
    }
    all_ports = fabric_ports["MESH"] | fabric_ports["CLOS"]
    active = {}
    for key, endpoints in endpoints_by_level.items():
        descriptor = key[0] == "TOPO_FILE_DESC"
        declared = all_ports if descriptor else link_ports.get(key, set())
        for ports in endpoints.values():
            if not ports <= declared:
                raise ValueError("rootinfo EID ports disagree with the driver topology")
            if descriptor:
                # A port label may be shared by both fabrics. An aggregated EID
                # can also span two fabrics even when each port label is unique.
                matches = [fabric for fabric, labels in fabric_ports.items() if ports & labels]
                if len(matches) != 1:
                    continue
                fabric_key = (matches[0], None)
            else:
                fabric_key = key
            active.setdefault(fabric_key, set()).update(ports)
    return active


def _driver_fabric(local_id, endpoints_by_level, topology, known_mesh_peers=frozenset(), *, mesh_instance=None):
    """Match active EIDs to device links in the driver's peer and edge inventory."""
    peers = {str(peer["local_id"]) for peer in topology.get("peer_list", [])}
    edges = topology.get("edge_list", [])
    if (
        local_id not in peers
        or len(peers) != len(topology["peer_list"])
        or len(peers) != topology.get("peer_count")
        or len(edges) != topology.get("edge_count")
    ):
        raise ValueError("incomplete or inconsistent driver topology inventory; specify machine_type explicitly")

    neighbors = {peer: set() for peer in peers}
    active_neighbors = set()
    mte_peer_edges = {}
    mesh_instances = {peer: set() for peer in peers}
    # Some SHMEM products describe several fabrics in one TOPO_FILE_DESC.
    # Explicit MESH/CLOS declarations, however, belong to their own net_layer.
    link_ports = {}
    local_links = []
    active_clos = False
    pcie = device_roce = device_egress = False
    for edge_index, edge in enumerate(edges):
        a, b, fabric = _driver_edge(edge, peers)
        if fabric is None:
            continue
        if fabric == "EGRESS":
            if local_id == a:
                device_egress = True
                pcie |= "PCIE" in edge["protocols"] and edge.get("local_a_ports") == ["d2h"]
                device_roce |= "ROCE" in edge["protocols"]
            continue
        if fabric == "MESH":
            neighbors[a].add(b)
            neighbors[b].add(a)
            instance = (edge.get("net_layer"), edge.get("topo_instance_id"))
            mesh_instances[a].add(instance)
            mesh_instances[b].add(instance)
        if local_id in (a, b):
            layer = edge.get("net_layer")
            if type(layer) is not int or not 0 <= layer <= 7:
                raise ValueError("driver NPU link has no valid net_layer")
            ports = edge["local_a_ports" if local_id == a else "local_b_ports"]
            key = (fabric, layer)
            link_ports.setdefault(key, set()).update(ports)
            local_links.append((key, ports, b if a == local_id else a, "UB_MEM" in edge["protocols"], edge_index))

    if missing := known_mesh_peers - neighbors[local_id]:
        raise ValueError(
            f"SDK driver topology disagrees with known Mesh neighbors at local_id {local_id}: {sorted(missing)}"
        )
    active = _active_link_ports(endpoints_by_level, link_ports)
    for key, ports, peer, memory, edge_index in local_links:
        fabric = key[0]
        if not (active.get(key, set()) | active.get((fabric, None), set())).intersection(ports):
            continue
        if fabric == "CLOS":
            active_clos = True
        else:
            active_neighbors.add(peer)
            if memory:
                mte_peer_edges.setdefault(peer, []).append(edge_index)
    if not active_clos and any(fabric == "CLOS" for fabric, _ in link_ports):
        raise ValueError("no matching rootinfo EID port for driver CLOS links")
    if not neighbors[local_id] and active_clos:
        return "global_clos", {"local_id": local_id}
    if not active_neighbors:
        raise ValueError("no matching rootinfo EID port for driver MESH links")
    if not active_clos and not device_egress:
        # An all-to-all MTE operation needs mappings to its EP peers, not to
        # every node in the installed graph. Group admission checks both ends.
        if not mte_peer_edges:
            raise ValueError("Mesh-only operation requires active UB_MEM peers")
        if not mesh_instance or mesh_instance.strip().lower() in ("", "unknown"):
            raise ValueError("cannot establish a single Mesh instance for MTE")
        return "mesh_only", {
            "local_id": local_id,
            "mesh_instance": mesh_instance,
            "mte_peers": sorted(mte_peer_edges),
            "mte_peer_edges": mte_peer_edges,
        }
    domain = neighbors[local_id] | {local_id}
    if active_neighbors != neighbors[local_id] or any(
        len(mesh_instances[peer]) != 1 or neighbors[peer] != domain - {peer} for peer in domain
    ):
        if active_clos:
            # The active endpoints establish the fabric family. HT additionally
            # needs a complete Mesh domain; LL checks its own peer mappings.
            return "mesh_clos", {
                "local_id": local_id,
                "mesh_ht_layout_error": "Mesh HT cannot verify a complete active Mesh domain from the driver topology",
            }
        raise ValueError("driver topology does not show a complete NPU Mesh domain")
    evidence = {"local_id": local_id, "mesh_domain": sorted(domain)}
    if active_clos:
        return "mesh_clos", evidence
    if len(domain) == 4 and pcie and not device_roce and mte_peer_edges.keys() == neighbors[local_id]:
        return "mesh_pcie", evidence
    raise ValueError("driver topology does not establish a supported Mesh/PCIe or Mesh/Clos route")


def _root_fabric(root, topology, physical, previous=None):
    local_id, endpoints, mesh_instance = _rank_ports(root, physical)
    if previous is not None and previous["local_id"] != local_id:
        raise ValueError(f"default and SDK RootInfo disagree on local_id ({previous['local_id']} vs {local_id})")
    known_peers = previous["mesh_peers"] if previous is not None else frozenset()
    return _driver_fabric(local_id, endpoints, topology, known_peers, mesh_instance=mesh_instance)


def classify_root(root, topology, physical):
    return _root_fabric(root, topology, physical)[0]


def _default_graph_evidence(root, topo, physical):
    """Keep identity and known links from a graph that only lists edge endpoints."""
    local_id, endpoints, _ = _rank_ports(root, physical)
    required = {key[0] for key in endpoints} & {"MESH", "CLOS"}
    peers = set()
    for edge in topo["edge_list"]:
        a, b = edge.get("local_a"), edge.get("local_b")
        ports = edge.get("local_a_ports")
        if a is None or ("local_b" in edge and (b is None or str(a) == str(b))):
            raise ValueError("invalid driver topology edge")
        if not isinstance(ports, list) or not ports or not all(isinstance(port, str) and port for port in ports):
            raise ValueError("invalid driver topology ports")
        a, b = str(a), str(b) if b is not None else None
        if local_id not in (a, b) or not any("/" in port for port in ports):
            continue
        if edge.get("topo_type") == "CLOS" or b is None:
            required.add("CLOS")
        else:
            required.add("MESH")
            peers.add(b if local_id == a else a)
    return {"local_id": local_id, "mesh_peers": peers, "required": required}


def physical_device():
    from ._native import npu_api

    device = npu_api().current_device()
    runtime = ctypes.CDLL("libascendcl.so")
    physical = ctypes.c_int32()
    for name in ("aclrtGetPhyDevIdByUserDevId", "aclrtGetPhyDevIdByLogicDevId"):
        fn = getattr(runtime, name, None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
            fn.restype = ctypes.c_int32
            code = fn(device, ctypes.byref(physical))
            if code != 0:
                raise RuntimeError(f"{name} returned {code}")
            return physical.value
    raise RuntimeError("physical device mapping unavailable; specify machine_type explicitly")


def detect(rootinfo_path=None):
    return detect_physical(physical_device(), rootinfo_path)


def sdk_rootinfo(physical):
    """Query only this package's SHMEM in an isolated process, before bootstrap."""
    directory = Path(__file__).resolve().parent
    if not (directory / "_build_info.json").exists() and not (directory / ".libs").exists():
        from importlib.machinery import EXTENSION_SUFFIXES

        if not any((directory / ("_C" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
            return None  # Source checkout without a bundled SDK.
    query = subprocess.run(
        [sys.executable, "-I", "-B", str(directory / "_native.py"), "--rootinfo", str(physical)],
        capture_output=True,
        timeout=15,
    )
    if query.returncode == 69:  # EX_UNAVAILABLE: this SDK lacks the probe function.
        return None
    if query.returncode:
        detail = query.stderr[-1500:].decode("utf-8", "replace").strip()
        raise RuntimeError(f"SHMEM RootInfo probe for device {physical} failed ({query.returncode}): {detail}")
    raw = query.stdout
    if not raw or len(raw) > 16 * 1024 * 1024:
        raise ValueError("invalid SHMEM RootInfo size")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _classify_source(physical, document, directory=None, previous=None, *, supplement=False):
    root, root_hash = document
    topo_path = Path(root["topo_file_path"])
    if directory is not None:
        topo_path = directory / topo_path
    elif not topo_path.is_absolute():
        raise ValueError("SHMEM RootInfo must identify the absolute driver topology path")
    topo, topo_hash = read_json(topo_path)
    if supplement and not {"peer_list", "peer_count", "edge_count"}.intersection(topo):
        edges = topo.get("edge_list")
        if isinstance(edges, list) and not any(
            not isinstance(edge, dict) or {"position", "link_type", "protocols", "net_layer"}.intersection(edge)
            for edge in edges
        ):
            return None, _default_graph_evidence(root, topo, physical)
    kind, evidence = _root_fabric(root, topo, physical, previous)
    return {
        "machine_type": kind,
        "source": "rootinfo" if directory is not None else "shmem_sdk",
        "physical_device": physical,
        "rootinfo_version": root.get("version"),
        "topology_version": topo.get("version"),
        "rootinfo_sha256": root_hash,
        "topology_sha256": topo_hash,
        **evidence,
    }, None


def detect_physical(physical, rootinfo_path=None):
    """Select from this physical chip's RootInfo and driver graph, before bootstrap."""
    if isinstance(physical, bool) or not isinstance(physical, int) or not 0 <= physical < 2**32:
        raise ValueError("physical device must be an unsigned 32-bit chip ID")
    path = Path(rootinfo_path or "/etc/hccl_rootinfo.json")
    previous = None
    if path.exists():
        selection, previous = _classify_source(physical, read_json(path), path.parent, supplement=rootinfo_path is None)
        if selection is not None:
            return selection
        reason = f"{path} references a driver graph without a peer inventory or typed links"
    elif rootinfo_path is not None:
        raise ValueError(f"explicit rootinfo is missing: {path}")
    else:
        reason = f"default rootinfo is missing: {path}"

    try:
        generated = sdk_rootinfo(physical)
    except Exception as exc:
        raise RuntimeError(f"{reason}; SDK query failed: {exc}; specify machine_type explicitly") from exc
    if generated is None:
        raise ValueError(f"{reason}; SDK RootInfo query unavailable; specify machine_type explicitly")
    try:
        selection, _ = _classify_source(physical, generated, previous=previous)
        if previous is not None:
            kind = selection["machine_type"]
            if ("MESH" in previous["required"] and kind == "global_clos") or (
                "CLOS" in previous["required"] and kind in ("mesh_pcie", "mesh_only")
            ):
                raise ValueError(f"default and SDK topologies disagree on NPU fabrics ({kind})")
    except Exception as exc:
        raise ValueError(f"{reason}; SDK topology check failed: {exc}; specify machine_type explicitly") from exc
    return selection


def gather_records(group, record):
    """Exchange selection records using the caller's EP group."""
    from ._store import StoreGroup

    if isinstance(group, StoreGroup):
        return group.all_gather(record, "machine selection")
    import torch.distributed as dist

    if isinstance(group, dist.ProcessGroup):
        records = [None] * dist.get_world_size(group)
        dist.all_gather_object(records, record, group=group)
        return records
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is None or not isinstance(group, mpi.Comm):
        raise TypeError("machine selection requires an EP ProcessGroup or MPI communicator")
    return group.allgather(record)


def _mesh_ht_layout_error(records):
    """Compare HT's rank // 8 groups to the declared host-local Mesh domains."""
    selections = [record["selection"] for record in records]
    for rank, item in enumerate(selections):
        if item.get("mesh_ht_layout_error"):
            return f"EP rank {rank}: {item['mesh_ht_layout_error']}"
    if not any("mesh_domain" in item for item in selections):
        return None  # Explicit and legacy selections have no domain inventory.
    previous_domains = set()
    devices = set()
    group_domain = None
    for rank, (record, item) in enumerate(zip(records, selections)):
        if not record.get("host") or "mesh_domain" not in item:
            return f"Mesh HT cannot verify the physical Mesh domain of EP rank {rank}"
        host = record["host"]
        identities = {(host, "physical", item["physical_device"]), (host, "local", item["local_id"])}
        if devices & identities:
            return f"Mesh HT has a duplicate device at EP rank {rank}"
        devices.update(identities)
        domain = {(host, local_id) for local_id in item["mesh_domain"]}
        if rank % 8 == 0:
            if domain & previous_domains:
                return f"Mesh HT ranks in different groups of eight have overlapping Mesh domains at rank {rank}"
            previous_domains.update(domain)
            group_domain = domain
        elif domain != group_domain:
            return f"Mesh HT ranks {rank // 8 * 8} and {rank} are not in the same declared Mesh domain"
    return None


def select(machine_type="auto", group=None, rootinfo_path=None, *, ll_rdma_enabled=None):
    """Check one EP group's choice before allocation. A size hint only queries the family."""
    error, result, host = None, None, None
    try:
        machine_type = normalize_machine_type(machine_type)
        if machine_type not in KINDS:
            raise ValueError(f"machine_type must be one of {KINDS}")
        result = (
            detect(rootinfo_path) if machine_type == "auto" else {"machine_type": machine_type, "source": "explicit"}
        )
        if result["machine_type"] == "mesh_clos":
            if ll_rdma_enabled is not None:
                mode = os.environ.get("DEEPEP_LL_BACKEND", "mte")
                if mode not in ("mte", "rdma"):
                    raise ValueError("DEEPEP_LL_BACKEND must be mte or rdma")
                if mode == "rdma" and not ll_rdma_enabled:
                    raise ValueError("RDMA LL requested but this DeepEP build has no RDMA LL support")
                result["ll_backend"] = mode
            if group is not None and "mesh_domain" in result:
                from ._runtime import _host_boot_id

                host = _host_boot_id()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    record = {"selection": result, "error": error, "host": host}
    if group is not None:
        records = gather_records(group, record)
        failed = [(i, r["error"]) for i, r in enumerate(records) if r["error"]]
        if failed:
            raise RuntimeError(f"machine selection failed collectively: {failed}")
        if len({r["selection"]["machine_type"] for r in records}) != 1:
            raise ValueError("EP ranks selected different machine backends")
        if result["machine_type"] == "mesh_clos":
            if len({r["selection"].get("ll_backend") for r in records}) != 1:
                raise ValueError("EP ranks selected different Mesh LL backends")
            layout_error = _mesh_ht_layout_error(records)
            if layout_error:
                result["mesh_ht_layout_error"] = layout_error
    if error:
        raise RuntimeError(error)
    return result


class MachineSelector(type):
    """Select the topology implementation once before constructing a Buffer."""

    def __call__(cls, *args, **kwargs):
        native = sys.modules[cls.__module__].require_native(f"{cls.__name__}.__init__")
        options = dict(kwargs)
        machine_type = options.pop("machine_type", "auto")
        rootinfo = options.pop("rootinfo_path", None)
        group = args[0] if args else options.get("group")
        if group is None:
            group = options.get("comm")
        # The target's explicit-rank MPI path has no ProcessGroup. Native
        # SHMEM bootstrap remains responsible for its collective configuration.
        # Accept transport only for legacy keyword-call compatibility. Ignore
        # every value (including None and conflicting defaults); machine_type
        # alone determines the engine. Do not forward it to the Mesh+Clos constructor
        # or include it in rank consensus, even if only one rank supplies it.
        options.pop("transport", None)
        rdma_enabled = getattr(native, "low_latency_rdma_enabled", False) if cls.__name__ == "ElasticBuffer" else None
        selection = select(machine_type, group, rootinfo, ll_rdma_enabled=rdma_enabled)
        with LOCK:
            transport = _TRANSPORT_BY_MACHINE.get(selection["machine_type"])
            if transport is not None:
                from .backends.global_clos import buffer_class

                if transport == "mte":
                    from .backends.mesh_pcie import buffer_class as card_class, prepare

                    prepare(group, options, selection)
                    implementation = card_class(cls.__name__)
                else:
                    implementation = buffer_class(cls.__name__)
                # Explicit internal values override legacy environment defaults.
                options["transport"] = transport
                result = implementation(*args, **options)
            else:
                # The constructor's compatibility wrapper handles both naming
                # styles; selection does not reinterpret values or defaults.
                result = super().__call__(*args, **options)
        result.machine_type = selection["machine_type"]
        result.machine_selection = selection
        return result

    @property
    def __signature__(cls):
        signature = inspect.signature(cls.__init__)
        return signature.replace(parameters=list(signature.parameters.values())[1:])

    def __instancecheck__(cls, instance):
        for name in ("deep_ep.backends.direct.api", "deep_ep.backends.global_clos", "deep_ep.backends.mesh_pcie"):
            module = sys.modules.get(name)
            if module is not None and type(instance) is module.buffer_class(cls.__name__):
                return True
        return super().__instancecheck__(instance)


class HandleSelector(type):
    def __instancecheck__(cls, instance):
        module = sys.modules.get("deep_ep.backends.direct.elastic")
        if module is not None and isinstance(instance, module.EPHandle):
            return True
        return super().__instancecheck__(instance)
