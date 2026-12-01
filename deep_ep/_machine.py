"""Select a Buffer backend once, before SHMEM configuration or allocation.

Match RootInfo endpoints to the driver's link inventory. SHMEM validates the
usable routes. Physical device IDs are independent of EP ranks.
"""

import ctypes
import hashlib
import json
import inspect
import os
import subprocess
from pathlib import Path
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
_TRANSPORT_BY_MACHINE = {"global_clos": "udma", "mesh_pcie": "mte"}
# A legacy graph can constrain the family even when it lacks the protocols
# needed to select a backend. Only an independent SDK result may complete it.
_LEGACY_CANDIDATES = {
    "mesh_and_clos": ("mesh_clos",),
    "mesh4": ("mesh_pcie", "mesh_clos"),
    "partial_mesh": ("mesh_pcie", "mesh_clos"),
    "partial_clos": ("global_clos", "mesh_clos"),
    "unresolved": ("global_clos", "mesh_clos", "mesh_pcie"),
}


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
    for level in levels:
        if level.get("net_type") not in ("MESH", "CLOS", "TOPO_FILE_DESC"):
            raise ValueError("unsupported rootinfo network type")
        for endpoint in level["rank_addr_list"]:
            # Card rootinfo can also describe a host NIC with an IP/d2h port.
            # It is not evidence of an NPU Clos link or MTE reachability.
            if endpoint.get("ports") == ["d2h"]:
                continue
            addr = endpoint.get("addr", "")
            if endpoint.get("addr_type") != "EID" or len(addr) != 32 or len(bytes.fromhex(addr)) != 16:
                raise ValueError("rootinfo endpoint must contain a 128-bit EID")
            ports = endpoint.get("ports")
            if not isinstance(ports, list) or not ports or not all(isinstance(p, str) and p for p in ports):
                raise ValueError("rootinfo endpoint has no ports")
            kind = level["net_type"]
            key = (kind, None if kind == "TOPO_FILE_DESC" else level.get("net_layer"))
            endpoints_by_level.setdefault(key, {}).setdefault(addr.lower(), set()).update(ports)
    if not endpoints_by_level:
        raise ValueError("rootinfo has no usable NPU endpoint records")
    return local_id, endpoints_by_level


def _legacy_fabric(local_id, declarations, topology):
    edges = topology.get("edge_list")
    if not isinstance(edges, list):
        raise ValueError("legacy topology requires an edge_list")
    neighbors = {}
    clos = False
    for edge in edges:
        if not isinstance(edge, dict) or edge.get("local_a") is None:
            raise ValueError("invalid legacy topology edge")
        a = str(edge["local_a"])
        b = str(edge["local_b"]) if "local_b" in edge else None
        if "local_b" in edge and (edge["local_b"] is None or a == b):
            raise ValueError("invalid legacy topology peer")
        ports = edge.get("local_a_ports")
        if not isinstance(ports, list) or not ports or not all(isinstance(port, str) and port for port in ports):
            raise ValueError("invalid legacy topology ports")
        if not any("/" in port for port in ports):
            continue  # Host links cannot establish an NPU fabric.
        if b is not None and edge.get("topo_type") != "CLOS":
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
        elif local_id in (a, b):
            clos = True

    local_peers = neighbors.get(local_id, set())
    mesh = bool(local_peers)
    evidence = {"local_id": local_id}
    if mesh:
        evidence["legacy_mesh_peers"] = local_peers
    declared_mesh = "MESH" in declarations
    declared_clos = "CLOS" in declarations
    if not mesh and not clos:
        # The old inventory can omit this chip's NPU links. A declared fabric
        # still rules out backends that do not have it.
        if declared_mesh:
            return ("mesh_and_clos" if declared_clos else "partial_mesh"), evidence
        return ("partial_clos" if declared_clos else "unresolved"), evidence
    descriptor = "TOPO_FILE_DESC" in declarations
    if (
        (declared_mesh and not mesh)
        or (declared_clos and not clos)
        or (not descriptor and (mesh != declared_mesh or clos != declared_clos))
    ):
        raise ValueError("rootinfo and topology disagree about current-device fabrics")
    if clos:
        return ("mesh_and_clos" if mesh else "global_clos"), evidence
    domain = {local_id} | local_peers
    if len(domain) == 4 and all(neighbors.get(node) == domain - {node} for node in domain):
        return "mesh4", evidence
    return "partial_mesh", evidence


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


def _driver_fabric(local_id, endpoints_by_level, topology, known_mesh_peers):
    """Match active EIDs to device links in a complete HCCL v2 driver inventory."""
    peers = {str(peer["local_id"]) for peer in topology.get("peer_list", [])}
    edges = topology.get("edge_list", [])
    if (
        topology.get("version") != "2.0"
        or local_id not in peers
        or len(peers) != len(topology["peer_list"])
        or len(peers) != topology.get("peer_count")
        or len(edges) != topology.get("edge_count")
    ):
        raise ValueError("incomplete or unsupported driver topology inventory")

    neighbors = {peer: set() for peer in peers}
    active_neighbors = set()
    mesh_memory = set()
    mesh_instances = {peer: set() for peer in peers}
    # Some SHMEM products describe several fabrics in one TOPO_FILE_DESC.
    # Explicit MESH/CLOS declarations, however, belong to their own net_layer.
    link_ports = {}
    local_links = []
    active_clos = False
    pcie = device_roce = False
    for edge in edges:
        a, b, fabric = _driver_edge(edge, peers)
        if fabric is None:
            continue
        if fabric == "EGRESS":
            if local_id == a:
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
            local_links.append((key, ports, b if a == local_id else a, "UB_MEM" in edge["protocols"]))

    if missing := known_mesh_peers - neighbors[local_id]:
        raise ValueError(
            f"SDK driver topology disagrees with known Mesh neighbors at local_id {local_id}: {sorted(missing)}"
        )
    active = _active_link_ports(endpoints_by_level, link_ports)
    for key, ports, peer, memory in local_links:
        fabric = key[0]
        if not (active.get(key, set()) | active.get((fabric, None), set())).intersection(ports):
            continue
        if fabric == "CLOS":
            active_clos = True
        else:
            active_neighbors.add(peer)
            if memory:
                mesh_memory.add(peer)
    if not active_clos and any(fabric == "CLOS" for fabric, _ in link_ports):
        raise ValueError("no matching rootinfo EID port for driver CLOS links")
    if not neighbors[local_id] and active_clos:
        return "global_clos", {"local_id": local_id}
    if not active_neighbors:
        raise ValueError("no matching rootinfo EID port for driver MESH links")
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
    if len(domain) == 4 and pcie and not device_roce and mesh_memory == neighbors[local_id]:
        return "mesh_pcie", evidence
    raise ValueError("driver topology does not establish a supported Mesh/PCIe or Mesh/Clos route")


def _root_fabric(root, topology, physical, previous=None):
    local_id, endpoints = _rank_ports(root, physical)
    if previous is not None and previous["local_id"] != local_id:
        raise ValueError(f"default and SDK RootInfo disagree on local_id ({previous['local_id']} vs {local_id})")
    if {"version", "peer_count", "peer_list", "edge_count"}.intersection(topology) or any(
        {"position", "link_type", "protocols", "net_layer"}.intersection(e) for e in topology.get("edge_list", [])
    ):
        if root.get("version", "2.0") != "2.0":
            raise ValueError("unsupported rootinfo version for driver topology")
        known_peers = previous.get("legacy_mesh_peers", set()) if previous is not None else set()
        return _driver_fabric(local_id, endpoints, topology, known_peers)
    return _legacy_fabric(local_id, {kind for kind, _ in endpoints}, topology)


def classify_root(root, topology, physical):
    kind, _ = _root_fabric(root, topology, physical)
    if kind in ("partial_mesh", "partial_clos", "unresolved"):
        raise ValueError("incomplete NPU topology")
    return kind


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


def _classify_source(physical, document, directory=None, previous=None):
    root, root_hash = document
    topo_path = Path(root["topo_file_path"])
    if directory is not None:
        topo_path = directory / topo_path
    elif not topo_path.is_absolute():
        raise ValueError("SHMEM RootInfo must identify the absolute driver topology path")
    topo, topo_hash = read_json(topo_path)
    kind, evidence = _root_fabric(root, topo, physical, previous)
    return {
        "machine_type": kind,
        "source": "rootinfo" if directory is not None else "shmem_sdk",
        "physical_device": physical,
        "rootinfo_sha256": root_hash,
        "topology_sha256": topo_hash,
        **evidence,
    }


def detect_physical(physical, rootinfo_path=None):
    """Select from this physical chip's RootInfo and driver graph, before bootstrap."""
    if isinstance(physical, bool) or not isinstance(physical, int) or not 0 <= physical < 2**32:
        raise ValueError("physical device must be an unsigned 32-bit chip ID")
    path = Path(rootinfo_path or "/etc/hccl_rootinfo.json")
    previous = None
    if path.exists():
        previous = _classify_source(physical, read_json(path), path.parent)
        if previous["machine_type"] not in _LEGACY_CANDIDATES:
            return previous
        reason = f"{path} has a legacy {previous['machine_type']} graph without link protocol evidence"
        if rootinfo_path is not None:
            raise ValueError(f"{reason}; specify machine_type explicitly")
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
        selection = _classify_source(physical, generated, previous=previous)
        kind = selection["machine_type"]
        if kind in _LEGACY_CANDIDATES:
            raise ValueError(f"SDK driver graph is inconclusive ({kind})")
        if previous is not None and kind not in _LEGACY_CANDIDATES[previous["machine_type"]]:
            raise ValueError(
                f"default and SDK topologies disagree on NPU fabrics ({previous['machine_type']} vs {kind})"
            )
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
            if selection["machine_type"] in ("global_clos", "mesh_pcie"):
                from .backends.global_clos import buffer_class

                if selection["machine_type"] == "mesh_pcie":
                    from .backends.mesh_pcie import buffer_class as card_class, prepare

                    prepare(group, options)
                    implementation = card_class(cls.__name__)
                else:
                    implementation = buffer_class(cls.__name__)
                # Explicit internal values override legacy environment defaults.
                options["transport"] = _TRANSPORT_BY_MACHINE[selection["machine_type"]]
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
