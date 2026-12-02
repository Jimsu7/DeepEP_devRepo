"""Backend selection and keyword translation, without loading an NPU runtime."""

import copy
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from deep_ep import _machine
from deep_ep._compat import keyword_aliases


def test_clos_sixteen_does_not_assume_eight_card_servers():
    root, topo = driver_v2_topology("global_clos", nodes=list(range(16)))
    assert _machine.classify_root(root, topo, 0) == "global_clos"
    assert _machine.classify_root(*driver_v2_topology("mesh_clos"), 0) == "mesh_clos"
    root["rank_list"][0]["level_list"][0]["net_type"] = "TOPO_FILE_DESC"
    assert _machine.classify_root(root, topo, 0) == "global_clos"


@pytest.mark.parametrize("fault", ["device", "duplicate", "empty", "eid", "mismatch", "pcie"])
def test_incomplete_or_ambiguous_evidence_is_rejected(fault):
    root, topo = driver_v2_topology("global_clos", nodes=list(range(16)))
    rank = root["rank_list"][0]
    if fault == "device":
        rank["device_id"] = 4
    elif fault == "duplicate":
        root["rank_list"].append(copy.deepcopy(rank))
    elif fault == "empty":
        rank["level_list"] = []
    elif fault == "eid":
        rank["level_list"][0]["rank_addr_list"][0]["addr"] = "invalid"
    elif fault == "mismatch":
        rank["level_list"][0]["net_type"] = "MESH"
    else:
        topo["edge_list"] = [{"local_a": "8", "local_a_ports": ["PCIe"]}]
    with pytest.raises(ValueError):
        _machine.classify_root(root, topo, 0)


def test_override_needs_no_runtime_or_rootinfo(monkeypatch):
    monkeypatch.setattr(_machine, "detect", lambda _: pytest.fail("unexpected detection"))
    assert _machine.select("global_clos")["source"] == "explicit"
    assert _machine.select("mesh_clos")["source"] == "explicit"


@pytest.mark.parametrize("old,new", [("pod", "mesh_clos"), ("clos_only", "global_clos"), ("card_4pmesh", "mesh_pcie")])
def test_legacy_machine_names_are_input_only_aliases(monkeypatch, old, new):
    monkeypatch.setattr(_machine, "detect", lambda _: pytest.fail("explicit alias must not probe"))
    assert _machine.select(old) == _machine.select(new) == {"machine_type": new, "source": "explicit"}
    assert old not in _machine.KINDS


def test_direct_is_implementation_not_machine_type():
    with pytest.raises(RuntimeError, match="machine_type must be one of"):
        _machine.select("direct")


def test_consensus_rejects_mixed_backends_and_local_errors(monkeypatch):
    pytest.importorskip("torch.distributed")

    class Group:
        def allgather(self, record):
            return [record, {"selection": {"machine_type": "global_clos"}, "error": None}]

    monkeypatch.setitem(sys.modules, "mpi4py.MPI", SimpleNamespace(Comm=Group))
    with pytest.raises(ValueError, match="different"):
        _machine.select("mesh_clos", Group())
    monkeypatch.setattr(_machine, "detect", lambda _: (_ for _ in ()).throw(ValueError("bad topology")))
    with pytest.raises(RuntimeError, match="collectively"):
        _machine.select("auto", Group())


def test_torch_process_group_uses_object_collective(monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    group = dist.ProcessGroup(0, 1)
    assert hasattr(group, "allgather")  # The real type that exposed the MPI misclassification.
    calls = []

    def gather(output, record, *, group):
        calls.append(group)
        output[:] = [record]

    monkeypatch.setattr(dist, "get_world_size", lambda actual: 1 if actual is group else pytest.fail("wrong group"))
    monkeypatch.setattr(dist, "all_gather_object", gather)
    assert _machine.select("global_clos", group)["machine_type"] == "global_clos"
    assert calls == [group]


def test_unrelated_allgather_object_is_rejected(monkeypatch):
    pytest.importorskip("torch.distributed")
    monkeypatch.delitem(sys.modules, "mpi4py.MPI", raising=False)

    class NotACommunicator:
        def allgather(self, record):
            pytest.fail("must not call an unrelated allgather method")

    with pytest.raises(TypeError, match="ProcessGroup or MPI"):
        _machine.select("mesh_clos", NotACommunicator())
    assert "mpi4py.MPI" not in sys.modules


@pytest.fixture
def default_rootinfo(monkeypatch, tmp_path):
    path = tmp_path / "hccl_rootinfo.json"
    monkeypatch.setattr(_machine, "Path", lambda value: path if value == "/etc/hccl_rootinfo.json" else Path(value))
    monkeypatch.setattr(_machine, "sdk_rootinfo", lambda _: pytest.fail("unexpected SDK probe"))
    return path


def write_legacy_default(path, kind, *, partial=False):
    root, topo = driver_v2_topology(kind)
    edges = [
        {k: v for k, v in edge.items() if k in {"local_a", "local_b", "local_a_ports", "local_b_ports", "topo_type"}}
        for edge in topo["edge_list"]
    ]
    if partial:
        edges.pop(0)
    graph = path.parent / "legacy_driver.json"
    graph.write_text(json.dumps({"edge_list": edges}), encoding="utf-8")
    root["topo_file_path"] = str(graph)
    path.write_text(json.dumps(root), encoding="utf-8")
    return root


def sdk_response(directory, kind, *, physical=0, nodes=None):
    root, topo = driver_v2_topology(kind, nodes=nodes)
    root["rank_list"][0]["device_id"] = physical
    graph = directory / "sdk_driver.json"
    graph.write_text(json.dumps(topo), encoding="utf-8")
    root["topo_file_path"] = str(graph)
    return root, "sdk-root-hash"


def test_missing_default_and_sdk_requires_explicit_selection(monkeypatch, default_rootinfo):
    query = Mock(return_value=None)
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    with pytest.raises(ValueError, match="machine_type"):
        _machine.detect_physical(13)
    query.assert_called_once_with(13)


@pytest.mark.parametrize(
    "legacy,partial,actual",
    [
        ("global_clos", False, "global_clos"),
        ("mesh_clos", False, "mesh_clos"),
        ("mesh_pcie", False, "mesh_pcie"),
        ("mesh_pcie", True, "mesh_pcie"),
        ("mesh_pcie", False, "mesh_clos"),  # The same four Mesh peers also have an independent Clos fabric.
    ],
)
def test_weak_default_uses_sdk_evidence(monkeypatch, default_rootinfo, legacy, partial, actual):
    write_legacy_default(default_rootinfo, legacy, partial=partial)
    nodes = [2, 5, 9, 14] if legacy == "mesh_pcie" else None
    query = Mock(return_value=sdk_response(default_rootinfo.parent, actual, nodes=nodes))
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    result = _machine.detect_physical(0)
    assert (result["machine_type"], result["source"], result["rootinfo_sha256"]) == (
        actual,
        "shmem_sdk",
        "sdk-root-hash",
    )
    assert result["local_id"] == "9"
    assert ("mesh_domain" in result) == (actual != "global_clos")
    query.assert_called_once_with(0)


@pytest.mark.parametrize("edges", [[], [{"local_a": 9, "local_a_ports": ["d2h"], "topo_type": "CLOS"}]])
def test_default_legacy_graph_without_npu_links_can_use_sdk(monkeypatch, default_rootinfo, edges):
    root, _ = driver_v2_topology("mesh_clos")
    default_rootinfo.write_bytes(write_topology(default_rootinfo.parent, root, {"edge_list": edges}).read_bytes())
    query = Mock(return_value=sdk_response(default_rootinfo.parent, "mesh_clos"))
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    result = _machine.detect_physical(0)
    assert (result["machine_type"], result["source"]) == ("mesh_clos", "shmem_sdk")
    query.assert_called_once_with(0)


@pytest.mark.parametrize(
    "fault", ["unavailable", "still_weak", "different_fabric", "different_chip", "different_local_id"]
)
def test_weak_default_rejects_unresolved_or_conflicting_sdk(monkeypatch, default_rootinfo, fault):
    old = write_legacy_default(default_rootinfo, "mesh_clos")
    if fault == "unavailable":
        data = None
    elif fault == "still_weak":
        data = (old, "old-root-hash")
    else:
        kind = "global_clos" if fault == "different_fabric" else "mesh_clos"
        data = sdk_response(default_rootinfo.parent, kind, physical=1 if fault == "different_chip" else 0)
        if fault == "different_local_id":
            old["rank_list"][0]["local_id"] = 2
            default_rootinfo.write_text(json.dumps(old), encoding="utf-8")
    query = Mock(return_value=data)
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    with pytest.raises(ValueError, match="specify machine_type"):
        _machine.detect_physical(0)
    query.assert_called_once_with(0)


def test_explicit_weak_rootinfo_never_queries_sdk(default_rootinfo):
    write_legacy_default(default_rootinfo, "mesh_clos")
    with pytest.raises(ValueError, match="machine_type"):
        _machine.detect_physical(0, default_rootinfo)


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_version_labels_do_not_change_incomplete_graph_policy(monkeypatch, default_rootinfo, explicit):
    root, _ = driver_v2_topology("global_clos")
    root["version"] = "2.1"
    graph = {"version": "2.0", "edge_list": [{"local_a": 9, "local_a_ports": ["1/0"], "topo_type": "CLOS"}]}
    default_rootinfo.write_bytes(write_topology(default_rootinfo.parent, root, graph).read_bytes())
    if explicit:
        with pytest.raises(ValueError, match="machine_type"):
            _machine.detect_physical(0, default_rootinfo)
        return

    sdk_root, sdk_graph = driver_v2_topology("global_clos")
    del sdk_root["version"]
    sdk_graph["version"] = "2.1"
    sdk_dir = default_rootinfo.parent / "sdk"
    sdk_dir.mkdir()
    write_topology(sdk_dir, sdk_root, sdk_graph)
    query = Mock(return_value=(sdk_root, "sdk-root-hash"))
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    result = _machine.detect_physical(0)
    assert (result["machine_type"], result["source"]) == ("global_clos", "shmem_sdk")
    assert (result["rootinfo_version"], result["topology_version"]) == (None, "2.1")
    query.assert_called_once_with(0)


def test_sdk_must_preserve_known_mesh_neighbors(monkeypatch, default_rootinfo):
    write_legacy_default(default_rootinfo, "mesh_pcie")
    root, digest = sdk_response(default_rootinfo.parent, "mesh_pcie")
    graph = Path(root["topo_file_path"])
    topo = json.loads(graph.read_text(encoding="utf-8"))
    # Both sources describe four mutually connected peers, including the same local NPU.
    # The SDK points one of its three peer links at a different NPU.
    for peer in topo["peer_list"]:
        if peer["local_id"] == 14:
            peer["local_id"] = 23
    for edge in topo["edge_list"]:
        for end in ("local_a", "local_b"):
            if edge.get(end) == 14:
                edge[end] = 23
    graph.write_text(json.dumps(topo), encoding="utf-8")
    assert _machine.classify_root(root, topo, 0) == "mesh_pcie"
    query = Mock(return_value=(root, digest))
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    with pytest.raises(ValueError, match="machine_type"):
        _machine.detect_physical(0)
    query.assert_called_once_with(0)


def test_ubx_selects_mesh_family_without_changing_ll_communication(monkeypatch, default_rootinfo):
    from deep_ep import ElasticBuffer

    monkeypatch.delenv("DEEPEP_LL_BACKEND", raising=False)
    monkeypatch.setattr(sys.modules[ElasticBuffer.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "physical_device", lambda: 0)
    root, topo = driver_v2_topology("mesh_clos")
    topo["edge_list"].pop(0)
    topo["edge_count"] -= 1
    graph = default_rootinfo.parent / "topology.json"
    graph.write_text(json.dumps(topo), encoding="utf-8")
    root["topo_file_path"] = str(graph)
    monkeypatch.setattr(_machine, "sdk_rootinfo", lambda physical: (root, "sdk-root-hash"))
    calls = []
    monkeypatch.setattr(ElasticBuffer.__base__, "__init__", lambda self, group, **opts: calls.append(opts))
    instance = ElasticBuffer(None)
    assert instance.machine_type == "mesh_clos" and calls == [{}]
    assert instance.machine_selection["source"] == "shmem_sdk"
    assert instance.machine_selection["mesh_ht_layout_error"]
    assert "DEEPEP_LL_BACKEND" not in os.environ


def test_valid_v2_default_never_queries_sdk(default_rootinfo):
    source = write_clos_files(default_rootinfo.parent)
    default_rootinfo.write_bytes(source.read_bytes())
    result = _machine.detect_physical(0)
    assert (result["machine_type"], result["source"]) == ("global_clos", "rootinfo")


@pytest.mark.parametrize("root_version,graph_version", [(None, None), ("2.1", "2.0"), ("2.0", "2.1")])
def test_complete_default_graph_selected_independently_of_version(default_rootinfo, root_version, graph_version):
    root, graph = driver_v2_topology("mesh_pcie")
    for document, label in ((root, root_version), (graph, graph_version)):
        if label is None:
            del document["version"]
        else:
            document["version"] = label
    default_rootinfo.write_bytes(write_topology(default_rootinfo.parent, root, graph).read_bytes())
    result = _machine.detect_physical(0)
    assert (result["machine_type"], result["source"]) == ("mesh_pcie", "rootinfo")
    assert (result["rootinfo_version"], result["topology_version"]) == (root_version, graph_version)


@pytest.mark.parametrize("fault", ["invalid_json", "conflicting_declarations"])
def test_invalid_v2_default_never_queries_sdk(default_rootinfo, fault):
    if fault == "invalid_json":
        default_rootinfo.write_bytes(b"invalid JSON")
    else:
        root, topo = driver_v2_topology("global_clos", nodes=list(range(16)))
        root["rank_list"][0]["level_list"][0]["net_type"] = "MESH"
        default_rootinfo.write_bytes(write_topology(default_rootinfo.parent, root, topo).read_bytes())
    with pytest.raises(ValueError):
        _machine.detect_physical(0)


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
def test_public_auto_without_rootinfo_selects_clos_udma(monkeypatch, default_rootinfo, api):
    import deep_ep

    entry = getattr(deep_ep, api)
    monkeypatch.setattr(sys.modules[entry.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "physical_device", lambda: 13)
    query = Mock(return_value=sdk_response(default_rootinfo.parent, "global_clos", physical=13))
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    calls = []

    class Backend:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    monkeypatch.setitem(sys.modules, "deep_ep.backends.global_clos", SimpleNamespace(buffer_class=lambda _: Backend))
    instance = entry(None)
    assert instance.machine_type == "global_clos"
    assert instance.machine_selection["source"] == "shmem_sdk"
    query.assert_called_once_with(13)
    assert calls == [((None,), {"transport": "udma"})]


def test_aliases_preserve_defaults_and_reject_conflicts():
    def original(a=20, *, flag=False):
        return a, flag

    call = keyword_aliases(original, {"num_sms": "a", "num_aiv": "a"})
    assert call(num_sms=32) == (32, False)
    assert call(32, num_aiv=32, flag=True) == (32, True)
    with pytest.raises(TypeError, match="conflicting"):
        call(a=20, num_sms=32)
    with pytest.raises(TypeError, match="conflicting"):
        call(num_sms=32, num_aiv=64)
    with pytest.raises(TypeError, match="unexpected"):
        call(unknown=True)
    assert inspect.signature(call) == inspect.signature(original)


def test_backend_is_selected_once_and_constructor_defaults_are_preserved(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "require_native", lambda _: None, raising=False)
    calls = []
    monkeypatch.setattr(
        _machine, "select", lambda *args, **kw: calls.append((args, kw)) or {"machine_type": "mesh_clos"}
    )

    class ElasticBuffer(metaclass=_machine.MachineSelector):
        from deep_ep._compat import public_keywords

        def __init__(self, group, num_device_timeout_secs=7):
            self.timeout = num_device_timeout_secs

        __init__ = public_keywords(__init__, {"num_gpu_timeout_secs": "num_device_timeout_secs"})

        def operation(self):
            return self.timeout

    instance = ElasticBuffer(None, num_gpu_timeout_secs=9)
    assert instance.operation() == instance.operation() == 9
    assert len(calls) == 1
    assert instance.machine_type == "mesh_clos"
    monkeypatch.setitem(
        sys.modules, "deep_ep.backends.direct.api", SimpleNamespace(buffer_class=lambda _: ElasticBuffer)
    )
    assert isinstance(instance, ElasticBuffer)


def test_operation_aliases_do_not_inspect_signatures_on_each_call(monkeypatch):
    from deep_ep import _compat

    call = keyword_aliases(lambda a=32: a, {"num_sms": "a"})
    monkeypatch.setattr(_compat.inspect, "signature", lambda _: pytest.fail("hot-path reflection"))
    assert call(a=64) == 64
    assert call(num_sms=32) == 32


def test_runtime_detection_delegates_to_physical_probe(monkeypatch):
    calls, selection = [], {"machine_type": "global_clos"}
    monkeypatch.setattr(_machine, "physical_device", lambda: 13)

    def probe(physical, rootinfo):
        calls.append((physical, rootinfo))
        return selection

    monkeypatch.setattr(_machine, "detect_physical", probe)
    assert _machine.detect("current.json") is selection
    assert calls == [(13, "current.json")]


@pytest.mark.parametrize("physical", [-1, 2**32, True, "0", None])
def test_physical_probe_rejects_invalid_ids_before_queries(monkeypatch, physical):
    monkeypatch.setattr(_machine, "sdk_rootinfo", lambda _: pytest.fail("unexpected SDK probe"))
    with pytest.raises(ValueError, match="physical device"):
        _machine.detect_physical(physical)


def machine_script():
    path = Path(__file__).resolve().parents[2] / "scripts/check_machine.py"
    spec = importlib.util.spec_from_file_location("machine_check_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_topology(tmp_path, root, topo):
    topo_path, root_path = tmp_path / "topo.json", tmp_path / "root.json"
    topo_path.write_text(json.dumps(topo), encoding="utf-8")
    root["topo_file_path"] = str(topo_path)
    root_path.write_text(json.dumps(root), encoding="utf-8")
    return root_path


def write_clos_files(tmp_path):
    return write_topology(tmp_path, *driver_v2_topology("global_clos"))


def driver_v2_topology(kind, *, nodes=None, local_id=9):
    # The current node can occur on either side of a link.
    if nodes is None:
        nodes = [2, 5, 9, 14] if kind == "mesh_pcie" else [2, 5, 9, 14, 16, 18, 22, 29]
    mesh, clos = kind != "global_clos", kind != "mesh_pcie"
    edges = []
    ports = set()
    if mesh:
        for a, b in combinations(nodes, 2):
            a_ports, b_ports = [f"0/{b}"], [f"0/{a}"]
            edges.append(
                dict(
                    position="DEVICE",
                    link_type="PEER2PEER",
                    topo_type="1DMESH",
                    protocols=["UB_CTP", "UB_MEM"],
                    local_a=a,
                    local_a_ports=a_ports,
                    local_b=b,
                    local_b_ports=b_ports,
                )
            )
            if local_id in (a, b):
                ports.update(a_ports if a == local_id else b_ports)
    for node in nodes:
        egress = dict(link_type="PEER2NET", topo_type="CLOS", local_a=node)
        edges.append(dict(egress, position="DEVICE", protocols=["PCIE"], local_a_ports=["d2h"]))
        edges.append(dict(egress, position="HOST", protocols=["ROCE"], local_a_ports=["d2h"]))
        if clos:
            edges.append(dict(egress, position="DEVICE", protocols=["UB_CTP"], local_a_ports=["1/0"]))
    if clos:
        ports.add("1/0")
    for edge in edges:
        edge.update(net_layer=0, topo_instance_id=0)
    topo = {
        "version": "2.0",
        "peer_count": len(nodes),
        "peer_list": [{"local_id": node} for node in nodes],
        "edge_count": len(edges),
        "edge_list": edges,
    }
    endpoints = [
        {"ports": [port], "addr_type": "EID", "addr": f"{i:032x}", "plane_id": "plane_0"}
        for i, port in enumerate(sorted(ports), 1)
    ]
    level = {"net_layer": 0, "net_instance_id": "unknown", "net_type": "TOPO_FILE_DESC", "rank_addr_list": endpoints}
    rank = {"device_id": 0, "local_id": local_id, "level_list": [level]}
    root = {"version": "2.0", "rank_count": 1, "rank_list": [rank]}
    return root, topo


def ub_scaleout_topology(*, full_mesh=False):
    # SDK layer layout: per-server Mesh and a separate superpod Clos, or a
    # Mesh shared by two servers. Both may advertise a cluster-wide UBoE IP.
    local_id = 11 if full_mesh else 3
    root, topo = driver_v2_topology("mesh_clos", nodes=range(16 if full_mesh else 8), local_id=local_id)
    rank = root["rank_list"][0]
    rank["device_id"] = 3
    levels = rank["level_list"]
    mesh = levels[0]
    mesh["net_instance_id"] = "sp_42" if full_mesh else "sp_42_srv_0"
    endpoints = mesh["rank_addr_list"]
    clos_eid = next(item for item in endpoints if item["ports"] == ["1/0"])
    endpoints.remove(clos_eid)
    if not full_mesh:
        clos_eid["plane_id"] = "plane_clos_1"
        levels.append(dict(net_layer=1, net_type="CLOS", net_instance_id="sp_42", rank_addr_list=[clos_eid]))
    ip = dict(addr_type="IPV4", addr="192.0.2.1", plane_id="plane_uboe", ports=["1/8"])
    levels.append(dict(net_layer=2, net_type="CLOS", net_instance_id="cluster", rank_addr_list=[ip]))

    edges = []
    for edge in topo["edge_list"]:
        if edge["link_type"] == "PEER2PEER" or edge["position"] == "HOST":
            edges.append(edge)
        elif not full_mesh and edge["protocols"] == ["UB_CTP"]:
            edges.append(dict(edge, net_layer=1))
            # The scale-out port in the driver need not be the SDK's IP port.
            edges.append(dict(edge, net_layer=2, topo_type="", protocols=["UB_TP"], local_a_ports=["0/8"]))
    topo.update(edge_count=len(edges), edge_list=edges)
    return root, topo


@pytest.mark.parametrize("addr_type,addr", [("IPV4", "192.0.2.1"), ("IPV6", "2001:db8::1")])
def test_uboe_keeps_independent_mesh_and_ub_clos_evidence(tmp_path, addr_type, addr):
    root, topo = ub_scaleout_topology()
    levels = root["rank_list"][0]["level_list"]
    levels[-1]["rank_addr_list"][0].update(addr_type=addr_type, addr=addr)
    result = _machine.detect_physical(3, write_topology(tmp_path, root, topo))
    assert (result["machine_type"], result["source"]) == ("mesh_clos", "rootinfo")
    del levels[1]  # The scale-out IP cannot stand in for the missing Clos EID.
    with pytest.raises(ValueError):
        _machine.classify_root(root, topo, 3)


@pytest.mark.parametrize("changed", [{"addr": "invalid"}, {"addr_type": "IPV6"}, {"plane_id": "unrelated"}])
def test_invalid_uboe_endpoint_is_rejected(changed):
    root, topo = ub_scaleout_topology()
    root["rank_list"][0]["level_list"][-1]["rank_addr_list"][0].update(changed)
    with pytest.raises(ValueError):
        _machine.classify_root(root, topo, 3)


@pytest.mark.parametrize("full_mesh,conflict", [(False, False), (True, False), (True, True)])
def test_uboe_can_supplement_a_default_graph(monkeypatch, default_rootinfo, full_mesh, conflict):
    root, topo = ub_scaleout_topology(full_mesh=full_mesh)
    local_id = root["rank_list"][0]["local_id"]
    simple = {"edge_list": [dict(local_a=local_id, local_b=5, local_a_ports=["0/5"], topo_type="1DMESH")]}
    if conflict:
        simple["edge_list"].append(dict(local_a=local_id, local_a_ports=["1/0"], topo_type="CLOS"))
    default_rootinfo.write_bytes(write_topology(default_rootinfo.parent, copy.deepcopy(root), simple).read_bytes())
    sdk_dir = default_rootinfo.parent / "sdk"
    sdk_dir.mkdir()
    write_topology(sdk_dir, root, topo)
    query = Mock(return_value=(root, "sdk-root-hash"))
    monkeypatch.setattr(_machine, "sdk_rootinfo", query)
    if conflict:
        with pytest.raises(ValueError, match="disagree"):
            _machine.detect_physical(3)
    else:
        result = _machine.detect_physical(3)
        assert (result["machine_type"], result["source"]) == ("mesh_only" if full_mesh else "mesh_clos", "shmem_sdk")
    query.assert_called_once_with(3)


def test_shared_mesh_reports_only_active_memory_peers(tmp_path):
    root, topo = ub_scaleout_topology(full_mesh=True)
    mesh_eids = root["rank_list"][0]["level_list"][0]["rank_addr_list"]
    mesh_eids.remove(next(eid for eid in mesh_eids if eid["ports"] == ["0/1"]))
    for edge in topo["edge_list"]:
        if {edge["local_a"], edge.get("local_b")} == {2, 11}:
            edge["protocols"] = ["UB_CTP"]
    result = _machine.detect_physical(3, write_topology(tmp_path, root, topo))
    assert (result["machine_type"], result["source"], result["local_id"]) == ("mesh_only", "rootinfo", "11")
    assert set(result["mte_peers"]) == {str(i) for i in range(16) if i not in (1, 2, 11)}


def test_shared_mesh_without_memory_peers_is_rejected():
    root, topo = ub_scaleout_topology(full_mesh=True)
    for edge in topo["edge_list"]:
        if edge["link_type"] == "PEER2PEER":
            edge["protocols"] = ["UB_CTP"]
    with pytest.raises(ValueError):
        _machine.classify_root(root, topo, 3)


@pytest.mark.parametrize("instance", [None, "", " Unknown "])
def test_shared_mesh_requires_a_known_instance(instance):
    root, topo = ub_scaleout_topology(full_mesh=True)
    root["rank_list"][0]["level_list"][0]["net_instance_id"] = instance
    with pytest.raises(ValueError):
        _machine.classify_root(root, topo, 3)


def test_without_uboe_address_mesh_peers_are_still_usable():
    root, topo = ub_scaleout_topology(full_mesh=True)
    root["rank_list"][0]["level_list"].pop()  # SDK omits an unconfigured scale-out layer.
    assert _machine.classify_root(root, topo, 3) == "mesh_only"


@pytest.mark.parametrize("kind", ["mesh_pcie", "mesh_clos", "global_clos"])
def test_driver_v2_topology_selects_from_file(tmp_path, kind):
    root_path = write_topology(tmp_path, *driver_v2_topology(kind))
    selection = _machine.detect_physical(0, root_path)
    assert selection["machine_type"] == kind and selection["source"] == "rootinfo"


@pytest.mark.parametrize("fault", ["asymmetric_mesh", "inactive_mesh_port"])
def test_active_mesh_and_clos_on_asymmetric_graph_selects_without_ht(tmp_path, fault):
    root, topo = driver_v2_topology("mesh_clos")
    if fault == "asymmetric_mesh":
        # The inventory is complete, but two peers other than this rank have no direct link.
        topo["edge_list"].pop(0)
        topo["edge_count"] -= 1
    else:
        # This card has an unused mesh link; all advertised active EIDs still map to real ports.
        level = root["rank_list"][0]["level_list"][0]
        level["rank_addr_list"] = [endpoint for endpoint in level["rank_addr_list"] if endpoint["ports"] != ["0/2"]]
    # Real UBX SHMEM can append an XML-derived host RoCE endpoint alongside the UB descriptors.
    root["rank_list"][0]["level_list"].append(
        {
            "net_layer": 3,
            "net_type": "CLOS",
            "rank_addr_list": [{"addr_type": "IPV4", "addr": "192.0.2.3", "ports": ["d2h"]}],
        }
    )
    root_path = write_topology(tmp_path, root, topo)
    result = _machine.detect_physical(0, root_path)
    assert result["machine_type"] == "mesh_clos"
    assert result["mesh_ht_layout_error"] and "mesh_domain" not in result


def test_ubx_compatibility_requires_an_active_npu_clos_endpoint(tmp_path):
    root, topo = driver_v2_topology("mesh_clos")
    level = root["rank_list"][0]["level_list"][0]
    # Host RoCE and PCIe egress edges remain in the driver graph.
    level["rank_addr_list"] = [endpoint for endpoint in level["rank_addr_list"] if endpoint["ports"] != ["1/0"]]
    with pytest.raises(ValueError):
        _machine.detect_physical(0, write_topology(tmp_path, root, topo))


@pytest.mark.parametrize("explicit_fabrics", [False, True])
def test_overlapping_mesh_and_clos_ports_need_independent_endpoint_evidence(tmp_path, explicit_fabrics):
    root, topo = driver_v2_topology("mesh_clos")
    for edge in topo["edge_list"]:
        if edge["local_a"] == 9 and edge["local_a_ports"] == ["1/0"]:
            edge["local_a_ports"] = ["0/2"]  # Already used by a Mesh edge at this device.
    levels = root["rank_list"][0]["level_list"]
    level = levels[0]
    level["rank_addr_list"] = [endpoint for endpoint in level["rank_addr_list"] if endpoint["ports"] != ["1/0"]]
    if explicit_fabrics:
        level["net_type"] = "MESH"
        levels.append(
            {
                "net_layer": 0,
                "net_type": "CLOS",
                "rank_addr_list": [
                    {"addr_type": "EID", "addr": "ab" * 16, "ports": ["0/2"], "plane_id": "plane_clos_0"}
                ],
            }
        )
    root_path = write_topology(tmp_path, root, topo)
    if explicit_fabrics:
        assert _machine.detect_physical(0, root_path)["machine_type"] == "mesh_clos"
    else:
        with pytest.raises(ValueError):
            _machine.detect_physical(0, root_path)


def test_one_descriptor_eid_cannot_prove_both_fabrics(tmp_path):
    root, topo = driver_v2_topology("mesh_clos")
    level = root["rank_list"][0]["level_list"][0]
    # SHMEM classifies the complete port list of each endpoint. This EID cannot
    # stand in for separate Mesh and Clos endpoints, even with disjoint port names.
    clos_endpoint = next(endpoint for endpoint in level["rank_addr_list"] if endpoint["ports"] == ["1/0"])
    clos_endpoint["ports"].append("0/2")
    with pytest.raises(ValueError):
        _machine.detect_physical(0, write_topology(tmp_path, root, topo))


@pytest.mark.parametrize(
    "fault",
    [
        "count",
        "missing_edge_count",
        "one_mesh_link_missing",
        "pcie_evidence_missing",
        "device_roce",
        "no_peer_memory",
        "unbound_eid",
        "net_type",
    ],
)
def test_partial_or_conflicting_driver_v2_default_never_queries_sdk(default_rootinfo, fault):
    root, topo = driver_v2_topology("mesh_pcie")
    if fault == "count":
        topo["version"] = "2.1"
        topo["edge_count"] += 1
    elif fault == "missing_edge_count":
        del topo["version"]
        del topo["edge_count"]
    elif fault == "one_mesh_link_missing":
        topo["edge_list"].pop(0)
        topo["edge_count"] -= 1
    elif fault == "pcie_evidence_missing":
        topo["edge_list"] = [edge for edge in topo["edge_list"] if "PCIE" not in edge["protocols"]]
        topo["edge_count"] = len(topo["edge_list"])
    elif fault == "device_roce":
        for edge in topo["edge_list"]:
            if edge["position"] == "HOST":
                edge["position"] = "DEVICE"
    elif fault == "no_peer_memory":
        for edge in topo["edge_list"]:
            if edge["link_type"] == "PEER2PEER":
                edge["protocols"].remove("UB_MEM")
    elif fault == "unbound_eid":
        # Globally valid port string, occurring only on the opposite ends of this card's edges.
        for endpoint in root["rank_list"][0]["level_list"][0]["rank_addr_list"]:
            endpoint["ports"] = ["0/9"]
    else:
        root["rank_list"][0]["level_list"][0]["net_type"] = "CLOS"
    source = write_topology(default_rootinfo.parent, root, topo)
    default_rootinfo.write_bytes(source.read_bytes())
    with pytest.raises(ValueError):
        _machine.detect_physical(0)


@pytest.mark.parametrize("expected,code", [("global_clos", 0), ("mesh_clos", 1), ("mesh_pcie", 1)])
def test_machine_cli_checks_expectation_without_overriding(tmp_path, expected, code):
    script = machine_script()
    root_path, output = write_clos_files(tmp_path), tmp_path / "report.json"
    assert (
        script.main(
            [
                "--implementation",
                "source",
                "--physical-device",
                "0",
                "--rootinfo",
                str(root_path),
                "--expect",
                expected,
                "--json",
                str(output),
            ]
        )
        == code
    )
    report = json.loads(output.read_text())
    assert report["passed"] is (code == 0)
    assert report["results"][0]["selection"]["machine_type"] == "global_clos"
    assert report["results"][0]["selection"]["source"] == "rootinfo"
    assert len(report["selector"]["sha256"]) == 64


def test_machine_cli_installed_path_does_not_import_package(monkeypatch, tmp_path):
    script = machine_script()
    package = tmp_path / "deep_ep"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('package must not execute')\n")
    (package / "_machine.py").write_bytes(Path(_machine.__file__).read_bytes())
    monkeypatch.syspath_prepend(str(tmp_path))
    root_path, output = write_clos_files(tmp_path), tmp_path / "report.json"
    assert script.main(["--physical-devices", "0", "--rootinfo", str(root_path), "--json", str(output)]) == 0
    report = json.loads(output.read_text())
    assert Path(report["selector"]["path"]) == package / "_machine.py"
    assert report["implementation"] == "installed"


def test_machine_cli_has_no_framework_runtime_or_shmem_import(tmp_path):
    root = Path(__file__).resolve().parents[2]
    root_path = write_clos_files(tmp_path)
    code = """
import ctypes, importlib.abc, runpy, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('torch', 'torch_npu', 'deep_ep', 'ascend_deepep'):
            raise AssertionError('unexpected package import: ' + name)
sys.meta_path.insert(0, Block())
def forbidden(*args, **kwargs):
    raise AssertionError('unexpected dynamic library load')
ctypes.CDLL = forbidden
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            code,
            str(root / "scripts/check_machine.py"),
            "--implementation",
            "source",
            "--physical-devices",
            "0",
            "--rootinfo",
            str(root_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MACHINE_CHECK_PASSED" in result.stdout


def test_machine_cli_preserves_missing_evidence_and_checks_all_devices(tmp_path):
    script = machine_script()
    root_path, output = write_clos_files(tmp_path), tmp_path / "report.json"
    assert (
        script.main(
            [
                "--implementation",
                "source",
                "--physical-devices",
                "1",
                "0",
                "--rootinfo",
                str(root_path),
                "--json",
                str(output),
            ]
        )
        == 1
    )
    records = json.loads(output.read_text())["results"]
    assert records[0]["selection"] is None and records[0]["error"]
    assert records[1]["passed"]


def test_machine_cli_rejects_mixed_machines(monkeypatch, tmp_path):
    script, output = machine_script(), tmp_path / "report.json"
    selector = SimpleNamespace(
        detect_physical=lambda device, _: {
            "physical_device": device,
            "machine_type": "mesh_clos" if device else "global_clos",
            "source": "stub",
        }
    )
    monkeypatch.setattr(script, "load_selector", lambda _: (selector, {"path": "CPU stub"}))
    assert script.main(["--physical-devices", "0", "1", "--json", str(output)]) == 1
    report = json.loads(output.read_text())
    assert not report["passed"] and "disagree" in report["errors"][0]


def test_machine_cli_does_not_overwrite_report(monkeypatch, tmp_path):
    script, output = machine_script(), tmp_path / "report.json"
    output.write_text("previous evidence")
    monkeypatch.setattr(script, "load_selector", lambda _: pytest.fail("must reject before querying"))
    with pytest.raises(SystemExit) as error:
        script.main(["--physical-devices", "0", "--json", str(output)])
    assert error.value.code == 2
    assert output.read_text() == "previous evidence"
