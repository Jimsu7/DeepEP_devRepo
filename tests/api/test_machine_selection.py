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

import pytest
from deep_ep import _machine
from deep_ep._compat import keyword_aliases


def topology(kind="clos"):
    levels = [{"net_type": "CLOS", "rank_addr_list": [{"addr_type": "EID", "addr": "00" * 16, "ports": ["0/0"]}]}]
    edges = [{"local_a": str(i), "local_a_ports": ["0/0"], "topo_type": "CLOS"} for i in range(16)]
    if kind == "mesh_clos":
        levels.append(dict(levels[0], net_type="MESH"))
        edges.append({"local_a": "8", "local_b": "9", "local_a_ports": ["0/1"]})
    root = {"rank_list": [{"device_id": 0, "local_id": 8, "level_list": levels}]}
    return root, {"edge_list": edges}


def test_clos_sixteen_does_not_assume_eight_card_servers():
    root, topo = topology()
    assert _machine.classify_root(root, topo, 0) == "global_clos"
    assert _machine.classify_root(*topology("mesh_clos"), 0) == "mesh_and_clos"
    root["rank_list"][0]["level_list"][0]["net_type"] = "TOPO_FILE_DESC"
    assert _machine.classify_root(root, topo, 0) == "global_clos"


@pytest.mark.parametrize("fault", ["device", "duplicate", "empty", "eid", "mismatch", "pcie"])
def test_incomplete_or_ambiguous_evidence_is_rejected(fault):
    root, topo = topology()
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


def test_driver_timeout_is_not_retried(monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        raise subprocess.TimeoutExpired(args[0], 5)

    monkeypatch.setattr(_machine.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        _machine.board_id(0)
    assert len(calls) == 1 and calls[0]["timeout"] == 5


def test_explicit_missing_rootinfo_does_not_use_known_board(monkeypatch, tmp_path):
    monkeypatch.setattr(_machine, "physical_device", lambda: 0)
    monkeypatch.setattr(_machine, "board_id", lambda _: 0x46)
    # Explicit absent files are errors, never silently replaced by board guesses.
    with pytest.raises(RuntimeError, match="explicit rootinfo"):
        _machine.select("auto", rootinfo_path=tmp_path / "absent")


@pytest.fixture
def default_rootinfo(monkeypatch, tmp_path):
    path = tmp_path / "hccl_rootinfo.json"
    monkeypatch.setattr(_machine, "Path", lambda value: path if value == "/etc/hccl_rootinfo.json" else Path(value))
    monkeypatch.setattr(_machine, "sdk_rootinfo", lambda _: None)
    return path


@pytest.mark.parametrize(
    "board,expected",
    [
        (0x03, "mesh_clos"),
        (0x07, "mesh_clos"),
        (0x46, "global_clos"),
        (0x48, "global_clos"),
        (0x6C, "mesh_pcie"),
    ],
)
def test_missing_default_rootinfo_uses_board_rule(monkeypatch, default_rootinfo, board, expected):
    queries = []
    monkeypatch.setattr(_machine, "board_id", lambda physical: queries.append(physical) or board)
    assert _machine.detect_physical(13) == {
        "machine_type": expected,
        "source": "dcmi_board_rule",
        "physical_device": 13,
        "board": board,
    }
    assert queries == [13]


@pytest.mark.parametrize("board", [0x2D, 0x44, 0x68, 0xFF])
def test_missing_default_rootinfo_rejects_unsupported_board(monkeypatch, default_rootinfo, board):
    monkeypatch.setattr(_machine, "board_id", lambda _: board)
    with pytest.raises(ValueError, match="no validated rule"):
        _machine.detect_physical(0)


def test_ubx_board_alone_cannot_disambiguate_legacy_mesh_clos_rootinfo(monkeypatch, tmp_path):
    root, topo = topology("mesh_clos")
    root_path = write_topology(tmp_path, root, topo)
    monkeypatch.setattr(_machine, "board_id", lambda _: 0x44)
    with pytest.raises(ValueError, match="specify machine_type"):
        _machine.detect_physical(0, root_path)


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
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("SDK and driver evidence is sufficient"))
    calls = []
    monkeypatch.setattr(ElasticBuffer.__base__, "__init__", lambda self, group, **opts: calls.append(opts))
    instance = ElasticBuffer(None)
    assert instance.machine_type == "mesh_clos" and calls == [{}]
    assert instance.machine_selection["source"] == "shmem_sdk"
    assert instance.machine_selection["mesh_ht_layout_error"]
    assert "DEEPEP_LL_BACKEND" not in os.environ


@pytest.mark.parametrize("invalid", [False, True])
def test_existing_default_rootinfo_never_falls_back_to_board(monkeypatch, default_rootinfo, invalid):
    source = write_clos_files(default_rootinfo.parent)
    default_rootinfo.write_bytes(b"invalid JSON" if invalid else source.read_bytes())
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("file must take precedence"))
    if invalid:
        with pytest.raises(json.JSONDecodeError):
            _machine.detect_physical(0)
    else:
        assert _machine.detect_physical(0)["source"] == "rootinfo"


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("board", [0x46, 0x48])
def test_public_auto_without_rootinfo_selects_clos_udma(monkeypatch, default_rootinfo, api, board):
    import deep_ep

    entry = getattr(deep_ep, api)
    monkeypatch.setattr(sys.modules[entry.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "physical_device", lambda: 13)
    monkeypatch.setattr(_machine, "board_id", lambda _: board)
    calls = []

    class Backend:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    monkeypatch.setitem(sys.modules, "deep_ep.backends.global_clos", SimpleNamespace(buffer_class=lambda _: Backend))
    instance = entry(None)
    assert instance.machine_type == "global_clos"
    assert instance.machine_selection["source"] == "dcmi_board_rule"
    assert instance.machine_selection["board"] == board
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
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("unexpected driver query"))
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
    return write_topology(tmp_path, *topology())


def driver_v2_topology(kind):
    # Physical device 0 maps to local_id 9, which occurs on either side of a link.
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
            if a == 9 or b == 9:
                ports.update(a_ports if a == 9 else b_ports)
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
    root = {"version": "2.0", "rank_count": 1, "rank_list": [{"device_id": 0, "local_id": 9, "level_list": [level]}]}
    return root, topo


@pytest.mark.parametrize("kind", ["mesh_pcie", "mesh_clos", "global_clos"])
def test_driver_v2_topology_selects_without_board_query(monkeypatch, tmp_path, kind):
    root_path = write_topology(tmp_path, *driver_v2_topology(kind))
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("complete evidence needs no board query"))
    selection = _machine.detect_physical(0, root_path)
    assert selection["machine_type"] == kind and selection["source"] == "rootinfo"


@pytest.mark.parametrize("fault", ["asymmetric_mesh", "inactive_mesh_port"])
def test_active_mesh_and_clos_on_asymmetric_graph_selects_without_board(monkeypatch, tmp_path, fault):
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
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("structural detection must not read a board"))
    result = _machine.detect_physical(0, root_path)
    assert result["machine_type"] == "mesh_clos" and "board" not in result
    assert result["mesh_ht_layout_error"] and "mesh_domain" not in result


def test_ubx_compatibility_requires_an_active_npu_clos_endpoint(monkeypatch, tmp_path):
    root, topo = driver_v2_topology("mesh_clos")
    level = root["rank_list"][0]["level_list"][0]
    # Host RoCE and PCIe egress edges remain in the driver graph.
    level["rank_addr_list"] = [endpoint for endpoint in level["rank_addr_list"] if endpoint["ports"] != ["1/0"]]
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("host RoCE cannot establish NPU Clos"))
    with pytest.raises(ValueError):
        _machine.detect_physical(0, write_topology(tmp_path, root, topo))


@pytest.mark.parametrize("explicit_fabrics", [False, True])
def test_overlapping_mesh_and_clos_ports_need_independent_endpoint_evidence(monkeypatch, tmp_path, explicit_fabrics):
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
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("a board ID cannot distinguish two endpoints"))
    if explicit_fabrics:
        assert _machine.detect_physical(0, root_path)["machine_type"] == "mesh_clos"
    else:
        with pytest.raises(ValueError):
            _machine.detect_physical(0, root_path)


def test_one_descriptor_eid_cannot_prove_both_fabrics(monkeypatch, tmp_path):
    root, topo = driver_v2_topology("mesh_clos")
    level = root["rank_list"][0]["level_list"][0]
    # SHMEM classifies the complete port list of each endpoint. This EID cannot
    # stand in for separate Mesh and Clos endpoints, even with disjoint port names.
    clos_endpoint = next(endpoint for endpoint in level["rank_addr_list"] if endpoint["ports"] == ["1/0"])
    clos_endpoint["ports"].append("0/2")
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("an ambiguous EID cannot validate a fabric"))
    with pytest.raises(ValueError):
        _machine.detect_physical(0, write_topology(tmp_path, root, topo))


@pytest.mark.parametrize(
    "fault",
    [
        "count",
        "one_mesh_link_missing",
        "pcie_evidence_missing",
        "device_roce",
        "no_peer_memory",
        "unbound_eid",
        "net_type",
    ],
)
def test_partial_or_conflicting_driver_v2_evidence_never_uses_board(monkeypatch, tmp_path, fault):
    root, topo = driver_v2_topology("mesh_pcie")
    if fault == "count":
        topo["edge_count"] += 1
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
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("contradictory data must not use a board rule"))
    with pytest.raises(ValueError):
        _machine.detect_physical(0, write_topology(tmp_path, root, topo))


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
