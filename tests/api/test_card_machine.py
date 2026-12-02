"""MESH_PCIE classification and public V1/V2 constructor policy (CPU only)."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deep_ep import _machine


def card_topology():
    # Deliberately nonconsecutive IDs: never derive the Mesh domain via rank//4.
    nodes = ["2", "5", "9", "14"]
    root = {
        "rank_list": [
            {
                "device_id": 3,
                "local_id": "5",
                "level_list": [
                    {
                        "net_type": "TOPO_FILE_DESC",
                        "rank_addr_list": [{"addr_type": "EID", "addr": "10" * 16, "ports": ["0/4"]}],
                    },
                    {
                        "net_type": "CLOS",
                        "rank_addr_list": [{"addr_type": "IPV4", "addr": "192.0.2.1", "ports": ["d2h"]}],
                    },
                ],
            }
        ],
    }
    edges = [
        {"local_a": a, "local_b": b, "local_a_ports": ["0/4"], "local_b_ports": ["0/5"]}
        for index, a in enumerate(nodes)
        for b in nodes[index + 1 :]
    ]
    edges.append({"local_a": "5", "local_a_ports": ["d2h"], "topo_type": "CLOS"})
    return root, {"edge_list": edges}


def test_explicit_legacy_card_graph_requires_transport_evidence(monkeypatch, tmp_path):
    root, topo = card_topology()
    topo_path, root_path = tmp_path / "topo.json", tmp_path / "root.json"
    topo_path.write_text(json.dumps(topo))
    root["topo_file_path"] = str(topo_path)
    root_path.write_text(json.dumps(root))
    monkeypatch.setattr(_machine, "physical_device", lambda: 3)
    monkeypatch.setattr(_machine, "sdk_rootinfo", lambda _: pytest.fail("explicit file must be authoritative"))
    with pytest.raises(ValueError, match="machine_type"):
        _machine.detect(root_path)


@pytest.fixture
def card(monkeypatch):
    pytest.importorskip("torch")
    from deep_ep.backends import mesh_pcie as _card_adapter

    monkeypatch.setattr(_card_adapter, "host_identity", lambda: "one-host")
    monkeypatch.setattr(_card_adapter, "gather_records", lambda _, record: [record, copy.deepcopy(record)])
    return _card_adapter


@pytest.mark.parametrize(
    "value", ["9bb60993-7841-4082-a37b-f9ce989ddab9\n", "", "bad", "00000000-0000-0000-0000-000000000000"]
)
def test_host_identity_requires_valid_boot_id(monkeypatch, value):
    pytest.importorskip("torch")
    from deep_ep.backends import mesh_pcie as _card_adapter

    monkeypatch.setattr(Path, "read_text", lambda _: value)
    if value.startswith("9bb6"):
        assert _card_adapter.host_identity() == value.strip()
    else:
        with pytest.raises(ValueError):
            _card_adapter.host_identity()


def test_card_preflight_does_not_change_constructor_options(card):
    options = {"udma_schedule": "peer", "num_bytes": 123456}
    card.prepare(object(), options)
    assert options == {"udma_schedule": "peer", "num_bytes": 123456}


def test_incompatible_schedule_rejected_collectively(card):
    with pytest.raises(RuntimeError, match="preflight failed collectively"):
        card.prepare(object(), {"udma_schedule": "token"})


def test_card_requires_same_host_and_group(card, monkeypatch):
    with pytest.raises(ValueError, match="requires an EP"):
        card.prepare(None, {})
    monkeypatch.setattr(card, "gather_records", lambda _, record: [record, {"host": "another-host", "error": None}])
    with pytest.raises(ValueError, match="same host"):
        card.prepare(object(), {})
    monkeypatch.setattr(card, "gather_records", lambda _, record: [record, {"host": None, "error": "boot ID missing"}])
    with pytest.raises(RuntimeError, match="boot ID missing"):
        card.prepare(object(), {})


@pytest.mark.parametrize(
    "change,expected",
    [
        ({}, None),
        ({"host": "other-os"}, "same host"),
        ({"mesh_instance": "second-mesh"}, "same driver topology and Mesh instance"),
        ({"topology_sha256": "b" * 64}, "same driver topology and Mesh instance"),
        ({"physical_device": 2}, "duplicate physical devices or local IDs"),
        ({"local_id": "9"}, "duplicate physical devices or local IDs"),
        ({"mte_peers": ["5"]}, "rank 1 has no active UB_MEM link to local IDs"),
        ({"mte_peer_edges": {"5": [7], "9": [99]}}, "no common active UB_MEM edge"),
    ],
)
def test_mesh_only_preflight_checks_all_directed_peer_links(card, monkeypatch, change, expected):
    selection = {
        "machine_type": "mesh_only",
        "physical_device": 0,
        "local_id": "5",
        "mte_peers": ["9", "14", "27"],
        "mte_peer_edges": {"9": [3], "14": [6, 7], "27": [10]},
        "mesh_instance": "sp_4",
        "topology_sha256": "a" * 64,
    }

    def gather(_, record):
        peer = copy.deepcopy(record)
        peer["mesh"].update(physical_device=1, local_id="14", mte_peers=["5", "9"], mte_peer_edges={"5": [7], "9": [8]})
        if "host" in change:
            peer["host"] = change["host"]
        else:
            peer["mesh"].update(change)
        other = copy.deepcopy(record)
        other["mesh"].update(
            physical_device=2, local_id="9", mte_peers=["5", "14"], mte_peer_edges={"5": [3], "14": [8]}
        )
        return [record, peer, other]

    monkeypatch.setattr(card, "gather_records", gather)
    if expected:
        with pytest.raises(ValueError, match=expected):
            card.prepare(object(), {}, selection)
    else:
        card.prepare(object(), {}, selection)


def test_mesh_only_missing_local_evidence_is_reported_collectively(card, monkeypatch):
    records = []

    def gather(_, record):
        records.append(record)
        return [record]

    monkeypatch.setattr(card, "gather_records", gather)
    with pytest.raises(RuntimeError, match="preflight failed collectively.*mte_peers"):
        card.prepare(object(), {}, {"machine_type": "mesh_only", "physical_device": 0, "local_id": "5"})
    assert len(records) == 1


@pytest.mark.parametrize("kind", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("backend", ["mesh_pcie", "mesh_only"])
@pytest.mark.parametrize("fault", [None, "local", "remote", "query", "old_library"])
def test_public_card_construction_checks_before_device_barrier(kind, backend, fault, card, monkeypatch):
    pytest.importorskip("torch")
    import deep_ep
    from deep_ep import buffer as legacy
    from deep_ep.buffers import elastic as public_elastic
    from deep_ep.backends.direct import buffer as source_v1, elastic as source_v2

    calls = []
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)

    class Native:
        def __init__(self, *args):
            assert args[3] == "mte"
            calls.append("native_init")

        def mte_mapping_errors(self):
            calls.append("mapping")
            if fault == "old_library":
                raise AttributeError("mte_mapping_errors unavailable")
            if fault == "query":
                raise RuntimeError("query unavailable")
            return ["peer 1 workspace unmapped"] if fault == "local" else []

        def abort_initialization(self):
            calls.append("abort")
            if fault == "old_library":
                raise AttributeError("abort_initialization unavailable")

        def num_device_aiv(self):
            return 64

    selection = {"machine_type": backend, "source": "rootinfo"}
    if backend == "mesh_only":
        selection.update(
            physical_device=0,
            local_id="5",
            mte_peers=["9"],
            mte_peer_edges={"9": [7]},
            mesh_instance="sp_4",
            topology_sha256="a" * 64,
        )
    monkeypatch.setattr(_machine, "select", lambda *args, **kw: selection)
    monkeypatch.setattr(legacy, "require_native", lambda _: None)
    monkeypatch.setattr(public_elastic, "require_native", lambda _: None)
    monkeypatch.setattr(source_v1, "_is_capturing", lambda: False)
    for module in (source_v1, source_v2):
        monkeypatch.setattr(module, "get_native_class", lambda _: Native)
        monkeypatch.setattr(module, "_prepare_shmem_bootstrap", lambda *args, **kwargs: ([], "test"))
        monkeypatch.setattr(module, "get_global_comm_stream", lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(source_v2, "_validate_group_consensus", lambda *args: None)
    monkeypatch.setattr(source_v2.ElasticBuffer, "barrier", lambda *args, **kw: calls.append("device_barrier"))

    def gather(_, record):
        if isinstance(record, list):
            return [record, ["peer 0 workspace unmapped"] if fault == "remote" else []]
        peer = copy.deepcopy(record)
        if "mesh" in peer:
            peer["mesh"].update(physical_device=1, local_id="9", mte_peers=["5"], mte_peer_edges={"5": [7]})
        return [record, peer]

    monkeypatch.setattr(card, "gather_records", gather)
    public = getattr(deep_ep, kind)
    kwargs = {"machine_type": "auto" if backend == "mesh_only" else backend, "num_bytes": 128 * 1024 * 1024}
    if fault:
        with pytest.raises(RuntimeError, match="mapping check failed collectively"):
            public(group, **kwargs)
        assert calls == ["native_init", "mapping", "abort"]
    else:
        result = public(group, **kwargs)
        assert isinstance(result, public) and result.machine_type == backend
        assert result.transport == "mte"
        assert calls == ["native_init", "mapping"] + (["device_barrier"] if kind == "ElasticBuffer" else [])
        # The CPU double has no device resources to release.
        result._destroyed = True


@pytest.mark.parametrize("backend", ["mesh_pcie", "mesh_only"])
def test_v2_card_hint_uses_direct_layout(monkeypatch, backend):
    pytest.importorskip("torch")
    from deep_ep.buffers import elastic
    from deep_ep.backends.direct import api as _clos_adapter

    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    monkeypatch.setattr(_clos_adapter.ElasticBuffer, "get_buffer_size_hint", lambda *args: 123456)
    monkeypatch.setattr(_machine, "detect", lambda _: {"machine_type": backend, "source": "rootinfo"})
    machine_type = "auto" if backend == "mesh_only" else backend
    assert elastic.ElasticBuffer.get_buffer_size_hint(None, 129, 6144, 8, machine_type=machine_type) == 123456
