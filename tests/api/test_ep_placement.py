"""Check the host placement of an EP group before constructing a Buffer."""

import sys

import pytest

from deep_ep import _machine


@pytest.fixture
def ep_group(monkeypatch):
    def configure(hosts, locations=None):
        group = object()
        monkeypatch.setattr(_machine, "host_identity", lambda: hosts[0])

        def gather(actual_group, record):
            assert actual_group is group
            if isinstance(record, tuple):
                if record[1] is not None:
                    return [record] * len(hosts)
                assert record == (locations[0], None)
                return [(location, None) for location in locations]
            assert record["host"] == hosts[0]
            return [{**record, "host": host} for host in hosts]

        monkeypatch.setattr(_machine, "gather_records", gather)
        return group

    return configure


@pytest.mark.parametrize("kind", ["mesh_clos", "global_clos", "mesh_pcie"])
@pytest.mark.parametrize("automatic", [False, True])
def test_single_host_preserves_selection(monkeypatch, ep_group, kind, automatic):
    group = ep_group("A" * 8)
    monkeypatch.setattr(_machine, "pod_location", lambda _: pytest.fail("unexpected single-host SPOD query"))
    local = {"machine_type": kind, "source": "rootinfo", "physical_device": 5}
    monkeypatch.setattr(
        _machine, "_detect_local", lambda _: (local, None) if automatic else pytest.fail("unexpected detection")
    )
    expected = local if automatic else {"machine_type": kind, "source": "explicit"}
    assert _machine.select("auto" if automatic else kind, group) == expected


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize(
    "hosts,counts",
    [("AB", [1, 1]), ("AAAABBBB", [4, 4]), ("AB" * 4, [4, 4]), ("A" * 8 + "B" * 8, [8, 8]), ("AABC", [2, 1, 1])],
)
def test_cross_host_mesh_pcie_is_rejected(monkeypatch, ep_group, automatic, hosts, counts):
    group = ep_group(hosts)
    monkeypatch.setattr(
        _machine, "_detect_local", lambda _: ({"machine_type": "mesh_pcie", "source": "rootinfo"}, None)
    )
    with pytest.raises(ValueError, match="cross-host EP") as error:
        _machine.select("auto" if automatic else "mesh_pcie", group)
    assert f"ranks_per_host={counts}" in str(error.value)


@pytest.mark.parametrize("api_name", ["Buffer", "ElasticBuffer"])
def test_cross_host_mesh_pcie_fails_before_backend_construction(monkeypatch, ep_group, api_name):
    import deep_ep
    from deep_ep import buffer as legacy
    from deep_ep.backends import global_clos, mesh_pcie
    from deep_ep.buffers import elastic

    def unexpected(*args, **kwargs):
        pytest.fail("attempted backend construction for a cross-host EP group")

    monkeypatch.setattr(legacy, "require_native", lambda _: None)
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    monkeypatch.setattr(global_clos, "buffer_class", unexpected)
    monkeypatch.setattr(mesh_pcie, "prepare", unexpected)
    public = getattr(deep_ep, api_name)
    monkeypatch.setattr(public.__bases__[0], "__init__", unexpected)
    with pytest.raises(ValueError, match="cross-host EP"):
        public(ep_group("AAAABBBB"), machine_type="mesh_pcie")


@pytest.mark.parametrize("mode,board", [("auto", 0x03), ("auto", 0x07), ("mesh_clos", None), ("pod", None)])
def test_cross_host_pod_uses_mesh_elastic_buffer(monkeypatch, ep_group, mode, board):
    import deep_ep

    # The Mesh instances follow EP subgroup order, not the numerical order of their IDs.
    locations = [(6, server) for server in (17, 2, 93, 8) for _ in range(8)]
    group = ep_group("D" * 8 + "A" * 8 + "C" * 8 + "B" * 8, locations)
    probes, calls = [], []

    def detect(_):
        if mode != "auto":
            pytest.fail("explicit backend triggered auto detection")
        probes.append("detect")
        return {"machine_type": "mesh_clos", "source": "dcmi_board_rule", "physical_device": 5, "board": board}, 2

    public = deep_ep.ElasticBuffer
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "_detect_local", detect)
    monkeypatch.setattr(_machine, "physical_device", lambda: probes.append("physical_device") or 7)
    monkeypatch.setattr(_machine, "_board_and_logical", lambda _: pytest.fail("unexpected extra board query"))
    monkeypatch.setattr(
        _machine, "pod_location", lambda physical, *, logical=None: probes.append((physical, logical)) or locations[0]
    )
    monkeypatch.setattr(public.__bases__[0], "__init__", lambda self, *args, **kw: calls.append((args, kw)))
    buffer = public(group, machine_type=mode)
    assert calls == [((group,), {})]
    assert probes == (["detect", (5, 2)] if mode == "auto" else ["physical_device", (7, None)])
    assert buffer.machine_type == "mesh_clos"


@pytest.mark.parametrize(
    "board,locations,reason",
    [
        (0x03, [(4, 91)] * 8 + [(7, 3)] * 8, "super_pod_id"),
        (0x03, [(4, 91), (4, 3)] * 8, "server_index"),
        (0x03, [(4, 91)] * 8 + [(4, 3)] * 8 + [(4, 91)] * 8, "server_index"),
        (0x44, [(4, 91)] * 8 + [(4, 3)] * 8, "Pod board"),
    ],
)
def test_cross_host_pod_rejects_incompatible_placement(monkeypatch, ep_group, board, locations, reason):
    group = ep_group([server for _, server in locations], locations)
    local = {"machine_type": "mesh_clos", "source": "rootinfo", "physical_device": 3, "board": board}
    monkeypatch.setattr(_machine, "_detect_local", lambda _: (local, 0))
    monkeypatch.setattr(
        _machine,
        "pod_location",
        lambda _, *, logical: locations[0] if board == 0x03 and logical == 0 else pytest.fail("queried SPOD"),
    )
    with pytest.raises(ValueError, match=f"cross-host EP.*{reason}"):
        _machine.select("auto", group)


@pytest.mark.parametrize("api_name", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("hosts", ["AAAABBBB", "AABC"])
def test_cross_host_global_clos_constructs_udma_backend(monkeypatch, ep_group, api_name, hosts):
    import deep_ep
    from deep_ep.backends import global_clos

    public = getattr(deep_ep, api_name)
    group = ep_group(hosts)
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(
        _machine, "_detect_local", lambda _: ({"machine_type": "global_clos", "source": "rootinfo"}, None)
    )

    class Backend:
        def __init__(self, *args, **kwargs):
            assert args == (group,)
            assert kwargs == {"transport": "udma"}

    def buffer_class(name):
        assert name == api_name
        return Backend

    monkeypatch.setattr(global_clos, "buffer_class", buffer_class)
    buffer = public(group)
    assert isinstance(buffer, Backend)
    assert buffer.machine_type == "global_clos"


def test_host_query_error_is_exchanged(monkeypatch):
    def failed():
        raise OSError("boot ID unavailable")

    def gather(group, record):
        assert "boot ID unavailable" in record["error"]
        return [record]

    monkeypatch.setattr(_machine, "host_identity", failed)
    monkeypatch.setattr(_machine, "gather_records", gather)
    with pytest.raises(RuntimeError, match="collectively.*boot ID unavailable"):
        _machine.select("mesh_clos", object())


def test_explicit_rank_world_without_ep_group_keeps_upstream_init(monkeypatch):
    import deep_ep
    from deep_ep.buffers import elastic

    calls = []
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "host_identity", lambda: pytest.fail("unexpected host lookup"))
    monkeypatch.setattr(_machine, "gather_records", lambda *_: pytest.fail("unexpected EP collective"))
    monkeypatch.setattr(deep_ep.ElasticBuffer.__bases__[0], "__init__", lambda self, **kw: calls.append(kw))
    buffer = deep_ep.ElasticBuffer(rank=0, world_size=8, machine_type="mesh_clos")
    assert calls == [{"rank": 0, "world_size": 8}]
    assert buffer.machine_selection == {"machine_type": "mesh_clos", "source": "explicit"}


def test_v1_keyword_mpi_comm_uses_the_same_host_check(monkeypatch, ep_group):
    import deep_ep
    from deep_ep import buffer as legacy

    monkeypatch.setattr(legacy, "require_native", lambda _: None)

    class CustomBuffer(deep_ep.Buffer):
        __module__ = legacy.__name__

    monkeypatch.setattr(_machine, "pod_location", lambda _: pytest.fail("V1 queried SPOD"))
    for api in (deep_ep.Buffer, CustomBuffer):
        with pytest.raises(ValueError, match="cross-host EP.*V1"):
            api(None, comm=ep_group("AB"), machine_type="mesh_clos")
