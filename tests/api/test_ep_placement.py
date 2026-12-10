"""Check the host placement of an EP group before constructing a Buffer."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_ep import _machine


@pytest.fixture
def ep_group(monkeypatch):
    def configure(hosts):
        group = object()
        monkeypatch.setattr(_machine, "host_identity", lambda: hosts[0])

        def gather(actual_group, record):
            assert actual_group is group
            assert record["host"] == hosts[0]
            return [{**record, "host": host} for host in hosts]

        monkeypatch.setattr(_machine, "gather_records", gather)
        return group

    return configure


@pytest.mark.parametrize("kind", ["mesh_clos", "global_clos", "mesh_pcie"])
@pytest.mark.parametrize("automatic", [False, True])
def test_single_host_preserves_selection(monkeypatch, ep_group, kind, automatic):
    group = ep_group("A" * 8)
    local = {"machine_type": kind, "source": "rootinfo", "physical_device": 5}
    monkeypatch.setattr(_machine, "detect", lambda _: local if automatic else pytest.fail("unexpected detection"))
    expected = local if automatic else {"machine_type": kind, "source": "explicit"}
    assert _machine.select("auto" if automatic else kind, group) == expected


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize(
    "hosts,counts",
    [("AB", [1, 1]), ("AAAABBBB", [4, 4]), ("AB" * 4, [4, 4]), ("A" * 8 + "B" * 8, [8, 8]), ("AABC", [2, 1, 1])],
)
def test_cross_host_mesh_pcie_is_rejected(monkeypatch, ep_group, automatic, hosts, counts):
    group = ep_group(hosts)
    monkeypatch.setattr(_machine, "detect", lambda _: {"machine_type": "mesh_pcie", "source": "rootinfo"})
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

    group = ep_group("D" * 8 + "A" * 8 + "C" * 8 + "B" * 8)
    probes, calls = [], []

    def detect(_):
        if mode != "auto":
            pytest.fail("explicit backend triggered auto detection")
        probes.append("detect")
        return {"machine_type": "mesh_clos", "source": "dcmi_board_rule", "physical_device": 5, "board": board}

    public = deep_ep.ElasticBuffer
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "detect", detect)
    monkeypatch.setattr(_machine, "physical_device", lambda: pytest.fail("unexpected physical device query"))
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("unexpected extra board query"))
    runtime = SimpleNamespace(closed=True)

    def initialize(self, *args, **kw):
        calls.append((args, kw))
        self._runtime = runtime

    configure = Mock(return_value=True)
    monkeypatch.setattr(public.__bases__[0], "__init__", initialize)
    monkeypatch.setattr(_machine, "_configure_peer_routes", configure)
    buffer = public(group, machine_type=mode)
    assert calls == [((group,), {})]
    assert probes == (["detect"] if mode == "auto" else [])
    assert buffer.machine_type == "mesh_clos"
    assert buffer.machine_selection["peer_schedule"] == "dynamic"
    configure.assert_called_once_with(group, runtime)


@pytest.mark.parametrize(
    "hosts",
    ["AAAABBBB", "AB" * 8, "A" * 8 + "B" * 5 + "C" * 3, "A" * 8 + "B" * 8, "A" * 16 + "B" * 16],
)
def test_cross_host_pod_defers_routes_to_runtime(monkeypatch, ep_group, hosts):
    group = ep_group(hosts)
    gather = Mock(wraps=_machine.gather_records)
    monkeypatch.setattr(_machine, "gather_records", gather)
    assert _machine.select("pod", group) == {"machine_type": "mesh_clos", "source": "explicit", "cross_host": True}
    gather.assert_called_once()


def _peer_runtime(rank, layers):
    native = Mock()
    native.query_peer_layers.return_value = layers
    return SimpleNamespace(rank=rank, world_size=len(layers), native=native)


def test_cross_host_pod_closes_runtime_when_peer_query_fails(monkeypatch):
    import deep_ep

    group = object()
    runtime = _peer_runtime(0, [-1, 1])
    runtime.closed = False
    runtime.close = Mock(side_effect=lambda: setattr(runtime, "closed", True))

    def gather(actual, record):
        assert actual is group
        if "host" in record:
            return [record, {**record, "host": "B"}]
        assert record == {"mismatch": True, "error": None}
        return [record, {"mismatch": False, "error": "unavailable QP0"}]

    public = deep_ep.ElasticBuffer
    monkeypatch.setattr(_machine, "host_identity", lambda: "A")
    monkeypatch.setattr(_machine, "gather_records", gather)
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(public.__bases__[0], "__init__", lambda self, group: setattr(self, "_runtime", runtime))
    with pytest.raises(RuntimeError, match="Mesh route query failed.*unavailable QP0"):
        public(group, machine_type="mesh_clos")
    runtime.close.assert_called_once_with()
    runtime.native.set_peer_routes.assert_not_called()


@pytest.mark.parametrize(
    "domains,dynamic",
    [
        ("AAAABBBB", True),
        ("AB" * 8, True),
        ("A" * 8 + "B" * 5 + "C" * 3, True),
        ("A" * 8 + "B" * 8, False),
        ("ABCDEFGH" * 4, True),
        (list(range(64)), True),
        ([i // 8 for i in range(512)], False),
    ],
)
def test_peer_layers_determine_schedule_for_entire_group(monkeypatch, domains, dynamic):
    # Fabric domains can differ from hosts. Rank order and expert ownership stay unchanged.
    layers = [
        [-1 if rank == peer else int(domain != other) for peer, other in enumerate(domains)]
        for rank, domain in enumerate(domains)
    ]
    records = [
        {
            "mismatch": any((domain == other) != (rank // 8 == peer // 8) for peer, other in enumerate(domains)),
            "error": None,
        }
        for rank, domain in enumerate(domains)
    ]
    group = object()
    gather = Mock(return_value=records)
    monkeypatch.setattr(_machine, "gather_records", gather)
    for rank in (0, len(domains) - 1):
        runtime = _peer_runtime(rank, layers[rank])
        assert _machine._configure_peer_routes(group, runtime) is dynamic
        runtime.native.query_peer_layers.assert_called_once_with()
        gather.assert_called_once_with(group, records[rank])
        runtime.native.set_peer_routes.assert_called_once_with(dynamic)
        gather.reset_mock()


@pytest.mark.parametrize(
    "invalid", [None, [0, -1, 0], [0, -1, 0, 0, 0], [0, 0, 0, 0], [-1, -1, 0, 0], [0, -1, 2, 0], [0, -1, True, 0]]
)
def test_invalid_peer_row_is_reported_collectively(monkeypatch, invalid):
    runtime = _peer_runtime(1, [0, -1, 0, 0])
    runtime.native.query_peer_layers.return_value = invalid

    def gather(_, record):
        assert "invalid Mesh route" in record["error"]
        other = {"mismatch": False, "error": None}
        return [other, record, other, other]

    monkeypatch.setattr(_machine, "gather_records", gather)
    with pytest.raises(RuntimeError, match="Mesh route query failed.*invalid Mesh route"):
        _machine._configure_peer_routes(object(), runtime)
    runtime.native.set_peer_routes.assert_not_called()


@pytest.mark.parametrize("api_name", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("hosts", ["AAAABBBB", "AABC"])
def test_cross_host_global_clos_constructs_udma_backend(monkeypatch, ep_group, api_name, hosts):
    import deep_ep
    from deep_ep.backends import global_clos

    public = getattr(deep_ep, api_name)
    group = ep_group(hosts)
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "detect", lambda _: {"machine_type": "global_clos", "source": "rootinfo"})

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

    for api in (deep_ep.Buffer, CustomBuffer):
        with pytest.raises(ValueError, match="cross-host EP.*V1"):
            api(None, comm=ep_group("AB"), machine_type="mesh_clos")
