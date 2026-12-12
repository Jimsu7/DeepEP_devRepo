# Copyright (c) 2026, Lu Lu
# Modified by candy_cloud_fly 2026

"""CPU checks for LL Host contracts; these do not qualify device kernels."""

from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace

import pytest
from deep_ep.backends.mesh_clos import elastic


def test_handle_schema(monkeypatch):
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    args = [True, 32, 1, 64, 0, None, None, 0, None, None, None, None, None, None, None, None]
    ht, ll = elastic.EPHandle(*args), elastic.EPHandle(*args, is_low_latency=True)
    assert vars(ht).keys() == vars(ll).keys()
    assert not ht.is_low_latency and ll.is_low_latency
    assert ll.dst is None and ll.forward_list is None
    assert ht.source_weights is None and ht.send_counts is None


def make_buffer(group=None):
    buffer = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    buffer._runtime = SimpleNamespace(group=group, rank=0, world_size=2, closed=True)
    return buffer


def test_no_group_does_not_read_inputs():
    assert make_buffer()._notify_low_latency(object(), 32) is None


@pytest.mark.parametrize(
    "dynamic,warm,failure,expected",
    [
        (False, False, None, ["prepare", "map", "upload", "agree", "stream"]),
        (False, False, "local", ["prepare", "agree"]),
        (False, False, "peer", ["prepare", "map", "upload", "agree"]),
        (False, False, "mapping", ["prepare", "map", "agree"]),
        (False, True, None, ["stream"]),
        (True, False, None, ["map", "upload", "agree", "stream"]),
        (True, False, "mapping", ["map", "agree"]),
        (True, False, "upload", ["map", "upload", "agree"]),
        (True, True, None, ["stream"]),
    ],
)
def test_ll_agrees_on_peer_mappings_before_work(monkeypatch, dynamic, warm, failure, expected):
    from deep_ep import _jit
    from deep_ep.utils import event

    pytest.importorskip("torch")
    buf = make_buffer()
    calls = []
    rt = buf._runtime
    rt.notify_lock = Lock()
    rt.notify_failed = False
    rt.debug_collectives = False
    rt.low_latency_comm_args = object() if warm else None
    rt.stream, rt.native, rt.ht_routes_pending = object(), object(), True

    def mapping(session):
        assert session is rt.native
        calls.append("map")
        if failure == "mapping":
            raise ValueError("unmapped peer")
        return b"table"

    def upload(table, device):
        assert table == b"table" and device == 0
        calls.append("upload")
        if failure == "upload":
            raise ValueError("upload failed")
        return object()

    native = SimpleNamespace(shmem_dynamic_meta=dynamic, low_latency_comm_args=mapping)
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: SimpleNamespace(stream=nullcontext))
    monkeypatch.setattr(buf, "_upload_low_latency", upload)

    def prepare(module, *, low_latency):
        assert module is native and low_latency
        calls.append("prepare")
        if failure == "local":
            raise ValueError("compiler failed")

    def agree(runtime, error, signature, operation, *, phase, force):
        assert runtime is rt and (error is not None) == (failure in ("local", "mapping", "upload"))
        assert runtime.low_latency_comm_args is None
        assert signature == [8, 8, 128, 2, 32, 0, 0, 0, 0]
        assert operation == "Dispatch" and phase == 2 and force
        calls.append("agree")
        if failure:
            raise RuntimeError("before stream")

    def enter_stream():
        calls.append("stream")
        raise RuntimeError("reached stream")

    monkeypatch.setattr(_jit, "preload_mesh", prepare)
    monkeypatch.setattr(elastic, "_collective_check", agree)
    monkeypatch.setattr(event, "EventHandle", enter_stream)
    hidden = SimpleNamespace(shape=(8, 128), dtype="bfloat16", device=0)
    indices = SimpleNamespace(shape=(8, 2))
    with pytest.raises(RuntimeError, match="stream"):
        buf._dispatch_low_latency(hidden, indices, None, 32, 8, False, False, {})
    assert calls == expected
    assert (rt.low_latency_comm_args is None) == bool(failure)
    assert rt.ht_routes_pending


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("do_cpu_sync", [None, True, False])
def test_ll_rejects_different_count_modes_before_stream(monkeypatch, warm, do_cpu_sync):
    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    buf = make_buffer(group=object())
    rt = buf._runtime
    rt.notify_lock, rt.notify_failed, rt.debug_collectives = Lock(), False, warm
    rt.stream, rt.native = object(), object()
    cached = object() if warm else None
    rt.low_latency_comm_args = cached
    native = SimpleNamespace(shmem_dynamic_meta=True, low_latency_comm_args=lambda _: b"table")
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: SimpleNamespace(stream=nullcontext))
    monkeypatch.setattr(buf, "_upload_low_latency", lambda *_: object())
    monkeypatch.setattr(dist, "get_backend", lambda _: "gloo")

    def gather(peers, local, group):
        assert group is rt.group
        end = 4 + int(local[3])
        assert local[4:end].tolist() == [8, 64, 128, 2, 32, 0, 1, 1, int(do_cpu_sync is not False)]
        for peer in peers:
            peer.copy_(local)
        peers[1][end - 1] = int(do_cpu_sync is False)

    monkeypatch.setattr(dist, "all_gather", gather)
    hidden = torch.empty((8, 128), dtype=torch.float8_e4m3fn)
    scales = torch.empty((8, 1), dtype=torch.int32)
    indices = torch.empty((8, 2), dtype=torch.int64)
    with pytest.raises(ValueError, match="ranks disagree on call parameters"):
        buf._dispatch_low_latency((hidden, scales), indices, None, 32, 64, False, do_cpu_sync, {})
    assert rt.low_latency_comm_args is cached


@pytest.mark.parametrize("op", ["Dispatch", "Notify", "Combine"])
def test_first_ht_checks_routes_collectively_and_only_caches_success(monkeypatch, op):
    checks = []

    def check():
        checks.append("query")
        if len(checks) == 1:
            raise RuntimeError("missing Clos on QP0")

    def agree(runtime, error, signature, operation, *, phase, force):
        assert operation == op and phase == 3 and force
        if error:
            raise error
        if len(checks) == 2:
            raise ValueError("another rank failed")

    rt = SimpleNamespace(native=SimpleNamespace(check_ht_routes=check), ht_routes_pending=False, notify_failed=True)
    monkeypatch.setattr(elastic, "_collective_check", agree)
    with pytest.raises(RuntimeError, match="previous communication launch failed"):
        elastic._check_ht_routes(rt, op)
    rt.ht_routes_pending = True
    with pytest.raises(RuntimeError, match="previous communication launch failed"):
        elastic._check_ht_routes(rt, op)
    assert not checks and rt.ht_routes_pending
    rt.notify_failed = False
    with pytest.raises(RuntimeError, match="QP0"):
        elastic._check_ht_routes(rt, op)
    with pytest.raises(ValueError, match="another rank"):
        elastic._check_ht_routes(rt, op)
    elastic._check_ht_routes(rt, op)
    elastic._check_ht_routes(rt, op)
    assert len(checks) == 3 and not rt.ht_routes_pending
