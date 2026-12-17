# Copyright (c) 2026, Lu Lu
# Modified by candy_cloud_fly 2026

"""CPU checks for LL Host contracts; these do not qualify device kernels."""

from contextlib import nullcontext
import sys
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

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
        (False, False, None, ["prepare", "agree", "stream"]),
        (False, False, "local", ["prepare", "agree"]),
        (False, False, "peer", ["prepare", "agree"]),
        (False, True, None, ["stream"]),
        (True, False, None, ["stream"]),
    ],
)
def test_fixed_sdk_agrees_on_first_ll_prepare_before_work(monkeypatch, dynamic, warm, failure, expected):
    from deep_ep import _jit
    from deep_ep.utils import event

    # Stop at the producer event before any Torch operation.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    buf = make_buffer(group=object())
    calls = []
    rt = buf._runtime
    rt.notify_lock = Lock()
    rt.notify_failed = False
    rt.stream = SimpleNamespace(device="npu:0")
    rt.low_latency_comm_args = object() if warm else None
    native = SimpleNamespace(shmem_dynamic_meta=True) if dynamic else SimpleNamespace()
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: None)

    def prepare(module, *, low_latency):
        assert module is native and low_latency
        calls.append("prepare")
        if failure == "local":
            raise ValueError("compiler failed")

    def agree(runtime, error, signature, operation, *, phase, force):
        assert runtime is rt and (error is not None) == (failure == "local")
        assert not signature and operation == "Dispatch" and phase == 2 and force
        calls.append("agree")
        if failure:
            raise RuntimeError("before stream")

    def enter_stream():
        calls.append("stream")
        raise RuntimeError("reached stream")

    monkeypatch.setattr(_jit, "preload_mesh", prepare)
    monkeypatch.setattr(elastic, "_collective_check", agree)
    monkeypatch.setattr(event, "EventHandle", enter_stream)
    hidden = SimpleNamespace(shape=(8, 128), dtype="bfloat16", device=rt.stream.device)
    indices = SimpleNamespace(shape=(8, 2), device=rt.stream.device)
    weights = SimpleNamespace(device=rt.stream.device)
    with pytest.raises(RuntimeError, match="stream"):
        buf._dispatch_low_latency(hidden, indices, weights, 32, 8, False, False, {})
    assert calls == expected


def test_ll_checks_new_inputs_after_caching_address_table(monkeypatch):
    from deep_ep.utils import event

    buf = make_buffer(group=object())
    buf._handle_token = object()
    rt = buf._runtime
    rt.world_size = 16
    rt.notify_lock, rt.notify_failed = Lock(), False
    rt.stream = SimpleNamespace(device="npu:0", npu_stream=1)
    rt.native, rt.low_latency_comm_args = object(), None
    native = Mock(shmem_dynamic_meta=True)
    agree = Mock()
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: SimpleNamespace(stream=nullcontext))
    monkeypatch.setattr(elastic, "_collective_check", agree)
    monkeypatch.setattr(event, "EventHandle", Mock())
    monkeypatch.setattr(event, "EventOverlap", Mock())
    monkeypatch.setattr(buf, "_upload_low_latency", Mock())

    hidden = Mock(shape=(32, 7168), dtype="float8_e4m3fn", device="npu:0")
    indices = Mock(shape=(32, 6), device="npu:0")
    weights, scales = Mock(device="npu:0"), Mock(device="npu:0")

    def dispatch():
        buf._dispatch_low_latency((hidden, scales), indices, weights, 256, 32, True, False, {"capacity_rows": 3072})

    dispatch()
    table = rt.low_latency_comm_args
    assert table is not None
    for value in (hidden, indices, weights, scales):
        value.device = "npu:1"
        with pytest.raises(ValueError, match="buffer NPU"):
            dispatch()
        value.device = "npu:0"
    indices.clone.assert_called_once()
    native.dispatch_low_latency.assert_called_once()
    dispatch()
    assert native.dispatch_low_latency.call_count == 2
    assert rt.low_latency_comm_args is table
    native.low_latency_comm_args.assert_called_once()
    agree.assert_not_called()
