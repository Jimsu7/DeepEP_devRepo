"""Host admission on Mesh layouts that cannot use the HT rank grouping."""

from contextlib import nullcontext
from datetime import timedelta
from threading import Lock
from types import SimpleNamespace

import pytest

from deep_ep.backends.mesh_clos import elastic


def _buffer(group=None, rank=0):
    buffer = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    buffer._runtime = SimpleNamespace(
        group=group,
        rank=rank,
        world_size=2,
        stream=object(),
        native=object(),
        notify_lock=Lock(),
        notify_failed=False,
        low_latency_comm_args=None,
        debug_collectives=False,
        ensure_alive=lambda: None,
        closed=True,
    )
    buffer.machine_selection = {"mesh_ht_layout_error": "Mesh HT cannot verify a complete active Mesh domain"}
    return buffer


def _dispatch(buffer):
    hidden = SimpleNamespace(shape=(8, 128), dtype="bfloat16", device="cpu")
    buffer._dispatch_low_latency(hidden, SimpleNamespace(shape=(8, 2)), None, 32, 8, False, False, {})


def _check_mappings(rank, store):
    import torch.distributed as dist
    from deep_ep import _jit
    from deep_ep.utils import event

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        for dynamic in (False, True):
            buffer = _buffer(dist.group.WORLD, rank)
            rt = buffer._runtime
            probes, prepares, agreements = [], [], []
            missing = True

            def mappings(session):
                assert session is rt.native
                probes.append(rank)
                if missing and rank == 1:
                    raise ValueError("Invalid LL peer mapping")
                return b"peer table"

            def before_payload():
                raise StopIteration("payload boundary")

            # Keep the real two-rank agreement. Only the native mappings,
            # stream and payload boundary are CPU doubles.
            check = elastic._collective_check

            def agree(*args, **kwargs):
                agreements.append(rank)
                return check(*args, **kwargs)

            with pytest.MonkeyPatch.context() as patch:
                native = SimpleNamespace(shmem_dynamic_meta=dynamic, low_latency_comm_args=mappings)
                patch.setattr(elastic, "require_native", lambda _: native)
                patch.setattr(elastic, "npu_api", lambda: SimpleNamespace(stream=lambda _: nullcontext()))
                patch.setattr(_jit, "preload_mesh", lambda *args, **kwargs: prepares.append(rank))
                patch.setattr(buffer, "_upload_low_latency", lambda data, device: data)
                patch.setattr(elastic, "_collective_check", agree)
                patch.setattr(event, "EventHandle", before_payload)
                with pytest.raises(ValueError, match=r"failed on ranks \[1\]"):
                    _dispatch(buffer)
                assert rt.low_latency_comm_args is None and not rt.notify_failed
                missing = False
                for _ in range(2):  # Retry successfully, then reuse the agreed peer table.
                    with pytest.raises(StopIteration, match="payload boundary"):
                        _dispatch(buffer)
                    assert rt.low_latency_comm_args == b"peer table"
                assert probes == agreements == [rank, rank]
                assert prepares == ([] if dynamic else [rank, rank])
    finally:
        dist.destroy_process_group()


def test_missing_peer_blocks_all_ranks_before_ll_work_and_allows_retry(tmp_path):
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    import torch.multiprocessing as mp

    mp.spawn(_check_mappings, args=((tmp_path / "store").resolve().as_uri(),), nprocs=2)


@pytest.mark.parametrize("mapped", [True, False])
def test_explicit_rank_checks_its_own_peer_mappings(monkeypatch, mapped):
    pytest.importorskip("torch")
    from deep_ep.utils import event

    buffer = _buffer()

    def mappings(session):
        assert session is buffer._runtime.native
        if not mapped:
            raise ValueError("Invalid LL peer mapping")
        return b"peer table"

    def before_payload():
        raise StopIteration("payload boundary")

    native = SimpleNamespace(shmem_dynamic_meta=True, low_latency_comm_args=mappings)
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: SimpleNamespace(stream=lambda _: nullcontext()))
    monkeypatch.setattr(buffer, "_upload_low_latency", lambda data, device: data)
    monkeypatch.setattr(event, "EventHandle", before_payload)
    if mapped:
        with pytest.raises(StopIteration, match="payload boundary"):
            _dispatch(buffer)
        assert buffer._runtime.low_latency_comm_args == b"peer table"
    else:
        with pytest.raises(ValueError, match="Invalid LL peer mapping"):
            _dispatch(buffer)
        assert buffer._runtime.low_latency_comm_args is None


def test_ht_notify_and_combine_require_an_admitted_layout(monkeypatch):
    pytest.importorskip("torch")
    buffer = _buffer()
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    monkeypatch.setattr(elastic, "npu_api", lambda: None)
    with pytest.raises(ValueError, match="complete active Mesh domain"):
        buffer._notify(
            None,
            None,
            None,
            None,
            num_experts=32,
            capacity=8,
            alignment=1,
            cores=0,
            qps=0,
            previous_event=None,
            previous_epilogue=None,
            async_with_compute=False,
            allocate_on_comm=False,
            handle=None,
            copy_handle=False,
            cpu_sync=None,
            expand=True,
            zero_padding=False,
            aligned_sf=False,
        )
    with pytest.raises(ValueError, match="complete active Mesh domain"):
        buffer.combine(None, None)
    ll_handle = elastic.EPHandle.__new__(elastic.EPHandle)
    ll_handle.is_low_latency = True
    monkeypatch.setattr(buffer, "_combine_low_latency", lambda *args: "LL combine")
    assert buffer.combine(None, ll_handle) == "LL combine"
