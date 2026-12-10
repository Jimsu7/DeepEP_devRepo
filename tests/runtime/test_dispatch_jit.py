"""SDK-free configuration, auxiliary-layout cache identity and validation-tool checks.

These checks do not establish Ascend ABI, ELF loading or multi-rank correctness.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("dispatch_jit_config", ROOT / "deep_ep/_jit.py")
jit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jit)


def test_signature_tracks_transitive_source_sdk_and_relocation(tmp_path):
    kernel, sdk = tmp_path / "kernel", tmp_path / "sdk"
    kernel.mkdir()
    sdk.mkdir()
    (kernel / "entry.hpp").write_text('#include "detail.hpp"\n')
    detail, sdk_header = kernel / "detail.hpp", sdk / "shmem.h"
    detail.write_text("constexpr int value = 1;\n")
    sdk_header.write_text("// SDK one\n")
    original = jit.content_signature([kernel, sdk])
    detail.write_text("constexpr int value = 2;\n")
    changed = jit.content_signature([kernel, sdk])
    assert changed != original
    sdk_header.write_text("// SDK two\n")
    final = jit.content_signature([kernel, sdk])
    assert final != changed
    moved = tmp_path / "moved"
    kernel.rename(moved)
    assert jit.content_signature([moved, sdk]) == final
    import shutil

    relocated = tmp_path / "relocated"
    shutil.copytree(moved, relocated)
    assert jit.content_signature([moved]) == jit.content_signature([relocated])


def test_missing_dependencies_fail_before_native_compile(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="missing"):
        jit.content_signature([tmp_path / "missing"])
    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "SHMEM_ROOT"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="requires"):
        jit.initialize(object(), tmp_path)


@pytest.mark.parametrize("layout", ["x86_64-linux", "aarch64-linux", "neutral"])
def test_jit_finds_same_sdk_adv_api_layout(tmp_path, monkeypatch, layout):
    cann, shmem, library = (tmp_path / name for name in ("cann", "shmem", "library"))
    for path in (
        cann / "include",
        cann / "x86_64-linux/include",
        cann / "compiler/tikcpp",
        shmem / "include",
        shmem / "src",
        library / "jit/kernels",
    ):
        path.mkdir(parents=True, exist_ok=True)
        (path / "header.h").write_text("// dependency\n")
    adv = cann / ("asc/include/adv_api" if layout == "neutral" else f"{layout}/asc/include/adv_api")
    adv.mkdir(parents=True)
    (adv / "device.h").write_text("// adv_api\n")
    bundled = library / ".libs/libshmem.so"
    bundled.parent.mkdir()
    bundled.write_bytes(b"test SDK")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann))
    monkeypatch.setenv("SHMEM_ROOT", str(shmem))
    monkeypatch.setattr(jit.platform, "machine", lambda: "x86_64")
    module = Mock(shmem_dynamic_meta=False)
    module.shmem_library_path.return_value = bundled
    jit.initialize(module, library)
    module.init_dispatch_jit.assert_called_once()
    first_signature = module.init_dispatch_jit.call_args.args[-1]
    (adv / "device.h").write_text("// updated adv_api\n")
    jit._initialize.cache_clear()
    jit.initialize(module, library)
    assert module.init_dispatch_jit.call_args.args[-1] != first_signature


def test_mesh_dispatch_sets_session_instance_in_generated_entry_and_simt_publisher():
    # Both execution domains select their instance independently. Hard-coding
    # zero can pass single-buffer tests while addressing the wrong SHMEM heap.
    ops = (ROOT / "csrc/ops/dispatch.cpp").read_text(encoding="utf-8")
    assert ops.index("t.instance_id = session.instance_id()") < ops.index("auto config = t;")
    kernels = ROOT / "csrc/kernels/dispatch"
    entry = (kernels / "jit_spec.hpp").read_text(encoding="utf-8").split("void dispatch_jit_kernel(", 1)[1]
    assert entry.index("aclshmemx_instance_ctx_set(runtime.instance_id)") < entry.index("Dispatch<true>")
    peer = (kernels / "peer_address.hpp").read_text(encoding="utf-8")
    assert "asc_vf_call<PublishPeerAddressRecordVf>(dim3(128), book, outgoing, t.rank, t.world, t.instance_id)" in peer
    assert peer.index("simt::aclshmemx_instance_ctx_set(instance_id)") < peer.index("simt::aclshmem_putmem(")


def test_mesh_shared_module_thunk_matches_native_launch_arguments():
    # DeepJIT supplies addresses of the host argument values. The six device
    # pointers must be dereferenced once; the trailing tiling is passed by value.
    kernels = ROOT / "csrc/kernels/dispatch"
    native = (kernels / "jit_launcher.hpp").read_text(encoding="utf-8")
    assert "workspace, destinations, forward, counts, weights, scales, tiling);" in native
    spec = (kernels / "jit_spec.hpp").read_text(encoding="utf-8")
    thunk = spec.rsplit("#ifdef DEEPEP_JIT_SHARED_MODULE", 1)[1].split("#endif", 1)[0]
    assert 'DEEPEP_EXPORT const char* deepep_jit_entry_name() { return "dispatch_jit_kernel"; }' in thunk
    signature = "void deepep_jit_launch_dispatch_jit_kernel(uint32_t blocks, void* stream, void* const* args)"
    assert "DEEPEP_EXPORT " + signature in thunk
    launch = thunk.split("dispatch_jit_kernel<<<blocks, DEEPEP_KERNEL_LAUNCH_UB(192 * 1024), stream>>>(", 1)[1]
    pointers = [f"*static_cast<uint8_t* const*>(args[{i}])" for i in range(6)]
    arguments = [*pointers, "*static_cast<const ascend_deepep::DispatchTiling*>(args[6])"]
    assert launch.split(");", 1)[0].split() == ", ".join(arguments).split()


def test_generic_validation_reuses_one_artifact_across_capacity_classes():
    from scripts.jit.validate_dispatch import validate_cache_record

    history = {}
    record = dict(cache_mode="preloaded_generic", key="mesh", context_kernel_count=1)
    for world in (2, 16, 64):
        assert validate_cache_record(history, world, record, previous_count=1) == 1
    with pytest.raises(AssertionError, match="different artifact"):
        validate_cache_record(history, 4, {**record, "key": "late"}, previous_count=1)
    with pytest.raises(AssertionError, match="changed the context kernel count"):
        validate_cache_record(history, 4, {**record, "context_kernel_count": 2}, previous_count=1)


@pytest.mark.parametrize("world", [True, 0, 1, 3, 1024])
def test_prepare_rejects_unsupported_world_before_sdk_discovery(world):
    with pytest.raises(ValueError, match="power of two"):
        jit.prepare(object(), world)


def test_prepare_only_passes_world_to_native(monkeypatch):
    observed = []
    module = SimpleNamespace(dispatch_jit_abi=4, prepare_dispatch_jit=observed.append)
    monkeypatch.setattr(jit, "initialize", lambda native, root: None)
    assert jit.prepare(module, 128) is None
    assert observed == [128]


@pytest.mark.parametrize("abi", [1, 2, 3])
def test_prepare_rejects_an_old_installed_extension(monkeypatch, abi):
    monkeypatch.setattr(
        jit, "initialize", lambda native, root: pytest.fail("old extension must fail before SDK discovery")
    )
    with pytest.raises(RuntimeError, match="rebuild the package"):
        jit.prepare(SimpleNamespace(dispatch_jit_abi=abi), 128)


@pytest.mark.parametrize("message", ["requires at least 64 AIVs", "Bisheng compilation failed"])
def test_prepare_propagates_native_capacity_or_compile_failure(monkeypatch, message):
    def fail(world):
        raise RuntimeError(message)

    module = SimpleNamespace(dispatch_jit_abi=4, prepare_dispatch_jit=fail)
    monkeypatch.setattr(jit, "initialize", lambda native, root: None)
    with pytest.raises(RuntimeError, match=message):
        jit.prepare(module, 2)


@pytest.mark.parametrize("machine_type", ["mesh_clos", "global_clos", "mesh_pcie"])
def test_validator_qualifies_only_the_selected_jit_backend(monkeypatch, machine_type):
    from deep_ep import _machine
    from scripts.jit.validate_dispatch import select_jit_backend

    group, observed = object(), []
    selection = dict(machine_type=machine_type, source="rootinfo")

    def select(**kwargs):
        observed.append(kwargs)
        return selection

    monkeypatch.setattr(_machine, "select", select)
    if machine_type == "mesh_clos":
        assert select_jit_backend(group) is selection
    else:
        with pytest.raises(NotImplementedError, match=f"selected {machine_type} uses Direct kernels"):
            select_jit_backend(group)
    assert observed == [dict(group=group)]


def test_validator_runs_the_requested_cases_and_preserves_runtime_options(tmp_path):
    from scripts.jit.validate_dispatch import load_cases

    path = tmp_path / "cases.json"
    path.write_text(json.dumps([dict(hidden=4096), dict(topk=4, weights=False, profile=True)]))
    args = SimpleNamespace(
        cases=path,
        ep_size=2,
        tokens=33,
        hidden=7168,
        topk=6,
        experts=1024,
        dtype="bf16",
        weights=True,
        profile=False,
        route="random",
        seed=1,
        routing="cached",
        dedup_mode="auto",
    )
    cases = load_cases(args)
    assert len(cases) == 2 and cases[0]["hidden"] == 4096
    assert cases[1]["topk"] == 4 and cases[1]["weights"] is False
    assert cases[1]["profile"] is True
    path.write_text('[{"hidden": 4112, "dtype": "fp8"}]')
    with pytest.raises(ValueError, match="aligned"):
        load_cases(args)


def test_validator_propagates_peer_failure():
    from scripts.jit.validate_dispatch import check_all_ranks

    class Group:
        def all_gather_object(self, output, value):
            output[:] = [value, "peer failed"]

    with pytest.raises(AssertionError, match="peer failed"):
        check_all_ranks(Group(), 2, lambda: None)


def test_cache_record_checks_capacity_and_shared_program_identity():
    from scripts.jit.validate_dispatch import validate_cache_record

    history = {}
    small = dict(cache_mode="aux_peer_capacity", aux_peer_capacity=1, key="A", context_kernel_count=1)
    assert validate_cache_record(history, 2, small) == 1
    assert validate_cache_record(history, 32, small, 1) == 1
    larger = small | dict(aux_peer_capacity=2, key="B", context_kernel_count=2)
    assert validate_cache_record(history, 64, larger, 1) == 2
    assert validate_cache_record(history, 2, small | dict(context_kernel_count=2), 2) == 2
    with pytest.raises(AssertionError, match="capacity does not match"):
        validate_cache_record(history, 32, larger, 2)
    with pytest.raises(AssertionError, match="shared one artifact"):
        validate_cache_record({1: "A"}, 64, larger | dict(key="A"), 1)
    with pytest.raises(AssertionError, match="distinct context handles"):
        validate_cache_record({1: "A"}, 64, larger | dict(context_kernel_count=1), 1)


def test_validator_preserves_latest_rank_and_server_plans():
    from scripts.jit.validate_dispatch import rank_dedup_enabled

    for world in (8, 16):
        assert rank_dedup_enabled(world, "auto") is True
        assert rank_dedup_enabled(world, "rank") is True
        assert rank_dedup_enabled(world, "server") is False
    assert rank_dedup_enabled(128, "auto") is False
    with pytest.raises(ValueError, match="EP8/16"):
        rank_dedup_enabled(32, "rank")
    with pytest.raises(ValueError, match="auto, rank or server"):
        rank_dedup_enabled(8, "invalid")


def test_jit_compile_preflight_is_forced_without_global_debug(monkeypatch):
    """Run the production function with a CPU-only collective transport stub."""
    import ast
    from contextlib import nullcontext
    import sys
    from types import ModuleType

    path = ROOT / "deep_ep/backends/mesh_clos/elastic.py"
    node = next(
        item
        for item in ast.parse(path.read_text()).body
        if isinstance(item, ast.FunctionDef) and item.name == "_collective_check"
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    check = namespace["_collective_check"]
    records, failed_rank, mismatched_field = [], None, None

    class Tensor:
        def __init__(self, values, device="cpu", dtype=None):
            self.values, self.device, self.dtype = list(values), device, dtype

    class Matrix:
        def __init__(self, shape, **kwargs):
            self.rows = [Tensor([0] * shape[1], **kwargs) for _ in range(shape[0])]

        def unbind(self, axis):
            assert axis == 0
            return self.rows

        def cpu(self):
            return self

        def tolist(self):
            return [row.values for row in self.rows]

    torch, dist = ModuleType("torch"), ModuleType("torch.distributed")
    torch.distributed, torch.int64 = dist, object()
    torch.inference_mode = lambda *_: nullcontext()
    torch.no_grad = nullcontext
    torch.tensor = lambda values, **kwargs: Tensor(values, **kwargs)
    torch.empty = lambda shape, **kwargs: Matrix(shape, **kwargs)
    dist.get_backend = lambda group: "gloo"

    def gather(peers, local, group):
        assert len(local.values) == 18
        records.append(list(local.values))
        for rank, peer in enumerate(peers):
            peer.values[:] = local.values
            if rank == failed_rank:
                peer.values[0] = 1
            if rank == 1 and mismatched_field is not None:
                peer.values[mismatched_field] += 1

    dist.all_gather = gather
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    runtime = SimpleNamespace(debug_collectives=False, group=object(), world_size=2, device=0)
    check(runtime, None, [0] * 9, "Notify")
    check(runtime, None, [0] * 9, "Combine")
    assert not records
    with pytest.raises(ValueError, match="local failure"):
        check(runtime, ValueError("local failure"), [], "Notify")
    check(runtime, None, [0] * 9, "Dispatch", phase=0, force=True)
    check(runtime, None, [0] * 14, "Dispatch", phase=1, force=True)
    assert [record[1:4] for record in records] == [[1, 0, 9], [1, 1, 14]]
    failed_rank = 1
    with pytest.raises(ValueError, match=r"Dispatch preflight failed on ranks \[1\]"):
        check(runtime, None, [0] * 14, "Dispatch", phase=1, force=True)
    failed_rank = None
    for mismatched_field in (16, 17):  # Profile and rank/server return-plan mode.
        with pytest.raises(ValueError, match="ranks disagree"):
            check(runtime, None, [0] * 13 + [8], "Dispatch", phase=1, force=True)
    mismatched_field = None
    with pytest.raises(ValueError, match="signature exceeds 14"):
        check(runtime, None, [0] * 15, "Dispatch", phase=1, force=True)
