"""NPU-only bitwise JIT dispatch and auxiliary-layout cache validation.

Run: python -m scripts.jit.validate_dispatch --output /tmp/run1 --cache-root /tmp/cache
Pass --cases cases.json to exercise several configurations in the same ACL context.
Each case checks fresh routing; --routing cached also sends a new payload using that routing.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

from tests.elastic import test_dispatch as oracle


def check_all_ranks(dist, world, validate):
    error = None
    try:
        validate()
    except Exception as exc:
        error = repr(exc)
    errors = [None] * world
    dist.all_gather_object(errors, error)
    if any(errors):
        raise AssertionError(f"Validation failed: {errors}")


def select_jit_backend(group):
    """Keep this Mesh+Clos kernel qualification behind upstream topology checks."""
    from deep_ep._machine import select

    selection = select(group=group)
    if selection["machine_type"] != "mesh_clos":
        raise NotImplementedError(
            f"Dispatch JIT validation requires mesh_clos; selected {selection['machine_type']} uses Direct kernels"
        )
    return selection


def rank_dedup_enabled(world, mode):
    if mode not in ("auto", "rank", "server"):
        raise ValueError("dedup_mode must be auto, rank or server")
    enabled = world in (8, 16) if mode == "auto" else mode == "rank"
    if enabled and world not in (8, 16):
        raise ValueError("Rank-deduplicated Dispatch supports EP8/16")
    return enabled


def validate_cache_record(history, world, record, previous_count=None):
    # A mixed-code Mesh module is registered once before SHMEM init. Shape
    # changes alter launch arguments and share the same preloaded entry.
    mode = record["cache_mode"]
    if mode == "preloaded_generic":
        identity = "preloaded_generic"
    elif mode == "aux_peer_capacity":
        identity = (world + 31) // 32
        if record["aux_peer_capacity"] != identity:
            raise AssertionError("Auxiliary peer capacity does not match the requested world")
    else:
        raise AssertionError(f"Unexpected Mesh HT cache mode {mode!r}")
    count = record["context_kernel_count"]
    if type(count) is not int or count < 1:
        raise AssertionError("Invalid context kernel count")
    if identity in history:
        if history[identity] != record["key"]:
            raise AssertionError("Same layout selected a different artifact")
        if previous_count is not None and count != previous_count:
            raise AssertionError("Repeated layout changed the context kernel count")
    else:
        if any(key == record["key"] for key in history.values()):
            raise AssertionError("Distinct layouts shared one artifact")
        # A context may have unrelated preloaded handles, so this is a lower bound.
        if count < len(history) + 1:
            raise AssertionError("Distinct layouts did not create distinct context handles")
    history[identity] = record["key"]
    return count


def load_cases(args):
    defaults = {
        name: getattr(args, name)
        for name in (
            "tokens",
            "hidden",
            "topk",
            "experts",
            "dtype",
            "weights",
            "profile",
            "route",
            "seed",
            "routing",
            "dedup_mode",
        )
    }
    rows = [{}] if args.cases is None else json.loads(args.cases.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("--cases must contain a nonempty JSON list")
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) - set(defaults):
            raise ValueError(f"Unknown case fields: {row!r}")
        case = defaults | row
        if (
            type(case["tokens"]) is not int
            or not 1 <= case["tokens"] <= 16384
            or type(case["hidden"]) is not int
            or not 0 < case["hidden"] <= 7168
            or type(case["topk"]) is not int
            or not 1 <= case["topk"] <= 16
            or type(case["experts"]) is not int
            or not args.ep_size <= case["experts"] <= 1024
            or case["experts"] % args.ep_size
            or case["dtype"] not in ("bf16", "fp8")
            or type(case["weights"]) is not bool
            or type(case["profile"]) is not bool
            or case["route"] not in oracle._ROUTES
            or case["routing"] not in ("fresh", "cached")
        ):
            raise ValueError(f"Invalid HT case: {case}")
        alignment = 128 if case["dtype"] == "fp8" else 16
        if case["hidden"] % alignment:
            raise ValueError(f"hidden must be aligned to {alignment}: {case}")
        rank_dedup_enabled(args.ep_size, case["dedup_mode"])
        result.append(case)
    return result


def worker(local_rank, args):
    import torch.distributed as dist

    try:
        _worker(local_rank, args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker(local_rank, args):
    rank, world = oracle._worker_identity(local_rank, args)
    cases = load_cases(args)
    deep_ep = oracle._import_installed_deep_ep()
    import torch
    import torch_npu
    import torch.distributed as dist
    from deep_ep._native import require_native
    from deep_ep.buffers._elastic_layout import dispatch_layout

    torch.npu.set_device(local_rank)
    torch.npu.init()
    os.environ["EP_JIT_CACHE_DIR"] = str(args.cache_root.resolve() / f"rank-{rank}")
    master = os.environ.get("MASTER_ADDR", args.master_addr)
    port = int(os.environ.get("MASTER_PORT", args.master_port))
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://{master}:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=args.timeout),
    )
    selection = select_jit_backend(dist.group.WORLD)
    native = require_native("dispatch JIT validation")
    if getattr(native, "dispatch_jit_abi", None) != 3:
        raise RuntimeError("Reinstall the wheel with Mesh Dispatch JIT ABI 3")
    # Guard against accidentally launching differing matrices across machines.
    peer_cases = [None] * world
    dist.all_gather_object(peer_cases, cases)
    if any(value != cases for value in peer_cases):
        raise ValueError("All ranks must use the same validation cases")

    output_dir = args.output / f"rank-{rank}"
    output_dir.mkdir(parents=True, exist_ok=False)
    key_history, all_cases, cache_count = {}, [], None
    for index, case in enumerate(cases):
        result = _run_case(torch, dist, deep_ep, native, dispatch_layout, rank, world, case, index)

        def validate_key():
            nonlocal cache_count
            cache_count = validate_cache_record(key_history, world, result["cache"], cache_count)

        check_all_ranks(dist, world, validate_key)
        all_cases.append(result)
        (output_dir / f"case-{index}.json").write_text(json.dumps(result, indent=2) + "\n")
    result = dict(
        rank=rank,
        passed=True,
        machine_selection=selection,
        dispatch_backend="mesh_clos_ht_jit",
        torch_version=str(torch.__version__),
        torch_npu_version=str(torch_npu.__version__),
        cases=all_cases,
    )
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    dist.barrier()
    if rank == 0:
        (args.output / "summary.json").write_text(
            json.dumps(dict(passed=True, ranks=world, cases=cases), indent=2) + "\n"
        )


def _run_case(torch, dist, deep_ep, native, dispatch_layout, rank, world, case, index):
    tokens, hidden, topk, experts = (case[name] for name in ("tokens", "hidden", "topk", "experts"))
    fp8 = case["dtype"] == "fp8"
    routes = oracle.make_routes(world, tokens, topk, experts, 0, case["route"], seed=case["seed"])
    rank_dedup = rank_dedup_enabled(world, case["dedup_mode"])
    notify_golden = oracle.build_notify_golden(routes, experts, 256, rank_dedup=rank_dedup)
    entries = oracle.expert_rows(routes, experts, rank)
    rows = oracle.receive_capacity(routes, experts)
    capacity = (
        2
        * dispatch_layout(world, tokens, topk, experts, rows, fp8, weights=case["weights"], hidden=hidden)["num_bytes"]
    )
    buffer = deep_ep.ElasticBuffer(
        group=dist.group.WORLD,
        num_bytes=capacity,
        num_max_tokens_per_rank=tokens,
        hidden=hidden,
        num_topk=topk,
        use_fp8_dispatch=fp8,
        explicitly_destroy=True,
        machine_type="mesh_clos",
    )
    buffer._notify_rank_dedup = rank_dedup
    handle, retained, cache = None, [], {}
    calls = 2 if case["routing"] == "cached" else 1
    try:
        for iteration in range(calls):
            generation = index * 2 + iteration
            local, scales = oracle.payload(rank, tokens, generation, fp8, hidden)
            x = (local.npu(), scales.npu()) if fp8 else local.npu()
            w = oracle.weights_for(rank, tokens, topk, generation).npu() if case["weights"] else None
            expected, expected_scales, expected_weights = oracle.expected_payload(
                routes, experts, rank, generation, fp8, entries=entries, width=hidden
            )
            diagnostics = {"kernel_timing": False}
            if case["profile"]:
                diagnostics["profile"] = torch.zeros((64, 32), dtype=torch.int64, device="npu")
            buffer._dispatch_diagnostics = diagnostics
            received = buffer.dispatch(
                x,
                topk_weights=w,
                handle=handle,
                topk_idx=torch.tensor(routes[rank], dtype=torch.int64, device="npu") if handle is None else None,
                num_experts=experts if handle is None else None,
                do_expand=True,
                async_with_compute_stream=True,
            )  # Explicit HT, even with small token counts.
            received[-1].current_stream_wait()
            torch.npu.synchronize()
            handle = received[3]
            data = received[0][0] if fp8 else received[0]

            def validate():
                if bool(handle._rank_return_plan) != rank_dedup:
                    raise AssertionError("Dispatch selected the wrong rank/server dedup plan")
                oracle.check_handle(handle, notify_golden, rank, routes, experts)
                oracle.assert_bytes(data, expected, "JIT hidden")
                if fp8:
                    oracle.assert_bytes(received[0][1], expected_scales, "JIT scales")
                if case["weights"]:
                    oracle.assert_bytes(received[2], expected_weights, "JIT weights")
                elif received[2] is not None:
                    raise AssertionError("Unweighted dispatch returned weights")

            check_all_ranks(dist, world, validate)
            retained = [(data, expected)]
            if fp8:
                retained.append((received[0][1], expected_scales))
            if case["weights"]:
                retained.append((received[2], expected_weights))
        # Observe the program prepared by the real Dispatch, before releasing its Buffer.
        check_all_ranks(dist, world, lambda: cache.update(native.dispatch_jit_metrics(world)))
    finally:
        buffer.destroy()
    check_all_ranks(
        dist,
        world,
        lambda: [oracle.assert_bytes(value, expected, "retained after destroy") for value, expected in retained],
    )
    return dict(case=case, passed=True, bitwise_checks=calls, cache=cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    oracle._add_launch_args(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--cases", type=Path, help="JSON list; override any per-case option")
    parser.add_argument("--tokens", type=int, default=33)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--experts", type=int, default=1024)
    parser.add_argument("--dtype", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--route", choices=oracle._ROUTES, default="random")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--routing",
        choices=("fresh", "cached"),
        default="cached",
        help="Check fresh routing alone, or follow it with one cached-route dispatch",
    )
    parser.add_argument("--weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dedup-mode", choices=("auto", "rank", "server"), default="auto")
    parser.add_argument("--timeout", type=int, default=900, help="Gloo timeout, including first JIT compile")
    args = parser.parse_args()
    if not __debug__ or args.timeout < 1:
        parser.error("Enable assertions and use timeout>=1")
    oracle._launch(args, worker)


if __name__ == "__main__":
    main()
