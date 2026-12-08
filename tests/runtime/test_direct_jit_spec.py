"""SDK-free Direct JIT registry and real CPU-preprocessor entry isolation checks.

The preprocessing uses empty SDK header stubs. It proves which original device
entry bodies reach Bisheng, not that CANN compiles or executes those bodies.
"""

import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIRECT = ROOT / "csrc/direct"
KERNELS = sorted((DIRECT / "kernels").rglob("*.cpp"))
GLOBAL = re.compile(r"__global__\s+__aicore__\s+void\s+(\w+)\s*\(")

# Hashes of the upstream 0fc15ed algorithms. UDMA's single-entry trace routing is checked separately.
BASELINE = {
    "kernels/combine/combine.cpp": "2e853e2bf32ed79f1329a6bf001eb5a1b811e12bf49a0c820bf50f6c7ca2ecf1",
    "kernels/combine/combine_udma.cpp": "04cde918e350ce341d3277e60e7e72fcf7add420faa6f8552df9a22b3565bb4c",
    "kernels/dispatch/dispatch.cpp": "267c6672486ae4d7d1878cbeaf64dfe9783c4ee8d9d93f90e90b27b1cc9ff0a7",
    "kernels/dispatch/dispatch_layout.cpp": "44911760f677f72d4983f7446da4b55a6c0f81faa7e4a86b1b9dfc973fe78564",
    # Common algorithm through the end of DispatchUdmaKernelImpl, before its entry wrappers.
    "kernels/dispatch/dispatch_udma.cpp": "42feead35f44a5103e84c840f389e2374d893ceecb56f3858afed3fabde196b5",
    "kernels/permute/permute.cpp": "680dedff8238add98a7723de99f47c4b31412e6cf3fe208a6356100c8cfbb46e",
    "kernels/unpermute/unpermute.cpp": "16e6717b60b70a34f6716daa503623defd007497ad17442f35bb0a6698324d40",
    "kernels/notify/notify_combine.cpp": "50d9fb35c032e386cead2c9d0ce9c59480e6926d1699f6223be9303f27d9fd13",
    "kernels/notify/notify_dispatch.cpp": "6b61a28bfa05852df595544b113aa04ccdc37c9ea57de1c09a8aac770683c69a",
}


@pytest.fixture(scope="module")
def compiler():
    value = shutil.which("g++") or shutil.which("clang++")
    if not value:
        pytest.skip("Requires a host C++ compiler")
    return value


@pytest.fixture(scope="module")
def registry(compiler, tmp_path_factory):
    directory = tmp_path_factory.mktemp("direct-jit-spec")
    source = directory / "registry.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <iostream>
#include <string>
#include <jit/spec.hpp>
using namespace ascend_deepep::direct_jit;
int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "source") {
        std::cout << source({parse_transport(argv[2]), Schedule::Runtime});
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "program") {
        std::cout << source(select_program(parse_transport(argv[2]), std::string(argv[3]) == "token"));
        return 0;
    }
    for (const auto invalid : {"", "mesh_clos", "auto", "MTE", "udma;anything"}) {
        bool rejected = false;
        try { parse_transport(invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    bool rejected = false;
    try { select_program(static_cast<Transport>(42), false); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    assert(descriptors.size() == 2);
    for (const auto* name : {"mte", "udma"}) {
        const auto transport = parse_transport(name);
        const auto program = select_program(transport, false);
        const auto& item = descriptor(program.first);
        assert(program.first == transport && item.transport == transport);
        std::cout << name << '\t' << item.source_path << '\t' << item.symbol << '\t' << item.ub_bytes << '\n';
    }
}
""",
        encoding="utf-8",
    )
    binary = directory / ("registry.exe" if sys.platform == "win32" else "registry")
    subprocess.run(
        [compiler, "-std=c++17", "-DASCEND_DEEPEP_ARCH=3510", "-I" + str(DIRECT), str(source), "-o", str(binary)],
        check=True,
        timeout=60,
    )
    records = {}
    for line in subprocess.check_output([str(binary)], text=True, timeout=30).splitlines():
        transport, path, symbol, ub = line.split("\t")
        records[transport] = {"path": path, "symbol": symbol, "ub": int(ub)}
    return binary, records


@pytest.fixture(scope="module")
def preprocess_root(tmp_path_factory):
    directory = tmp_path_factory.mktemp("direct-device-preprocess")
    for source in KERNELS:
        destination = directory / source.relative_to(DIRECT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        for included in re.findall(r'^#include [<"]([^>"]+)[>"]', source.read_text(), re.MULTILINE):
            stub = directory / included
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.touch()
    return directory


def preprocess(compiler, directory, source):
    return subprocess.check_output(
        [compiler, "-E", "-P", "-x", "c++", "-nostdinc", "-I" + str(directory), "-"],
        input=source,
        text=True,
        timeout=30,
    )


def test_registry_contains_only_payload_dispatch_and_keeps_other_device_entries(registry):
    _, records = registry
    original = [symbol for path in KERNELS for symbol in GLOBAL.findall(path.read_text())]
    assert len(original) == len(set(original)) == 20
    assert set(records) == {"mte", "udma"}
    assert {item["symbol"] for item in records.values()} == {"direct_dispatch_kernel", "direct_dispatch_udma_kernel"}
    for item in records.values():
        assert item["symbol"] in GLOBAL.findall((DIRECT / item["path"]).read_text())
        assert item["ub"] == 216 * 1024 - 64


@pytest.mark.parametrize("transport", ["mte", "udma"])
def test_jit_preprocessing_keeps_one_selected_entry_and_no_aot_wrappers(transport, registry, compiler, preprocess_root):
    binary, records = registry
    generated = subprocess.check_output([str(binary), "source", transport], text=True, timeout=30)
    assert generated == f"#include <{records[transport]['path']}>\n"
    compiled = preprocess(compiler, preprocess_root, generated)
    assert GLOBAL.findall(compiled) == [records[transport]["symbol"]]
    assert not re.search(r"\b\w+_kernel_do\s*\(", compiled)
    assert "<<<" not in compiled
    assert "direct_multi_instance_abi_4" not in compiled


@pytest.mark.parametrize("transport", ["mte", "udma"])
def test_shared_module_preprocessing_uses_selected_bisheng_wrapper(transport, registry, compiler, preprocess_root):
    binary, records = registry
    generated = subprocess.check_output([str(binary), "source", transport], text=True, timeout=30)
    compiled = preprocess(compiler, preprocess_root, "#define DEEPEP_JIT_SHARED_MODULE 1\n" + generated)
    symbol = records[transport]["symbol"]
    assert GLOBAL.findall(compiled) == [symbol]
    assert f"{symbol}<<<" in compiled
    assert "static void LaunchSharedPayload(" in compiled
    # jit_thunk.h is stubbed in this preprocess-only test. The host-bridge test
    # exercises the actual export macro and argument unpacking separately.
    assert f"DEEPEP_DIRECT_EXPORT_JIT_THUNK({symbol}, LaunchSharedPayload)" in compiled
    assert not re.search(r"extern \"C\" .*?void direct_dispatch_\w+_do\(", compiled)


PAYLOADS = {
    "kernels/dispatch/dispatch.cpp": "direct_dispatch_kernel_do",
    "kernels/dispatch/dispatch_udma.cpp": "direct_dispatch_udma_plan_kernel_do",
}


@pytest.mark.parametrize("relative", sorted(set(BASELINE) - PAYLOADS.keys()))
def test_non_dispatch_aot_preprocessing_retains_original_entries(relative, compiler, preprocess_root):
    original = (DIRECT / relative).read_text()
    compiled = preprocess(compiler, preprocess_root, f"#include <{relative}>\n")
    assert GLOBAL.findall(compiled) == GLOBAL.findall(original)
    assert compiled.count("<<<") == original.count("<<<")


@pytest.mark.parametrize("relative", sorted(BASELINE))
def test_topology_jit_preserves_original_algorithm_bytes(relative):
    restored = (DIRECT / relative).read_text(encoding="utf-8")
    if relative in PAYLOADS:
        # The mixed-module thunk now owns the original Bisheng call. Normalize
        # its declaration/export and keep its entire launch argument list in the hash.
        restored = restored.replace(
            '#ifdef DEEPEP_JIT_SHARED_MODULE\n#include "kernels/dispatch/jit_thunk.h"\nstatic void LaunchSharedPayload(',
            f'extern "C" ASCEND_DEEPEP_EXPORT void {PAYLOADS[relative]}(',
        )
        restored = re.sub(r"^DEEPEP_DIRECT_EXPORT_JIT_THUNK[^\n]+\n#endif\n", "", restored, flags=re.MULTILINE)
    if relative == "kernels/dispatch/dispatch_udma.cpp":
        # Restore the original generic entry. Fixed-SDK preprocessed scheduler
        # definitions and call sites are independently checked below.
        first = restored.index('#include "kernels/dispatch/udma_dispatch_scale_ready.h"')
        last = restored.index('#include "kernels/dispatch/udma_dispatch_metadata.h"', first)
        restored = (
            restored[:first] + '#include "kernels/dispatch/udma_dispatch_schedule.h"\n'
            '#include "kernels/dispatch/udma_token_dispatch_schedule.h"\n' + restored[last:]
        )
        # Remove specialization guards from the two original sender bodies.
        macro = "DEEPEP_DIRECT_UDMA_TOKEN_SCHEDULE"
        restored = restored.replace(
            "    const bool token_schedule = ascend_deepep::udma::DispatchUsesTokenSchedule(tiling);\n", ""
        ).replace(
            "token_schedule ? ascend_deepep::udma::TokenWorkers",
            "tiling.udma_token_schedule ? ascend_deepep::udma::TokenWorkers",
        )
        restored = restored.replace(
            f"#if !defined({macro}) || {macro}\n    if (token_schedule)", "    if (tiling.udma_token_schedule)"
        )
        restored = restored.replace(
            f"    }}\n#endif\n#if !defined({macro}) || !{macro}\n    if (!token_schedule) {{", "    } else {"
        )
        restored = restored.replace(
            "    }\n#endif\n\n    const int32_t actual_recv_tokens", "    }\n\n    const int32_t actual_recv_tokens"
        )
        restored = restored.split('extern "C" [[bisheng::core_ratio', 1)[0]
    assert hashlib.sha256(restored.encode()).hexdigest() == BASELINE[relative]


def test_udma_trace_selects_the_upstream_implementation_with_identical_arguments(registry, compiler, preprocess_root):
    binary, _ = registry
    generated = subprocess.check_output([str(binary), "source", "udma"], text=True, timeout=30)
    compiled = preprocess(compiler, preprocess_root, "#define DEEPEP_JIT_SHARED_MODULE 1\n" + generated)
    compact = " ".join(compiled.split())
    args = (
        "x, x_scales, topk_idx, topk_weights, num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert, "
        "symmetric_buffer, recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, rank_prefix_matrix, "
        "channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, send_head, dispatch_plan, tiling, ffts_addr"
    )
    call = "DispatchUdmaKernelImpl<ascend_deepep::udma::"
    assert (
        f"if (tiling.dispatch_device_trace) {{ {call}DispatchDeviceTrace>( {args}); "
        f"}} else {{ {call}DisabledDispatchDeviceTrace>( {args}); }}"
    ) in compact
    shared_launch = (
        "direct_dispatch_udma_kernel<<<block_dim, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(kDispatchUbBytes), "
        f"stream>>>( {args.replace(', tiling,', ', *td,')});"
    )
    assert shared_launch in compact


@pytest.mark.parametrize(
    "transport,schedule,peer,token",
    [
        ("mte", "peer", False, False),
        ("udma", "peer", True, False),
        ("udma", "token", False, True),
        ("udma", "generic", True, True),
    ],
)
def test_real_preprocessed_senders_match_program(transport, schedule, peer, token, registry, compiler, tmp_path):
    binary, _ = registry
    args = ["source", transport] if schedule == "generic" else ["program", transport, schedule]
    generated = subprocess.check_output([str(binary), *args], text=True, timeout=30)
    # Use the actual project headers. Stub only external SDK/system headers.
    for path in (DIRECT / "kernels").rglob("*"):
        if path.is_file():
            for name in re.findall(r'^#include [<"]([^>"]+)[>"]', path.read_text(), re.MULTILINE):
                if not (DIRECT / name).exists():
                    stub = tmp_path / name
                    stub.parent.mkdir(parents=True, exist_ok=True)
                    stub.touch()
    for path in (DIRECT / "common").glob("*.h"):
        for name in re.findall(r'^#include [<"]([^>"]+)[>"]', path.read_text(), re.MULTILINE):
            if not (DIRECT / name).exists():
                (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / name).touch()
    result = subprocess.check_output(
        [
            compiler,
            "-E",
            "-P",
            "-x",
            "c++",
            "-nostdinc",
            "-D__CCE_KT_TEST__=1",
            "-DASCEND_DEEPEP_ARCH=3510",
            "-DEP_NUM_TOPK_IDX_BITS=64",
            "-I" + str(DIRECT),
            "-I" + str(tmp_path),
            "-",
        ],
        input=generated,
        text=True,
        timeout=30,
    )
    assert bool(re.search(r"void DispatchRemoteImpl\(", result)) is peer
    assert bool(re.search(r"::udma::DispatchRemote\(", result)) is peer
    assert bool(re.search(r"void DispatchTokenRemote\(", result)) is token
    assert bool(re.search(r"::udma::DispatchTokenRemote\(", result)) is token
    if transport == "udma":
        assert "token_schedule = ascend_deepep::udma::DispatchUsesTokenSchedule(tiling)" in result
        assert (
            "token_schedule ? ascend_deepep::udma::TokenWorkers" in result
            and "DispatchUsesTokenSchedule(td) ?" in result
        )
        assert ("return td.udma_token_schedule != 0;" in result) is (schedule == "generic")
        if schedule != "generic":
            assert f"return {int(token)} != 0;" in result
