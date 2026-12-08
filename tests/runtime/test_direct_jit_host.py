"""Check the real Direct Host bridge with the production headers and with mock drivers.

This verifies preparation transactions, context separation, ABI source checks,
and every argument passed by the two payload Dispatch C launch interfaces. It does not
establish actual Bisheng compilation, ACL loading, or NPU communication.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIRECT = ROOT / "csrc/direct"


@pytest.mark.skipif(sys.platform != "linux", reason="DeepJIT uses Linux Host headers")
def test_direct_runtime_compiles_with_private_deepjit_headers(tmp_path):
    """Compile both SHMEM modes using the same include order and namespace as the wheel."""
    cmake = shutil.which("cmake")
    compiler = shutil.which("g++") or shutil.which("clang++")
    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles" if shutil.which("make") else None
    if not (cmake and compiler and generator):
        pytest.skip("Requires a host compiler, CMake and Ninja or Make")
    if not (ROOT / "third-party/deep_jit/include/deep_jit").is_dir():
        pytest.skip("Requires the locked DeepJIT checkout")

    # Configure the production Dispatch include rules. Only Torch discovery
    # and the external driver declarations are stubbed; DeepJIT is the real checkout.
    for name in ("cmake", "csrc", "scripts", "third-party"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    (tmp_path / "TorchConfig.cmake").write_text("set(Torch_FOUND TRUE)\n")
    stubs = ROOT / "tests/runtime/stubs"
    stream_header = tmp_path / "include/torch_npu/csrc/core/npu/NPUStream.h"
    stream_header.parent.mkdir(parents=True)
    stream_header.write_text(
        "#pragma once\n#include <acl/acl.h>\nnamespace c10_npu { aclrtStream getCurrentNPUStream(); }\n"
    )
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libtorch_npu.so").touch()
    (tmp_path / "empty.cpp").touch()
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.20)
project(direct_jit_host_headers LANGUAGES CXX)
set(Torch_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(TORCH_NPU_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
add_library(_C STATIC EXCLUDE_FROM_ALL empty.cpp)
include(cmake/DispatchJit.cmake)
foreach(mode IN ITEMS fixed dynamic)
    add_library(${mode} OBJECT csrc/direct/jit/runtime.cpp)
    target_compile_features(${mode} PRIVATE cxx_std_20)
    target_compile_definitions(${mode} PRIVATE DJ_DISABLE_GIL=1 ASCEND_DEEPEP_ARCH=3510 EP_NUM_TOPK_IDX_BITS=64)
    if(mode STREQUAL "dynamic")
        target_compile_definitions(${mode} PRIVATE DEEPEP_JIT_DYNAMIC_SHMEM=1)
    endif()
    target_include_directories(${mode} PRIVATE csrc/direct csrc include "${STUBS}")
    deepep_apply_dispatch_jit(${mode})
    get_target_property(definitions ${mode} COMPILE_DEFINITIONS)
    if(NOT "deep_jit=deepep_dispatch_deepjit" IN_LIST definitions)
        message(FATAL_ERROR "Dispatch headers must have a private runtime namespace")
    endif()
endforeach()
"""
    )
    build = tmp_path / "build"
    configure = [
        cmake,
        "-G",
        generator,
        "-S",
        tmp_path,
        "-B",
        build,
        f"-DCMAKE_CXX_COMPILER={compiler}",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DSTUBS={stubs}",
    ]
    for command in (configure, [cmake, "--build", build, "--target", "fixed", "dynamic", "--parallel", "2"]):
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        assert result.returncode == 0, result.stdout


BACKEND_STUB = r"""
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
using aclrtContext = void*;
using aclrtStream = void*;
namespace fake {
inline aclrtContext context = reinterpret_cast<void*>(1);
inline int arch = 3510;
inline bool active = false, preload_locked = false;
inline unsigned lookups = 0, builds = 0, loads = 0, launches = 0;
inline std::string fail_build, fail_load, wrong_symbol, last_name, last_artifact;
inline std::map<std::string, std::string> artifacts;
inline std::vector<std::vector<uint8_t>> arguments;
inline void* stream = nullptr;
inline uint32_t blocks = 0, ub = 0;
template<class T> std::vector<uint8_t> bytes(const T& value) {
    std::vector<uint8_t> result(sizeof(value));
    std::memcpy(result.data(), &value, sizeof(value));
    return result;
}
}
inline int aclrtGetCurrentContext(aclrtContext* result) { *result = fake::context; return 0; }
#define DJ_ACL_CHECK(expr) do { if ((expr) != 0) throw std::runtime_error("ACL failure"); } while (0)
#define DJ_HOST_ASSERT(expr, ...) do { if (!(expr)) throw std::runtime_error("Host assertion"); } while (0)
namespace deep_jit {
template<class T> T get_env(const std::string& name) { assert(name == "SHMEM_ROOT"); return T("/sdk"); }
struct Ascend {};
struct Config {
    std::filesystem::path shmem_device_archive;
    Config(std::filesystem::path root, std::string prefix, std::string signature,
           std::vector<std::filesystem::path>, std::vector<std::string>) {
        assert(root.is_absolute() && prefix == "EP_DIRECT" && !signature.empty());
    }
};
namespace ascend {
struct Kernel {
    std::string name, artifact;
    static std::shared_ptr<Kernel> load(const std::filesystem::path& path, int) {
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        assert(fake::preload_locked && !fake::active);
#endif
        const auto name = path.filename().string();
        if (fake::fail_load == name) throw std::runtime_error("load failed");
        ++fake::loads;
        return std::make_shared<Kernel>(Kernel{name, path.parent_path().filename().string()});
    }
    void check_entry(const std::string& expected) const {
        const auto actual = fake::wrong_symbol.empty() ? name : fake::wrong_symbol;
        if (actual != expected) throw std::runtime_error("wrong kernel symbol");
    }
};
}
struct Options { std::vector<std::string> bisheng_flags; };
struct LaunchOptions {
    void* stream = nullptr;
    unsigned num_blocks = 0;
    unsigned num_ubuf_bytes = 0;
    unsigned num_launch_timeout_secs = 0;
};
template<class Backend> struct Runtime {
    struct Device { int get_npu_arch() { return fake::arch; } } device;
    int env = 0;
    Options default_compiler_options;
    LaunchOptions default_launch_options;
    explicit Runtime(const Config& config) {
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        assert(config.shmem_device_archive == "/sdk/lib/libshmem_device.a");
#else
        assert(config.shmem_device_archive.empty());
#endif
    }
    std::filesystem::path compile_without_load(const std::string& name, const std::string& source) {
        assert(std::find(default_compiler_options.bisheng_flags.begin(), default_compiler_options.bisheng_flags.end(),
                         "-DMULTI_INSTANCE") != default_compiler_options.bisheng_flags.end());
        ++fake::lookups;
        if (fake::fail_build == name) throw std::runtime_error("compile failed");
        const auto hash = std::to_string(std::hash<std::string>{}(source));
        const auto artifact = name + "." + hash;
        if (!fake::artifacts.contains(artifact)) {
            ++fake::builds;
            fake::artifacts.emplace(artifact, source);
        }
        assert(fake::artifacts.at(artifact) == source);
        assert(source.find("static_assert(__builtin_offsetof") != std::string::npos);
        return std::filesystem::path("/fake") / artifact / name;
    }
    template<class... Args> void launch(const std::shared_ptr<ascend::Kernel>& kernel,
                                       const LaunchOptions& options, const Args&... args) {
        ++fake::launches;
        fake::last_name = kernel->name;
        fake::last_artifact = kernel->artifact;
        fake::arguments = {fake::bytes(args)...};
        fake::stream = options.stream;
        fake::blocks = options.num_blocks;
        fake::ub = options.num_ubuf_bytes;
    }
};
}
"""

HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <deep_jit/backend/ascend/backend.hpp>
#include <common/launch.h>
#include <common/types.h>
#include <jit/abi.hpp>
#include <jit/runtime.hpp>
#include <kernels/dispatch/jit_thunk.h>
using namespace ascend_deepep::direct_jit;
extern "C" uint64_t direct_aot_dispatch_split_abi_2();
static void mock_launcher(uint32_t blocks, void* stream, uint8_t* payload, uint8_t* tiling, uint64_t ffts) {
    assert(blocks == 13 && stream == fake::stream && payload == reinterpret_cast<uint8_t*>(0x100));
    const auto* td = reinterpret_cast<const ascend_deepep::DispatchTilingData*>(tiling);
    assert(td->instance_id == 17 && td->npu_timeout_cycles == 12345678 && ffts == 0x2012345678ULL);
    ++fake::launches;
}
DEEPEP_DIRECT_EXPORT_JIT_THUNK(test_payload, mock_launcher)
template<class F> void rejects(F action) {
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    assert(rejected);
}
void wrapper_cases();
void launch_mte();
void launch_udma(bool token_schedule);
void reject_unready_mte_launch();
void reject_unready_udma_launch();
void reject_invalid_launches();
int main(int argc, char** argv) {
    assert(argc == 2);
    assert(direct_aot_dispatch_split_abi_2() ==
           ((uint64_t(sizeof(ascend_deepep::DispatchTilingData)) << 32) |
            uint64_t(sizeof(ascend_deepep::CombineTilingData))));
    const std::string mode = argv[1];
    if (mode == "shared-thunk") {
        uint8_t* payload = reinterpret_cast<uint8_t*>(0x100);
        ascend_deepep::DispatchTilingData td{};
        td.instance_id = 17;
        td.npu_timeout_cycles = 12345678;
        uint64_t ffts = 0x2012345678ULL;
        fake::stream = reinterpret_cast<void*>(0x42);
        void* values[]{&payload, &td, &ffts};
        assert(std::string(deepep_jit_entry_name()) == "test_payload");
        deepep_jit_launch_test_payload(13, fake::stream, values);
        assert(fake::launches == 1);
        return 0;
    }
    if (mode == "abi") { std::cout << abi_source(); return 0; }
    rejects([] { ensure_prepared("mte"); });
    reject_unready_mte_launch();
    initialize("/package", {"/package/jit/direct"}, "complete-source-sdk-signature");
    rejects([] { initialize("/package", {}, "another-signature"); });
    rejects([] { prepare("mesh_clos"); });
    assert(fake::builds == 0 && fake::launches == 0);
    if (mode == "schedule") {
        rejects([] { prepare("mte", true); });
        prepare("udma", false);
        launch_udma(false);
        const auto peer = fake::last_artifact;
        fake::active = true;
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        ensure_prepared("udma", true);
        prepare("udma", true);
        launch_udma(true);
        assert(fake::builds == 1 && fake::loads == 1 && fake::last_artifact == peer);
        assert(fake::artifacts.at(peer).find("DEEPEP_DIRECT_UDMA_TOKEN_SCHEDULE") == std::string::npos);
#else
        rejects([] { ensure_prepared("udma", true); });
        rejects([] { launch_udma(true); });
        prepare("udma", true);
        launch_udma(true);
        assert(fake::builds == 2 && fake::loads == 2 && fake::last_artifact != peer);
        assert(fake::artifacts.at(peer).find("#define DEEPEP_DIRECT_UDMA_TOKEN_SCHEDULE 0") != std::string::npos);
        assert(fake::artifacts.at(fake::last_artifact).find("#define DEEPEP_DIRECT_UDMA_TOKEN_SCHEDULE 1") != std::string::npos);
#endif
        launch_udma(false);
        assert(fake::last_artifact == peer && prepared_entries().size() == 1);
    } else if (mode == "lifecycle") {
        prepare("mte");
        fake::active = true;
        prepare("mte");  // The preloaded transport remains usable.
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        rejects([] { prepare("udma"); });
        assert(fake::loads == 1 && fake::lookups == 1);
        fake::active = false;
#endif
        prepare("udma");
        assert(fake::loads == 2);
    } else if (mode == "cache") {
        prepare("mte");
        assert(fake::builds == 1 && fake::loads == 1);
        assert(prepared_entries().size() == 1);
        ensure_prepared("mte");
        rejects([] { ensure_prepared("udma"); });
        for (int i = 0; i != 100; ++i) prepare("mte");
        assert(fake::lookups == 1 && fake::loads == 1);
        for (const auto& [name, code] : fake::artifacts)
            assert(name.find("udma") == std::string::npos);
        prepare("udma");
        assert(fake::builds == 2 && fake::loads == 2);
        assert(prepared_entries().size() == 2);
    } else if (mode == "compile-failure" || mode == "load-failure" || mode == "wrong-symbol") {
        const std::string failing = "direct_dispatch_kernel";
        if (mode == "compile-failure") fake::fail_build = failing;
        if (mode == "load-failure") fake::fail_load = failing;
        if (mode == "wrong-symbol") fake::wrong_symbol = "unrelated_kernel";
        rejects([] { prepare("mte"); });
        rejects([] { ensure_prepared("mte"); });
        assert(prepared_entries().empty());
        reject_unready_mte_launch();
        assert(fake::launches == 0);
        fake::fail_build.clear(); fake::fail_load.clear(); fake::wrong_symbol.clear();
        prepare("mte");
        ensure_prepared("mte");
        assert(fake::builds == 1 && fake::loads == (mode == "wrong-symbol" ? 2U : 1U));
    } else if (mode == "other-failure") {
        prepare("mte");
        fake::fail_build = "direct_dispatch_udma_kernel";
        rejects([] { prepare("udma"); });
        ensure_prepared("mte");
        rejects([] { ensure_prepared("udma"); });
        assert(prepared_entries().size() == 1);
        reject_unready_udma_launch();
        assert(fake::launches == 0);
        launch_mte();
        assert(fake::launches == 1);  // The already-ready MTE backend remains usable.
        fake::fail_build.clear();
        prepare("udma");
        assert(prepared_entries().size() == 2 && fake::builds == 2);
    } else if (mode == "context") {
        prepare("udma");
        assert(fake::builds == 1 && fake::loads == 1);
        fake::context = reinterpret_cast<void*>(2);
        rejects([] { ensure_prepared("udma"); });
        reject_unready_udma_launch();
        prepare("udma");
        assert(fake::builds == 1 && fake::loads == 2);
        fake::context = reinterpret_cast<void*>(1);
        ensure_prepared("udma");
        prepare("udma");
        assert(fake::loads == 2);
    } else if (mode == "architecture") {
        fake::arch = 2201;
        rejects([] { prepare("mte"); });
        assert(fake::builds == 0);
        fake::arch = 3510;
        fake::context = nullptr;
        rejects([] { prepare("mte"); });
        assert(fake::builds == 0);
    } else if (mode == "wrappers") {
        prepare("mte"); prepare("udma");
        wrapper_cases();
        assert(fake::launches == 2);
        const auto builds = fake::builds, lookups = fake::lookups, loads = fake::loads;
        wrapper_cases();
        assert(fake::launches == 4);
        assert(fake::builds == builds && fake::lookups == lookups && fake::loads == loads);
        reject_invalid_launches();
        assert(fake::launches == 4);
    } else {
        assert(false);
    }
}
"""


def _wrapper_cases():
    """Compare raw Host launches with the original Bisheng call in each mixed-module thunk."""
    header = (DIRECT / "common/launch.h").read_text()
    declarations = [
        (name, parameters)
        for name, parameters in re.findall(r"ASCEND_DEEPEP_EXPORT void (\w+)\((.*?)\);", header, re.S)
        if name in {"direct_dispatch_kernel_do", "direct_dispatch_udma_plan_kernel_do"}
    ]
    device_sources = {
        "direct_dispatch_kernel_do": DIRECT / "kernels/dispatch/dispatch.cpp",
        "direct_dispatch_udma_plan_kernel_do": DIRECT / "kernels/dispatch/dispatch_udma.cpp",
    }
    lines = ["void wrapper_cases() {\n"]
    helpers = []
    invalid = []
    assert len(declarations) == 2
    for index, (name, parameters) in enumerate(declarations):
        body = re.search(
            r"static void LaunchSharedPayload\(.*?\)\s*\{(.*?)\n\}",
            device_sources[name].read_text(),
            re.S,
        ).group(1)
        device_call = re.search(r"(\w+)<<<.*?>>>\((.*?)\);", body, re.S)
        symbol, original_args = device_call.groups()
        params = [re.search(r"(\w+)$", p.strip()).group(1) for p in parameters.split(",")]
        tiling = re.search(r"reinterpret_cast<ascend_deepep::(\w+)\*>\(tiling_host\)", body)
        lines.append("{\n")
        if tiling:
            lines.append(
                f"ascend_deepep::{tiling.group(1)} td; "
                f"std::fill_n(reinterpret_cast<unsigned char*>(&td), sizeof(td), {index + 1});\n"
            )
        values = {
            "block_dim": "uint32_t(13)",
            "stream": "reinterpret_cast<void*>(0x4321)",
            "ffts_addr": "uint64_t(0xfedcba9876543210ULL)",
        }
        for number, param in enumerate(params):
            if param not in values:
                values[param] = (
                    "reinterpret_cast<uint8_t*>(&td)"
                    if param == "tiling_host"
                    else f"reinterpret_cast<uint8_t*>({0x1000 + number * 32})"
                )
        call = ", ".join(values[param] for param in params)
        transport = "udma" if "udma" in name else "mte"
        helpers.append(
            f"void reject_unready_{transport}_launch() {{\n"
            f"ascend_deepep::{tiling.group(1)} td{{}};\n"
            f"rejects([&] {{ {name}({call}); }});\n}}\n"
        )
        if transport == "udma":
            lines.append("td.udma_token_schedule = 0;\n")
            helpers.append(
                f"void launch_udma(bool token_schedule) {{\nascend_deepep::{tiling.group(1)} td{{}};\n"
                f"td.udma_token_schedule = token_schedule;\n{name}({call});\n}}\n"
            )
        if transport == "mte":
            helpers.append(f"void launch_mte() {{\nascend_deepep::{tiling.group(1)} td{{}};\n{name}({call});\n}}\n")
        invalid.append("{\n" + f"ascend_deepep::{tiling.group(1)} td{{}};\n")
        for field, value in (("block_dim", "uint32_t(0)"), ("tiling_host", "nullptr")):
            args = ", ".join(value if param == field else values[param] for param in params)
            invalid.append(f"rejects([&] {{ {name}({args}); }});\n")
        invalid.append("}\n")
        lines.append(f"{name}({call});\n")
        expected = []
        for arg in original_args.split(","):
            arg = arg.strip()
            expected.append("fake::bytes(td)" if arg == "*td" else f"fake::bytes({values[arg]})")
        lines.append("assert(fake::arguments == std::vector<std::vector<uint8_t>>({" + ", ".join(expected) + "}));\n")
        lines.append(f'assert(fake::last_name == "{symbol}");\n')
        ub = 216 * 1024 - 64  # Ascend950 reserves the SIMT instance context in shared UB.
        lines.append(
            f"assert(fake::blocks == 13 && fake::ub == {ub} && fake::stream == reinterpret_cast<void*>(0x4321));\n"
        )
        lines.append("}\n")
    return "".join(lines) + "}\n" + "".join(helpers) + "void reject_invalid_launches() {\n" + "".join(invalid) + "}\n"


@pytest.fixture(scope="module", params=[False, True], ids=["fixed-meta", "dynamic-meta"])
def host_bridge(tmp_path_factory, request):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Requires a host C++ compiler")
    directory = tmp_path_factory.mktemp("direct-jit-host")
    stub = directory / "include/deep_jit/backend/ascend/backend.hpp"
    stub.parent.mkdir(parents=True)
    stub.write_text(BACKEND_STUB)
    preload = directory / "include/runtime/jit_preload.hpp"
    preload.parent.mkdir()
    preload.write_text(
        "namespace deepep { struct PreloadLock {\n"
        '    PreloadLock() { if (fake::active) throw std::runtime_error("late load"); fake::preload_locked = true; }\n'
        "    ~PreloadLock() { fake::preload_locked = false; }\n"
        "}; }\n"
    )
    harness = directory / "harness.cpp"
    harness.write_text(HARNESS + _wrapper_cases())
    binary = directory / "host-bridge"
    flags = [
        compiler,
        *(["-DDEEPEP_JIT_DYNAMIC_SHMEM=1"] if request.param else []),
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DASCEND_DEEPEP_ARCH=3510",
        "-DEP_NUM_TOPK_IDX_BITS=64",
    ]
    subprocess.run(
        [
            *flags,
            "-I" + str(directory / "include"),
            "-I" + str(DIRECT),
            str(DIRECT / "jit/runtime.cpp"),
            str(DIRECT / "kernels/abi.cpp"),
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary, flags, directory


@pytest.mark.parametrize(
    "case",
    [
        "cache",
        "schedule",
        "compile-failure",
        "load-failure",
        "wrong-symbol",
        "other-failure",
        "context",
        "architecture",
        "wrappers",
        "shared-thunk",
        "lifecycle",
    ],
)
def test_actual_host_bridge_with_fake_compiler_and_acl(host_bridge, case):
    binary, _, _ = host_bridge
    subprocess.run([str(binary), case], check=True, capture_output=True, text=True)


def test_generated_device_checks_cover_dispatch_tiling_and_reject_abi_mismatch(host_bridge):
    binary, flags, directory = host_bridge
    generated = subprocess.check_output([str(binary), "abi"], text=True)
    types = (DIRECT / "common/types.h").read_text()
    expected = set()
    for name, body in re.findall(r"struct alignas\(8\) (\w+) \{(.*?)\n\};", types, re.S):
        if name != "DispatchTilingData":
            assert f"sizeof(ascend_deepep::{name})" not in generated
            assert f"alignof(ascend_deepep::{name})" not in generated
            continue
        assert f"sizeof(ascend_deepep::{name})" in generated
        assert f"alignof(ascend_deepep::{name})" in generated
        expected.update((name, field) for field in re.findall(r"uint(?:32|64)_t\s+(\w+)", body))
    actual = set(re.findall(r"__builtin_offsetof\(ascend_deepep::(\w+), (\w+)\)", generated))
    assert actual == expected
    source = directory / "device-abi.cpp"
    source.write_text(generated + "\nint main() {}\n")
    command = [*flags, "-I" + str(DIRECT), "-fsyntax-only", str(source)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    changed = generated.replace("DispatchTilingData, rank) == 0", "DispatchTilingData, rank) == 4")
    assert changed != generated
    source.write_text(changed)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "static assertion failed" in result.stderr
