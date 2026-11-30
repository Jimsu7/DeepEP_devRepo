"""Check the RoCE Dispatch build graph, packaged variants and collective preparation on CPU."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
PAYLOAD_SOURCES = (
    "csrc/kernels/dispatch/dispatch.cpp",
    "csrc/direct/kernels/dispatch/dispatch.cpp",
    "csrc/direct/kernels/dispatch/dispatch_udma.cpp",
)
LL_DEVICE = "deep_ep/include/deep_ep/impls/ep/dispatch.hpp"


def test_device_targets_keep_non_dispatch_aot(tmp_path):
    """Inspect CMake's actual per-target inputs, including merged Direct unity sources."""
    cmake = os.environ.get("CMAKE_COMMAND") or shutil.which("cmake")
    compiler = shutil.which("g++") or shutil.which("clang++")
    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
    if not cmake or not compiler or not (shutil.which("ninja") or shutil.which("make")):
        pytest.skip("Requires CMake, a host C++ compiler and a build tool")
    cann, sdk, build = (tmp_path / name for name in ("cann", "shmem", "build"))
    for library in (cann / "lib64/libascendcl.so", cann / "lib64/libruntime.so", sdk / "lib/libshmem.so"):
        library.parent.mkdir(parents=True, exist_ok=True)
        library.touch()
    manifest = {
        "cann_version": "9.2.0",
        "cann_timestamp": "fixture",
        "target": "Ascend950",
        "source_patches": [],
        "rdma_backend": "HNS_1825",
        "hns_1825_pi_on_chip": 1,
    }
    (sdk / "deepep-sdk.json").write_text(json.dumps({"build": manifest}))
    subprocess.run(
        [
            cmake,
            "-S",
            str(ROOT / "cmake/device"),
            "-B",
            str(build),
            "-G",
            generator,
            f"-DCMAKE_CXX_COMPILER={compiler}",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            f"-DDEEPEP_SOURCE_DIR={ROOT}",
            f"-DASCEND_HOME_PATH={cann}",
            f"-DSHMEM_ROOT={sdk}",
        ],
        check=True,
    )

    compiled = set()
    for cmd in json.loads((build / "compile_commands.json").read_text()):
        unit = Path(cmd["file"])
        if unit.is_relative_to(ROOT):
            compiled.add(unit.relative_to(ROOT).as_posix())
        else:
            # CMake emits absolute include paths for the sources in a unity translation unit.
            for name in re.findall(r'^#include "([^"]+\.cpp)"', unit.read_text(), re.MULTILINE):
                compiled.add(Path(name).relative_to(ROOT).as_posix())
    assert compiled.isdisjoint((*PAYLOAD_SOURCES, "csrc/kernels/dispatch/low_latency.cpp"))
    assert {
        "csrc/kernels/runtime/clock_alignment.cpp",
        "csrc/kernels/notify/notify.cpp",
        "csrc/kernels/combine/low_latency.cpp",
        "csrc/kernels/combine/combine.cpp",
        "csrc/kernels/combine/reuse.cpp",
        "csrc/kernels/combine/combine_ep8.cpp",
        "csrc/ubx/kernels/combine.cpp",
        "csrc/direct/kernels/abi.cpp",
        "csrc/direct/kernels/dispatch/dispatch_layout.cpp",
        "csrc/direct/kernels/notify/notify_dispatch.cpp",
        "csrc/direct/kernels/notify/notify_combine.cpp",
        "csrc/direct/kernels/combine/combine.cpp",
        "csrc/direct/kernels/combine/combine_udma.cpp",
        "csrc/direct/kernels/expand/expand.cpp",
        "csrc/direct/kernels/aggregate/aggregate.cpp",
    } <= compiled


@pytest.fixture(scope="module")
def installed_package(tmp_path_factory):
    from setuptools import Distribution

    from build_support import CheckedInstallLib, bundle_kernel_sources

    tmp = tmp_path_factory.mktemp("dispatch-wheel")
    staging, destination = tmp / "build", tmp / "install"
    bundle_kernel_sources(staging / "deep_ep", {"SHMEM_ROOT": tmp / "sdk"})
    install = CheckedInstallLib(Distribution())
    install.build_dir, install.install_dir = str(staging), str(destination)
    install.install()
    stamp = Path("deep_ep/_kernel_src/dispatch-sources.sha256")
    assert (destination / stamp).read_bytes() == (staging / stamp).read_bytes()
    return destination / "deep_ep"


@pytest.mark.parametrize("entry", (*PAYLOAD_SOURCES, LL_DEVICE))
def test_installed_dispatch_source_closure(entry, installed_package):
    """Follow project-owned includes through all branches using the wheel's install_lib payload."""
    kernel_src = installed_package / "_kernel_src"
    csrc, public = ROOT / "csrc", ROOT / "deep_ep/include"
    include_roots = [csrc, public]
    if entry.startswith("csrc/direct/"):
        include_roots.insert(0, csrc / "direct")
    pending = [ROOT / entry]
    visited = set()
    while pending:
        source = pending.pop()
        if source in visited:
            continue
        visited.add(source)
        if source.is_relative_to(csrc):
            installed = kernel_src / source.relative_to(ROOT)
        else:
            installed = installed_package / "include" / source.relative_to(public)
        assert installed.read_bytes() == source.read_bytes(), installed
        text = source.read_text(encoding="utf-8")
        for form, name in re.findall(r'^\s*#\s*include\s*(["<])([^">]+)[">]', text, re.MULTILINE):
            roots = [source.parent, *include_roots] if form == '"' else include_roots
            dependency = next(((root / name).resolve() for root in roots if (root / name).is_file()), None)
            if dependency is not None:
                pending.append(dependency)
    assert len(visited) > 1


def test_backend_cache_identity(tmp_path, monkeypatch):
    """Changing one backend's device source must leave the other backend's cache reusable."""
    import build_support

    root = tmp_path / "src"
    direct = root / "csrc/direct/kernels/dispatch/dispatch.cpp"
    mesh = root / "csrc/kernels/dispatch/dispatch.cpp"
    sdk = tmp_path / "shmem"
    shared = sdk / "include/shared.h"
    for path in (direct, mesh, shared):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
    monkeypatch.setattr(build_support, "ROOT", root)
    package = tmp_path / "package"

    def signatures():
        build_support.bundle_kernel_sources(package, {"SHMEM_ROOT": sdk})
        rows = (package / "_kernel_src/dispatch-sources.sha256").read_text().splitlines()
        assert len(rows) == 2
        result = dict(row.split() for row in rows)
        assert set(result) == {"mesh", "direct"}
        assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in result.values())
        return result

    first = signatures()
    direct.write_text("changed Direct Dispatch")
    second = signatures()
    assert first["direct"] != second["direct"]
    assert first["mesh"] == second["mesh"]
    shared.write_text("changed SDK")
    third = signatures()
    assert all(second[name] != third[name] for name in second)


def test_direct_program_selection(tmp_path, installed_package):
    """Preprocess the selected wheel source and inspect which Dispatch call sites survive."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Requires a host C++ compiler")
    selector = tmp_path / "select.cpp"
    selector.write_text(r"""
#include "jit/spec.hpp"
#include <iostream>

int main(int, char** argv) {
    const auto program = ascend_deepep::direct_jit::select(argv[1][0] == '1', argv[2][0] == '1');
    std::cout << program.cache_name << '\n' << program.entry_point << '\n' << program.source;
}
""")
    binary = tmp_path / "select"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(ROOT / "csrc/direct"), str(selector), "-o", str(binary)],
        check=True,
    )
    direct_root = installed_package / "_kernel_src/csrc/direct"
    # Isolate the device entry's preprocessing decisions from SDK intrinsics. The
    # source-closure test independently checks the real bundled project headers.
    stubs = tmp_path / "stubs"
    for name in ("dispatch.cpp", "dispatch_udma.cpp"):
        text = (direct_root / "kernels/dispatch" / name).read_text(encoding="utf-8")
        for header in re.findall(r'^#include "([^"]+)"', text, re.MULTILINE):
            target = stubs / header
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
    names = set()
    cases = [
        ("0", "0", "v1_dispatch_kernel", None),
        ("1", "0", "v1_dispatch_udma_kernel", "DispatchRemote"),
        ("1", "1", "v1_dispatch_udma_kernel", "DispatchTokenRemote"),
    ]
    for udma, token, expected_entry, expected_call in cases:
        cache_name, entry, source = subprocess.check_output([binary, udma, token], text=True).split("\n", 2)
        assert entry == expected_entry
        names.add(cache_name)
        unit = subprocess.run(
            [compiler, "-E", "-P", "-x", "c++", "-I", str(stubs), "-I", str(direct_root), "-"],
            input=source,
            text=True,
            capture_output=True,
            check=True,
        ).stdout
        for symbol in {"v1_dispatch_kernel", "v1_dispatch_udma_kernel"}:
            assert (f"void {symbol}(" in unit) == (symbol == expected_entry)
        for call in {"DispatchRemote", "DispatchTokenRemote"}:
            assert (f"::{call}(" in unit) == (call == expected_call)
    assert len(names) == len(cases)


@pytest.mark.parametrize("failed_rank", [None, 0, 1])
def test_direct_prepare_agreement_precedes_bootstrap(monkeypatch, failed_rank):
    pytest.importorskip("torch")
    from deep_ep.backends.direct import buffer

    steps = []

    def prepare(root, udma, token_schedule):
        steps.append("prepare")
        assert Path(root) == ROOT / "deep_ep"
        assert udma and token_schedule
        if failed_rank == 0:
            raise RuntimeError("local compile failure")

    def unique_id():
        steps.append("bootstrap")
        return b"uid"

    def gather(group, comm, size, value):
        if value is None or isinstance(value, str):
            steps.append("agree")
            return [value, "peer compile failure" if failed_rank == 1 else None]
        return [value, value]

    native = SimpleNamespace(
        get_shmem_bootstrap=lambda key: (0, b""),
        prepare_direct_dispatch=prepare,
        get_shmem_unique_id=unique_id,
    )
    monkeypatch.setattr(buffer, "load_native_module", lambda: native)
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", gather)
    args = (object(), None, 0, 2, 4096, "udma", False, None)
    if failed_rank is None:
        uid, _ = buffer._prepare_shmem_bootstrap(*args, udma_schedule="token")
        assert uid == b"uid"
        assert steps == ["prepare", "agree", "bootstrap"]
    else:
        with pytest.raises(RuntimeError, match=f"rank {failed_rank}: .*compile failure"):
            buffer._prepare_shmem_bootstrap(*args, udma_schedule="token")
        assert steps == ["prepare", "agree"]
