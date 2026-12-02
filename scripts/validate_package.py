# Copyright (c) 2026, Lu Lu

"""Build wheel/sdist, install into a fresh venv, and test outside the checkout.

No packages are installed into the caller's environment. --system-site-packages
explicitly reuses a provisioned framework/SDK Python environment, not a claim
of complete dependency isolation. CANN remains external; the wheel carries SHMEM.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import venv
import zipfile


def run(command, cwd, env, timeout=1800):
    print("Running:", " ".join(map(str, command)), flush=True)
    with subprocess.Popen(list(map(str, command)), cwd=cwd, env=env, start_new_session=True) as process:
        try:
            status = process.wait(timeout=timeout)
        except BaseException:
            # Kill only the process group created for this command, including
            # torchrun workers. Never leave orphaned device users after timeout.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if status:
            raise subprocess.CalledProcessError(status, command)


def one(directory, pattern):
    matches = list(directory.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern} in {directory}; found {len(matches)}")
    return matches[0]


def inspect_wheel(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len([n for n in names if n.startswith("deep_ep/_C.") and n.endswith(".so")]) != 1:
            raise RuntimeError("Wheel must contain exactly one native extension")
        if "deep_ep/_build_info.json" not in names:
            raise RuntimeError("Missing build identity")
        if any(n.startswith(("tests/", "benchmarks/", "csrc/")) for n in names):
            raise RuntimeError("Unexpected package content")
        if len([n for n in names if n.endswith("deepseek-deepep.LICENSE")]) != 1:
            raise RuntimeError("Wheel must include the adopted API's third-party license")
        info = json.loads(archive.read("deep_ep/_build_info.json"))
        megamoe_enabled = info.get("megamoe", {}).get("enabled", False)
        component = "deep_ep_experimental/megamoe/"
        members = [n for n in names if n.startswith(component)]
        if any(component in n and not n.startswith(component) for n in names):
            raise RuntimeError("Wheel contains nested MegaMoE staging")
        if megamoe_enabled:
            required = (
                "__init__.py",
                "api.py",
                "_bf16.py",
                "_autograd.py",
                "benchmark.py",
                "configs/smoke.json",
                "libmegamoe_kernel.so",
            )
            libraries = [n for n in members if n.endswith(".so")]
            extensions = [n for n in libraries if n.startswith(component + "_C.")]
            if len(extensions) != 1 or any(component + n not in names for n in required):
                raise RuntimeError("Incomplete MegaMoE wheel")
            if len(libraries) != 2:
                raise RuntimeError("MegaMoE wheel must contain exactly one Host extension and one device library")
        elif members:
            raise RuntimeError("MegaMoE payload in an OFF wheel; use a fresh build directory")
        component = "deep_ep_experimental/ep_gmm_fused/"
        if any(component in n and not n.startswith(component) for n in names):
            raise RuntimeError("Wheel contains nested EP_GMM_FUSED staging artifacts")
        if info.get("ep_gmm_fused", {}).get("enabled", False):
            if len([n for n in names if n.startswith(component + "_C.") and n.endswith(".so")]) != 1:
                raise RuntimeError("EP_GMM_FUSED wheel must contain exactly one component extension")
            required = {
                "__init__.py",
                "_build_info.json",
                "NOTICE.md",
                "upstream.json",
                "licenses/shmem/LICENSE",
                "licenses/catccos/LICENSE",
                "licenses/catlass/LICENSE",
            }
            missing = sorted(component + name for name in required if component + name not in names)
            if missing:
                raise RuntimeError(f"Incomplete EP_GMM_FUSED wheel: {missing}")
            if any(n.startswith(component + ".libs/") for n in names):
                raise RuntimeError("EP_GMM_FUSED must share the core SHMEM runtime, not carry a second copy")
            component_info = json.loads(archive.read(component + "_build_info.json"))
            if (
                not info.get("shmem", {}).get("revision")
                or component_info.get("shmem_revision") != info["shmem"]["revision"]
            ):
                raise RuntimeError("EP_GMM_FUSED and the core runtime must use the same SHMEM revision")
        elif any(n.startswith(component) for n in names):
            raise RuntimeError("Core wheel contains disabled EP_GMM_FUSED artifacts")

        kernel_capabilities = {
            "elastic-notify-metadata-v6",
            "elastic-notify-metadata-v7",
            "elastic-dispatch-expanded-v1",
            "elastic-combine-expanded-v3",
        }
        if kernel_capabilities.intersection(info.get("capabilities", [])):
            if "deep_ep/libdeepep_kernels.so" not in names:
                raise RuntimeError("Kernel capabilities require their packaged Device library")
        if "deep_ep/libdeepep_notify.so" in names:
            raise RuntimeError("Wheel contains a stale libdeepep_notify.so; rebuild the package")
        sources = info.get("jit_sources", {})
        mesh_jit = info.get("machine_backends", {}).get("mesh_clos", {}).get("device_jit")
        if mesh_jit is not None:
            if mesh_jit != {"schema": 1, "scope": "dispatch", "source_root": "jit/kernels/dispatch"}:
                raise RuntimeError("Invalid Mesh Device JIT metadata")
            required_mesh = {
                "DeepJIT.LICENSE",
                "kernels/dispatch/dispatch_impl.hpp",
                "kernels/dispatch/low_latency.cpp",
                "kernels/dispatch/low_latency/dispatch_server_dedup_kernel.h",
            }
            if not isinstance(sources, dict) or not required_mesh.issubset(sources):
                raise RuntimeError("Incomplete Mesh Device JIT source manifest")
        direct_jit = [
            info.get("machine_backends", {}).get(backend, {}).get("device_jit")
            for backend in ("mesh_pcie", "global_clos")
        ]
        if any(direct_jit):
            expected_jit = {"schema": 2, "scope": "dispatch", "source_root": "jit/direct"}
            if any(entry != expected_jit for entry in direct_jit):
                raise RuntimeError("Invalid Direct Device JIT metadata")
            if "deep_ep/libdeepep_clos_kernels.so" not in names or any(
                info["machine_backends"][backend].get("device_library") != "libdeepep_clos_kernels.so"
                for backend in ("mesh_pcie", "global_clos")
            ):
                raise RuntimeError("Direct AOT operators require their packaged Device library")
            if len([n for n in names if n.startswith("deep_ep/_clos_C.") and n.endswith(".so")]) != 1:
                raise RuntimeError("Direct Device JIT requires exactly one Host extension")
            required_sources = {
                "DeepJIT.LICENSE",
                "direct/common/types.h",
                "direct/common/launch.h",
                "direct/kernels/dispatch/dispatch.cpp",
                "direct/kernels/dispatch/dispatch_udma.cpp",
                "direct/common/dispatch_channel_metadata.h",
                "direct/kernels/dispatch/channel_metadata.h",
                "direct/kernels/dispatch/dispatch_device_trace.h",
                "direct/kernels/common/udma_shared_sender.h",
                "direct/kernels/dispatch/udma_dispatch_sender.h",
                "direct/kernels/dispatch/udma_dispatch_scale_ready.h",
                "direct/kernels/dispatch/udma_dispatch_schedule.h",
                "direct/kernels/dispatch/udma_token_dispatch_schedule.h",
            }
            if not isinstance(sources, dict) or not required_sources.issubset(sources):
                raise RuntimeError("Incomplete Direct Device JIT source manifest")
            direct_cpp = {name for name in sources if name.startswith("direct/") and name.endswith(".cpp")}
            if direct_cpp != {"direct/kernels/dispatch/dispatch.cpp", "direct/kernels/dispatch/dispatch_udma.cpp"}:
                raise RuntimeError("Direct Device JIT must package only payload Dispatch entry sources")
        if mesh_jit is not None or any(direct_jit):
            packaged = {
                n.removeprefix("deep_ep/jit/") for n in names if n.startswith("deep_ep/jit/") and not n.endswith("/")
            }
            if packaged != set(sources):
                raise RuntimeError("Device JIT source payload differs from its manifest")
            for name, digest in sources.items():
                if hashlib.sha256(archive.read("deep_ep/jit/" + name)).hexdigest() != digest:
                    raise RuntimeError(f"Corrupt Device JIT source: {name}")
        operations = info.get("communication_operations")
        known = {
            "Buffer.get_dispatch_layout",
            "Buffer.dispatch",
            "Buffer.combine",
            "ElasticBuffer.dispatch",
            "ElasticBuffer.combine",
        }
        if (
            not isinstance(operations, list)
            or any(not isinstance(operation, str) or operation not in known for operation in operations)
            or len(operations) != len(set(operations))
        ):
            raise RuntimeError("Invalid or unknown communication_operations build metadata")
        runtime = info.get("shmem_runtime", {})
        required_runtime = {
            "libshmem.so",
            "libshmem_utils.so",
            "aclshmem_bootstrap_config_store.so",
            "aclshmem_bootstrap_uid.so",
        }
        if set(runtime) != required_runtime:
            raise RuntimeError("Wheel must contain the complete SHMEM runtime manifest")
        if not any(n.endswith("cann.LICENSE") for n in names):
            raise RuntimeError("Missing CANN license for bundled SHMEM")
        for name, digest in runtime.items():
            member = "deep_ep/.libs/" + name
            if member not in names or hashlib.sha256(archive.read(member)).hexdigest() != digest:
                raise RuntimeError(f"Missing or corrupt bundled SHMEM library: {name}")
        if {n.removeprefix("deep_ep/.libs/") for n in names if n.startswith("deep_ep/.libs/")} != required_runtime:
            raise RuntimeError("Unexpected files in the bundled SHMEM runtime")
        return info


def resolve_component_paths(env, source):
    # A rebuild from an unpacked sdist must use the same provisioned SDKs.
    if env.get("DEEPEP_BUILD_EP_GMM_FUSED", "OFF").upper() not in {"ON", "1", "TRUE"}:
        return
    for name, default in (
        ("CATCCOS_SOURCE_PATH", source / "third-party/catccos"),
        ("SHMEM_SOURCE_PATH", source / "third-party/shmem"),
    ):
        env[name] = str(Path(env.get(name, default)).resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New, dedicated artifact directory")
    parser.add_argument("--system-site-packages", action="store_true")
    parser.add_argument(
        "--wheelhouse",
        type=Path,
        help="Use only pre-downloaded build/test wheels (offline)",
    )
    parser.add_argument("--runtime-ranks", type=int, choices=[0, 2, 4, 8], default=0)
    parser.add_argument(
        "--ep-roundtrip",
        choices=("npu-stub", "native"),
        help="After installation, run the EP2 NPU Tensor dispatch/expert/combine suite (explicit backend)",
    )
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Package validation requires Python assertions; unset PYTHONOPTIMIZE and do not use -O")
    source = Path(__file__).resolve().parents[1]
    if sys.platform != "linux":
        parser.error("Native package validation requires Linux")
    output = args.output.resolve()
    if output == source or source.is_relative_to(output):
        parser.error("output cannot contain the source tree")
    if args.ep_roundtrip and output.is_relative_to(source):
        parser.error("EP roundtrip output must be outside the source tree")
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    # sdist 不包含子模块源码；两次构建必须使用原 checkout 的同一份依赖。
    env.setdefault("SHMEM_ROOT", str(source / "third-party/shmem/install/shmem"))
    env.setdefault("CATLASS_ROOT", str(source / "third-party/catlass"))
    env.pop("PYTHONPATH", None)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    resolve_component_paths(env, source)
    if args.ep_roundtrip:
        if __package__:
            from .validate_ep import validate_devices
        else:
            from validate_ep import validate_devices

        try:
            validate_devices(env.get("ASCEND_RT_VISIBLE_DEVICES"))
        except ValueError as error:
            parser.error(str(error))
        if args.runtime_ranks not in (0, 2):
            parser.error("EP roundtrip uses exactly two devices; runtime-ranks must be 0 or 2")
        if args.ep_roundtrip == "native" and not env.get("DEEPEP_SHMEM_ENDPOINT"):
            parser.error("Native EP roundtrip requires DEEPEP_SHMEM_ENDPOINT")
    if args.runtime_ranks:
        devices = env.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if (
            not env.get("DEEPEP_SHMEM_ENDPOINT")
            or len(devices) != args.runtime_ranks
            or any(not device.isdecimal() for device in devices)
            or len(set(devices)) != len(devices)
        ):
            parser.error("Runtime tests require an explicit, distinct device per rank and DEEPEP_SHMEM_ENDPOINT")
    virtual = output / "venv"
    venv.EnvBuilder(with_pip=True, system_site_packages=args.system_site_packages).create(virtual)
    python = virtual / "bin/python"
    dependencies = [
        python,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--timeout",
        "20",
        "--retries",
        "1",
        "-r",
        source / "requirements-build.txt",
        "-r",
        source / "requirements-dev.txt",
    ]
    if args.wheelhouse:
        dependencies.extend(["--no-index", "--find-links", args.wheelhouse.resolve()])
    run(dependencies, output, env)
    run(
        [
            python,
            "-m",
            "pytest",
            "--require-framework",
            "--junitxml=" + str(output / "source-tests.xml"),
        ],
        source,
        env,
    )
    run(
        [
            python,
            "-m",
            "build",
            "--sdist",
            "--wheel",
            "--no-isolation",
            "--outdir",
            output / "dist",
            source,
        ],
        output,
        env,
    )
    wheel = one(output / "dist", "*.whl")
    info = inspect_wheel(wheel)
    unpacked = output / "sdist"
    unpacked.mkdir()
    with tarfile.open(one(output / "dist", "*.tar.gz")) as archive:
        for member in archive.getmembers():
            target = (unpacked / member.name).resolve()
            if not target.is_relative_to(unpacked) or not (member.isfile() or member.isdir()):
                raise RuntimeError("Unsafe source archive member")
        archive.extractall(unpacked, filter="data")
    rebuild_source = one(unpacked, "*")
    run(
        [
            python,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            output / "rebuilt",
            rebuild_source,
        ],
        output,
        env,
    )
    rebuilt = one(output / "rebuilt", "*.whl")
    if inspect_wheel(rebuilt) != info:
        raise RuntimeError("sdist rebuild has a different capability/build identity")
    with zipfile.ZipFile(wheel) as original, zipfile.ZipFile(rebuilt) as reconstructed:
        original_files = {
            name: original.read(name)
            for name in original.namelist()
            if name.startswith(("deep_ep/", "deep_ep_experimental/")) and ".so" not in Path(name).suffixes
        }
        reconstructed_files = {
            name: reconstructed.read(name)
            for name in reconstructed.namelist()
            if name.startswith(("deep_ep/", "deep_ep_experimental/")) and ".so" not in Path(name).suffixes
        }
        if original_files != reconstructed_files:
            raise RuntimeError("sdist rebuild changed installed Python/metadata content")
    run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--ignore-installed",
            "--no-deps",
            "--no-index",
            wheel,
        ],
        output,
        env,
    )
    probe = (
        "import pathlib,sys,json; import deep_ep; from deep_ep._native import require_native; "
        "root=pathlib.Path(sys.prefix).resolve(); p=pathlib.Path(deep_ep.__file__).resolve(); "
        "assert p.is_relative_to(root), 'Package shadowed by another installation'; "
        "m=require_native('installation check'); assert pathlib.Path(m.__file__).resolve().is_relative_to(root); "
        "import torch,torch_npu; assert not torch.npu.is_initialized(); print('Installed native package verified')"
    )
    if info.get("ep_gmm_fused", {}).get("enabled", False):
        # Both extensions must coexist and load exactly the same external SDK.
        probe += (
            "; import deep_ep_experimental.ep_gmm_fused._C as component; "
            "assert pathlib.Path(component.__file__).resolve().is_relative_to(root); "
            "loaded={pathlib.Path(line.split(maxsplit=5)[5]).resolve() "
            "for line in pathlib.Path('/proc/self/maps').read_text().splitlines() "
            "if len(line.split(maxsplit=5)) == 6 "
            "and pathlib.Path(line.split(maxsplit=5)[5]).name.startswith('libshmem.so')}; "
            "assert loaded == {pathlib.Path(m.shmem_library_path()).resolve()}, loaded; "
            "assert not torch.npu.is_initialized(); print('Installed shared EP_GMM_FUSED runtime verified')"
        )
    run([python, "-I", "-c", probe], output, env, 120)
    megamoe = info.get("megamoe", {})
    if megamoe.get("enabled"):
        probe_megamoe = (
            "import pathlib,sys,torch,torch_npu; from deep_ep_experimental.megamoe.api import _extension; "
            "m=_extension(); assert pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve()); "
            "assert m.quantized_enabled and m.bf16_enabled; "
            "assert callable(m.Plan.forward) and callable(m.BF16Plan.forward) and callable(m.BF16Plan.backward); "
            f"assert m.timer_enabled is {megamoe['timer']!r}; "
            "assert not torch.npu.is_initialized(); print('Installed MegaMoE extension verified')"
        )
        run([python, "-I", "-c", probe_megamoe], output, env, 120)
    # Copy tests, not the Python package: sys.path cannot select checkout code.
    shutil.copytree(source / "tests", output / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(
        source / "benchmarks",
        output / "benchmarks",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(source / "pytest.ini", output / "pytest.ini")
    # Keep source-dependent checks runnable without putting the checkout on sys.path.
    for name in ("csrc", "scripts"):
        (output / name).symlink_to(source / name, target_is_directory=True)
    run(
        [
            python,
            "-m",
            "pytest",
            "--require-framework",
            "--junitxml=installed-tests.xml",
            "tests",
        ],
        output,
        env,
    )
    if args.runtime_ranks:
        run(
            [
                python,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                args.runtime_ranks,
                output / "tests/runtime/device_probe.py",
            ],
            output,
            env,
            600,
        )
    if args.ep_roundtrip:
        run(
            [
                python,
                source / "scripts/validate_ep.py",
                "--backend",
                args.ep_roundtrip,
                "--output",
                output / "ep-roundtrip",
            ],
            output,
            env,
            3700,
        )
    result = {
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "build_info": info,
        "runtime_ranks": args.runtime_ranks,
        "framework_dependencies_reused": args.system_site_packages,
        "ep_backend": args.ep_roundtrip,
        "npu_tensor_roundtrip_tested": args.ep_roundtrip is not None,
        "ep_communication_tested": args.ep_roundtrip == "native",
    }
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
