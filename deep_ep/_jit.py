# Copyright (c) 2026, Lu Lu
"""Dispatch JIT configuration and Mesh kernel preparation."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
from threading import Lock

_initialization_lock = Lock()


def content_signature(roots):
    """Hash every dependency byte, sharing enumeration and reads for overlaps.

    The byte stream is unchanged from the original per-root rglob implementation,
    including root order and duplicate logical entries. Only work within this
    invocation is shared; timestamps never stand in for dependency contents.
    """
    roots = [Path(root) for root in roots]
    for root in roots:
        if not root.is_dir():
            raise RuntimeError(f"Dispatch JIT dependency directory is missing: {root}")
    canonical = [root.resolve() for root in roots]
    inventories = {}
    for root in sorted(set(canonical), key=lambda path: len(path.parts)):
        parent = next((path for path in inventories if root.is_relative_to(path)), None)
        if parent is not None:
            inventories[root] = tuple(path for path in inventories[parent] if path.is_relative_to(root))
            continue
        pending, files = [root], []
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    # rglob does not descend through directory symlinks. A file
                    # symlink does contribute its target bytes under its own name.
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif entry.is_file():
                        files.append(Path(entry.path))
        inventories[root] = tuple(sorted(files))
    remaining = Counter(path for root in canonical for path in inventories[root])
    shared = {}
    digest = hashlib.sha256()
    for index, root in enumerate(canonical):
        prefix_length = len(root.parts)
        for path in inventories[root]:
            # Inventory membership already establishes this root prefix. Taking
            # the suffix avoids pathlib's repeated ancestor walk per entry.
            relative_name = "/".join(path.parts[prefix_length:])
            name = f"{index}/{relative_name}".encode()
            data = shared.get(path)
            if data is None:
                data = path.read_bytes()
                if remaining[path] > 1:
                    shared[path] = data
            digest.update(len(name).to_bytes(8, "little"))
            digest.update(name)
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
            remaining[path] -= 1
            if not remaining[path]:
                shared.pop(path, None)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _library_root():
    """Resolve the installed package once, without import-time filesystem work."""
    return Path(__file__).resolve().parent


def initialize(module, library_root):
    with _initialization_lock:
        return _initialize(module, str(library_root))


def preload_mesh(module, *, low_latency=False):
    """Prepare Mesh entries before submission so ranks can exchange preparation failures."""
    dynamic = getattr(module, "shmem_dynamic_meta", False)
    if dynamic or low_latency:
        initialize(module, _library_root())
    if dynamic:
        module.preload_mesh_dispatch_jit()
    if low_latency:
        module.prepare_mesh_ll_dispatch_jit()


@lru_cache(maxsize=None)
def _initialize(module, library_root):
    includes, signature = _configuration(module, library_root)
    module.init_dispatch_jit(str(Path(library_root).resolve()), includes, signature)


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dynamic_shmem_archive_digest(package, sdk, loaded_library, loaded_digest):
    # The wheel preloads its own libshmem.so; Bisheng also consumes the headers,
    # device archive and link-time libshmem.so under the selected SHMEM_ROOT.
    # All must belong to the SDK recorded when this wheel was built.
    info_path = package / "_build_info.json"
    try:
        identity = json.loads(info_path.read_text(encoding="utf-8"))["shmem"]
        expected = identity["sha256"]
        if identity["metadata_mode"] != "dynamic" or not isinstance(expected, dict):
            raise ValueError("missing dynamic SHMEM identity")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Missing or invalid dynamic SHMEM build identity: {info_path}") from exc

    host_key, archive_key = "lib/libshmem.so", "lib/libshmem_device.a"
    headers = {
        path.relative_to(sdk).as_posix()
        for directory in (sdk / "include", sdk / "src")
        for path in directory.rglob("*")
        if path.suffix in {".h", ".hpp"} and path.is_file()
    }
    names = headers | {host_key, archive_key}
    for key in ("include/host_device/shmem_common_macros.h", "src/host_device/shmem_device_symbol.h"):
        if key not in headers:
            raise RuntimeError(f"Dynamic SHMEM SDK is missing {key}")
    if names != expected.keys():
        differing = sorted(names.symmetric_difference(expected))
        raise RuntimeError(f"Dynamic SHMEM SDK inputs differ from the installed wheel: {', '.join(differing)}")
    if loaded_digest != expected[host_key]:
        raise RuntimeError("Loaded SHMEM library differs from the installed wheel: lib/libshmem.so")
    for key in sorted(names):
        path = sdk / key
        if not path.is_file():
            raise RuntimeError(f"Dynamic SHMEM SDK is missing {path}")
        digest = loaded_digest if key == host_key and path.samefile(loaded_library) else _file_sha256(path)
        if digest != expected[key]:
            raise RuntimeError(f"Dynamic SHMEM SDK differs from the installed wheel: {key}")
    return expected[archive_key]


def _configuration(module, library_root, *, source_directory="jit/kernels", include_directory="jit"):
    """Resolve and hash one backend's source tree plus its actual SDK dependencies.

    Direct calls this only on first Direct use, with its own include namespace.
    Mesh+Clos never enumerates the installed Direct source tree.
    """
    library_root = Path(library_root).resolve()
    cann_root = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    shmem_root = os.environ.get("SHMEM_ROOT")
    if not cann_root or not shmem_root:
        raise RuntimeError("Dispatch JIT requires ASCEND_HOME_PATH (or ASCEND_TOOLKIT_HOME) and SHMEM_ROOT")
    cann, shmem = Path(cann_root).resolve(), Path(shmem_root).resolve()
    tikcpp = cann / "compiler/tikcpp"
    arch_include = cann / f"{platform.machine()}-linux/include"
    includes = [
        library_root / include_directory,
        cann / "include",
        arch_include,
        tikcpp,
        tikcpp / "tikcfw",
        tikcpp / "tikcfw/impl",
        tikcpp / "tikcfw/interface",
        shmem / "include",
        shmem / "src",
        shmem / "src/device",
        shmem / "src/device_simt",
    ]
    rt_candidates = [
        cann / "include/runtime",
        cann / "include/experiment/runtime",
        cann / "include",
        cann / "include/acl/runtime",
        cann / "runtime/include",
        arch_include / "runtime",
        arch_include / "experiment/runtime",
        arch_include / "acl/runtime",
        arch_include,
        cann / "pkg_inc/runtime",
        cann / f"{platform.machine()}-linux/pkg_inc/runtime",
        cann / f"{platform.machine()}-linux/runtime/include",
    ]
    compatibility = next((path for path in rt_candidates if (path / "rt.h").is_file()), None)
    if compatibility is not None and compatibility not in includes:
        includes.append(compatibility)
    includes = [path for path in includes if path.is_dir()]
    # DeepJIT's upstream compiler command concatenates paths without quoting.
    for path in [library_root, cann, shmem, *includes]:
        if not re.fullmatch(r"[A-Za-z0-9_./:+-]+", str(path)):
            raise RuntimeError(f"Dispatch JIT paths contain whitespace or shell metacharacters: {path}")
    asc_candidates = [
        cann / f"{platform.machine()}-linux/asc/include/adv_api",
        cann / "asc/include/adv_api",
        cann / "aarch64-linux/asc/include/adv_api",
    ]
    asc_include = next((path for path in asc_candidates if path.is_dir()), None)
    if asc_include is None:
        raise RuntimeError(f"Ascend adv_api include directory is missing under {cann}")
    roots = [
        library_root / source_directory,
        shmem / "include",
        shmem / "src",
        cann / "include",
        arch_include,
        tikcpp,
        asc_include,
    ]
    if compatibility is not None and not any(compatibility.is_relative_to(root) for root in roots):
        roots.append(compatibility)
    signature = content_signature(roots)
    library = Path(module.shmem_library_path()).resolve()
    if not library.is_file():
        raise RuntimeError(f"Dispatch JIT SHMEM library is missing: {library}")
    loaded_digest = _file_sha256(library)
    signature = hashlib.sha256((signature + loaded_digest).encode()).hexdigest()
    header = shmem / "include/host_device/shmem_common_macros.h"
    dynamic = header.is_file() and bool(
        re.search(r"^#define ACLSHMEM_DYNAMIC_META 1$", header.read_text(), re.MULTILINE)
    )
    if dynamic != getattr(module, "shmem_dynamic_meta", False):
        raise RuntimeError("Dispatch JIT SHMEM metadata mode differs from the installed native extension")
    if dynamic:
        archive_digest = _dynamic_shmem_archive_digest(library_root, shmem, library, loaded_digest)
        # This artifact also contains executable Host code and a resident registration thunk.
        identity = f"shmem-mixed-dso-v1-nodelete:{platform.machine()}:{signature}:{archive_digest}"
        signature = hashlib.sha256(identity.encode()).hexdigest()
    return [str(path) for path in includes], signature


def prepare(module, world):
    """Prepare the Mesh HT program for the current process group on this device."""
    if type(world) is not int or world < 2 or world > 512 or world & (world - 1):
        raise ValueError("Dispatch JIT world must be a power of two from 2 to 512")
    if getattr(module, "dispatch_jit_abi", None) != 4:
        raise RuntimeError("The installed DeepEP extension lacks Mesh Dispatch JIT ABI 4; rebuild the package")
    initialize(module, _library_root())
    module.prepare_dispatch_jit(world)
