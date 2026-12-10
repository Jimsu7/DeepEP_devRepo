# SPDX-License-Identifier: BSD-3-Clause
"""Compile the actual peer scheduler with CPU stand-ins for SHMEM and AIV I/O."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_dispatch_peer_schedule(tmp_path):
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Dispatch schedule test requires a C++17 compiler")
    # Only the legacy branch uses the device-specific vector polling implementation.
    wait = (root / "csrc/kernels/dispatch/completion_wait.hpp").read_text(encoding="utf-8")
    (tmp_path / "wait.inc").write_text(wait.replace('#include "aggregate_packet.hpp"', ""), encoding="utf-8")
    source = Path(__file__).with_name("dispatch_peer_test.cpp")
    binary = tmp_path / "dispatch_peer_test"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(root / "csrc"), "-I", str(tmp_path), str(source), "-o", str(binary)],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
