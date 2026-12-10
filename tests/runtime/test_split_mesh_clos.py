# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the Mesh+Clos device schedule and completion polling on the CPU."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


def test_split_mesh_clos(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Mesh+Clos schedule test requires a C++17 compiler")
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    dispatch = csrc / "kernels/dispatch"
    flag = cpp_functions((dispatch / "completion.hpp").read_text(encoding="utf-8"), "DispatchCompletionFlag")
    wait = cpp_functions((dispatch / "completion_wait.hpp").read_text(encoding="utf-8"), "WaitDispatchIncoming")
    (tmp_path / "receiver.inc").write_text(flag + wait, encoding="utf-8")
    source = Path(__file__).with_name("split_mesh_clos_test.cpp")
    binary = tmp_path / "split_mesh_clos"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(csrc), "-I", str(tmp_path), str(source), "-o", str(binary)],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
