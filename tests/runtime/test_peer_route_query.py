# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the native session against a per-instance SHMEM route double."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("with_getter", [False, True])
def test_peer_route_query(tmp_path, with_getter):
    compiler = shutil.which("g++")
    if sys.platform != "linux" or compiler is None:
        pytest.skip("SHMEM host doubles require Linux and a C++17 compiler")
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "peer_routes.cpp"
    source.write_text(
        r"""
#define main lifecycle_main
#include "session_test.cpp"
#undef main

#ifdef WITH_GETTER
extern "C" int aclshmemx_get_qp_net_layer(data_op_engine_type_t engine, int peer, uint32_t qp,
                                          aclshmemx_net_layer_t* layer)
{
    assert(engine == ACLSHMEM_DATA_OP_UDMA && qp == 0 && peer != 3);
    if (peer == 32 && fault == "query") return -5;
    if (peer == 32 && fault == "layer") return 0;  // Leave the sentinel unchanged.
    *layer = (peer + current_id) % 2 ? ACLSHMEM_NET_LAYER_0 : ACLSHMEM_NET_LAYER_1;
    return 0;
}
#endif

int main()
{
    setenv("DEEPEP_SHMEM_DENSE_QPS", "1", 1);
    const char* addr = "tcp://127.0.0.1:19091";
    deepep::Session mte(0, 2, expected_bytes, addr, 30);
    fails([&] { mte.query_peer_layers(); });
    mte.close();
    expected_world = 512;
    deepep::Session first(3, expected_world, expected_bytes, addr, 30, true);
    fails([&] { first.set_peer_routes(true); });
#ifdef WITH_GETTER
    deepep::Session second(3, expected_world, expected_bytes, addr, 30, true);
    for (const auto* error : {"query", "layer"}) {
        fault = error;
        try {
            first.query_peer_layers();
            assert(false);
        } catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find("peer 32") != std::string::npos);
        }
        fails([&] { first.set_peer_routes(true); });
        assert(!first.peer_routes().enabled && first.peer_routes().mesh[0] == 0);
    }
    fault.clear();
    for (auto* session : {&second, &first}) {
        const auto layers = session->query_peer_layers();
        assert(layers.size() == 512 && !session->peer_routes().enabled);
        for (int peer = 0; peer < expected_world; ++peer) {
            const bool mesh = peer != 3 && (peer + session->instance_id()) % 2;
            assert(layers[peer] == (peer == 3 ? -1 : mesh ? 0 : 1));
            assert(ascend_deepep::IsMeshPeer(session->peer_routes(), peer) == mesh);
        }
        const bool enabled = session == &first;
        session->set_peer_routes(enabled);
        assert(session->peer_routes().enabled == enabled);
        fails([&] { session->set_peer_routes(!enabled); });
        fails([&] { session->query_peer_layers(); });
    }
    second.close();
#else
    fails([&] { first.query_peer_layers(); });
    fails([&] { first.set_peer_routes(true); });
#endif
    first.close();
    fails([&] { first.query_peer_layers(); });
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "peer_routes"
    command = [
        compiler,
        "-std=c++17",
        "-rdynamic",
        "-I" + str(root / "tests/runtime/stubs"),
        "-I" + str(root / "tests/runtime"),
        "-I" + str(root / "csrc"),
        str(root / "csrc/runtime/session.cpp"),
        str(root / "csrc/runtime/instances.cpp"),
        str(source),
        "-ldl",
        "-o",
        str(binary),
    ]
    if with_getter:
        command.append("-DWITH_GETTER")
    subprocess.run(command, check=True, timeout=60)
    subprocess.run([str(binary)], check=True, timeout=10)
