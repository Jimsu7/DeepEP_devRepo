#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "common/platform.h"

namespace ascend_deepep::direct_jit {

enum class Transport { Mte, Udma };
// Only fixed-address SHMEM can load a second scheduler while a Buffer is active.
enum class Schedule { Runtime, Peer, Token };
using Program = std::pair<Transport, Schedule>;

struct Descriptor {
    Transport transport;
    const char* source_path;  // Relative to the separately installed jit/direct include root.
    const char* symbol;
    uint32_t ub_bytes;
};

inline constexpr std::array<Descriptor, 2> descriptors{{
    {Transport::Mte, "kernels/dispatch/dispatch.cpp", "direct_dispatch_kernel", platform::kKernelUbBytes},
    {Transport::Udma, "kernels/dispatch/dispatch_udma.cpp", "direct_dispatch_udma_kernel", platform::kKernelUbBytes},
}};

inline const Descriptor& descriptor(Transport transport)
{
    for (const auto& item : descriptors)
        if (item.transport == transport) return item;
    throw std::invalid_argument("Invalid Direct Dispatch transport");
}

inline Transport parse_transport(std::string_view value)
{
    if (value == "mte") return Transport::Mte;
    if (value == "udma") return Transport::Udma;
    throw std::invalid_argument("Direct JIT transport must be mte or udma");
}

inline Program select_program(Transport transport, bool token_schedule)
{
    if (transport == Transport::Mte && !token_schedule) return {Transport::Mte, Schedule::Runtime};
    if (transport != Transport::Udma) throw std::invalid_argument("Only Direct UDMA supports token scheduling");
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    // One registered module serves both policies even with a live SHMEM session.
    return {Transport::Udma, Schedule::Runtime};
#else
    return {Transport::Udma, token_schedule ? Schedule::Token : Schedule::Peer};
#endif
}

inline std::string source(Program program)
{
    const auto [transport, schedule] = program;
    const auto& item = descriptor(transport);
    std::string code;
    if (schedule != Schedule::Runtime)
        code =
            std::string("#define DEEPEP_DIRECT_UDMA_TOKEN_SCHEDULE ") + (schedule == Schedule::Token ? "1\n" : "0\n");
    return code + "#include <" + item.source_path + ">\n";
}

}  // namespace ascend_deepep::direct_jit
