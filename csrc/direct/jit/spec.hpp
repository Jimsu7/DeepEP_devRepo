#pragma once

#include <stdexcept>

namespace ascend_deepep::direct_jit {

// The two UDMA schedules share a device entry name, but each needs its own prepared handle.
struct Program {
    const char* cache_name;
    const char* entry_point;
    const char* source;
};

inline constexpr Program select(bool udma, bool token_schedule)
{
    if (!udma) {
        if (token_schedule) {
            throw std::invalid_argument("Token scheduling requires Direct UDMA Dispatch");
        }
        return {"v1_dispatch_kernel", "v1_dispatch_kernel", "#include <kernels/dispatch/dispatch.cpp>\n"};
    }
    if (token_schedule) {
        return {"v1_dispatch_udma_token", "v1_dispatch_udma_kernel",
                "#define DEEPEP_DIRECT_TOKEN_SCHEDULE 1\n#include <kernels/dispatch/dispatch_udma.cpp>\n"};
    }
    return {"v1_dispatch_udma_peer", "v1_dispatch_udma_kernel",
            "#define DEEPEP_DIRECT_TOKEN_SCHEDULE 0\n#include <kernels/dispatch/dispatch_udma.cpp>\n"};
}

}  // namespace ascend_deepep::direct_jit
