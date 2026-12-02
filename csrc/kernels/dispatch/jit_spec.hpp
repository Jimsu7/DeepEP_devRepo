// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace deepep::dispatch_jit {
inline uint32_t program_capacity(uint32_t world)
{
    if (world < 2 || world > 512 || (world & (world - 1)))
        throw std::invalid_argument("Mesh HT Dispatch requires a power-of-two EP size from 2 to 512");
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    // The pre-registered program computes its workspace layout from runtime tiling.
    return 0;
#else
    return (world + 31U) / 32U;
#endif
}
inline constexpr char kMeshKernelTag[] = "dispatch_mesh_generic";
// A dynamic-metadata SDK must see every operator DSO before SHMEM init.
// One mixed-code module serves all runtime shapes, including profile mode.
inline std::string generic_source()
{
    return R"(#include <kernels/dispatch/dispatch_impl.hpp>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void dispatch_jit_kernel(
    GM_ADDR workspace, GM_ADDR destinations, GM_ADDR forward, GM_ADDR counts,
    GM_ADDR weights, GM_ADDR scales, ascend_deepep::DispatchTiling runtime)
{
    aclshmemx_instance_ctx_set(runtime.instance_id);
    util_set_ffts_config(0U);
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    if (runtime.profile)
        Dispatch<true>(workspace, destinations, forward, counts, weights, scales, runtime);
    else
        Dispatch<false>(workspace, destinations, forward, counts, weights, scales, runtime);
#endif
}
#ifdef DEEPEP_JIT_SHARED_MODULE
#include <kernels/launch.hpp>
extern "C" DEEPEP_EXPORT const char* deepep_jit_entry_name() { return "dispatch_jit_kernel"; }
extern "C" DEEPEP_EXPORT void deepep_jit_launch_dispatch_jit_kernel(uint32_t blocks, void* stream, void* const* args)
{
    dispatch_jit_kernel<<<blocks, DEEPEP_KERNEL_LAUNCH_UB(192 * 1024), stream>>>(
        *static_cast<uint8_t* const*>(args[0]), *static_cast<uint8_t* const*>(args[1]),
        *static_cast<uint8_t* const*>(args[2]), *static_cast<uint8_t* const*>(args[3]),
        *static_cast<uint8_t* const*>(args[4]), *static_cast<uint8_t* const*>(args[5]),
        *static_cast<const ascend_deepep::DispatchTiling*>(args[6]));
}
#endif
)";
}
#ifndef DEEPEP_JIT_DYNAMIC_SHMEM
inline std::string fixed_source(uint32_t aux_peer_capacity)
{
    return "#define DEEPEP_MESH_AUX_PEER_CAPACITY " + std::to_string(aux_peer_capacity) + "U\n" + generic_source();
}
#endif
}  // namespace deepep::dispatch_jit
