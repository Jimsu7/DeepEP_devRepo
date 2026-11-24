// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include "kernels/dispatch/core_policy.hpp"
#include "kernels/dispatch/jit_spec.hpp"
#include "kernels/dispatch/tiling.hpp"
#include "runtime/aiv_capacity.hpp"
#include "runtime/jit.hpp"
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
#include "runtime/jit_preload.hpp"
#endif

namespace deepep::dispatch_jit {
using Runtime = jit::Runtime;

struct Prepared {
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Runtime::Kernel> kernel;
    aclrtContext context;
    uint32_t aux_peer_capacity;
};

// Check the symbol before publishing a handle in the current ACL context.
inline jit::MeshProgram load_program(Runtime& runtime, const std::string& code)
{
    const auto& options = runtime.default_compiler_options;
    auto key = runtime.cache_key(code, options);
    const auto path = runtime.compile(kMeshKernelTag, code, key, options);
    auto kernel = Runtime::Kernel::load(path, runtime.env);
    kernel->check_entry("dispatch_jit_kernel");
    return {std::move(kernel), std::move(key), path.string()};
}

#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
inline void preload()
{
    std::lock_guard lock(jit::mutex);
    auto& state = jit::current_state();
    if (state.mesh_module.kernel) return;
    deepep::PreloadLock before_shmem;
    state.mesh_module = load_program(*state.runtime, generic_source());
}
#endif

inline Prepared prepare(uint32_t world)
{
    const auto capacity = program_capacity(world);
    (void)select_block_count(QueryAvailableVectorCores());
    std::lock_guard lock(jit::mutex);
    auto& state = jit::current_state();
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    if (!state.mesh_module.kernel) throw std::runtime_error("Mesh Dispatch module was not preloaded before SHMEM init");
    const auto& program = state.mesh_module;
#else
    auto it = state.prepared_dispatch.find(capacity);
    if (it == state.prepared_dispatch.end()) {
        auto program = load_program(*state.runtime, fixed_source(capacity));
        it = state.prepared_dispatch.emplace(capacity, std::move(program)).first;
    }
    const auto& program = it->second;
#endif
    return {state.runtime, program.kernel, state.context, capacity};
}

inline void launch(const Prepared& prepared, aclrtStream stream, uint8_t* workspace, uint8_t* destinations,
                   uint8_t* forward, uint8_t* counts, uint8_t* weights, uint8_t* scales,
                   const ascend_deepep::DispatchTiling& tiling)
{
    static_assert(std::is_trivially_copyable_v<ascend_deepep::DispatchTiling>);
    if (prepared.aux_peer_capacity != program_capacity(tiling.world))
        throw std::invalid_argument("Prepared Dispatch layout differs from the runtime peer capacity");
    if ((scales != nullptr) != (tiling.fp8 != 0))
        throw std::invalid_argument("Dispatch scales do not match the payload format");
    aclrtContext context = nullptr;
    DJ_ACL_CHECK(aclrtGetCurrentContext(&context));
    DJ_HOST_ASSERT(context == prepared.context, "Dispatch JIT handle belongs to a different ACL context");
    const auto blocks = select_block_count(QueryAvailableVectorCores());
    prepared.runtime->launch(prepared.kernel, {.stream = stream, .num_blocks = blocks, .num_ubuf_bytes = 192 * 1024},
                             workspace, destinations, forward, counts, weights, scales, tiling);
}

struct Metrics {
    uint32_t num_blocks, aux_peer_capacity;
    std::size_t context_kernel_count;
    std::string key, artifact;
};

// Inspect an already prepared program without compiling or loading anything.
inline Metrics diagnostics(uint32_t world)
{
    const auto capacity = program_capacity(world);
    const auto blocks = select_block_count(QueryAvailableVectorCores());
    std::lock_guard lock(jit::mutex);
    auto& state = jit::current_state();
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    const auto& program = state.mesh_module;
    if (!program.kernel) throw std::runtime_error("Mesh Dispatch module has not been preloaded");
    return {blocks, capacity, 1, program.key, program.artifact};
#else
    const auto it = state.prepared_dispatch.find(capacity);
    if (it == state.prepared_dispatch.end()) throw std::runtime_error("Mesh Dispatch layout has not been prepared");
    const auto& program = it->second;
    return {blocks, capacity, state.prepared_dispatch.size(), program.key, program.artifact};
#endif
}
}  // namespace deepep::dispatch_jit
