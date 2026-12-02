// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <deep_jit/backend/ascend/backend.hpp>

namespace deepep::jit {
using Runtime = deep_jit::Runtime<deep_jit::Ascend>;
inline std::mutex mutex;
inline std::unique_ptr<deep_jit::Config> configuration;

struct MeshProgram {
    std::shared_ptr<Runtime::Kernel> kernel;
    std::string key, artifact;
};

struct ContextState {
    aclrtContext context;
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Runtime::Kernel> low_latency_dispatch;
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    MeshProgram mesh_module;
#else
    std::map<uint32_t, MeshProgram> prepared_dispatch;
#endif

    explicit ContextState(aclrtContext current, const deep_jit::Config& config)
        : context(current), runtime(std::make_shared<Runtime>(config))
    {
        DJ_HOST_ASSERT(runtime->device.get_npu_arch() == 3510, "Dispatch JIT requires dav-3510");
        runtime->default_compiler_options.bisheng_flags =
            std::vector<std::string>{"--cce-aicore-only",   "--cce-auto-infer-kernel-type=false",
                                     "-DCATLASS_ARCH=3510", "-DMULTI_INSTANCE",
                                     "-DUSE_SIMT",          "-DL2_CACHE_HINT"};
        // Retain the original dispatch launch; Session transport timeouts remain active.
        runtime->default_launch_options.num_launch_timeout_secs = 0;
    }
};
// Loaded kernel handles belong to their ACL context. Contexts must remain alive
// until process exit; destroying/recreating contexts in the same process is unsupported.
inline std::unordered_map<aclrtContext, std::unique_ptr<ContextState>> contexts;

inline void initialize(const std::string& library_root, const std::vector<std::string>& include_dirs,
                       const std::string& signature)
{
    std::lock_guard lock(mutex);
    if (configuration) throw std::runtime_error("DeepEP JIT is already configured");
    std::vector<std::filesystem::path> paths;
    for (const auto& path : include_dirs) paths.emplace_back(path);
    // Original device headers contain quoted relative includes. Python hashes
    // the complete installed source/SDK tree; Bisheng resolves those includes.
    auto config = std::make_unique<deep_jit::Config>(library_root, "EP", signature, paths, std::vector<std::string>{});
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    config->shmem_device_archive =
        std::filesystem::absolute(deep_jit::get_env<std::string>("SHMEM_ROOT")) / "lib/libshmem_device.a";
#endif
    configuration = std::move(config);
}

// The caller holds mutex: DeepJIT parser/memory-cache accesses are serialized.
inline ContextState& current_state()
{
    if (!configuration) throw std::runtime_error("DeepEP JIT must be initialized through deep_ep");
    aclrtContext context = nullptr;
    DJ_ACL_CHECK(aclrtGetCurrentContext(&context));
    DJ_HOST_ASSERT(context != nullptr, "Dispatch JIT requires an active ACL context");
    auto& state = contexts[context];
    if (!state) state = std::make_unique<ContextState>(context, *configuration);
    return *state;
}
}  // namespace deepep::jit
