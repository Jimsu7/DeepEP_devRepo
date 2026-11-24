#include "jit/runtime.hpp"

#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <deep_jit/backend/ascend/backend.hpp>

#include "common/launch.h"
#include "common/types.h"
#include "jit/abi.hpp"
#include "jit/spec.hpp"
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
#include "runtime/jit_preload.hpp"
#endif

namespace ascend_deepep::direct_jit {
namespace {

using Runtime = deep_jit::Runtime<deep_jit::Ascend>;
using Kernel = deep_jit::ascend::Kernel;
std::mutex mutex;
std::unique_ptr<deep_jit::Config> configuration;

struct ContextState {
    std::shared_ptr<Runtime> runtime;
    std::map<Program, std::shared_ptr<Kernel>> kernels;

    explicit ContextState(const deep_jit::Config& config) : runtime(std::make_shared<Runtime>(config))
    {
        DJ_HOST_ASSERT(runtime->device.get_npu_arch() == 3510, "Direct JIT requires dav-3510");
        runtime->default_compiler_options.bisheng_flags = std::vector<std::string>{
            "--cce-aicore-only", "--cce-auto-infer-kernel-type=false", "-DASCEND_DEEPEP_ARCH=3510",
            "-DMULTI_INSTANCE",  "-DEP_NUM_TOPK_IDX_BITS=64",          "-DUSE_SIMT",
            "-DL2_CACHE_HINT"};
        runtime->default_launch_options.num_launch_timeout_secs = 0;
    }
};

// ACL contexts must remain alive while these handles are cached. In-process
// source/SDK reload and destroyed/recreated contexts are not supported.
std::map<aclrtContext, std::unique_ptr<ContextState>> contexts;

ContextState& current_state(bool create)
{
    if (!configuration) throw std::runtime_error("Direct JIT must be initialized before SHMEM construction");
    aclrtContext context = nullptr;
    DJ_ACL_CHECK(aclrtGetCurrentContext(&context));
    DJ_HOST_ASSERT(context != nullptr, "Direct JIT requires an active ACL context");
    auto found = contexts.find(context);
    if (found == contexts.end()) {
        if (!create) throw std::runtime_error("Direct JIT is not prepared in the current ACL context");
        auto state = std::make_unique<ContextState>(*configuration);
        found = contexts.emplace(context, std::move(state)).first;
    }
    return *found->second;
}

template <typename... Args>
void launch(Program program, uint32_t block_dim, void* stream, const Args&... args)
{
    if (block_dim == 0) throw std::invalid_argument("Direct JIT block_dim must be positive");
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Kernel> kernel;
    {
        std::lock_guard lock(mutex);
        auto& state = current_state(false);
        const auto found = state.kernels.find(program);
        if (found == state.kernels.end())
            throw std::runtime_error("Direct JIT kernel was not prepared before SHMEM construction");
        runtime = state.runtime;
        kernel = found->second;
    }
    // This path deliberately never compiles: one rank must not enter a
    // communication kernel while another rank is still preparing or failing.
    runtime->launch(kernel,
                    {.stream = static_cast<aclrtStream>(stream),
                     .num_blocks = block_dim,
                     .num_ubuf_bytes = descriptor(program.first).ub_bytes},
                    args...);
}

template <typename T>
T tiling_value(const uint8_t* address)
{
    static_assert(std::is_trivially_copyable_v<T>);
    if (address == nullptr) throw std::invalid_argument("Direct JIT tiling_host must not be null");
    T value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

}  // namespace

void initialize(const std::string& library_root, const std::vector<std::string>& include_dirs,
                const std::string& signature)
{
    std::lock_guard lock(mutex);
    if (configuration) throw std::runtime_error("Direct JIT is already configured");
    if (signature.empty()) throw std::invalid_argument("Direct JIT dependency signature must not be empty");
    std::vector<std::filesystem::path> paths;
    for (const auto& path : include_dirs) paths.emplace_back(path);
    auto config =
        std::make_unique<deep_jit::Config>(library_root, "EP_DIRECT", signature, paths, std::vector<std::string>{});
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    config->shmem_device_archive =
        std::filesystem::absolute(deep_jit::get_env<std::string>("SHMEM_ROOT")) / "lib/libshmem_device.a";
#endif
    configuration = std::move(config);
}

void prepare(const std::string& transport, bool token_schedule)
{
    const auto program = select_program(parse_transport(transport), token_schedule);
    std::lock_guard lock(mutex);
    auto& state = current_state(true);
    if (state.kernels.contains(program)) return;
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    // The SDK registers roots at dlopen and requires all modules before SHMEM initialization.
    deepep::PreloadLock preload_lock;
#endif
    const auto& item = descriptor(program.first);
    const auto artifact = state.runtime->compile_without_load(item.symbol, abi_source() + source(program));
    auto kernel = Kernel::load(artifact, state.runtime->env);
    kernel->check_entry(item.symbol);
    state.kernels.emplace(program, std::move(kernel));
}

void ensure_prepared(const std::string& transport, bool token_schedule)
{
    const auto program = select_program(parse_transport(transport), token_schedule);
    std::lock_guard lock(mutex);
    if (!current_state(false).kernels.contains(program))
        throw std::runtime_error("Prepare Direct JIT collectively before constructing a SHMEM Buffer");
}

std::vector<std::string> prepared_entries()
{
    std::lock_guard lock(mutex);
    const auto& kernels = current_state(false).kernels;
    std::set<std::string> symbols;
    for (const auto& [program, kernel] : kernels)
        symbols.emplace(descriptor(program.first).symbol);
    return {symbols.begin(), symbols.end()};
}

}  // namespace ascend_deepep::direct_jit

using ascend_deepep::direct_jit::select_program;
using ascend_deepep::direct_jit::Transport;
using ascend_deepep::direct_jit::launch;
using ascend_deepep::direct_jit::tiling_value;

// The C ABI below is the existing Host launcher contract. Only submission
// changes; each tiling record is copied into the ACL argument buffer BY VALUE.

extern "C" ASCEND_DEEPEP_EXPORT void direct_dispatch_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* x, uint8_t* x_scales, uint8_t* topk_idx, uint8_t* topk_weights,
    uint8_t* num_tokens_per_rank, uint8_t* is_token_in_rank, uint8_t* num_tokens_per_expert, uint8_t* symmetric_buffer,
    uint8_t* recv_x, uint8_t* recv_x_scales, uint8_t* recv_topk_idx, uint8_t* recv_topk_weights,
    uint8_t* rank_prefix_matrix, uint8_t* channel_prefix_matrix, uint8_t* recv_channel_prefix_matrix,
    uint8_t* recv_src_idx, uint8_t* send_head, uint8_t* tiling_host, uint64_t ffts_addr)
{
    launch(select_program(Transport::Mte, false), block_dim, stream, x, x_scales, topk_idx, topk_weights, num_tokens_per_rank,
           is_token_in_rank, num_tokens_per_expert, symmetric_buffer, recv_x, recv_x_scales, recv_topk_idx,
           recv_topk_weights, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx,
           send_head, tiling_value<ascend_deepep::DispatchTilingData>(tiling_host), ffts_addr);
}

extern "C" ASCEND_DEEPEP_EXPORT void direct_dispatch_udma_plan_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* x, uint8_t* x_scales, uint8_t* topk_idx, uint8_t* topk_weights,
    uint8_t* num_tokens_per_rank, uint8_t* is_token_in_rank, uint8_t* num_tokens_per_expert, uint8_t* symmetric_buffer,
    uint8_t* recv_x, uint8_t* recv_x_scales, uint8_t* recv_topk_idx, uint8_t* recv_topk_weights,
    uint8_t* rank_prefix_matrix, uint8_t* channel_prefix_matrix, uint8_t* recv_channel_prefix_matrix,
    uint8_t* recv_src_idx, uint8_t* send_head, uint8_t* dispatch_plan, uint8_t* tiling_host, uint64_t ffts_addr)
{
    const auto tiling = tiling_value<ascend_deepep::DispatchTilingData>(tiling_host);
    launch(select_program(Transport::Udma, tiling.udma_token_schedule != 0), block_dim, stream, x, x_scales, topk_idx, topk_weights, num_tokens_per_rank,
           is_token_in_rank, num_tokens_per_expert, symmetric_buffer, recv_x, recv_x_scales, recv_topk_idx,
           recv_topk_weights, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx,
           send_head, dispatch_plan, tiling, ffts_addr);
}
