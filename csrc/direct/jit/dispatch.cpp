#include "jit/dispatch.hpp"
#include "jit/spec.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include "common/launch.h"
#include "common/platform.h"
#include "common/types.h"
#include "runtime/dispatch_programs.hpp"

namespace ascend_deepep::direct_jit {
namespace {

deep_ep::dispatch_jit::Programs programs{deep_ep::dispatch_jit::Backend::Direct};

}  // namespace

void prepare(const std::string& package_root, bool udma, bool token_schedule)
{
    const auto program = select(udma, token_schedule);
    programs.initialize(package_root);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = {
        "-std=c++17",
        "--cce-auto-infer-kernel-type=false",
        "-DASCEND_DEEPEP_ARCH=3510",
        "-DEP_NUM_TOPK_IDX_BITS=64",
        "-DUSE_SIMT",
        "-DL2_CACHE_HINT",
    };
    programs.prepare(program.cache_name, program.source, options, program.entry_point);
}

void require_prepared(bool udma, bool token_schedule)
{
    programs.get(select(udma, token_schedule).cache_name);
}

static DispatchTilingData tiling_value(const uint8_t* bytes)
{
    static_assert(std::is_trivially_copyable_v<DispatchTilingData>);
    if (bytes == nullptr) {
        throw std::invalid_argument("Direct Dispatch tiling is missing");
    }
    DispatchTilingData value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

template <typename... Args>
static void submit(Program program, uint32_t block_dim, void* stream, const Args&... args)
{
    if (block_dim == 0) {
        throw std::invalid_argument("Direct Dispatch requires a positive block count");
    }
    const auto prepared = programs.get(program.cache_name);
    deep_jit::ascend::LaunchOptions options;
    options.stream = static_cast<aclrtStream>(stream);
    options.num_blocks = static_cast<int>(block_dim);
    options.num_ubuf_bytes = static_cast<int>(platform::kKernelUbBytes);
    options.num_launch_timeout_secs = 0;
    prepared.runtime->launch(prepared.kernel, options, args...);
}

}  // namespace ascend_deepep::direct_jit

using ascend_deepep::direct_jit::select;
using ascend_deepep::direct_jit::submit;
using ascend_deepep::direct_jit::tiling_value;

extern "C" void v1_dispatch_kernel_do(uint32_t block_dim, void* stream, uint8_t* x, uint8_t* x_scales,
                                      uint8_t* topk_idx, uint8_t* topk_weights, uint8_t* num_tokens_per_rank,
                                      uint8_t* is_token_in_rank, uint8_t* num_tokens_per_expert,
                                      uint8_t* symmetric_buffer, uint8_t* recv_x, uint8_t* recv_x_scales,
                                      uint8_t* recv_topk_idx, uint8_t* recv_topk_weights, uint8_t* rank_prefix_matrix,
                                      uint8_t* channel_prefix_matrix, uint8_t* recv_channel_prefix_matrix,
                                      uint8_t* recv_src_idx, uint8_t* send_head, uint8_t* tiling_host,
                                      uint64_t ffts_addr)
{
    const auto tiling = tiling_value(tiling_host);
    submit(select(false, false), block_dim, stream, x, x_scales, topk_idx, topk_weights, num_tokens_per_rank,
           is_token_in_rank, num_tokens_per_expert, symmetric_buffer, recv_x, recv_x_scales, recv_topk_idx,
           recv_topk_weights, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx,
           send_head, tiling, ffts_addr);
}

extern "C" void v1_dispatch_udma_plan_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* x, uint8_t* x_scales, uint8_t* topk_idx, uint8_t* topk_weights,
    uint8_t* num_tokens_per_rank, uint8_t* is_token_in_rank, uint8_t* num_tokens_per_expert, uint8_t* symmetric_buffer,
    uint8_t* recv_x, uint8_t* recv_x_scales, uint8_t* recv_topk_idx, uint8_t* recv_topk_weights,
    uint8_t* rank_prefix_matrix, uint8_t* channel_prefix_matrix, uint8_t* recv_channel_prefix_matrix,
    uint8_t* recv_src_idx, uint8_t* send_head, uint8_t* dispatch_plan, uint8_t* tiling_host, uint64_t ffts_addr)
{
    const auto tiling = tiling_value(tiling_host);
    submit(select(true, tiling.udma_token_schedule != 0), block_dim, stream, x, x_scales, topk_idx, topk_weights,
           num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert, symmetric_buffer, recv_x, recv_x_scales,
           recv_topk_idx, recv_topk_weights, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix,
           recv_src_idx, send_head, dispatch_plan, tiling, ffts_addr);
}
