#pragma once

#include "kernels/common/udma_shared_sender.h"
#include "common/types.h"

namespace ascend_deepep::udma {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// Each producer owns one 512-byte local flag slot. Before Begin, zero is
// drained by every core. After both SIMT outputs drain, producers publish one.
template <class Resource>
__aicore__ inline void StorePackedScaleReady(Resource& resource, const DispatchTilingData& td,
    uint32_t core, uint64_t value)
{
    auto scratch = resource.template GetBufferByByte<uint64_t>(0);
    scratch.SetValue(0, value);
    AscendC::GlobalTensor<uint64_t> flag;
    flag.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(td.packed_scale_ready + uint64_t(core) * 512U));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
    AscendC::DataCopyExtParams copy{1, 8U, 0, 0, 0};
    AscendC::DataCopyPad(flag, scratch, copy);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
}

__aicore__ inline void WaitPackedScaleReady(const DispatchTilingData& td, uint32_t core, uint32_t cores)
{
    const uint32_t first = MetadataFirst(td.world_size, td.udma_peers_per_worker, cores,
        td.udma_peer_order, td.udma_ranks_per_group, td.udma_workers_per_peer);
    const uint64_t started = static_cast<uint64_t>(AscendC::GetSystemCycle());
    for (uint32_t producer = first; producer < cores; ++producer) {
        auto* address = reinterpret_cast<__gm__ uint64_t*>(td.packed_scale_ready + uint64_t(producer) * 512U);
        AscendC::GlobalTensor<uint64_t> flag;
        flag.SetGlobalBuffer(address);
        while (true) {
            dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(address));
            const uint64_t value = flag.GetValue(0);
            if (value == 1U) break;
            const uint64_t elapsed = static_cast<uint64_t>(AscendC::GetSystemCycle()) - started;
            if (elapsed >= td.npu_timeout_cycles) {
                AscendC::printf(
                    "[CLOS_SCALE_TIMEOUT] op=dispatch stage=scale_ready rank=%u aiv_core_idx=%u "
                    "producer_aiv_core_idx=%u instance_id=%u cached=%u expected=1 observed=%llu "
                    "elapsed_us=%llu timeout_s=%u\n",
                    td.rank, core, producer, td.instance_id, td.cached_mode, static_cast<unsigned long long>(value),
                    static_cast<unsigned long long>(elapsed / kNpuSystemCyclesPerUs),
                    static_cast<uint32_t>(td.npu_timeout_cycles / kNpuSystemCyclesPerSecond));
                trap(); return;
            }
        }
    }
}
#endif
} // namespace ascend_deepep::udma
