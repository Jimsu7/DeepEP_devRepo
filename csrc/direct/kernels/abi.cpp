#include "common/launch.h"
#include "common/types.h"

extern "C" ASCEND_DEEPEP_EXPORT uint64_t v1_direct_dispatch_jit_abi()
{
    return (uint64_t(sizeof(ascend_deepep::DispatchTilingData)) << 32) |
           uint64_t(sizeof(ascend_deepep::CombineTilingData));
}
