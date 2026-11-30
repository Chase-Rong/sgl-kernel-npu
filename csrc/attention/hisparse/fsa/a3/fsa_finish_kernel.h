#include "control_runtime.h"
#pragma once

// Non-owning cores return to the caller and must still reach enclosing
// barriers. Post status writes must be visible before this unique executor.
#include "kernel_operator.h"
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
#include "stage_cache.h"
#endif
using namespace AscendC;
namespace FsaFinish {
namespace {
#if __CCE_AICORE__ == 220 || defined(FSA_A3_CONTROL_CPU_TEST)
__aicore__ inline void FillRows(
    __gm__ uint16_t *output, __gm__ const int64_t *requests,
    __gm__ const int32_t *rows, __gm__ const int32_t *status,
    int64_t B, int64_t T, int64_t width, int64_t first, bool failed) {
    FsaA3StageCache::Begin(output);
    for (int64_t row = first; row < T; ++row) {
        const int32_t b = rows[row];
        uint16_t value = 0;
        if (b < 0 || b >= B || requests[b] <= 0) {
            if (b >= B || failed) value = 0x7fc0;
        } else {
            if (status[b] == 0) continue;
            value = 0x7fc0;
        }
        for (int64_t i = 0U; i < width; i += 1U)
            output[row * width + i] = value;
    }
    FsaA3Control::Fence();
}
#endif
template<class Value> __aicore__ inline GlobalTensor<Value> G(GM_ADDR address) {
    GlobalTensor<Value> tensor;
    tensor.SetGlobalBuffer((__gm__ Value*)address);
    return tensor;
}
__aicore__ inline void Flush(GM_ADDR address, int64_t bytes) {
    auto tensor = G<int8_t>(address);
    for (int64_t offset = 0; offset < bytes; offset += 64)
        DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(tensor[offset]);
}
}  // namespace

__aicore__ inline void RunSelected(
    GM_ADDR outputp, GM_ADDR requestp, GM_ADDR rowp, GM_ADDR idp,
    GM_ADDR statusp, GM_ADDR completionp, int64_t B, int64_t T,
    int64_t query_heads) {
    FsaA3Control::Invocation a3Invocation(statusp);
    if (!FsaA3Control::IsExecutor()) return;
    auto requests = reinterpret_cast<__gm__ const int64_t *>(requestp);
    auto status = reinterpret_cast<__gm__ const int32_t *>(statusp);
    auto identities = reinterpret_cast<__gm__ const int64_t *>(idp);
    auto completion = reinterpret_cast<__gm__ int64_t *>(completionp);
    bool failed = false;
    for (int64_t batch = 0; batch < B; ++batch) {
        if (status[batch] != 0) failed = true;
        else if (requests[batch] > 0)
            for (int64_t field = 0; field < 9; ++field)
                completion[batch * 9 + field] = identities[batch * 9 + field];
    }
    FillRows(reinterpret_cast<__gm__ uint16_t *>(outputp), requests,
        reinterpret_cast<__gm__ const int32_t *>(rowp), status,
        B, T, query_heads * 512, 0, failed);
}

__aicore__ inline void FillSelected(GM_ADDR output, GM_ADDR request, GM_ADDR row,
    GM_ADDR status, uint32_t batches, uint32_t rows, uint32_t heads) {
    auto states = reinterpret_cast<__gm__ const int32_t *>(status);
    bool failed = false;
    for (uint32_t batch = 0; batch < batches; ++batch) failed |= states[batch] != 0;
    FillRows(reinterpret_cast<__gm__ uint16_t *>(output), reinterpret_cast<__gm__ const int64_t *>(request),
        reinterpret_cast<__gm__ const int32_t *>(row), states, batches, rows, heads * 512, 0, failed);
}

}
