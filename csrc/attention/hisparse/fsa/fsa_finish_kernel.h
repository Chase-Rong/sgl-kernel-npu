#pragma once

// Non-owning cores return to the caller and must still reach enclosing
// barriers. Post status writes must be visible before this unique executor.
#include "kernel_operator.h"
#if __CCE_AICORE__ == 310
#include "simt_api/asc_simt.h"
#include "simt_api/device_sync_functions.h"
#include "simt_stage_cache.h"
#endif
using namespace AscendC;
namespace FsaFinish {
namespace {
#if __CCE_AICORE__ == 310
__simt_vf__ __launch_bounds__(256) void FillRows(__gm__ uint16_t *output, __gm__ const int64_t *requests,
                                                 __gm__ const int32_t *rows, __gm__ const int32_t *status, int64_t B,
                                                 int64_t T, int64_t width, int64_t first, bool failed)
{
    FsaSimtStageCache::Begin(output);
    for (int64_t row = first; row < T; ++row) {
        const int32_t b = rows[row];
        uint16_t value = 0;
        if (b < 0 || b >= B || requests[b] <= 0) {
            if (b >= B || failed) value = 0x7fc0;
        } else {
            if (status[b] == 0) continue;
            value = 0x7fc0;
        }
        for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
            output[row * width + i] = value;
    }
    asc_threadfence();
}
#endif
template <class Value>
__aicore__ inline GlobalTensor<Value> G(GM_ADDR address)
{
    GlobalTensor<Value> tensor;
    tensor.SetGlobalBuffer((__gm__ Value *)address);
    return tensor;
}
__aicore__ inline void Flush(GM_ADDR address, int64_t bytes)
{
    auto tensor = G<int8_t>(address);
    for (int64_t offset = 0; offset < bytes; offset += 64)
        DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(tensor[offset]);
}
}  // namespace

__aicore__ inline void RunSelected(GM_ADDR outputp, GM_ADDR requestp, GM_ADDR rowp, GM_ADDR idp, GM_ADDR statusp,
                                   GM_ADDR completionp, int64_t B, int64_t T, int64_t query_heads)
{
#if __CCE_AICORE__ == 310
    if ASCEND_IS_AIC {
        return;
    }
    if (GetBlockIdx() != 0 || GetSubBlockIdx() != 0) return;
#else
    if (GetBlockIdx() != 0) return;
#endif
    auto requests = G<int64_t>(requestp);
    auto rows = G<int32_t>(rowp), status = G<int32_t>(statusp);
    auto identities = G<int64_t>(idp), completion = G<int64_t>(completionp);
    bool failed = false;
    for (int64_t batch = 0; batch < B; ++batch) {
        if (status.GetValue(batch) != 0)
            failed = true;
        else if (requests.GetValue(batch) > 0)
            for (int64_t field = 0; field < 9; ++field)
                completion.SetValue(batch * 9 + field, identities.GetValue(batch * 9 + field));
    }
    auto output = G<uint16_t>(outputp);
    const auto row_elements = query_heads * 512;
    for (int64_t row = 0; row < T; ++row) {
        const auto batch = rows.GetValue(row);
        uint16_t value = 0;
        if (batch < 0 || batch >= B || requests.GetValue(batch) <= 0) {
            if (batch >= B || failed) value = 0x7fc0;
        } else {
            if (status.GetValue(batch) == 0) continue;
            value = 0x7fc0;
        }
#if __CCE_AICORE__ == 310
        SetFlag<HardEvent::S_V>(EVENT_ID7);
        WaitFlag<HardEvent::S_V>(EVENT_ID7);
        asc_vf_call<FillRows>(dim3(256), (__gm__ uint16_t *)outputp, (__gm__ const int64_t *)requestp,
                              (__gm__ const int32_t *)rowp, (__gm__ const int32_t *)statusp, B, T, row_elements, row,
                              failed);
        SetFlag<HardEvent::V_S>(EVENT_ID7);
        WaitFlag<HardEvent::V_S>(EVENT_ID7);
        break;
#else
        for (int64_t element = 0; element < row_elements; ++element)
            output.SetValue(row * row_elements + element, value);
        Flush(outputp + row * row_elements * 2, row_elements * 2);
#endif
    }
    Flush(statusp, B * 4);
    Flush(completionp, B * 9 * 8);
}

}  // namespace FsaFinish
