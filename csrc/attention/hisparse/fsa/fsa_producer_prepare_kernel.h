#pragma once
#include "../fsa_attention/op_kernel/arch35/fsa_prepared_plan.h"
#if __CCE_AICORE__ == 310
#include "simt_api/device_warp_functions.h"
#endif

namespace FsaProducer {
#if __CCE_AICORE__ == 310
using namespace AscendC;
#endif
using namespace FsaPreparedPlan;

__simt_callee__ inline uint32_t Sum(__ubuf__ uint32_t *scratch, uint32_t value)
{
    uint32_t lane = threadIdx.x;
    uint32_t warp = lane / warpSize;
    uint32_t reduced = asc_reduce_add(value);
    if (lane % warpSize == 0) scratch[warp] = reduced;
    asc_syncthreads();
    uint32_t partial = lane < blockDim.x / warpSize ? scratch[lane] : 0;
    uint32_t total = asc_reduce_add(partial);
    if (lane == 0) scratch[0] = total;
    asc_syncthreads();
    uint32_t result = scratch[0];
    asc_syncthreads();
    return result;
}

__simt_callee__ inline void SafeRows(__gm__ int32_t *safe, __gm__ int16_t *membership, uint32_t begin, uint32_t end,
                                     uint32_t K, uint32_t C, uint32_t W)
{
    for (uint32_t offset = threadIdx.x; offset < (end - begin) * K; offset += blockDim.x) {
        uint32_t position = begin * K + offset;
        safe[position] = -1;
        membership[int64_t(position / K) * kMembershipInt16Stride + kControlInt16Offset - K + position % K] = 0;
    }
    for (uint32_t row = begin + threadIdx.x; row < end; row += blockDim.x) {
        int64_t base = int64_t(row) * kMembershipInt16Stride + kControlInt16Offset;
        membership[base] = 0x5A4D;
        membership[base + 1] = 0x5A45;
        membership[base + 2] = K;
        membership[base + 3] = kControlInt16Offset - K;
        membership[base + 4] = 0;
        membership[base + 5] = 0x5A53;
        membership[base + 6] = C;
        membership[base + 7] = 3;
        membership[base + 8] = W;
        for (uint32_t field = 9; field < 16; ++field)
            membership[base + field] = 0;
    }
}

__simt_callee__ inline void Build(__gm__ int32_t *safe, __gm__ int16_t *membership, __gm__ int32_t *status,
                                  __ubuf__ uint32_t *scratch, uint32_t batch, uint32_t B, uint32_t T, uint32_t K,
                                  uint32_t W, uint32_t C, uint32_t begin, uint32_t end, uint32_t missCount,
                                  uint32_t occurrences, bool active, bool invalid)
{
    uint32_t lane = threadIdx.x;
    auto seq = reinterpret_cast<__gm__ int32_t *>(membership);
    uint32_t clearEnd = batch + 1 == B ? T : end;
    for (uint32_t row = begin + lane; row < clearEnd; row += blockDim.x) {
        int64_t base = int64_t(row) * kMembershipInt32Stride;
        for (uint32_t subblock = 0; subblock < 2; ++subblock)
            for (uint32_t field = 0; field < kReportFields; ++field)
                seq[base + kReportInt32Offset + subblock * kReportSubblockStride + field] = 0;
    }
    asc_syncthreads();
    if (!active || invalid) {
        missCount = 0;
        occurrences = 0;
    }
    uint32_t occurrenceMissCount = Sum(scratch, occurrences);
    if (invalid || !active) SafeRows(safe, membership, begin, end, K, C, W);
    asc_threadfence();
    asc_syncthreads();
    if (lane == 0) {
        int32_t mode = missCount == 0 ? kReadOnly : (occurrenceMissCount == missCount ? kInlineUnique : kPreloadShared);
        if (!active || invalid) seq[B + batch] = 0;
        if (invalid) {
            asc_atomic_max(status + batch, 4);
            mode = kInvalid;
        }
        seq[2 * B + batch] = kPreparedMagic | mode;
    }
    asc_threadfence();
}

}  // namespace FsaProducer
