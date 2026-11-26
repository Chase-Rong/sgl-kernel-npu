#pragma once

namespace FsaFinishRequest {
__simt_vf__ __launch_bounds__(256) void Finish(__gm__ uint16_t *output, __gm__ const int32_t *rowBatch,
                                               __gm__ const int64_t *owners, __gm__ const int64_t *finishOwners,
                                               __gm__ const int64_t *identity, __gm__ const int32_t *status,
                                               __gm__ int64_t *completion, uint32_t request, uint32_t requests,
                                               uint32_t batches, uint32_t rows, uint32_t queryHeads)
{
    const uint32_t lane = threadIdx.x;
    bool failed = false;
    for (uint32_t batch = 0; batch < batches; ++batch)
        failed |= status[batch] != 0;
    for (uint32_t position = lane; position < batches * 9; position += blockDim.x) {
        const uint32_t batch = position / 9;
        const int64_t owner = owners[batch];
        const uint32_t responsible = owner > 0 && owner < requests ? owner : 0;
        if (responsible == request && finishOwners[batch] > 0 && status[batch] == 0)
            completion[position] = identity[position];
    }
    const uint32_t elements = queryHeads * 512;
    for (uint32_t row = 0; row < rows; ++row) {
        const int32_t batch = rowBatch[row];
        const bool validBatch = batch >= 0 && static_cast<uint32_t>(batch) < batches;
        const int64_t owner = validBatch ? owners[batch] : 0;
        const int64_t finishOwner = validBatch ? finishOwners[batch] : 0;
        const uint32_t responsible = owner > 0 && owner < requests ? owner : 0;
        if (responsible != request) continue;
        uint16_t value = 0;
        if (!validBatch || finishOwner <= 0) {
            if (batch >= static_cast<int32_t>(batches) || failed) value = 0x7fc0;
        } else {
            if (status[batch] == 0) continue;
            value = 0x7fc0;
        }
        for (uint32_t element = lane; element < elements; element += blockDim.x)
            output[static_cast<uint64_t>(row) * elements + element] = value;
    }
    asc_threadfence();
}
}  // namespace FsaFinishRequest
