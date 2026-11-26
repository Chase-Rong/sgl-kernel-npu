#pragma once

#include "kernel_operator.h"

namespace BaseApi {

__simd_vf__ inline void PrepareFsaSharedMask(__ubuf__ float *output, __ubuf__ int32_t *tokens, uint32_t columns,
                                             int32_t tokenLimit, float negative)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> selected;
    RegTensor<float> zeros, invalid, maskValues;
    Duplicate(zeros, 0.0F);
    Duplicate(invalid, negative);
    MaskReg nonnegative, causal, valid;
    for (uint16_t part = 0; part < static_cast<uint16_t>((columns + 63) / 64); ++part) {
        LoadAlign(selected, tokens + part * 64);
        Compares<int32_t, CMPMODE::GE>(nonnegative, selected, 0, all);
        Compares<int32_t, CMPMODE::LT>(causal, selected, tokenLimit, all);
        And(valid, nonnegative, causal, all);
        Select(maskValues, zeros, invalid, valid);
        StoreAlign(output + part * 64, maskValues, all);
    }
}

__simd_vf__ inline void ApplyFsaSharedMask(__ubuf__ float *scores, __ubuf__ float *taskMask, uint32_t columns,
                                           uint32_t rows, uint32_t pitch, float negative)
{
    using namespace AscendC;
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> values, maskValues, invalid;
    Duplicate(invalid, negative);
    MaskReg valid;
    for (uint16_t part = 0; part < static_cast<uint16_t>((columns + 63) / 64); ++part) {
        LoadAlign(maskValues, taskMask + part * 64);
        Compares<float, CMPMODE::EQ>(valid, maskValues, 0.0F, all);
        for (uint16_t row = 0; row < static_cast<uint16_t>(rows); ++row) {
            LoadAlign(values, scores + row * pitch + part * 64);
            Select(values, values, invalid, valid);
            StoreAlign(scores + row * pitch + part * 64, values, all);
        }
    }
}

}  // namespace BaseApi
