#pragma once

#include <cstdint>

namespace FsaPlannerInput {

enum class Format : uint32_t { Pooled = 0, Token = 1 };

struct Geometry {
    Format format;
    uint32_t poolSize;
    uint32_t sourceColumns;
    uint32_t realRows;
    uint32_t paddedRows;
    int64_t sourceRowStride;
    int64_t sourceColumnStride;
    int64_t queryLengthStride;
};

// Host-validated geometry: explicit valid format; realRows <= paddedRows;
// pooled poolSize in [1, INT32_MAX]; nonnegative element strides with all
// addressed offsets fitting int64_t and the supplied allocations. realRows is
// already clamped to the available source/length rows, as in the Python wrapper.
//
// This is one element of kpool_topk_npu.py's expansion, not metadata validation.
// Negative/out-of-sequence pools are expanded unchanged, including int32 wrap.
// Token input is already expanded and does not access queryLengths at all.
// The caller writes every padded output element on every replay and owns the
// synchronization before metadata reads those writes; there is no barrier here.
__simt_callee__ inline int32_t ReadToken(__gm__ const int32_t *source, __gm__ const int32_t *queryLengths,
                                         const Geometry &geometry, uint32_t row, uint32_t column)
{
    if (row >= geometry.realRows || row >= geometry.paddedRows) return -1;
    if (geometry.format == Format::Token) {
        if (column >= geometry.sourceColumns) return -1;
        return source[static_cast<int64_t>(row) * geometry.sourceRowStride +
                      static_cast<int64_t>(column) * geometry.sourceColumnStride];
    }

    const uint64_t expandedColumns = static_cast<uint64_t>(geometry.sourceColumns) * geometry.poolSize;
    if (column < expandedColumns) {
        const int32_t pool = source[static_cast<int64_t>(row) * geometry.sourceRowStride +
                                    static_cast<int64_t>(column / geometry.poolSize) * geometry.sourceColumnStride];
        // Triton performs pid_val * POOL_SIZE and + o_offs in int32. Unsigned
        // arithmetic gives the same low 32 bits without signed-overflow UB.
        const uint32_t bits = static_cast<uint32_t>(pool) * geometry.poolSize + column % geometry.poolSize;
        // Avoid implementation-defined uint32 -> int32 conversion as well.
        return bits <= static_cast<uint32_t>(INT32_MAX) ? static_cast<int32_t>(bits)
                                                        : -1 - static_cast<int32_t>(UINT32_MAX - bits);
    }

    const uint64_t tailOffset = static_cast<uint64_t>(column) - expandedColumns;
    if (tailOffset >= geometry.poolSize - 1) return -1;
    const int32_t sequenceLength = queryLengths[static_cast<int64_t>(row) * geometry.queryLengthStride];
    // Triton integer // has C-style truncation toward zero. With a positive
    // int32 pool size, these three operations cannot overflow signed int32.
    const int32_t poolLength = sequenceLength / static_cast<int32_t>(geometry.poolSize);
    const int32_t tailStart = poolLength * static_cast<int32_t>(geometry.poolSize);
    const int32_t tailCount = sequenceLength - tailStart;
    return tailCount > 0 && tailOffset < static_cast<uint32_t>(tailCount) ? tailStart + static_cast<int32_t>(tailOffset)
                                                                          : -1;
}

}  // namespace FsaPlannerInput
