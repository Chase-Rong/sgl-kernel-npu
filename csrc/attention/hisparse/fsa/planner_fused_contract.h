#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

namespace FsaPlannerHost {
struct RawGeometry {
    int64_t inputFormat, poolSize, realRows, paddedRows, sourceRows, sourceColumns;
    int64_t sourceRowStride, sourceColumnStride, queryLengthCount, queryLengthStride;
    int64_t expandedColumns, shortSequenceThreshold;
};

inline bool ByteSpan(const int64_t *sizes, const int64_t *strides, size_t rank, uint64_t elementBytes, uint64_t &bytes)
{
    bytes = 0;
    if (elementBytes == 0) return false;
    bool empty = false;
    for (size_t dim = 0; dim < rank; ++dim) {
        if (sizes[dim] < 0 || strides[dim] < 0) return false;
        empty |= sizes[dim] == 0;
    }
    if (empty) return true;
    uint64_t last = 0;
    // Device indexes use signed int64 element arithmetic.
    constexpr uint64_t limit = std::numeric_limits<int64_t>::max();
    for (size_t dim = 0; dim < rank; ++dim) {
        const auto count = static_cast<uint64_t>(sizes[dim] - 1);
        const auto stride = static_cast<uint64_t>(strides[dim]);
        if (count != 0 && stride > (limit - last) / count) return false;
        last += count * stride;
    }
    if (last >= limit / elementBytes) return false;
    bytes = (last + 1) * elementBytes;
    return true;
}

inline bool AddressFits(uint64_t address, uint64_t bytes)
{
    return bytes <= std::numeric_limits<uint64_t>::max() - address;
}

inline bool SpansOverlap(uint64_t left, uint64_t leftBytes, uint64_t right, uint64_t rightBytes)
{
    if (leftBytes == 0 || rightBytes == 0) return false;
    return left <= right ? right - left < leftBytes : left - right < rightBytes;
}

inline const char *ValidateRaw(const RawGeometry &g, uint64_t &sourceBytes, uint64_t &lengthBytes)
{
    sourceBytes = lengthBytes = 0;
    if (g.inputFormat != 0 && g.inputFormat != 1) return "input format must be pooled=0 or token=1";
    if (g.poolSize <= 0 || g.poolSize > INT32_MAX) return "pool size outside positive int32";
    if (g.paddedRows < 0 || g.paddedRows > 6144 || g.sourceRows < 0 || g.realRows < 0 || g.realRows > g.paddedRows ||
        g.realRows > g.sourceRows)
        return "raw source row capacity";
    if (g.sourceColumns <= 0 || g.sourceColumns > UINT32_MAX || g.expandedColumns <= 0 || g.expandedColumns > 2051)
        return "raw source column capacity";
    const uint64_t expanded = uint64_t(g.sourceColumns) * uint64_t(g.poolSize);
    if (g.inputFormat == 0 ? expanded + g.poolSize - 1 != uint64_t(g.expandedColumns)
                           : g.sourceColumns != g.expandedColumns)
        return "expanded TopK mismatch";
    if (g.shortSequenceThreshold != 0 && g.shortSequenceThreshold != 2048)
        return "unsupported short sequence threshold";
    if (g.shortSequenceThreshold != 0 && (g.inputFormat != 0 || expanded < 2048))
        return "short sequence correction requires pooled TopK >= 2048";
    const int64_t sizes[]{g.realRows, g.sourceColumns};
    const int64_t strides[]{g.sourceRowStride, g.sourceColumnStride};
    if (!ByteSpan(sizes, strides, 2, 4, sourceBytes)) return "raw source stride/span overflow";
    if (g.inputFormat == 0) {
        if (g.queryLengthCount < g.realRows) return "query length capacity";
        if (!ByteSpan(&g.realRows, &g.queryLengthStride, 1, 4, lengthBytes)) return "query length stride/span overflow";
    }
    return nullptr;
}
}  // namespace FsaPlannerHost
