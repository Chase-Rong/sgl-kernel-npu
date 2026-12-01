#pragma once
#include <cstdint>
namespace FsaV4 {
inline constexpr uint64_t kContractRevision = 1;
inline constexpr uint64_t kPlannerRevision = 1;
inline constexpr uint32_t kInputCount = 58;

inline constexpr int64_t kMaxA3QueryHeads = 128;
inline constexpr int64_t kMaxA5UnsplitQueryHeads = 64;
inline constexpr int64_t kA5SplitQueryHeads = 128;

inline constexpr bool UsesSplitG(int64_t heads, bool isA5)
{
    return isA5 && heads == kA5SplitQueryHeads;
}

inline constexpr bool SupportsQueryHeads(int64_t heads, bool isA5)
{
    return heads > 0 && (heads <= (isA5 ? kMaxA5UnsplitQueryHeads : kMaxA3QueryHeads) || UsesSplitG(heads, isA5));
}

inline constexpr const char *QueryHeadRange(bool isA5)
{
    return isA5 ? "1-64 or 128" : "1-128";
}

// Serialized verbatim before the unmodified Attention tiling payload.
// All fields are uint64 so host/device alignment and offset are explicit.
struct StageTiling {
    uint64_t contractRevision;
    uint64_t plannerRevision;
    uint64_t layerIndex;
    uint64_t batches;
    uint64_t rows;
    uint64_t heads;
    uint64_t topk;
    uint64_t width;
    uint64_t capacity;
    uint64_t requests;
    uint64_t columns;
    uint64_t statusStride;
    uint64_t layers;
    uint64_t directoryWidth;
    uint64_t hostPages;
    uint64_t attentionWorkspaceBytes;
    uint64_t workspaceBytes;
    uint64_t legacyTilingBytes;
};
static_assert(sizeof(StageTiling) == 144, "V4 stage tiling wire size");
}  // namespace FsaV4
