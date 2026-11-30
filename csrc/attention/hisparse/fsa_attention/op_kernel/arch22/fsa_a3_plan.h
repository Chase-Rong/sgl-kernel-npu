#pragma once
#include <cstdint>

namespace FsaA3Plan {
inline constexpr int64_t kMembershipStride = 16400;
inline constexpr int64_t kControlOffset = 16384;
inline constexpr int32_t kPreparedMagic = 0x46530000;
inline constexpr int32_t kReadOnly = 0;
inline constexpr int32_t kInlineUnique = 1;
inline constexpr int32_t kPreloadShared = 2;
inline constexpr uint32_t kWindow = 32;
inline constexpr uint32_t kWindowCounts = 16;
inline constexpr uint32_t kWindowCountOffset = 16;
inline constexpr uint32_t kReportOffset = 96;
inline constexpr uint32_t kPublicationScratchOffset = 768;

struct Range {
    int64_t begin;
    int64_t end;
};

__aicore__ inline Range Half(int64_t count, uint32_t subblock) {
    int64_t middle = ((count + 3) / 4) * 2;
    if (middle > count) middle = count;
    return subblock == 0 ? Range{0, middle} : Range{middle, count};
}

__aicore__ inline Range Part(Range half, uint32_t part, uint32_t parts) {
    const int64_t size = ((half.end - half.begin + parts * kWindow - 1) /
        (parts * kWindow)) * kWindow;
    int64_t begin = half.begin + part * size;
    int64_t end = begin + size;
    if (begin > half.end) begin = half.end;
    if (end > half.end) end = half.end;
    return {begin, end};
}

__aicore__ inline uint32_t CountIndex(uint32_t slot, uint32_t window) {
    return kWindowCountOffset + slot * kWindowCounts + window;
}

__aicore__ inline bool Header(const int16_t *control, int64_t topk,
    int64_t capacity, int64_t requests, int64_t width) {
    return topk > 0 && topk <= kControlOffset && control[0] == 0x5A4D &&
        control[1] == 0x5A45 && control[2] == topk &&
        control[3] == kControlOffset - topk && control[4] >= 0 &&
        control[4] < requests && control[5] == 0x5A53 &&
        control[6] == capacity && capacity > 0 && control[7] == 3 &&
        control[8] == width;
}

__aicore__ inline int16_t Plan(int16_t encoded, int64_t token, int64_t limit,
    int64_t capacity, int32_t mode) {
    const int32_t slot = encoded > 0 ? int32_t(encoded) - 1 : -int32_t(encoded) - 1;
    if (token < 0 || token >= limit || encoded == 0 || slot < 0 || slot >= capacity)
        return 0;
    return mode == kPreloadShared && encoded < 0 ? -int32_t(encoded) : encoded;
}
}
