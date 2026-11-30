#pragma once

#include "dma.h"
#include "resident_directory_kernel.h"

namespace FsaA3MutableDirectory {

constexpr uint32_t kMaxKeys = 32;
constexpr uint32_t kMaxCapacity = 16384;
constexpr uint32_t kFlagsOffset = 58208;
constexpr uint32_t kTargetBytes = kFlagsOffset;
constexpr uint32_t kProbeLimit = 128;

template<class Inputs, class Geometry, class Scratch>
__aicore__ inline bool Invalidate(const Inputs &input, const Geometry &geometry,
    uint32_t owner, __ubuf__ const int32_t *positions, uint32_t count, Scratch scratch) {
    if (count > kMaxKeys || geometry.capacity == 0 ||
        geometry.capacity > kMaxCapacity ||
        uint64_t(geometry.capacity) * sizeof(int32_t) > kTargetBytes ||
        !ResidentDirectory::ValidShape(geometry.capacity, geometry.directoryWidth) ||
        input.physical == nullptr || input.identity == nullptr ||
        input.reusable == nullptr || input.directory == nullptr ||
        (count != 0 && positions == nullptr)) return false;
    if (count == 0) return true;

    auto targets = reinterpret_cast<__ubuf__ int32_t *>(scratch.memory.GetPhyAddr());
    const uint64_t ownerBase = uint64_t(owner) * geometry.capacity;
    const uint32_t bound = geometry.directoryWidth < kProbeLimit ?
        geometry.directoryWidth : kProbeLimit;
    uint32_t targetCount = 0;

    for (uint32_t keyIndex = 0; keyIndex < count; ++keyIndex) {
        const int64_t key = input.physical[positions[keyIndex]];
        const uint32_t start = ResidentDirectory::KeyHash(key);
        bool terminated = false;
        for (uint32_t probe = 0; probe < bound; ++probe) {
            const uint32_t bucket = (start + probe) & (geometry.directoryWidth - 1);
            const int32_t slot = input.directory[uint64_t(owner) * geometry.directoryWidth + bucket];
            if (slot == ResidentDirectory::kEmpty) {
                terminated = true;
                break;
            }
            if (slot == ResidentDirectory::kTombstone) continue;
            if (slot < 0 || static_cast<uint32_t>(slot) >= geometry.capacity) return false;
            const int64_t identity = input.identity[ownerBase + static_cast<uint32_t>(slot)];
            if (identity < 0) return false;
            if (identity != key) continue;
            if (targetCount >= geometry.capacity) return false;
            targets[targetCount++] = slot;
        }
        if (!terminated) return false;
    }

    if (targetCount == 0) return true;
    auto zero = scratch.Flags();
    reinterpret_cast<__ubuf__ uint8_t *>(zero.GetPhyAddr())[0] = 0;
    auto reusable = reinterpret_cast<__gm__ uint8_t *>(
        const_cast<__gm__ bool *>(input.reusable)) + ownerBase;
    for (uint32_t index = 0; index < targetCount; ++index)
        FsaA3Dma::Store(reusable + static_cast<uint32_t>(targets[index]), zero, 1);
    return true;
}

}
