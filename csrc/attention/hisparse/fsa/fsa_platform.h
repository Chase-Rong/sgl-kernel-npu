#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

namespace FsaPlatform {

enum class Architecture { Unsupported, A3, A5 };

inline Architecture Resolve(const char *soc) {
    if (soc == nullptr) return Architecture::Unsupported;
    if (std::strncmp(soc, "Ascend910_93", 12) == 0) {
        for (const char *suffix = soc + 12; *suffix != '\0'; ++suffix)
            if (*suffix < '0' || *suffix > '9') return Architecture::Unsupported;
        return Architecture::A3;
    }
    if (std::strcmp(soc, "Ascend950DT_9582") == 0) return Architecture::A5;
    return Architecture::Unsupported;
}

#if defined(FSA_TARGET_A3)
inline constexpr Architecture kTargetArchitecture = Architecture::A3;
#else
inline constexpr Architecture kTargetArchitecture = Architecture::A5;
#endif

inline bool Supports(Architecture architecture) {
    return architecture == kTargetArchitecture;
}

inline bool A3PlannerScratchFits(uint64_t width, uint64_t capacity, uint64_t topK) {
    const uint64_t tableBytes = 2U * width * 4U;
    const uint64_t hashBytes = tableBytes < 77824U ? 77824U : tableBytes;
    const uint64_t protectedWords = capacity + topK <= 16384U ? capacity + topK : capacity;
    return hashBytes + protectedWords * 4U + 256U * 4U <= 192U * 1024U;
}

inline bool WorkspaceBound(Architecture architecture, uint64_t cores,
                           uint64_t libraryBytes, uint64_t &result) {
    constexpr uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    constexpr uint64_t a5PerCore = uint64_t{128} * 576 * 2 * 3;
    constexpr uint64_t a3PerCore = uint64_t{2} * 512 * 128 * (4 + 2 + 4) +
        uint64_t{2} * 128 * (4 + 4) + uint64_t{4} * 512 * 576 * 2 +
        uint64_t{4} * 128 * 4 * 2;
    const uint64_t perCore = architecture == Architecture::A3 ? a3PerCore :
        architecture == Architecture::A5 ? a5PerCore : 0;
    if (perCore == 0 || cores == 0 || libraryBytes > limit ||
        cores > (limit - libraryBytes) / perCore) return false;
    result = libraryBytes + cores * perCore;
    return true;
}

}
