#pragma once
#ifndef SGLANG_FSA_PREPARED_PLAN_H
#define SGLANG_FSA_PREPARED_PLAN_H
#include <cstdint>

namespace FsaPreparedPlan {
inline constexpr int64_t kMembershipInt16Stride = 16400;
inline constexpr int64_t kMembershipInt32Stride = kMembershipInt16Stride / 2;
inline constexpr int64_t kControlInt16Offset = 16384;
inline constexpr int64_t kReportInt32Offset = 4096;
inline constexpr int64_t kReportSubblockStride = 16;
inline constexpr int32_t kPreparedMagic = 0x46530000;
inline constexpr int32_t kPreparedMask = 0xFFFF0000;
inline constexpr int32_t kReadOnly = 0;
inline constexpr int32_t kInlineUnique = 1;
inline constexpr int32_t kPreloadShared = 2;
inline constexpr int32_t kInvalid = 3;
inline constexpr int32_t kReportDone = 0;
inline constexpr int32_t kReportLoads = 1;
inline constexpr int32_t kReportWrites = 2;
inline constexpr int32_t kReportFields = 3;
}  // namespace FsaPreparedPlan
#endif  // SGLANG_FSA_PREPARED_PLAN_H
