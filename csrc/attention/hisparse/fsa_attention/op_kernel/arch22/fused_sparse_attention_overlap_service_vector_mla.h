/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_sparse_attention_overlap_service_vector_mla.h
 * \brief
 */
#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_SERVICE_VECTOR_MLA_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_SERVICE_VECTOR_MLA_H


#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "fsa_a3_common.h"
#include "fsa_a3_plan.h"

using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

template <typename FusedSparseAttentionOverlapTraits> class FusedSparseAttentionOverlapVectorService {
public:
    // Use float for intermediate computations in high-precision mode.
    using T = float;
    using KV_T = typename FusedSparseAttentionOverlapTraits::kvType;
    using OUT_T = typename FusedSparseAttentionOverlapTraits::outputType;
    using UPDATE_T = T;
    using MM1_OUT_T = float;
    using MM2_OUT_T = float;

    __aicore__ inline FusedSparseAttentionOverlapVectorService(){};
    __aicore__ inline void ProcessVec1L(const RunInfo &info);
    __aicore__ inline void ProcessVec2L(const RunInfo &info);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct ConstInfo &constInfo,
                                      const FusedSparseAttentionOverlapTilingDataMla *__restrict tilingData);
    __aicore__ inline void InitMm2ResInt32GmGlobalTensor(GlobalTensor<int32_t> mm2ResInt32Gm);
    __aicore__ inline void InitVec0GlobalTensor(const GlobalTensor<int32_t> &kvValidSizeGm,
                                                const GlobalTensor<KV_T> &kvMergeGm,
                                                const GlobalTensor<KV_T> &keyRopeGm, const GlobalTensor<KV_T> &keyGm,
                                                const GlobalTensor<int32_t> &blkTableGm);
    __aicore__ inline void InitSelectionUpdateGlobalTensor(
        const GlobalTensor<KV_T> &selectionKRopeGm, const GlobalTensor<KV_T> &selectionKvCacheGm,
        const GlobalTensor<int32_t> &selectionKvBlockTableGm,
        const GlobalTensor<int32_t> &selectionKvBlockStatusGm,
        const GlobalTensor<int16_t> &selectionMembershipMapGm,
        const GlobalTensor<int32_t> &selectionKvActualSeqGm, int64_t selectionKvBlockSize,
        int64_t selectionMaxBlockNum, int64_t selectionTopkBlockSize,
        int64_t selectionStatusStride, int64_t selectionMembershipStride,
        bool enableSelectionUpdate);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm,
                                                GlobalTensor<int32_t> actualSeqLengthsQGm,
                                                GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<T> lseMaxFdGm,
                                                GlobalTensor<T> lseSumFdGm, GlobalTensor<int32_t> topKGm);
    __aicore__ inline void InitVec2GlobalTensor(GlobalTensor<T> accumOutGm, GlobalTensor<UPDATE_T> vec2ResGm,
                                                GlobalTensor<MM2_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitSoftmaxDefaultBuffer();
    // ================================Base Vector==========================================
    __aicore__ inline void RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    // ================================Vector0==========================================
    __aicore__ inline void MergeKv(const RunInfo &runInfo);
    __aicore__ inline int64_t GetKeyGmOffset(int64_t realS2Idx, const RunInfo &runInfo, int64_t s2IdLimit);
    __aicore__ inline int64_t GetKeyRopeGmOffset(int64_t realS2Idx, const RunInfo &runInfo, int64_t s2IdLimit);
    __aicore__ inline bool CanUsePairedKvCopy(
        int64_t realS2Idx1, int64_t realS2Idx2,
        int64_t keyOffset1, int64_t keyOffset2, int64_t s2IdLimit,
        const RunInfo &runInfo, int64_t &keySrcStride, int64_t &keyRopeSrcStride);
    __aicore__ inline bool CanUsePairedSelectionCopy(
        int64_t selectionTokenOffset1, int64_t selectionTokenOffset2,
        int64_t &kvSrcStride, int64_t &ropeSrcStride);
    __aicore__ inline int64_t GetSelectionRow(const RunInfo &runInfo);
    __aicore__ inline int64_t GetSelectionSlotTokenOffset(
        int64_t selectionRow, int32_t selectionSlot,
        int64_t &cachedBlockTableIdx, int32_t &cachedBlockNum);
    __aicore__ inline void CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx1,
                                    int64_t realS2Idx2, int64_t selectionTokenOffset1,
                                    int64_t selectionTokenOffset2, int64_t s2IdLimit,
                                    const RunInfo &runInfo,
                                    int64_t &ubTokenIdx1, int64_t &ubTokenIdx2);
    __aicore__ inline void CopyInSelectionKvRun(int64_t &mte2Size, int64_t mte3Size,
                                                int64_t mergeMte3Idx, int64_t selectionTokenOffset,
                                                int64_t tokenCount);
    __aicore__ inline void CopyInSelectionKvPair(
        int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
        int64_t selectionTokenOffset, int64_t kvSrcStride, int64_t ropeSrcStride);
    __aicore__ inline void CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size, int64_t s2StartGmOffset,
                                             int64_t mergeMte3Idx, const RunInfo &runInfo);
    __aicore__ inline void CopyOutSelectionUpdateFromKvMerge(const RunInfo &runInfo);
    __aicore__ inline bool IsSelectionUpdateEnabled() const;
    __aicore__ inline bool UsePreparedSelection() const;
    __aicore__ inline void PrepareSelectionHeader(const RunInfo &runInfo, int64_t selectionRow);
    __aicore__ inline void SetInfInBlk(const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t columnCount,
                                       uint64_t startId, uint64_t endId);
    __aicore__ inline void SetMidInf(const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t columnCount,
                                     uint64_t startId, uint64_t endId);
    __aicore__ inline void CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx,
                                          int64_t keyBNBOffset, int64_t selectionTokenOffset,
                                          int64_t s2IdLimit, const RunInfo &runInfo);
    // ================================Vector1==========================================
    __aicore__ inline void ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount, uint32_t loopId);
    __aicore__ inline void SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                 LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
                                                 uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                 uint32_t actualColumnCount);
    __aicore__ inline void AmlaVecCompute(const RunInfo &info, const MSplitInfo &mSplitInfo, LocalTensor<T> &mmResUb,
                                          LocalTensor<uint8_t> &softmaxTmpUb, uint32_t startRow, uint32_t dealRowCount,
                                          uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void ElewiseCompute(const RunInfo &info, const LocalTensor<T> &mmResUb, uint32_t dealRowCount,
                                          uint32_t columnCount);
    __aicore__ inline void ProcessAmlaNupdate(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                       LocalTensor<T> &softmaxSumUb, LocalTensor<T> &softmaxMaxUb);
    // ================================Vecotr2==========================================
    __aicore__ inline void ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t mStartRow,
                                            uint32_t mDealSize);
    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb, uint32_t wsMStart,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                          uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                              uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                             uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline uint64_t CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx);
    __aicore__ inline void ReduceSplitKV(uint32_t slotBegin, uint32_t partNum, uint32_t mCount,
                                         uint64_t attenOutOffset);
    // ====== helper：空闲核的 V0/V1 帮搬 MergeKv ======
    __aicore__ inline void InitHelperSync(const GlobalTensor<int32_t> &doneGm,
                                          const GlobalTensor<int32_t> &creditGm,
                                          uint32_t pairs);
    __aicore__ inline void InitHelperV0(const GlobalTensor<KV_T> &targetKvMergeGm, uint32_t pairIdx);
    __aicore__ inline void SetHelperParts(uint32_t partIdx, uint32_t partCount,
                                          const GlobalTensor<int32_t> &helperValidSizeGm,
                                          uint32_t pairIdx);
    __aicore__ inline bool IsHelperV0() const { return isHelperV0_; }
    __aicore__ inline void PublishHelperCredit(uint32_t loop);
    __aicore__ inline void WaitHelperCredit(uint32_t loop);
    __aicore__ inline void SignalMergeDone(uint32_t loop);
    __aicore__ inline void WaitMergeDone(uint32_t loop);
    __aicore__ inline void FixValidSize(const RunInfo &info);
    __aicore__ inline void ZeroHelperSyncArea();

    // Byte sizes of BLOCK and REPEAT
    static constexpr uint64_t BYTE_BLOCK = 32UL;
    static constexpr uint32_t REPEAT_BLOCK_BYTE = 256U;
    // Number of FP32 elements in BLOCK and REPEAT
    static constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(float);
    static constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);
    // Repeat stride cannot exceed 256.
    static constexpr uint32_t REPEATE_STRIDE_UP_BOUND = 256;

    // ====== helper：空闲核帮搬 MergeKv 的核间握手参数 ======
    // 环形槽 64 个，每槽 32B（8 个 int32）：DataCopyPad 和 SetAtomicAdd 都要求 32B 粒度。
    // ring 远大于 kvMergeGm_ 的 4 槽流水深度，helper 又被 credit 通道卡住领先幅度，
    // 不会绕回冲突。事件 id 用 2：本文件现有代码只用了 0/1/4/5。
    static constexpr uint32_t HELPER_SYNC_RING = 64;
    static constexpr uint32_t HELPER_SYNC_SLOT_INT32 = 8;
    static constexpr uint32_t HELPER_SIGNALS_PER_BLOCK = 2;   // helper 的 V0、V1 子核各发一次
    static constexpr uint32_t HELPER_SYNC_EVENT_ID = 2;
    static constexpr uint32_t HELPER_POLL_BACKOFF = 128;      // 轮询退避拍数（≈0.3μs）

private:
    static constexpr bool PAGE_ATTENTION = FusedSparseAttentionOverlapTraits::pageAttention;
    static constexpr int TEMPLATE_MODE = FusedSparseAttentionOverlapTraits::templateMode;
    static constexpr bool FLASH_DECODE = FusedSparseAttentionOverlapTraits::flashDecode;
    static constexpr FusedSparseAttentionOverlapLayout LAYOUT_T = FusedSparseAttentionOverlapTraits::layout;
    static constexpr FusedSparseAttentionOverlapLayout KV_LAYOUT_T = FusedSparseAttentionOverlapTraits::kvLayout;

    static constexpr uint64_t MERGE_CACHE_GM_BUF_NUM = 4;
    static constexpr int64_t SELECTION_STATUS_UB_OFFSET = 512;
    static constexpr uint64_t SYNC_INPUT_BUF1_FLAG = 2;
    static constexpr uint64_t SYNC_INPUT_BUF1_PONG_FLAG = 3;
    static constexpr uint64_t SYNC_INPUT_BUF2_FLAG = 4;
    static constexpr uint64_t SYNC_INPUT_BUF2_PONG_FLAG = 5;
    static constexpr uint64_t SYNC_OUTPUT_BUF1_FLAG = 4;
    static constexpr uint64_t SYNC_OUTPUT_BUF2_FLAG = 5;
    static constexpr uint32_t INPUT1_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_32K;
    static constexpr uint32_t SOFTMAX_TMP_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_1K;
    static constexpr uint32_t BASE_BLOCK_MAX_ELEMENT_NUM = ConstInfo::BUFFER_SIZE_BYTE_32K / sizeof(T);  // 32768/4=8096
    static constexpr uint32_t BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(T);                                // 32/4=8
    static constexpr T FLOAT_E_SCALAR = 8388608;
    static constexpr T LN2 = 0.6931471805599453094172;
    static constexpr T RECIP_OF_LN2 = 1 / LN2;
    static constexpr T SOFTMAX_MIN_NUM = -2e38;

    const FusedSparseAttentionOverlapTilingDataMla *__restrict tilingData;

    uint32_t pingpongFlag = 0U;
    ConstInfo constInfo = {};

    GlobalTensor<int32_t> mm2ResInt32Gm;
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<T> lseSumFdGm;
    GlobalTensor<T> lseMaxFdGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<UPDATE_T> vec2ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<T> accumOutGm;
    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<int32_t> blkTableGm_;

    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<KV_T> keyRopeGm_;
    GlobalTensor<KV_T> keyGm_;
    GlobalTensor<int32_t> topkGm_;
    GlobalTensor<int32_t> kvValidSizeGm_;
    GlobalTensor<KV_T> selectionKRopeGm_;
    GlobalTensor<KV_T> selectionKvCacheGm_;
    GlobalTensor<int32_t> selectionKvBlockTableGm_;
    GlobalTensor<int32_t> selectionKvBlockStatusGm_;
    GlobalTensor<int16_t> selectionMembershipMapGm_;
    GlobalTensor<int32_t> selectionKvActualSeqGm_;
    int64_t selectionKvBlockSize_ = 0;
    int64_t selectionMaxBlockNum_ = 0;
    int64_t selectionTopkBlockSize_ = 0;
    int64_t selectionStatusStride_ = 0;
    int64_t selectionMembershipStride_ = 0;
    bool enableSelectionUpdate_ = false;
    bool selectionUpdatePlanActive_ = false;
    int32_t sharedLoadMode_ = FsaA3Plan::kReadOnly;
    int32_t sharedLoadedRows_ = 0;
    int32_t sharedWrittenRows_ = 0;
    GlobalTensor<int32_t> sharedPreparedGm_;
    __aicore__ inline void PublishPreparedRow(const RunInfo &runInfo);
    __aicore__ inline void FlushPreparedSelection(const int64_t *slots,
        const int64_t *indices, int64_t count, int64_t mergeIndex);
    int64_t selectionUpdatePlanOffset_ = 0;
    int64_t selectionDataRow_ = -1;
    int64_t selectionDirectRowStride_ = 0;
    int64_t selectionPreparedRow_ = -1;
    int64_t selectionPreparedBatch_ = -1;
    bool selectionPairedCopyActive_ = false;
    // ================================Local Buffer Area====================================
    TBuf<> inputBuff1;            // 64K
    TBuf<> inputBuff2;            // 16K
    TBuf<> outputBuff1;           // 32K
    TBuf<> outputBuff2;           // 4K

    TBuf<> tmpBuff1;              // 32K
    TBuf<> v0ValidSizeBuff;       // 8K
    TBuf<> helperSyncBuff;        // 2K，helper 握手 scratch（与所有计算 buffer 无重叠）

    TBuf<> nValueBuff;
    TBuf<> cofValueBuff;
    TBuf<> aMlaSumBuff;
    TBuf<> softmaxMaxBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxExpBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxSumBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxMaxDefaultBuff; // 2K
    TBuf<> softmaxSumDefaultBuff; // 2K

    LocalTensor<T> softmaxMaxDefaultUb;
    LocalTensor<T> softmaxSumDefaultUb;

    LocalTensor<T> nValueUb;
    LocalTensor<T> cofValueUb;
    LocalTensor<T> aMlaSumUb;
    LocalTensor<T> softmaxMaxUb;
    LocalTensor<T> softmaxSumUb;
    LocalTensor<T> softmaxExpUb;
    LocalTensor<KV_T> kvMergUb_;
    LocalTensor<KV_T> ropeMergUb_;
    LocalTensor<int32_t> v0ValidSizeUb_;

    // ====== helper：空闲核帮搬 MergeKv ======
    bool isHelperV0_ = false;          // 本核是 helper（V0/V1 子核同值，名字沿用最初设计）
    uint32_t helperPartIdx_ = 0;       // 半区内第几份：target=0，helper=1
    uint32_t helperPartCount_ = 1;     // 半区分几份：1=无 helper（原行为），2=target+helper 各半
    bool mergeSplitActive_ = false;    // 本轮 MergeKv 是否真的切了（selection 路径不切）
    GlobalTensor<int32_t> mergeDoneGm_;       // done 计数环形槽：helper 原子加，target 轮询
    GlobalTensor<int32_t> mergeCreditGm_;     // credit 槽：target 发布，helper 轮询
    GlobalTensor<int32_t> helperValidSizeGm_; // target 用：helper 核的 kvValidSizeGm_（回收部分计数）
    int32_t helperCreditSeen_ = 0;            // helper 已读到的信用水位（缓存，覆盖本轮就免轮询）
    uint32_t helperSyncPairs_ = 1;            // 握手 ring 的 pair 数（ring 按 pair 隔离）
    uint32_t mergeSyncPairOffset_ = 0;        // 本 pair 的 ring 起点（int32）= pairIdx*RING*SLOT
};

template <typename FusedSparseAttentionOverlapTraits> __aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitBuffers(TPipe *pipe)
{
    pipe->InitBuffer(inputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K * 2); // 2:pingpong
    pipe->InitBuffer(inputBuff2, ConstInfo::BUFFER_SIZE_BYTE_8K * 2);  // 2:pingpong
    pipe->InitBuffer(outputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(outputBuff2, ConstInfo::BUFFER_SIZE_BYTE_4K);

    pipe->InitBuffer(tmpBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(v0ValidSizeBuff, ConstInfo::BUFFER_SIZE_BYTE_8K);
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        // helper 握手 scratch，只有 V 模板会用到；C 模板不分配，不占它的 UB 预算
        pipe->InitBuffer(helperSyncBuff, ConstInfo::BUFFER_SIZE_BYTE_2K);
    }

    // M_MAX = 512/2vector = 256, 256 * sizeof(T) * N_Buffer
    pipe->InitBuffer(nValueBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(cofValueBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(aMlaSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxExpBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);
    pipe->InitBuffer(softmaxSumDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);

    nValueUb = nValueBuff.Get<T>();
    cofValueUb = cofValueBuff.Get<T>();
    aMlaSumUb = aMlaSumBuff.Get<T>();

    softmaxMaxUb = softmaxMaxBuff.Get<T>();
    softmaxSumUb = softmaxSumBuff.Get<T>();
    softmaxExpUb = softmaxExpBuff.Get<T>();

    softmaxMaxDefaultUb = softmaxMaxDefaultBuff.Get<T>();
    softmaxSumDefaultUb = softmaxSumDefaultBuff.Get<T>();

    kvMergUb_ = inputBuff1.Get<KV_T>();
    ropeMergUb_ = inputBuff2.Get<KV_T>();

    v0ValidSizeUb_ = v0ValidSizeBuff.Get<int32_t>();
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitParams(const struct ConstInfo &constInfo,
                                                 const FusedSparseAttentionOverlapTilingDataMla *__restrict tilingData)
{
    this->constInfo = constInfo;
    this->tilingData = tilingData;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitMm2ResInt32GmGlobalTensor(GlobalTensor<int32_t> mm2ResInt32Gm)
{
    this->mm2ResInt32Gm = mm2ResInt32Gm;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitVec0GlobalTensor(
    const GlobalTensor<int32_t> &kvValidSizeGm, const GlobalTensor<KV_T> &kvMergeGm,
    const GlobalTensor<KV_T> &keyRopeGm, const GlobalTensor<KV_T> &keyGm, const GlobalTensor<int32_t> &blkTableGm)
{
    this->kvMergeGm_ = kvMergeGm;
    this->keyRopeGm_ = keyRopeGm;
    this->keyGm_ = keyGm;
    this->blkTableGm_ = blkTableGm;
    this->kvValidSizeGm_ = kvValidSizeGm;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitSelectionUpdateGlobalTensor(
    const GlobalTensor<KV_T> &selectionKRopeGm, const GlobalTensor<KV_T> &selectionKvCacheGm,
    const GlobalTensor<int32_t> &selectionKvBlockTableGm,
    const GlobalTensor<int32_t> &selectionKvBlockStatusGm,
    const GlobalTensor<int16_t> &selectionMembershipMapGm,
    const GlobalTensor<int32_t> &selectionKvActualSeqGm, int64_t selectionKvBlockSize,
    int64_t selectionMaxBlockNum, int64_t selectionTopkBlockSize,
    int64_t selectionStatusStride, int64_t selectionMembershipStride,
    bool enableSelectionUpdate)
{
    this->selectionKRopeGm_ = selectionKRopeGm;
    this->selectionKvCacheGm_ = selectionKvCacheGm;
    this->selectionKvBlockTableGm_ = selectionKvBlockTableGm;
    this->selectionKvBlockStatusGm_ = selectionKvBlockStatusGm;
    this->selectionMembershipMapGm_ = selectionMembershipMapGm;
    sharedPreparedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(selectionMembershipMapGm.GetPhyAddr(0)));
    this->selectionKvActualSeqGm_ = selectionKvActualSeqGm;
    this->selectionKvBlockSize_ = selectionKvBlockSize;
    this->selectionMaxBlockNum_ = selectionMaxBlockNum;
    this->selectionTopkBlockSize_ = selectionTopkBlockSize;
    this->selectionStatusStride_ = selectionStatusStride;
    this->selectionMembershipStride_ = selectionMembershipStride;
    this->enableSelectionUpdate_ = enableSelectionUpdate;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitVec1GlobalTensor(
    GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm,
    GlobalTensor<int32_t> actualSeqLengthsQGm, GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<T> lseMaxFdGm,
    GlobalTensor<T> lseSumFdGm, GlobalTensor<int32_t> topKGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->actualSeqLengthsQGm = actualSeqLengthsQGm;
    this->actualSeqLengthsKVGm = actualSeqLengthsKVGm;
    this->lseMaxFdGm = lseMaxFdGm;
    this->lseSumFdGm = lseSumFdGm;
    this->topkGm_ = topKGm;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitVec2GlobalTensor(GlobalTensor<T> accumOutGm,
                                                                    GlobalTensor<UPDATE_T> vec2ResGm,
                                                                    GlobalTensor<MM2_OUT_T> mm2ResGm,
                                                                    GlobalTensor<OUT_T> attentionOutGm)
{
    this->accumOutGm = accumOutGm;
    this->vec2ResGm = vec2ResGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
}

template <typename FusedSparseAttentionOverlapTraits> __aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::AllocEventID()
{
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename FusedSparseAttentionOverlapTraits> __aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::FreeEventID()
{
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename FusedSparseAttentionOverlapTraits> __aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitSoftmaxDefaultBuffer()
{
    Duplicate(softmaxMaxDefaultUb, SOFTMAX_MIN_NUM, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
    Duplicate(softmaxSumDefaultUb, ConstInfo::FLOAT_ZERO, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ComputeLogSumExpAndCopyToGm(const RunInfo &info,
                                                                                         const MSplitInfo &mSplitInfo,
                                                                                         LocalTensor<T> &softmaxSumUb,
                                                                                         LocalTensor<T> &softmaxMaxUb)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint64_t baseOffset = mSplitInfo.nBufferStartM / 2;
    size_t size = mSplitInfo.vecDealM * FP32_BLOCK_ELEMENT_NUM;
    uint64_t accumTmpOutNum = CalcAccumOffset(info.bIdx, info.gS1Idx);
    uint64_t offset = (accumTmpOutNum * constInfo.kvHeadNum * constInfo.mBaseSize +              // taskoffset
                       info.tndCoreStartKVSplitPos * constInfo.kvHeadNum * constInfo.mBaseSize + // Partition offset
                       mSplitInfo.nBufferStartM + mSplitInfo.vecStartM) *
                       FP32_BLOCK_ELEMENT_NUM; // M-axis offset
    if (info.actualSingleProcessSInnerSize != 0) {
        LocalTensor<T> tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        Brcb(tmp, softmaxSumUb[baseOffset], (mSplitInfo.vecDealM + 7) / 8, {1, 8});
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(lseSumFdGm[offset], tmp, size);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);

        tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        Brcb(tmp, softmaxMaxUb[baseOffset], (mSplitInfo.vecDealM + 7) / 8, {1, 8});
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(lseMaxFdGm[offset], tmp, size);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    } else {
        matmul::InitOutput<T>(lseSumFdGm[offset], size, ConstInfo::FLOAT_ZERO);
        matmul::InitOutput<T>(lseMaxFdGm[offset], size, SOFTMAX_MIN_NUM);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ElewiseCompute(const RunInfo &info,
                                                                            const LocalTensor<T> &mmResUb,
                                                                            uint32_t dealRowCount, uint32_t columnCount)
{
    Muls(mmResUb, mmResUb, static_cast<T>(tilingData->baseParams.scaleValue), dealRowCount * columnCount);
    for (uint32_t subblock = 0; subblock < 2; ++subblock) {
        const auto half = FsaA3Plan::Half(info.actualSingleProcessSInnerSize, subblock);
        for (int64_t begin = half.begin; begin < half.end; begin += 32) {
            const int64_t end = Min(begin + 32, half.end);
            const uint32_t index = 128 + subblock * 128 +
                FsaA3Plan::CountIndex(info.loop % MERGE_CACHE_GM_BUF_NUM, (begin - half.begin) / 32);
            const int64_t validEnd = begin + v0ValidSizeUb_.GetValue(index);
            const int64_t startAlign = (validEnd + 7) / 8 * 8;
            const int64_t endAlign = end / 8 * 8;
            SetInfInBlk(mmResUb, dealRowCount, columnCount, validEnd, Min(startAlign, end));
            SetMidInf(mmResUb, dealRowCount, columnCount, startAlign, endAlign);
            SetInfInBlk(mmResUb, dealRowCount, columnCount,
                startAlign > endAlign ? startAlign : endAlign, end);
        }
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::SetInfInBlk(const LocalTensor<T> &mmResUb,
                                                                         uint32_t dealRowCount, uint32_t columnCount,
                                                                         uint64_t startId, uint64_t endId)
{
    //       startId     endId
    // x x x   0      0   0     x x x
    // Set [startId, endId) to -inf; startId and endId are indices within the block containing endId.
    if (startId >= endId) {
        return;
    }

    uint64_t startFloorAlignSize = startId / BLOCK_ELEMENT_NUM * BLOCK_ELEMENT_NUM;
    uint64_t notComputePreMaskOneBlk = (1 << (startId - startFloorAlignSize)) - 1;
    uint64_t notComputePostMaskOneBlk = ~((1 << (endId - startFloorAlignSize)) - 1);
    uint64_t notComputeMaskOneBlk = notComputePreMaskOneBlk ^ notComputePostMaskOneBlk;

    uint64_t maskOneBlk = ~notComputeMaskOneBlk;
    uint64_t mask[1] = {maskOneBlk};
    for (int i = 1; i < 8; i++) {
        mask[0] = mask[0] | (maskOneBlk << (i * 8));
    }
    for (uint64_t rowId = 0; rowId < dealRowCount; rowId += 8) {
        Duplicate(mmResUb[rowId * columnCount + startFloorAlignSize], SOFTMAX_MIN_NUM, mask,
                  1, CeilDiv(columnCount, 8), 0);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::SetMidInf(const LocalTensor<T> &mmResUb,
                                                                       uint32_t dealRowCount, uint32_t columnCount,
                                                                       uint64_t startId, uint64_t endId)
{
    if (startId >= endId) {
        return;
    }
    // startId        endId
    //    0      ...    0
    // Set [startId, endId) to -inf; startId and endId are 32-byte-aligned indices.
    for (uint64_t rowId = 0; rowId < dealRowCount; rowId++) {
        Duplicate(mmResUb[rowId * columnCount + startId], SOFTMAX_MIN_NUM, endId - startId);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::SoftmaxFlashV2Compute(
    const RunInfo &info, const MSplitInfo &mSplitInfo, LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> inSumTensor;
    LocalTensor<T> inMaxTensor;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    if (info.isFirstSInnerLoop) {
        inMaxTensor = softmaxMaxDefaultUb;
        inSumTensor = softmaxSumDefaultUb;
    } else {
        uint32_t inIdx = (info.loop - 1) % (constInfo.preLoadNum);
        inMaxTensor = softmaxMaxUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
        inSumTensor = softmaxSumUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
    }
    if (actualColumnCount !=0) {
        SoftMaxShapeInfo srcShape{dealRowCount, columnCount, dealRowCount, actualColumnCount};
        SoftMaxTiling newTiling =
            SoftMaxFlashV2TilingFunc(srcShape, sizeof(T), sizeof(T), softmaxTmpUb.GetSize(), true, false);
        SoftmaxFlashV2<T, true, true, false, false, FUSED_SPARSE_ATTENTION_OVERLAP_SOFTMAX_FLASHV2_CFG_WITHOUT_BRC>(
        mmResUb, softmaxSumUb[softmaxOutOffset], softmaxMaxUb[softmaxOutOffset], mmResUb,
        softmaxExpUb[softmaxOutOffset], inSumTensor, inMaxTensor, softmaxTmpUb, newTiling, srcShape);
    } else {
        uint32_t dealRowCountAlign = FusedSparseAttentionOverlapAlign(dealRowCount, FP32_BLOCK_ELEMENT_NUM);
        DataCopy(softmaxSumUb[softmaxOutOffset], inSumTensor, dealRowCountAlign);
        pipe_barrier(PIPE_V);
        DataCopy(softmaxMaxUb[softmaxOutOffset], inMaxTensor, dealRowCountAlign);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::AmlaVecCompute(
    const RunInfo &info, const MSplitInfo &mSplitInfo, LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t calCount = dealRowCount;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    // compute n(i)
    LocalTensor<T> nTmp = softmaxTmpUb.template ReinterpretCast<T>();
    LocalTensor<T> nUpdateTmp = nTmp[SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Muls(nTmp, softmaxMaxUb[softmaxOutOffset], ((T)(-1.0)) * RECIP_OF_LN2, calCount);

    pipe_barrier(PIPE_V);
    Cast(nTmp, nTmp, RoundMode::CAST_ROUND, calCount);
    pipe_barrier(PIPE_V);

    uint32_t prOutIdx = (info.loop - 1) % (constInfo.preLoadNum);
    uint32_t PreSoftmaxOutOffset = prOutIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    // n(i) - n(i-1)
    if (info.isFirstSInnerLoop) {
        Duplicate(nUpdateTmp, ConstInfo::FLOAT_ZERO, calCount); // n1=n0
    } else {
        Sub(nUpdateTmp, nTmp, nValueUb[PreSoftmaxOutOffset], calCount);
    }
    pipe_barrier(PIPE_V);
    // update n(i), DataCopy not support when calCount is not align 32B, so use Adds
    Adds(nValueUb[softmaxOutOffset], nTmp, ConstInfo::FLOAT_ZERO, calCount);
    pipe_barrier(PIPE_V);

    // update softmax res
    LocalTensor<T> nUpdateTmp2 = nTmp[2 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    LocalTensor<KV_T> nTmp_KvT = nTmp[3 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)].template ReinterpretCast<KV_T>();
    LocalTensor<T> tmpCofUb = nTmp[4 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    LocalTensor<T> epsUb = nTmp[5 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Muls(nUpdateTmp2, softmaxMaxUb[softmaxOutOffset], RECIP_OF_LN2, calCount);
    pipe_barrier(PIPE_V);
    Add(nTmp, nUpdateTmp2, nTmp, calCount);
    pipe_barrier(PIPE_V);
    Muls(nTmp, nTmp, LN2, calCount);
    pipe_barrier(PIPE_V);
    Exp(nTmp, nTmp, calCount);
    pipe_barrier(PIPE_V);
    Cast(nTmp_KvT, nTmp, RoundMode::CAST_ROUND, calCount);       // fp32->fp16/bf16
    pipe_barrier(PIPE_V);
    Cast(nUpdateTmp2, nTmp_KvT, RoundMode::CAST_NONE, calCount); // fp16/bf16->fp32
    pipe_barrier(PIPE_V);
    if (info.s2Idx + 1 == info.curSInnerLoopTimes) {
        Mul(aMlaSumUb[softmaxOutOffset], softmaxSumUb[softmaxOutOffset], nUpdateTmp2, calCount);
    }
    if (actualColumnCount == 0) {
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        return;
    }
    LocalTensor<T> nTmp3 = nTmp[6 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Brcb(nTmp3, nUpdateTmp2, (dealRowCount + 7) / 8, {1, 8});
    pipe_barrier(PIPE_V);
    RowMuls(mmResUb, mmResUb, nTmp3, dealRowCount, columnCount, actualColumnCount);

    Div(tmpCofUb, nTmp, nUpdateTmp2, calCount); // cof(i)=tmpS32/tmpS16
    if (info.isFirstSInnerLoop) {
        Duplicate(cofValueUb[softmaxOutOffset], (T)1.0, calCount);       // cof_0=1
        pipe_barrier(PIPE_V);
        Div(epsUb, cofValueUb[softmaxOutOffset], tmpCofUb, calCount);    // 1 / cof(i)
    } else {
        pipe_barrier(PIPE_V);
        Div(epsUb, cofValueUb[PreSoftmaxOutOffset], tmpCofUb, calCount); // cof(i - 1) / cof(i)
    }
    pipe_barrier(PIPE_V);

    Adds(cofValueUb[softmaxOutOffset], tmpCofUb, ConstInfo::FLOAT_ZERO, calCount); // store cof(i)
    Adds(epsUb, epsUb, (T)(-1.0), calCount); // cof(i - 1) / cof(i) - 1
    pipe_barrier(PIPE_V);
    Muls(epsUb, epsUb, (T)1.5, calCount);    // (cof(i - 1) - cof(i)) / cof(i) * 1.5

    Maxs(nUpdateTmp, nUpdateTmp, (T)(-30.0), calCount); // N = max(n(i) - n(i-1), -30)
    pipe_barrier(PIPE_V);
    Adds(epsUb, epsUb, (T)(0.000001), calCount);
    pipe_barrier(PIPE_V);
    Add(nUpdateTmp, nUpdateTmp, epsUb, calCount);
    pipe_barrier(PIPE_V);
    Muls(nUpdateTmp, nUpdateTmp, FLOAT_E_SCALAR, calCount); // N = N * pow(2, 23)
    pipe_barrier(PIPE_V);

    // nUpdate int32 out
    LocalTensor<int32_t> tmQue = outputBuff2.Get<int32_t>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    LocalTensor<int32_t> nInt32Out = tmQue[startRow]; // Cache nUpdate

    Cast(nInt32Out, nUpdateTmp, RoundMode::CAST_ROUND, dealRowCount);
    pipe_barrier(PIPE_V);

    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::DealBmm1ResBaseBlock(
    const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t loopId)
{
    uint32_t computeSize = dealRowCount * columnCount;
    uint64_t inOutGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.mmResUbSize +
                             (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow) * columnCount;
    LocalTensor<MM1_OUT_T> mmResUb = inputBuff1.Get<MM1_OUT_T>();
    mmResUb = mmResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM1_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    DataCopy(mmResUb, mm1ResGm[inOutGmOffset], computeSize);
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        if (loopId == 0) {
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    ElewiseCompute(info, mmResUb, dealRowCount, columnCount);

    pipe_barrier(PIPE_V);
    LocalTensor<T> tmpAFloorUb = tmpBuff1.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();

    SoftmaxFlashV2Compute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                            info.actualSingleProcessSInnerSize);

    pipe_barrier(PIPE_V);
    AmlaVecCompute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                    info.actualSingleProcessSInnerSize);

    pipe_barrier(PIPE_V);
    LocalTensor<KV_T> tmpMMResCastTensor = outputBuff1.Get<KV_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);

    Cast(tmpMMResCastTensor, mmResUb, AscendC::RoundMode::CAST_ROUND, computeSize);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(vec1ResGm[inOutGmOffset], tmpMMResCastTensor, computeSize);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ProcessAmlaNupdate(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    if (info.isFirstSInnerLoop) {
        return;
    }

    LocalTensor<int32_t> nUpdateTensor = outputBuff2.Get<int32_t>(); // shape:1/2*s1*g
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);

    constexpr uint32_t dGroupSize = 128U;
    constexpr uint32_t mSplitSize = 64U;     // tmpQue is 32 KB and processes at most 64 N values at once; maximum stored data is 64 * 128 * sizeof(int32)
    constexpr uint32_t ONE_BLOCK_SIZE = 32U; // 32B

    uint32_t subMSize = FusedSparseAttentionOverlapAlign(mSplitInfo.vecDealM, 16U);
    uint16_t elementPerBlock = ONE_BLOCK_SIZE / sizeof(int32_t);      // Elements per data block; for int32_t, 32 / 4 = 8
    uint32_t loopCount = (subMSize + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = subMSize - (loopCount - 1) * mSplitSize; // Tail block

    for (uint32_t loop = 0, processMSize = mSplitSize; loop < loopCount; loop++) {
        if (loop == (loopCount - 1)) {
            processMSize = tailSplitSize;
        }
        LocalTensor<int32_t> tmpQue = outputBuff1.Get<int32_t>();

        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
        // One BRCB expands (m, 1) to (m, 8); repeating 16 times expands it to (m, 128).
        for (uint32_t i = 0; i < dGroupSize / elementPerBlock; i++) {
            Brcb(tmpQue[i * elementPerBlock],
                 nUpdateTensor[loop * mSplitSize],
                 static_cast<uint8_t>((processMSize + elementPerBlock - 1) / elementPerBlock),
                 {static_cast<uint16_t>(dGroupSize / elementPerBlock), // Address stride between destination data blocks in one iteration, in data blocks
                  static_cast<uint16_t>(dGroupSize)});                 // Address stride for the same destination data block between adjacent iterations
        }

        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);

        uint64_t baseoffset = (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize +
                              (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + loop * mSplitSize) * constInfo.headDim;

        SetAtomicAdd<int32_t>();
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = static_cast<uint16_t>(processMSize);
        dataCopyParams.blockLen = dGroupSize * sizeof(int32_t) / ONE_BLOCK_SIZE; // Each block has 128 elements, in 32-byte units
        dataCopyParams.srcStride = 0;                                            // Gap between the end of one data block and the start of the next
        dataCopyParams.dstStride = static_cast<uint16_t>((constInfo.headDim - dGroupSize) *
                                                         sizeof(int32_t) / ONE_BLOCK_SIZE); // In 32-byte units
        for (uint32_t i = 0; i < constInfo.headDim / dGroupSize; i++) {          // 4=512/128
            DataCopy(mm2ResInt32Gm[baseoffset + i * dGroupSize] ,tmpQue, dataCopyParams);
        }
        SetAtomicNone();
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ProcessVec1SingleBuf(const RunInfo &info,
                                                                                  const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint32_t mSplitSize = info.actualSingleProcessSInnerSize == 0 ?
        16 : BASE_BLOCK_MAX_ELEMENT_NUM / info.actualSingleProcessSInnerSizeAlign;
    // 1. Aligning down to 8 is required because UB operations use at least 32 bytes.
    // 2. info.actualSingleProcessSInnerSizeAlign is at most 512; mSplitSize ensures a minimum of 16.
    mSplitSize = mSplitSize / 8 * 8;

    if (mSplitSize > mSplitInfo.vecDealM) {
        mSplitSize = mSplitInfo.vecDealM;
    }
    uint32_t loopCount = (mSplitInfo.vecDealM + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mSplitInfo.vecDealM - (loopCount - 1) * mSplitSize;

    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = 256 * sizeof(int32_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        DataCopyPadExtParams<int32_t> padParams;
        // Add a 128-element offset so v0 and v1 from different loops do not interfere.
        DataCopyPad(v0ValidSizeUb_[128], kvValidSizeGm_[info.loop % MERGE_CACHE_GM_BUF_NUM * (128 * 2)],
                    dataCopyParams, padParams);
        SetFlag<HardEvent::MTE2_S>(0);
        if (unlikely(loopCount == 0)) {
            // Scalar synchronization is expensive, so move it inside the loop.
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }
    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm1ResBaseBlock(info, mSplitInfo, i * mSplitSize, dealSize, info.actualSingleProcessSInnerSizeAlign, i);
        pingpongFlag ^= 1; // Toggle ping-pong buffer 0/1
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline int64_t
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::GetSelectionRow(const RunInfo &runInfo)
{
    int64_t qTokenOffset = 0;
    if constexpr (LAYOUT_T == FusedSparseAttentionOverlapLayout::TND) {
        uint64_t actualSeqQPrefixSum =
            (runInfo.bIdx <= 0) ? 0 : actualSeqLengthsQGm.GetValue(runInfo.bIdx - 1);
        qTokenOffset = static_cast<int64_t>(actualSeqQPrefixSum) +
                       static_cast<int64_t>(runInfo.gS1Idx / constInfo.gSize);
    } else {
        qTokenOffset = static_cast<int64_t>(runInfo.bIdx) * static_cast<int64_t>(constInfo.qSeqSize) +
                       static_cast<int64_t>(runInfo.gS1Idx / constInfo.gSize);
    }
    return qTokenOffset * static_cast<int64_t>(constInfo.kvHeadNum) +
           static_cast<int64_t>(runInfo.n2Idx);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline int64_t
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::GetSelectionSlotTokenOffset(
    int64_t selectionRow, int32_t selectionSlot,
    int64_t &cachedBlockTableIdx, int32_t &cachedBlockNum)
{
    if (selectionSlot < 0) {
        return -1;
    }
    if (selectionDirectRowStride_ > 0) {
        if (selectionSlot >= selectionDirectRowStride_) {
            return -1;
        }
        return selectionRow * selectionDirectRowStride_ + selectionSlot;
    }
    if (selectionSlot >= static_cast<int32_t>(constInfo.sparseBlockCount)) {
        return -1;
    }

    int64_t selectionBlockTableIdx = selectionSlot / selectionKvBlockSize_;
    if (selectionBlockTableIdx >= selectionMaxBlockNum_) {
        return -1;
    }
    if (selectionBlockTableIdx != cachedBlockTableIdx) {
        cachedBlockTableIdx = selectionBlockTableIdx;
        cachedBlockNum = selectionKvBlockTableGm_.GetValue(
            selectionRow * selectionMaxBlockNum_ + selectionBlockTableIdx);
    }
    if (cachedBlockNum < 0) {
        return -1;
    }
    return static_cast<int64_t>(cachedBlockNum) * selectionKvBlockSize_ +
           selectionSlot % selectionKvBlockSize_;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline int64_t FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::GetKeyGmOffset(int64_t realS2Idx,
                                                                 const RunInfo &runInfo, int64_t s2IdLimit)
{
    if (realS2Idx < 0 || realS2Idx >= s2IdLimit) {
        return -1;
    }
    int64_t realKeyGmOffset = 0;
    if constexpr (PAGE_ATTENTION) {
        int64_t blkTableIdx = realS2Idx / constInfo.kvCacheBlockSize;
        int64_t blkTableOffset = realS2Idx % constInfo.kvCacheBlockSize;
        realKeyGmOffset = blkTableGm_.GetValue(runInfo.bIdx * constInfo.maxBlockNumPerBatch + blkTableIdx) *
                                static_cast<int64_t>(constInfo.kvCacheBlockSize) *
                                static_cast<int64_t>(constInfo.kvHeadNum) +
                                blkTableOffset;
    } else {
        realKeyGmOffset = (runInfo.tensorBOffset +
                           realS2Idx * constInfo.kvHeadNum * constInfo.headDim) /
                           constInfo.headDim;
    }
    return realKeyGmOffset;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline int64_t FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::GetKeyRopeGmOffset(int64_t realS2Idx,
                                                                 const RunInfo &runInfo, int64_t s2IdLimit)
{
    return -1;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline bool
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CanUsePairedKvCopy(
    int64_t realS2Idx1, int64_t realS2Idx2,
    int64_t keyOffset1, int64_t keyOffset2, int64_t s2IdLimit,
    const RunInfo &runInfo, int64_t &keySrcStride, int64_t &keyRopeSrcStride)
{
    keySrcStride = 0;
    keyRopeSrcStride = 0;
    if constexpr (PAGE_ATTENTION) {
        int64_t blockTableSrcStride =
            ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) :
              (keyOffset2 - keyOffset1)) - constInfo.sparseBlockSize);
        keySrcStride = blockTableSrcStride * constInfo.headDim * sizeof(KV_T);
        keyRopeSrcStride = blockTableSrcStride * constInfo.headDimRope * sizeof(KV_T);
    } else {
        int64_t keyRopeOffset1 = GetKeyRopeGmOffset(realS2Idx1, runInfo, s2IdLimit);
        int64_t keyRopeOffset2 = GetKeyRopeGmOffset(realS2Idx2, runInfo, s2IdLimit);
        keySrcStride = ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) :
                         (keyOffset2 - keyOffset1)) - constInfo.sparseBlockSize) *
                       constInfo.headDim * sizeof(KV_T);
        keyRopeSrcStride = ((keyRopeOffset1 > keyRopeOffset2 ? (keyRopeOffset1 - keyRopeOffset2) :
                             (keyRopeOffset2 - keyRopeOffset1)) - constInfo.sparseBlockSize) *
                           constInfo.headDimRope * sizeof(KV_T);
    }

    return keySrcStride < INT32_MAX && keySrcStride >= 0 &&
        (PAGE_ATTENTION || (keyRopeSrcStride < INT32_MAX && keyRopeSrcStride >= 0)) &&
        realS2Idx1 + constInfo.sparseBlockSize < s2IdLimit &&
        realS2Idx2 + constInfo.sparseBlockSize < s2IdLimit;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline bool
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CanUsePairedSelectionCopy(
    int64_t selectionTokenOffset1, int64_t selectionTokenOffset2,
    int64_t &kvSrcStride, int64_t &ropeSrcStride)
{
    if (selectionDirectRowStride_ <= 0 ||
        selectionTokenOffset1 < 0 || selectionTokenOffset2 <= selectionTokenOffset1) {
        return false;
    }
    int64_t skippedTokens = selectionTokenOffset2 - selectionTokenOffset1 - 1;
    kvSrcStride = skippedTokens * constInfo.headDim * sizeof(KV_T);
    ropeSrcStride = skippedTokens * constInfo.headDimRope * sizeof(KV_T);
    return kvSrcStride < INT32_MAX && ropeSrcStride < INT32_MAX;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx,
                                       int64_t keyBNBOffset, int64_t selectionTokenOffset,
                                       int64_t s2IdLimit, const RunInfo &runInfo)
{
    if (selectionTokenOffset < 0 && keyBNBOffset < 0) {
        return;
    }
    int64_t validS2Count =
        (realS2Idx + constInfo.sparseBlockSize > s2IdLimit ? s2IdLimit - realS2Idx : constInfo.sparseBlockSize);
    DataCopyExtParams intriParams;
    intriParams.blockLen = validS2Count * constInfo.headDim * sizeof(KV_T);
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    DataCopyPadExtParams<KV_T> padParams;
    if (selectionTokenOffset >= 0) {
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 + (mte2Size - mte3Size) * constInfo.headDim],
                    selectionKvCacheGm_[selectionTokenOffset * constInfo.headDim], intriParams, padParams);
    } else {
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 + (mte2Size - mte3Size) * constInfo.headDim],
                    keyGm_[keyBNBOffset * constInfo.headDim], intriParams, padParams);
    }
    intriParams.blockLen = validS2Count * constInfo.headDimRope * sizeof(KV_T);

    if (selectionTokenOffset >= 0) {
        if (constInfo.headDimRope > 0) {
        DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 + (mte2Size - mte3Size) * constInfo.headDimRope],
                    selectionKRopeGm_[selectionTokenOffset * constInfo.headDimRope], intriParams, padParams);
        }
    } else {
        if (constInfo.headDimRope > 0) {
        DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 + (mte2Size - mte3Size) * constInfo.headDimRope],
                    keyRopeGm_[keyBNBOffset * constInfo.headDimRope], intriParams, padParams);
        }
    }
    mte2Size += validS2Count;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CopyInSelectionKvRun(
    int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t selectionTokenOffset,
    int64_t tokenCount)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint32_t>(tokenCount);
    copyParams.blockLen = constInfo.headDim * sizeof(KV_T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<KV_T> padParams;
    DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 + (mte2Size - mte3Size) * constInfo.headDim],
                selectionKvCacheGm_[selectionTokenOffset * constInfo.headDim], copyParams, padParams);

    copyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
    if (constInfo.headDimRope > 0) {
    DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 + (mte2Size - mte3Size) * constInfo.headDimRope],
                selectionKRopeGm_[selectionTokenOffset * constInfo.headDimRope], copyParams, padParams);
    }
    mte2Size += tokenCount;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CopyInSelectionKvPair(
    int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
    int64_t selectionTokenOffset, int64_t kvSrcStride, int64_t ropeSrcStride)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 2;
    copyParams.blockLen = constInfo.headDim * sizeof(KV_T);
    copyParams.srcStride = kvSrcStride;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<KV_T> padParams;
    DataCopyPad(
        kvMergUb_[mergeMte3Idx % 2 * 32 * 512 +
                  (mte2Size - mte3Size) * constInfo.headDim],
        selectionKvCacheGm_[selectionTokenOffset * constInfo.headDim],
        copyParams, padParams);

    copyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
    copyParams.srcStride = ropeSrcStride;
    if (constInfo.headDimRope > 0) {
    DataCopyPad(
        ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 +
                    (mte2Size - mte3Size) * constInfo.headDimRope],
        selectionKRopeGm_[selectionTokenOffset * constInfo.headDimRope],
        copyParams, padParams);
    }
    mte2Size += 2;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                        int64_t realS2Idx1, int64_t realS2Idx2,
                                                        int64_t selectionTokenOffset1,
                                                        int64_t selectionTokenOffset2, int64_t s2IdLimit,
                                                        const RunInfo &runInfo,
                                                        int64_t &ubTokenIdx1, int64_t &ubTokenIdx2)
{
    // ubTokenIdxN = 这个 token 落在 UB 半区里的第几格，−1 = 没写入或不需要。
    // 只有**未命中**的 token 才可能是 update 条目（IsSelectionPlanHit 与
    // IsSelectionPlanUpdate 互斥），命中的一律留 −1。
    //
    // 换位在这里是现成的：配对搬运按 keyOffset 小的那个起头，谁在前当场就知道。
    // 回写路 CopyOutSelectionUpdateFromKvMerge 是事后从 GM 重读 topk 和块表反推
    // 同一件事（优化 02 把那四次读包进了条件，仍要读）——从这里直接带出去，
    // 那段倒推可以整个不做。
    ubTokenIdx1 = -1;
    ubTokenIdx2 = -1;
    bool validS2Idx1 = realS2Idx1 >= 0 && realS2Idx1 < s2IdLimit;
    bool validS2Idx2 = realS2Idx2 >= 0 && realS2Idx2 < s2IdLimit;
    bool selectionHit1 = selectionTokenOffset1 >= 0 && validS2Idx1;
    bool selectionHit2 = selectionTokenOffset2 >= 0 && validS2Idx2;
    if (selectionHit1 || selectionHit2) {
        if (selectionHit1 && selectionHit2 && selectionTokenOffset2 == selectionTokenOffset1 + 1) {
            CopyInSelectionKvRun(mte2Size, mte3Size, mergeMte3Idx, selectionTokenOffset1, 2);
            return;
        }
        int64_t kvSrcStride = 0;
        int64_t ropeSrcStride = 0;
        // CanUsePairedSelectionCopy 要求后一个槽位号更大（stride 不能为负）。
        // 槽位打散之后两者的先后是随机的，约一半的对配不上，退成两次
        // CopyInSingleKv = 四条搬运指令，而配上只要两条。
        //
        // 但这两项都是**命中**（selectionTokenOffsetN >= 0 只可能来自
        // IsSelectionPlanHit 为真），而它们在合并缓冲里的先后是可以换的：
        // attention 对 key 的次序不敏感，回写路 CopyOutSelectionUpdateFromKvMerge
        // 只处理未命中条目、跟这两项不相交。所以按槽位号排一下就能让 stride
        // 恒为正，配对总能成 —— 搬运指令从平均 1.5 条/token 降到 1.0。
        int64_t pairLo = selectionTokenOffset1;
        int64_t pairHi = selectionTokenOffset2;
        if (pairHi < pairLo) {
            pairLo = selectionTokenOffset2;
            pairHi = selectionTokenOffset1;
        }
        if (selectionPairedCopyActive_ && selectionHit1 && selectionHit2 &&
            CanUsePairedSelectionCopy(
                pairLo, pairHi,
                kvSrcStride, ropeSrcStride)) {
            CopyInSelectionKvPair(
                mte2Size, mte3Size, mergeMte3Idx, pairLo,
                kvSrcStride, ropeSrcStride);
            return;
        }

        int64_t keyOffset1 = selectionHit1 ? -1 : GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
        int64_t keyOffset2 = selectionHit2 ? -1 : GetKeyGmOffset(realS2Idx2, runInfo, s2IdLimit);
        int64_t singleSlot1 = mte2Size - mte3Size;
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx1, keyOffset1,
                       selectionHit1 ? selectionTokenOffset1 : -1, s2IdLimit, runInfo);
        int64_t singleSlot2 = mte2Size - mte3Size;
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx2, keyOffset2,
                       selectionHit2 ? selectionTokenOffset2 : -1, s2IdLimit, runInfo);
        // 两个来源都无效时 CopyInSingleKv 不写、mte2Size 不动，那一格归下一个 token
        if (!selectionHit1 && keyOffset1 >= 0) {
            ubTokenIdx1 = singleSlot1;
        }
        if (!selectionHit2 && keyOffset2 >= 0) {
            ubTokenIdx2 = singleSlot2;
        }
        return;
    }

    int64_t keyOffset1 = GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
    int64_t keyOffset2 = GetKeyGmOffset(realS2Idx2, runInfo, s2IdLimit);
    if (unlikely(keyOffset1 < 0 && keyOffset2 < 0)) {
        return;
    }

    int64_t keySrcStride = 0;
    int64_t keyRopeSrcStride = 0;
    bool usePairedCopy = CanUsePairedKvCopy(
        realS2Idx1, realS2Idx2, keyOffset1, keyOffset2, s2IdLimit,
        runInfo, keySrcStride, keyRopeSrcStride);
    int64_t pairBaseSlot = mte2Size - mte3Size;
    if (unlikely(!usePairedCopy)) {
        // stride溢出、stride为负数、s2超长等异常场景，还原�?条搬运指�?
        int64_t fallbackSlot1 = mte2Size - mte3Size;
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx1, keyOffset1, -1, s2IdLimit, runInfo);
        int64_t fallbackSlot2 = mte2Size - mte3Size;
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx2, keyOffset2, -1, s2IdLimit, runInfo);
        if (keyOffset1 >= 0) {
            ubTokenIdx1 = fallbackSlot1;
        }
        if (keyOffset2 >= 0) {
            ubTokenIdx2 = fallbackSlot2;
        }
    } else {
        DataCopyExtParams intriParams;
        intriParams.blockLen = constInfo.sparseBlockSize * constInfo.headDim * sizeof(KV_T);
        intriParams.blockCount = (keyOffset1 >= 0) + (keyOffset2 >= 0);
        intriParams.dstStride = 0;
        intriParams.srcStride = keySrcStride;
        DataCopyPadExtParams<KV_T> padParams;

        int64_t startGmOffset = keyOffset1 > -1 ? keyOffset1 : keyOffset2;
        if (keyOffset2 > -1 && keyOffset2 < keyOffset1) {
            startGmOffset = keyOffset2;
        }
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * 32 * 512 + (mte2Size - mte3Size) * constInfo.headDim],
                    keyGm_[startGmOffset * constInfo.headDim], intriParams, padParams);

        intriParams.blockLen = constInfo.sparseBlockSize * constInfo.headDimRope * sizeof(KV_T);
        intriParams.dstStride = 0;
        intriParams.srcStride = keyRopeSrcStride;
        if (constInfo.headDimRope > 0) {
        DataCopyPad(ropeMergUb_[mergeMte3Idx % 2 * 32 * 64 + (mte2Size - mte3Size) * constInfo.headDimRope],
                    keyRopeGm_[startGmOffset * constInfo.headDimRope], intriParams, padParams);
        }
        // keyOffset 小的那个排在前面 —— 这正是回写路事后要反推的那个换位。
        bool pairTransposed = keyOffset1 > -1 && keyOffset2 > -1 && keyOffset2 < keyOffset1;
        if (keyOffset1 > -1) {
            ubTokenIdx1 = pairTransposed ? pairBaseSlot + constInfo.sparseBlockSize : pairBaseSlot;
        }
        if (keyOffset2 > -1) {
            ubTokenIdx2 = (keyOffset1 > -1 && !pairTransposed) ?
                pairBaseSlot + constInfo.sparseBlockSize : pairBaseSlot;
        }
        mte2Size += ((keyOffset1 > -1) + (keyOffset2 > -1)) * constInfo.sparseBlockSize;
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size,
                                                                 int64_t s2GmStartOffset, int64_t mergeMte3Idx,
                                                                 const RunInfo &runInfo)
{
    if (mte2Size <= mte3Size) {
        return;
    }
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = mte2Size - mte3Size;
    dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    DataCopyPad(kvMergeGm_[runInfo.loop % 4 * 512 * 576 + (s2GmStartOffset + mte3Size)*constInfo.headDim],
                kvMergUb_[mergeMte3Idx % 2 * 32 * 512], dataCopyParams);

    dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
    if (constInfo.headDimRope > 0) {
    DataCopyPad(kvMergeGm_[runInfo.loop % 4 * 512 * 576 + 512 * 512 + (s2GmStartOffset + mte3Size) *
                constInfo.headDimRope], ropeMergUb_[mergeMte3Idx % 2 * 32 * 64], dataCopyParams);
    }

    (void)runInfo;
}

// 未命中的 token 取回来时已经在 kvMergUb_ 里待过一趟。CopyOutMrgeResult 把它写进
// kvMergeGm_（计算流要读），而回写路 CopyOutSelectionUpdateFromKvMerge 之后又从
// kvMergeGm_ 读回 UB 才写进 selection 缓存 —— 同一份数据在 UB 里出现两次，中间
// 白跑一个 GM 来回。这里趁数据还在 UB 就把 update 条目直接发出去。
//
// 只接条目密的窗口。条目稀时优化 03 的按需回读只读回真要写的那几个，本来就不亏，
// 留给它走老路 —— 那也是这一刀的零对照臂（命中率 ≥75% 的点结构上一行不变）。


template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline bool FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::IsSelectionUpdateEnabled() const
{
    return enableSelectionUpdate_;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline bool
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::UsePreparedSelection() const
{
    return enableSelectionUpdate_ && PAGE_ATTENTION && TEMPLATE_MODE == V_TEMPLATE &&
        selectionKvBlockSize_ == 128 && constInfo.sparseBlockSize == 1 &&
        selectionMembershipStride_ == FsaA3Plan::kMembershipStride;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::PrepareSelectionHeader(
    const RunInfo &runInfo, int64_t selectionRow)
{
    if (selectionUpdatePlanActive_ && selectionPreparedRow_ == selectionRow &&
        selectionPreparedBatch_ == runInfo.bIdx) return;
    selectionUpdatePlanActive_ = false;
    selectionDataRow_ = -1;
    selectionDirectRowStride_ = 0;
    const bool usePrepared = UsePreparedSelection();
    auto publication = v0ValidSizeBuff.Get<int32_t>()[FsaA3Plan::kPublicationScratchOffset];
    auto plan = v0ValidSizeBuff.Get<int16_t>()[SELECTION_STATUS_UB_OFFSET * 2];
    DataCopyPad(publication, sharedPreparedGm_[2 * constInfo.batchSize + runInfo.bIdx],
        DataCopyExtParams{1, sizeof(int32_t), 0, 0, 0},
        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    if (usePrepared) {
        const int64_t base = selectionRow * selectionMembershipStride_ + FsaA3Plan::kControlOffset;
        DataCopyPad(plan, selectionMembershipMapGm_[base],
            DataCopyExtParams{1, 16 * sizeof(int16_t), 0, 0, 0},
            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    sharedLoadMode_ = publication.GetValue(0) - FsaA3Plan::kPreparedMagic;
    if (!usePrepared || sharedLoadMode_ < FsaA3Plan::kReadOnly ||
        sharedLoadMode_ > FsaA3Plan::kPreloadShared) return;
    int16_t control[16];
    for (uint32_t field = 0; field < 16; ++field) control[field] = plan.GetValue(field);
    if (!FsaA3Plan::Header(control, constInfo.sparseBlockCount,
            tilingData->baseParams.sharedCapacity, tilingData->baseParams.sharedRequestCapacity,
            tilingData->baseParams.sharedWidth)) return;
    selectionDataRow_ = control[4];
    selectionDirectRowStride_ = control[6];
    selectionUpdatePlanOffset_ = control[3];
    selectionPreparedRow_ = selectionRow;
    selectionPreparedBatch_ = runInfo.bIdx;
    selectionUpdatePlanActive_ = true;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CopyOutSelectionUpdateFromKvMerge(const RunInfo &runInfo)
{
    if (!isHelperV0_) PublishPreparedRow(runInfo);
}

// b s1 k
template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::MergeKv(const RunInfo &runInfo)
{
    const auto half = FsaA3Plan::Half(runInfo.actualSingleProcessSInnerSize, GetSubBlockIdx());
    const auto part = FsaA3Plan::Part(half, helperPartIdx_, helperPartCount_);
    const uint32_t mergeSlot = runInfo.loop % MERGE_CACHE_GM_BUF_NUM;
    mergeSplitActive_ = helperPartCount_ > 1;
    selectionPairedCopyActive_ = true;
    if (runInfo.s2Idx == 0) {
        sharedLoadedRows_ = 0;
        sharedWrittenRows_ = 0;
    }
    auto publication = v0ValidSizeBuff.Get<int32_t>()[FsaA3Plan::kPublicationScratchOffset];
    const int64_t selectionRow = GetSelectionRow(runInfo);
    PrepareSelectionHeader(runInfo, selectionRow);
    const int64_t membershipBase = selectionRow * selectionMembershipStride_;
    auto plan = v0ValidSizeBuff.Get<int16_t>()[SELECTION_STATUS_UB_OFFSET * 2];
    if (selectionUpdatePlanActive_ && runInfo.actualSingleProcessSInnerSize > 0) {
        DataCopyPad(plan, selectionMembershipMapGm_[membershipBase + selectionUpdatePlanOffset_ +
                runInfo.s2Idx * constInfo.s2BaseSize],
            DataCopyExtParams{1, uint32_t(runInfo.actualSingleProcessSInnerSize * sizeof(int16_t)), 0, 0, 0},
            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
    }
    auto tokens = v0ValidSizeBuff.Get<int32_t>()[1024];
    if (runInfo.actualSingleProcessSInnerSize > 0) {
        DataCopyPad(tokens, topkGm_[selectionRow * constInfo.sparseBlockCount +
                runInfo.s2Idx * constInfo.s2BaseSize],
            DataCopyExtParams{1, uint32_t(runInfo.actualSingleProcessSInnerSize * sizeof(int32_t)), 0, 0, 0},
            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    if (!isHelperV0_ && GetSubBlockIdx() == 0 && runInfo.s2Idx == 0) {
        publication.SetValue(0, selectionUpdatePlanActive_ ? constInfo.sparseBlockCount : 0);
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        DataCopyPad(selectionKvActualSeqGm_[selectionRow * selectionStatusStride_], publication,
            DataCopyExtParams{1, sizeof(int32_t), 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    }
    for (uint32_t window = 0; window < FsaA3Plan::kWindowCounts; ++window)
        v0ValidSizeUb_.SetValue(FsaA3Plan::CountIndex(mergeSlot, window), 0);
    const int32_t loadedBefore = sharedLoadedRows_;
    const int32_t writtenBefore = sharedWrittenRows_;
    int64_t validTotal = 0;
    int64_t mergeIndex = 0;
    const int64_t limit = constInfo.sparseMode == 3 ?
        int64_t(runInfo.curActualSeqLenOri) - int64_t(runInfo.actS1Size) +
            int64_t(runInfo.gS1Idx / constInfo.gSize) + 1 : runInfo.curActualSeqLenOri;
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    for (int64_t windowStart = part.begin; windowStart < part.end; windowStart += 32) {
        WaitFlag<HardEvent::MTE3_MTE2>(mergeIndex % 2);
        const int64_t count = Min(int64_t{32}, part.end - windowStart);
        int16_t slots[32];
        for (int64_t offset = 0; offset < count; ++offset) {
            slots[offset] = selectionUpdatePlanActive_ ?
                FsaA3Plan::Plan(plan.GetValue(windowStart + offset),
                    tokens.GetValue(windowStart + offset), limit,
                    selectionDirectRowStride_, sharedLoadMode_) : 0;
        }
        int64_t copied = 0;
        int64_t written = 0;
        int64_t updateCount = 0;
        int64_t updateSlots[32];
        int64_t updateIndices[32];
        int64_t cachedTable = -1;
        int32_t cachedBlock = -1;
        for (int64_t offset = 0; offset < count;) {
            if (slots[offset] == 0) {
                ++offset;
                continue;
            }
            if (slots[offset] > 0) {
                const int64_t source = GetSelectionSlotTokenOffset(selectionDataRow_,
                    slots[offset] - 1, cachedTable, cachedBlock);
                int64_t runLength = 1;
                while (offset + runLength < count &&
                    slots[offset + runLength] == slots[offset] + runLength) ++runLength;
                if (runLength >= 2) {
                    CopyInSelectionKvRun(copied, written, mergeIndex, source, runLength);
                    offset += runLength;
                    continue;
                }
                if (offset + 1 < count && slots[offset + 1] > 0) {
                    int64_t second = GetSelectionSlotTokenOffset(selectionDataRow_,
                        slots[offset + 1] - 1, cachedTable, cachedBlock);
                    int64_t low = source < second ? source : second;
                    int64_t high = source < second ? second : source;
                    int64_t kvStride = 0;
                    int64_t ropeStride = 0;
                    if (CanUsePairedSelectionCopy(low, high, kvStride, ropeStride)) {
                        CopyInSelectionKvPair(copied, written, mergeIndex, low, kvStride, ropeStride);
                        offset += 2;
                        continue;
                    }
                }
                CopyInSelectionKvRun(copied, written, mergeIndex, source, 1);
                ++offset;
                continue;
            }
            const bool paired = offset + 1 < count && slots[offset + 1] < 0;
            const int64_t firstToken = tokens.GetValue(windowStart + offset);
            const int64_t secondToken = paired ? tokens.GetValue(windowStart + offset + 1) : -1;
            int64_t firstIndex = -1;
            int64_t secondIndex = -1;
            CopyInKv(copied, written, mergeIndex, firstToken, secondToken,
                -1, -1, limit, runInfo, firstIndex, secondIndex);
            if (firstIndex >= 0) {
                updateSlots[updateCount] = -int32_t(slots[offset]) - 1;
                updateIndices[updateCount++] = firstIndex;
                ++sharedLoadedRows_;
            }
            if (paired && secondIndex >= 0) {
                updateSlots[updateCount] = -int32_t(slots[offset + 1]) - 1;
                updateIndices[updateCount++] = secondIndex;
                ++sharedLoadedRows_;
            }
            offset += paired ? 2 : 1;
        }
        CopyOutMrgeResult(copied, written, windowStart, mergeIndex, runInfo);
        FlushPreparedSelection(updateSlots, updateIndices, updateCount, mergeIndex);
        if (copied < count) {
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            auto zero = kvMergUb_[mergeIndex % 2 * 32 * 512];
            Duplicate(zero, static_cast<KV_T>(0), constInfo.headDim);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            for (int64_t offset = copied; offset < count; ++offset) {
                DataCopyPad(kvMergeGm_[mergeSlot * 512 * 576 +
                    (windowStart + offset) * constInfo.headDim], zero,
                    DataCopyExtParams{1, uint32_t(constInfo.headDim * sizeof(KV_T)), 0, 0, 0});
            }
        }
        v0ValidSizeUb_.SetValue(FsaA3Plan::CountIndex(mergeSlot,
            (windowStart - half.begin) / 32), copied);
        validTotal += copied;
        SetFlag<HardEvent::MTE3_MTE2>(mergeIndex % 2);
        ++mergeIndex;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    v0ValidSizeUb_.SetValue(mergeSlot, validTotal);
    v0ValidSizeUb_.SetValue(FsaA3Plan::kReportOffset + mergeSlot * 8, sharedLoadedRows_ - loadedBefore);
    v0ValidSizeUb_.SetValue(FsaA3Plan::kReportOffset + mergeSlot * 8 + 1, sharedWrittenRows_ - writtenBefore);
    SetFlag<HardEvent::S_MTE3>(1);
    WaitFlag<HardEvent::S_MTE3>(1);
    DataCopyPad(kvValidSizeGm_[mergeSlot * 256 + GetSubBlockIdx() * 128], v0ValidSizeUb_,
        DataCopyExtParams{1, 128 * sizeof(int32_t), 0, 0, 0});
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ProcessVec1L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }

        CrossCoreWaitFlag(constInfo.syncC1V1);
        // vec1 compute
        ProcessVec1SingleBuf(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::FUSED_SPARSE_ATTENTION_OVERLAP_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C2);
        CrossCoreWaitFlag(constInfo.syncC2V1);
        // add nUpdate to mm2ResGm
        if (info.actualSingleProcessSInnerSize != 0) {
            ProcessAmlaNupdate(info, mSplitInfo);
            CrossCoreSetFlag<ConstInfo::FUSED_SPARSE_ATTENTION_OVERLAP_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1NupdateC2);
        }
        // move lse for flash decode
        if (info.s2Idx == info.curSInnerLoopTimes - 1) {
            if (info.tndIsS2SplitCore) {
                if constexpr (FLASH_DECODE) {
                    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
                    auto sumTensor = softmaxSumUb[outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
                    auto maxTensor = softmaxMaxUb[outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
                    ComputeLogSumExpAndCopyToGm(info, mSplitInfo, sumTensor, maxTensor);
                }
            }
        }
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline uint64_t FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx)
{
    // 保持 0：splitKV 把「第几份」整个交给 tndCoreStartKVSplitPos，而那个值就是核号。
    // 任务号 = 核号 / 段数、段号 = 核号 % 段数，两下合起来还原成核号本身，
    // 于是每个核写自己那一格，天生不会撞车。见 kernel_mla.h 的 InitCalcParamsEach。
    return 0;
}

// splitKV 归约：把同一个请求的 partNum 份局部结果并成一份，写进 attentionOutGm。
//
// 每份存着那一段 KV 自己算出来的 attention 结果，外加那一段的 softmax 分母 sum
// 和最大值 max。合并就是按分母加权平均：
//     M    = max(各段的 max)
//     d[s] = sum[s] * exp(max[s] - M)      把各段的分母折算到同一个基准上
//     out  = Σ(结果[s] * d[s]) / Σ d[s]
// ⚠ 这是教科书 FlashDecode，与 AMLA 那套 2 的幂缩放无关 —— accumOutGm 里存的
//    已经是 DealBmm2ResBaseBlock 除干净之后的局部输出，缩放因子早消掉了。
template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ReduceSplitKV(
    uint32_t slotBegin, uint32_t partNum, uint32_t mCount, uint64_t attenOutOffset)
{
    // ⚠ 整个函数体包在 if constexpr 里，FD=0 时它一行都不进二进制。
    //    按 C++ 规则这本来就该如此（唯一的调用点在 if constexpr(false) 分支里，
    //    不算 odr-use），加这层是因为不确定这条编译器守不守 —— 而 bs=16
    //    实测退化 4.4 μs 只出现在全命中端，形状正像多出一段代码占了 I-cache。
    //    为了让 diff 只有两行，里面没有跟着缩进。
    if constexpr (FLASH_DECODE) {
    if (partNum <= 1 || mCount == 0) {
        return;
    }
    // 一个 aiCore 上有两个 vector，让偶数那个把这个请求的行全干完。
    // ⚠ 没照抄主计算那边的分半公式 —— 那边是先按 nBufferMBaseSize 分块、块内再分半，
    //    两层。归约这点活（k 份加权和）不值得为省一半时间去跟那套耦合，
    //    耦合上了以后那边一改分块方式，这边就静默算错。
    if ((GetBlockIdx() % 2) != 0) {
        return;
    }
    uint32_t mStart = 0;
    uint32_t mNum = mCount;

    const uint32_t hd = static_cast<uint32_t>(constInfo.headDim);
    const uint32_t rowsPerSlot = static_cast<uint32_t>(constInfo.kvHeadNum) * constInfo.mBaseSize;
    // 累加区放 tmpBuff1(32K)，一批最多装得下这么多行
    uint32_t mBatch = static_cast<uint32_t>(ConstInfo::BUFFER_SIZE_BYTE_32K / sizeof(T)) / hd;
    if (mBatch == 0) {
        mBatch = 1;
    }

    LocalTensor<T> accUb = tmpBuff1.Get<T>();      // [rows, hd] 加权累加
    LocalTensor<T> partUb = inputBuff1.Get<T>();   // [rows, hd] 当前这一份
    LocalTensor<OUT_T> outUb = inputBuff2.Get<OUT_T>();
    LocalTensor<T> lseBuf = outputBuff1.Get<T>();  // 五张 [rows, 8] 的小表

    for (uint32_t m0 = 0; m0 < mNum; m0 += mBatch) {
        uint32_t rows = ((mNum - m0) < mBatch) ? (mNum - m0) : mBatch;
        uint32_t lseLen = rows * FP32_BLOCK_ELEMENT_NUM;
        LocalTensor<T> curMax = lseBuf;
        LocalTensor<T> curSum = lseBuf[lseLen];
        LocalTensor<T> gMax = lseBuf[lseLen * 2];
        LocalTensor<T> dSum = lseBuf[lseLen * 3];
        LocalTensor<T> wTmp = lseBuf[lseLen * 4];
        uint64_t rowBase = static_cast<uint64_t>(slotBegin) * rowsPerSlot + mStart + m0;
        uint64_t lseBase = rowBase * FP32_BLOCK_ELEMENT_NUM;
        uint64_t outBase = rowBase * hd;
        uint64_t lseStride = static_cast<uint64_t>(rowsPerSlot) * FP32_BLOCK_ELEMENT_NUM;
        uint64_t outStride = static_cast<uint64_t>(rowsPerSlot) * hd;

        // 一遍：找出各段最大值里的最大值
        for (uint32_t s = 0; s < partNum; s++) {
            DataCopy(curMax, lseMaxFdGm[lseBase + s * lseStride], lseLen);
            pipe_barrier(PIPE_ALL);
            if (s == 0) {
                Adds(gMax, curMax, ConstInfo::FLOAT_ZERO, lseLen);
            } else {
                Max(gMax, gMax, curMax, lseLen);
            }
            // ⚠ 要 ALL 不是 V：下一轮的 DataCopy 会盖掉 curMax，
            //    得先等这一轮读完，而 PIPE_V 拦不住搬运提前动手。
            pipe_barrier(PIPE_ALL);
        }

        // 二遍：算各段的权重，加权累加分子与分母
        Duplicate(accUb, ConstInfo::FLOAT_ZERO, rows * hd);
        Duplicate(dSum, ConstInfo::FLOAT_ZERO, lseLen);
        pipe_barrier(PIPE_V);
        for (uint32_t s = 0; s < partNum; s++) {
            DataCopy(curMax, lseMaxFdGm[lseBase + s * lseStride], lseLen);
            DataCopy(curSum, lseSumFdGm[lseBase + s * lseStride], lseLen);
            DataCopy(partUb, accumOutGm[outBase + s * outStride], rows * hd);
            pipe_barrier(PIPE_ALL);
            Sub(wTmp, curMax, gMax, lseLen);
            pipe_barrier(PIPE_V);
            Exp(wTmp, wTmp, lseLen);
            pipe_barrier(PIPE_V);
            Mul(curSum, curSum, wTmp, lseLen); // d[s]：这一段折算后的分母
            pipe_barrier(PIPE_V);
            Add(dSum, dSum, curSum, lseLen);
            RowMuls(partUb, partUb, curSum, rows, hd, hd);
            pipe_barrier(PIPE_V);
            Add(accUb, accUb, partUb, rows * hd);
            pipe_barrier(PIPE_ALL);   // 同上：下一轮要把 partUb 重新搬一遍
        }

        // ⚠ 不原地除：RowDivs 的现有调用点 dst 都与 src 分开，别在这里开先例
        RowDivs(partUb, accUb, dSum, rows, hd, hd);
        pipe_barrier(PIPE_V);
        if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双
            Cast(outUb, partUb, AscendC::RoundMode::CAST_RINT, rows * hd);
        } else {
            Cast(outUb, partUb, AscendC::RoundMode::CAST_ROUND, rows * hd);
        }
        pipe_barrier(PIPE_ALL);
        DataCopyExtParams copyParams;
        copyParams.blockCount = rows;
        copyParams.blockLen = hd * sizeof(OUT_T);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(attentionOutGm[attenOutOffset + (mStart + m0) * hd], outUb, copyParams);
        pipe_barrier(PIPE_ALL);
    }
    }  // if constexpr (FLASH_DECODE)
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ProcessVec2SingleBuf(const RunInfo &info,
                                                                                  const MSplitInfo &mSplitInfo)
{
    if (info.s2Idx + 1 != info.curSInnerLoopTimes) {
        return;
    }
    if (mSplitInfo.vecDealM == 0) {
        return;
    }

    ProcessVec2Inner(info, mSplitInfo, 0, mSplitInfo.vecDealM);
}

template <typename FusedSparseAttentionOverlapTraits> __aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ProcessVec2L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }
        CrossCoreWaitFlag(constInfo.syncC2V2);
        ProcessVec2SingleBuf(info, mSplitInfo);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ProcessVec2Inner(const RunInfo &info,
                                                                              const MSplitInfo &mSplitInfo,
                                                                              uint32_t mStartRow, uint32_t mDealSize)
{
    uint32_t mSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / constInfo.headDim;
    if (mSplitSize > mDealSize) {
        mSplitSize = mDealSize;
    }

    uint32_t loopCount = (mDealSize + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mDealSize - (loopCount - 1) * mSplitSize;
    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm2ResBaseBlock(info, mSplitInfo, i * mSplitSize + mStartRow, dealSize,
                             constInfo.headDim, constInfo.headDim);
        pingpongFlag ^= 1; // Toggle ping-pong buffer 0/1
    }
}


template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                        uint32_t wsMStart, uint32_t dealRowCount, uint32_t columnCount,
                                                        uint32_t actualColumnCount)
{
    LocalTensor<T> tmp = outputBuff1.Get<T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(tmp, bmm2ResUb, columnCount * dealRowCount);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    uint64_t accumTmpOutNum = CalcAccumOffset(info.bIdx, info.gS1Idx);
    uint64_t offset = accumTmpOutNum * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim +              // taskoffset
                      info.tndCoreStartKVSplitPos * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim + // Partition offset
                      wsMStart * actualColumnCount;                                                                 // M-axis offset
    GlobalTensor<T> dst = accumOutGm[offset];
    // ⚠ 这个判断原来是反的：`== 0`（这一段没有数据）时把 tmp 写出去，
    // `!= 0`（有数据）时反而清零。旁边的 ComputeLogSumExpAndCopyToGm 同一个
    // 判断是对的 —— 有数据写数据、没数据填中性值，两相对照可确认。
    // FLASH_DECODE=1 从没编译过，所以没人发现。
    if (info.actualSingleProcessSInnerSize != 0) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = dealRowCount;
        dataCopyParams.blockLen = actualColumnCount * sizeof(T);
        dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(dst, tmp, dataCopyParams);
    } else {
        matmul::InitOutput<T>(dst, dealRowCount * actualColumnCount, ConstInfo::FLOAT_ZERO);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb,
                                                           uint32_t wsMStart, uint32_t dealRowCount,
                                                           uint32_t columnCount, uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[info.attenOutOffset + wsMStart * actualColumnCount], attenOutUb, dataCopyParams);
    return;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                         uint32_t wsMStart, uint32_t dealRowCount, uint32_t columnCount,
                                                         uint32_t actualColumnCount)
{
    LocalTensor<OUT_T> tmpBmm2ResCastTensor = outputBuff1.Get<OUT_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // BF16 uses round-to-nearest-even
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_RINT, dealRowCount * columnCount);
    } else {
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_ROUND, dealRowCount * columnCount);
    }

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    Bmm2DataCopyOutTrans(info, tmpBmm2ResCastTensor, wsMStart, dealRowCount, columnCount, actualColumnCount);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                                     uint32_t dealRowCount, uint32_t columnCount,
                                                     uint32_t actualColumnCount)
{
    if constexpr (FLASH_DECODE) {
        if (info.tndIsS2SplitCore) {
            Bmm2FDDataCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        } else {
            Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        }
    } else {
        Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                           uint32_t startRow, uint32_t dealRowCount,
                                                           uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    uint32_t mStart = mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow;
    uint64_t srcGmOffset = (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize +
                            mStart * columnCount;
    LocalTensor<MM2_OUT_T> tmpBmm2ResUb = inputBuff1.Get<MM2_OUT_T>();
    tmpBmm2ResUb = tmpBmm2ResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    DataCopy(tmpBmm2ResUb, mm2ResGm[srcGmOffset], vec2ComputeSize);

    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    // Set values with an absolute value greater than 1e10 to zero.
    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    bmm2ResUb.SetSize(vec2ComputeSize);
    LocalTensor<T> absBmm2ResUb = bmm2ResUb.template ReinterpretCast<T>();
    Abs(absBmm2ResUb, tmpBmm2ResUb, vec2ComputeSize);
    pipe_barrier(PIPE_V);
    LocalTensor<uint8_t> cmpMaskUb = absBmm2ResUb.template ReinterpretCast<uint8_t>();
    CompareScalar(cmpMaskUb, absBmm2ResUb, (T)1e10, CMPMODE::LE, vec2ComputeSize);
    pipe_barrier(PIPE_V);
    Select(tmpBmm2ResUb, cmpMaskUb, tmpBmm2ResUb, ConstInfo::FLOAT_ZERO,
           SELMODE::VSEL_TENSOR_SCALAR_MODE, vec2ComputeSize);
    pipe_barrier(PIPE_V);
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t idx = info.loop % (constInfo.preLoadNum);
    LocalTensor<T> tmpSumUb = v0ValidSizeBuff.Get<T>()[384]; // Temporary memory for sumUb: 16 * 32 B = 512 B
    Brcb(tmpSumUb, aMlaSumUb[idx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset], (dealRowCount + 7) / 8, {1, 8});
    pipe_barrier(PIPE_V);
    RowDivs(bmm2ResUb, tmpBmm2ResUb, tmpSumUb, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    Bmm2ResCopyOut(info, bmm2ResUb, mStart, dealRowCount, columnCount, actualColumnCount);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    // Divide by row: all elements in each row are divided by the same value.
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] / src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount], src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    uint32_t dtypeMask = FP32_REPEAT_ELEMENT_NUM;
    uint32_t dLoop = actualColumnCount / dtypeMask;
    uint32_t dRemain = actualColumnCount % dtypeMask;

    BinaryRepeatParams repeatParamsDiv;
    repeatParamsDiv.src0BlkStride = 1;
    repeatParamsDiv.src1BlkStride = 0;
    repeatParamsDiv.dstBlkStride = 1;
    repeatParamsDiv.src0RepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    repeatParamsDiv.src1RepStride = 1;
    repeatParamsDiv.dstRepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    uint32_t columnRepeatCount = dLoop;
    if (columnRepeatCount <= dealRowCount) {
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dLoop; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub, dtypeMask, dealRowCount, repeatParamsDiv);
            offset += dtypeMask;
        }
    } else {
        BinaryRepeatParams columnRepeatParams;
        columnRepeatParams.src0BlkStride = 1;
        columnRepeatParams.src1BlkStride = 0;
        columnRepeatParams.dstBlkStride = 1;
        columnRepeatParams.src0RepStride = 8; // Along columns, repeat start addresses differ by dtypeMask=64 elements, or 8 blocks
        columnRepeatParams.src1RepStride = 0;
        columnRepeatParams.dstRepStride = 8;  // Along columns, repeat start addresses differ by dtypeMask=64 elements, or 8 blocks
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dealRowCount; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub[i * FP32_BLOCK_ELEMENT_NUM], dtypeMask, columnRepeatCount,
                columnRepeatParams);
            offset += columnCount;
        }
    }
    if (dRemain > 0) {
        Div(dstUb[dLoop * dtypeMask], src0Ub[dLoop * dtypeMask], src1Ub, dRemain, dealRowCount, repeatParamsDiv);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                                uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    // Multiply by row: all elements in each row are multiplied by the same value.
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] * src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount] src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    // dealRowCount is repeat times, must be less 256
    uint32_t repeatElementNum = FP32_REPEAT_ELEMENT_NUM;
    uint32_t blockElementNum = FP32_BLOCK_ELEMENT_NUM;

    if constexpr (std::is_same<T, half>::value) {
        // This limit exists because each repeat can read at most 256 bytes contiguously.
        repeatElementNum = FP32_REPEAT_ELEMENT_NUM * 2; // 256/4 * 2=128
        blockElementNum = FP32_BLOCK_ELEMENT_NUM * 2;   // 32/4 * 2 = 16
    }

    // Each computation can read only 256 contiguous bytes, so each iteration handles 256 B / sizeof(dType) elements.
    // Split the column dimension into dLoop iterations, processing eight columns each time.
    uint32_t dLoop = actualColumnCount / repeatElementNum;
    uint32_t dRemain = actualColumnCount % repeatElementNum;
    // REPEATE_STRIDE_UP_BOUND is 256 because src0RepStride is uint8 and can represent at most 256 data-block strides.
    if (columnCount < REPEATE_STRIDE_UP_BOUND * blockElementNum) {
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = columnCount / blockElementNum;
        repeatParams.src1RepStride = 1;
        repeatParams.dstRepStride = columnCount / blockElementNum;

        // Process by columns when the column-repeat count is smaller than the row-repeat count; otherwise process by rows.
        if (dLoop <= dealRowCount) {
            uint32_t offset = 0;
            for (uint32_t i = 0; i < dLoop; i++) {
                Mul(dstUb[offset], src0Ub[offset], src1Ub, repeatElementNum, dealRowCount, repeatParams);
                offset += repeatElementNum;
            }
        } else {
            BinaryRepeatParams columnRepeatParams;
            columnRepeatParams.src0BlkStride = 1;
            columnRepeatParams.src1BlkStride = 0;
            columnRepeatParams.dstBlkStride = 1;
            columnRepeatParams.src0RepStride = 8; // Along columns, repeat start addresses differ by dtypeMask=64 elements, or 8 blocks
            columnRepeatParams.src1RepStride = 0;
            columnRepeatParams.dstRepStride = 8;  // Along columns, repeat start addresses differ by dtypeMask=64 elements, or 8 blocks
            for (uint32_t i = 0; i < dealRowCount; i++) {
                Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum,
                    dLoop, columnRepeatParams);
            }
        }

        // The final iteration covers [dealRowCount, dRemain] * [dealRowCount, blockElementNum] and computes only valid elements.
        if (dRemain > 0) {
            Mul(dstUb[dLoop * repeatElementNum], src0Ub[dLoop * repeatElementNum], src1Ub, dRemain, dealRowCount,
                repeatParams);
        }
    } else {
        BinaryRepeatParams repeatParams;
        repeatParams.src0RepStride = 8; // Each repeat handles 256 bytes, exactly eight data blocks
        repeatParams.src0BlkStride = 1;
        repeatParams.src1RepStride = 0;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = 8;
        repeatParams.dstBlkStride = 1;
        // Compute one row at a time for a total of dealRowCount rows.
        for (uint32_t i = 0; i < dealRowCount; i++) {
            // Compute dLoop repeats in one row; each repeat processes 256 / block_size data blocks.
            Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum, dLoop,
                repeatParams);
            // Compute the tail block in one row.
            if (dRemain > 0) {
                Mul(dstUb[i * columnCount + dLoop * repeatElementNum],
                    src0Ub[i * columnCount + dLoop * repeatElementNum], src1Ub[i * blockElementNum], dRemain, 1,
                    repeatParams);
            }
        }
    }
}

// ====== helper：空闲核帮搬 MergeKv 的核间握手 ======
// 协议（每个 S2 块一轮，以流水线序号 loop 做 ring 索引）：
//   target V0 拿到 flag3 信用（= AIC 已读完该槽）→ PublishHelperCredit 发布 loop+1
//   helper V0/V1 轮询 credit 到位 → 各搬 1/4 范围 → SignalMergeDone 原子加 1
//   target V0/V1 轮询 done 到 2（按圈数折算期望）→ 并回 helper 的有效计数 → set syncV0C1
// credit 是回压通道：helper 最多领先 target 一个信用窗口，不会套圈覆写 AIC 正读的槽。
// GM 读写全部走 DataCopyPad/DataCopy（MTE2/MTE3，过 L2，跨核可见），不用 scalar 轮询。
template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitHelperSync(
    const GlobalTensor<int32_t> &doneGm, const GlobalTensor<int32_t> &creditGm, uint32_t pairs)
{
    mergeDoneGm_ = doneGm;
    mergeCreditGm_ = creditGm;
    helperSyncPairs_ = pairs > 0 ? pairs : 1;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::InitHelperV0(
    const GlobalTensor<KV_T> &targetKvMergeGm, uint32_t pairIdx)
{
    isHelperV0_ = true;
    helperPartIdx_ = 1;
    helperPartCount_ = 2;
    kvMergeGm_ = targetKvMergeGm; // helper 直接写 target 核的 merge 缓冲
    mergeSyncPairOffset_ = pairIdx * HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::SetHelperParts(
    uint32_t partIdx, uint32_t partCount, const GlobalTensor<int32_t> &helperValidSizeGm,
    uint32_t pairIdx)
{
    helperPartIdx_ = partIdx;
    helperPartCount_ = partCount;
    helperValidSizeGm_ = helperValidSizeGm;
    mergeSyncPairOffset_ = pairIdx * HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32;
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::PublishHelperCredit(uint32_t loop)
{
    if (GetSubBlockIdx() != 0) {
        return; // credit 只由 target 的 V0 发一次，helper 两个子核都读它
    }
    // scratch 按 loop 轮换 4 槽：同槽复用隔着 4 个流水线迭代（μs 级），
    // 32B 的 MTE3 拷贝早已落地，省掉等拷贝的 MTE3_S 同步，发布即发即弃
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>()[(loop & 3) * HELPER_SYNC_SLOT_INT32];
    scratch.SetValue(0, static_cast<int32_t>(loop + 1));
    SetFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    WaitFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPad(mergeCreditGm_[mergeSyncPairOffset_ + (loop % HELPER_SYNC_RING) * HELPER_SYNC_SLOT_INT32], scratch, params);
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::WaitHelperCredit(uint32_t loop)
{
    // target 发布的是 loop+1，单调递增：ring 绕圈后旧值必然小于期望值，不会误判
    int32_t expected = static_cast<int32_t>(loop + 1);
    if (helperCreditSeen_ >= expected) {
        return; // 已读到的信用水位覆盖本轮（初始 4 信用爆发期），零 GM 流量
    }
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    uint32_t spinsink = 0;
    while (true) {
        DataCopyPad(scratch, mergeCreditGm_[mergeSyncPairOffset_ + (loop % HELPER_SYNC_RING) * HELPER_SYNC_SLOT_INT32],
                    params, padParams);
        SetFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        WaitFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        helperCreditSeen_ = scratch.GetValue(0);
        if (helperCreditSeen_ >= expected) {
            break;
        }
        // 轮询降频：两次 GM 读之间垫一段标量空转，把 MTE2 从事务风暴里卸下来。
        // LCG 乘法链 + UB 写，编译器折不掉；scratch[1] 没人读，值无所谓
        for (uint32_t i = 0; i < HELPER_POLL_BACKOFF; ++i) {
            spinsink = spinsink * 1664525 + 1013904223;
        }
        scratch.SetValue(1, spinsink);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::SignalMergeDone(uint32_t loop)
{
    // MergeKv 的 kvMerge 数据和 validSize 都是 MTE3 写，全部落地后才能计数
    pipe_barrier(PIPE_ALL);
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>()[HELPER_SYNC_SLOT_INT32];
    scratch.SetValue(0, 1);
    SetFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    WaitFlag<AscendC::HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    // 照抄 sparse_flash_attention 的原子加写法：DataCopyParams 的 blockLen 以 32B 为单位
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t) / 32;
    params.srcStride = 0;
    params.dstStride = 0;
    SetAtomicAdd<int32_t>();
    DataCopy(mergeDoneGm_[mergeSyncPairOffset_ + (loop % HELPER_SYNC_RING) * HELPER_SYNC_SLOT_INT32], scratch, params);
    SetAtomicNone();
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::WaitMergeDone(uint32_t loop)
{
    // 同一槽每绕 ring 一圈被 helper 两个子核各 +1，期望值按圈数折算
    //（scratch 在 [32]，避开 credit 发布的 4 槽轮换区 [0,32) 这段）
    uint32_t slot = loop % HELPER_SYNC_RING;
    int32_t expected = static_cast<int32_t>((loop / HELPER_SYNC_RING + 1) * HELPER_SIGNALS_PER_BLOCK);
    LocalTensor<int32_t> scratch = helperSyncBuff.Get<int32_t>()[4 * HELPER_SYNC_SLOT_INT32];
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    uint32_t spinsink = 0;
    while (true) {
        DataCopyPad(scratch, mergeDoneGm_[mergeSyncPairOffset_ + slot * HELPER_SYNC_SLOT_INT32], params, padParams);
        SetFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        WaitFlag<AscendC::HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
        if (scratch.GetValue(0) >= expected) {
            break;
        }
        // 轮询降频：两次 GM 读之间垫一段标量空转（LCG 乘法链 + UB 写防优化），
        // 把 MTE2 从事务风暴里卸下来；scratch[1] 没人读，值无所谓
        for (uint32_t i = 0; i < HELPER_POLL_BACKOFF; ++i) {
            spinsink = spinsink * 1664525 + 1013904223;
        }
        scratch.SetValue(1, spinsink);
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::FixValidSize(
    const RunInfo &info)
{
    if (!mergeSplitActive_) return;
    const uint32_t slot = info.loop % MERGE_CACHE_GM_BUF_NUM;
    const uint32_t base = slot * 256 + GetSubBlockIdx() * 128;
    auto helper = helperSyncBuff.Get<int32_t>()[128];
    SetFlag<HardEvent::MTE3_MTE2>(HELPER_SYNC_EVENT_ID);
    WaitFlag<HardEvent::MTE3_MTE2>(HELPER_SYNC_EVENT_ID);
    DataCopyPad(helper, helperValidSizeGm_[base],
        DataCopyExtParams{1, 128 * sizeof(int32_t), 0, 0, 0},
        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
    WaitFlag<HardEvent::MTE2_S>(HELPER_SYNC_EVENT_ID);
    for (uint32_t window = 0; window < FsaA3Plan::kWindowCounts; ++window) {
        const uint32_t index = FsaA3Plan::CountIndex(slot, window);
        v0ValidSizeUb_.SetValue(index, v0ValidSizeUb_.GetValue(index) + helper.GetValue(index));
    }
    sharedLoadedRows_ += helper.GetValue(FsaA3Plan::kReportOffset + slot * 8);
    sharedWrittenRows_ += helper.GetValue(FsaA3Plan::kReportOffset + slot * 8 + 1);
    v0ValidSizeUb_.SetValue(slot, v0ValidSizeUb_.GetValue(slot) + helper.GetValue(slot));
    SetFlag<HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    WaitFlag<HardEvent::S_MTE3>(HELPER_SYNC_EVENT_ID);
    DataCopyPad(kvValidSizeGm_[base], v0ValidSizeUb_,
        DataCopyExtParams{1, 128 * sizeof(int32_t), 0, 0, 0});
}

// 清零握手区（done 2KB + credit 2KB）。仅 core0 的 V0 在 Process 的 SyncAll 前调一次。
// 必须走 MTE3（DataCopyPad）：本算子的跨核可见性先例（splitKV 归约）就是
// MTE3 写 + SyncAll。标量 store（S 管）与 SyncAll 旗标/原子加之间没有跨管序
// 保证 —— 曾经 1024 次标量写清零在背靠背调用下被 helper 的首次原子加反超，
// done 被抹回 0，target 死等（scattered 路 helper 信号极快才踩中，plan=off 没事）。
template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::ZeroHelperSyncArea()
{
    // helperSyncBuff 2KB 恰好装满 512 个 int32 零；ring 按 pair 隔离，逐 pair 清 done+credit。
    // ⚠ 不要改成 blockCount=pairs 单发：DataCopyPad 的 srcStride=0 是"连续推进源地址"，
    // 会从 2KB 的 zeroLocal 越界读出 pairs×2KB（bs≥2 时 UB 越界）。
    LocalTensor<int32_t> zeroLocal = helperSyncBuff.Get<int32_t>();
    Duplicate(zeroLocal, static_cast<int32_t>(0), HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32);
    SetFlag<AscendC::HardEvent::V_MTE3>(HELPER_SYNC_EVENT_ID);
    WaitFlag<AscendC::HardEvent::V_MTE3>(HELPER_SYNC_EVENT_ID);
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32 * sizeof(int32_t);
    params.srcStride = 0;
    params.dstStride = 0;
    for (uint32_t pair = 0; pair < helperSyncPairs_; pair++) {
        uint32_t pairOffset = pair * HELPER_SYNC_RING * HELPER_SYNC_SLOT_INT32;
        DataCopyPad(mergeDoneGm_[pairOffset], zeroLocal, params);
        DataCopyPad(mergeCreditGm_[pairOffset], zeroLocal, params);
    }
    // 拷贝落地再返回，下一次调用复用 zeroLocal 才安全
    SetFlag<AscendC::HardEvent::MTE3_V>(HELPER_SYNC_EVENT_ID);
    WaitFlag<AscendC::HardEvent::MTE3_V>(HELPER_SYNC_EVENT_ID);
}


template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::FlushPreparedSelection(
    const int64_t *slots, const int64_t *indices, int64_t count, int64_t mergeIndex)
{
    if (count == 0) return;
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    const int64_t ubBase = mergeIndex % 2 * 32 * 512;
    for (int64_t offset = 0; offset < count;) {
        int64_t runLength = 1;
        while (offset + runLength < count &&
            slots[offset + runLength] == slots[offset] + runLength &&
            indices[offset + runLength] == indices[offset] + runLength) ++runLength;
        const int64_t destination = selectionDataRow_ * selectionDirectRowStride_ + slots[offset];
        DataCopyPad(selectionKvCacheGm_[destination * constInfo.headDim],
            kvMergUb_[ubBase + indices[offset] * constInfo.headDim],
            DataCopyExtParams{static_cast<uint16_t>(runLength), uint32_t(constInfo.headDim * sizeof(KV_T)), 0, 0, 0});
        sharedWrittenRows_ += runLength;
        offset += runLength;
    }
}

template <typename FusedSparseAttentionOverlapTraits>
__aicore__ inline void
FusedSparseAttentionOverlapVectorService<FusedSparseAttentionOverlapTraits>::PublishPreparedRow(const RunInfo &runInfo)
{
    if (sharedLoadMode_ != FsaA3Plan::kInlineUnique || !runInfo.isLastS2Loop) return;
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
    auto report = v0ValidSizeBuff.Get<int32_t>()[FsaA3Plan::kPublicationScratchOffset];
    report.SetValue(0, 1);
    report.SetValue(1, sharedLoadedRows_);
    report.SetValue(2, sharedWrittenRows_);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    const int64_t address = GetSelectionRow(runInfo) * (selectionMembershipStride_ / 2) +
        4096 + GetSubBlockIdx() * 16;
    DataCopyPad(sharedPreparedGm_[address], report,
        DataCopyExtParams{1, 3 * sizeof(int32_t), 0, 0, 0});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

#endif // FUSED_SPARSE_ATTENTION_OVERLAP_SERVICE_VECTOR_MLA_H
