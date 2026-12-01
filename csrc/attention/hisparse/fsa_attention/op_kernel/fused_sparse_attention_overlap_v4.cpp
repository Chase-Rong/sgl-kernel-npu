#include "kernel_operator.h"
#include "fused_sparse_attention_overlap_v4_template_tiling_key.h"
#if __CCE_AICORE__ == 220
#include "arch22/fsa_a3_attention.h"
#include "native/fsa/a3/control_runtime.h"
#else
// Reserve SIMT DCache while retaining the original attention compute tiles.
#define FSA_ATTENTION_KV_BATCH_ROWS 14
#define FSA_V4_SIMT_CACHE 1
#define FSA_V4_PARALLEL_PRELOAD 1
#include "arch35/fused_sparse_attention_overlap_kernel_mla.h"
#include "../common/fused_sparse_attention_overlap_v4_contract.h"
#include <cstdint>
#if __CCE_AICORE__ == 310
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#endif
#endif
// CANN builds each template specialization into the same FATBIN. Application
// VF bodies must not export duplicate named *_simt_entry symbols across them.
// SDK/standard dependencies above stay in global scope; native wrappers retain
// their original linkage because only this OPP translation unit wraps them.
namespace {
#if __CCE_AICORE__ == 220
#include "native/fsa/a3/stages.h"
#else
#include "native/fsa/fsa_consumer_stages.h"
#include "native/fsa/v4_parallel_preload.h"
#include "native/fsa/fsa_finish_kernel.h"
#include "native/fsa/checked_resident_complete_stages.h"
#endif
}  // namespace
using namespace AscendC;
#if __CCE_AICORE__ == 220
#include "fsa_v4_a3_pipeline.h"
#else
#include "fsa_v4_pipeline.h"
#endif
#include "fsa_v4_schedule.h"

namespace {
template <typename T, int FLASH_DECODE, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
__aicore__ inline void RunFused(GM_ADDR (&inputs)[FsaV4::kInputCount], GM_ADDR output, GM_ADDR workspace,
                                GM_ADDR tiling, const FsaV4::StageTiling &stage)
{
#if __CCE_AICORE__ == 220
    TPipe pipe;
    FsaV4::A3Pipeline pipeline{inputs, output, GetUserWorkspace(workspace),
                              tiling + sizeof(FsaV4::StageTiling), stage};
    FsaV4::RunSchedule<true>(pipeline, pipe);
#else
    constexpr bool pageAttention = KV_LAYOUT_T == FUSED_SPARSE_ATTENTION_OVERLAP_LAYOUT_PA_BSND;
    constexpr auto layout = static_cast<FusedSparseAttentionOverlapLayoutArch35>(LAYOUT_T);
    constexpr auto kvLayout = static_cast<FusedSparseAttentionOverlapLayoutArch35>(KV_LAYOUT_T);
    constexpr auto mode = TEMPLATE_MODE == C_TEMPLATE ? FusedSparseAttentionOverlapTemplateModeArch35::C_TEMPLATE_MODE
                                                      : FusedSparseAttentionOverlapTemplateModeArch35::V_TEMPLATE_MODE;
    using Cube = typename std::conditional<
        g_coreType == AIC,
        BaseApi::FusedSparseAttentionOverlapMatmulService<T, T, float, T, FLASH_DECODE, pageAttention, layout, kvLayout,
                                                          mode, IS_SPLIT_G>,
        BaseApi::FusedSparseAttentionOverlapMatmulServiceDummy<T, T, float, T, FLASH_DECODE, pageAttention, layout,
                                                               kvLayout, mode, IS_SPLIT_G>>::type;
    using Vector = typename std::conditional<
        g_coreType == AIC,
        BaseApi::FusedSparseAttentionOverlapVectorServiceDummy<T, T, float, T, FLASH_DECODE, pageAttention, layout,
                                                               kvLayout, mode, IS_SPLIT_G>,
        BaseApi::FusedSparseAttentionOverlapVectorService<T, T, float, T, FLASH_DECODE, pageAttention, layout, kvLayout,
                                                          mode, IS_SPLIT_G>>::type;
    TPipe pipe;
    FsaV4::Pipeline<Cube, Vector> pipeline{inputs, output, GetUserWorkspace(workspace),
                                           tiling + sizeof(FsaV4::StageTiling), stage};
    FsaV4::RunSchedule(pipeline, pipe);
#endif
}
}  // namespace

template <int FLASH_DECODE, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
__global__ __aicore__ void fused_sparse_attention_overlap_v4(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR sparse_indices, GM_ADDR block_table,
    GM_ADDR actual_seq_lengths_query, GM_ADDR actual_seq_lengths_kv, GM_ADDR query_rope, GM_ADDR key_rope,
    GM_ADDR selection_k_rope, GM_ADDR selection_kv_cache, GM_ADDR selection_kv_block_table,
    GM_ADDR selection_kv_block_status, GM_ADDR selection_membership_map, GM_ADDR shared_row_union,
    GM_ADDR shared_union_keys, GM_ADDR shared_union_count, GM_ADDR shared_ready, GM_ADDR shared_counters,
    GM_ADDR shared_request_slots, GM_ADDR shared_union_slots, GM_ADDR original_q_ends, GM_ADDR original_kv_lengths,
    GM_ADDR logical_topk, GM_ADDR row_to_request, GM_ADDR union_miss, GM_ADDR union_owner, GM_ADDR identity,
    GM_ADDR status, GM_ADDR completion_identity, GM_ADDR publication_owners, GM_ADDR lease_active,
    GM_ADDR lease_generation, GM_ADDR lease_epoch, GM_ADDR lease_version, GM_ADDR lease_serial, GM_ADDR lease_terminal,
    GM_ADDR lease_owners, GM_ADDR lease_keys, GM_ADDR lease_slots, GM_ADDR lease_cacheable, GM_ADDR lease_counts,
    GM_ADDR bank_identity, GM_ADDR bank_allocated, GM_ADDR bank_payload, GM_ADDR bank_reusable,
    GM_ADDR resident_generation, GM_ADDR resident_epoch, GM_ADDR planner_version, GM_ADDR release, GM_ADDR blocked,
    GM_ADDR layer_inflight, GM_ADDR layer_serial, GM_ADDR aggregate_inflight, GM_ADDR lifecycle_error,
    GM_ADDR directory_entries, GM_ADDR directory_control, GM_ADDR adapter_success, GM_ADDR attention_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GlobalTensor<uint64_t> header;
    header.SetGlobalBuffer((__gm__ uint64_t *)tiling);
    const FsaV4::StageTiling stage{header.GetValue(0),  header.GetValue(1),  header.GetValue(2),  header.GetValue(3),
                                   header.GetValue(4),  header.GetValue(5),  header.GetValue(6),  header.GetValue(7),
                                   header.GetValue(8),  header.GetValue(9),  header.GetValue(10), header.GetValue(11),
                                   header.GetValue(12), header.GetValue(13), header.GetValue(14), header.GetValue(15),
                                   header.GetValue(16), header.GetValue(17)};
    GM_ADDR inputs[FsaV4::kInputCount] = {query,
                                          key,
                                          value,
                                          sparse_indices,
                                          block_table,
                                          actual_seq_lengths_query,
                                          actual_seq_lengths_kv,
                                          query_rope,
                                          key_rope,
                                          selection_k_rope,
                                          selection_kv_cache,
                                          selection_kv_block_table,
                                          selection_kv_block_status,
                                          selection_membership_map,
                                          shared_row_union,
                                          shared_union_keys,
                                          shared_union_count,
                                          shared_ready,
                                          shared_counters,
                                          shared_request_slots,
                                          shared_union_slots,
                                          original_q_ends,
                                          original_kv_lengths,
                                          logical_topk,
                                          row_to_request,
                                          union_miss,
                                          union_owner,
                                          identity,
                                          status,
                                          completion_identity,
                                          publication_owners,
                                          lease_active,
                                          lease_generation,
                                          lease_epoch,
                                          lease_version,
                                          lease_serial,
                                          lease_terminal,
                                          lease_owners,
                                          lease_keys,
                                          lease_slots,
                                          lease_cacheable,
                                          lease_counts,
                                          bank_identity,
                                          bank_allocated,
                                          bank_payload,
                                          bank_reusable,
                                          resident_generation,
                                          resident_epoch,
                                          planner_version,
                                          release,
                                          blocked,
                                          layer_inflight,
                                          layer_serial,
                                          aggregate_inflight,
                                          lifecycle_error,
                                          directory_entries,
                                          directory_control,
                                          adapter_success};
    if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_BF16 && ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        RunFused<bfloat16_t, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G>(inputs, attention_out,
                                                                                             workspace, tiling, stage);
    } else {
        RunFused<half, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G>(inputs, attention_out, workspace,
                                                                                       tiling, stage);
    }
}
