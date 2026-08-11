/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 *
 * Internal launch interface for the experimental fused Compact V2 backends.
 */

#ifndef ACC_OFFLOAD_LRU_COMPACT_FUSED_UB_V2_H
#define ACC_OFFLOAD_LRU_COMPACT_FUSED_UB_V2_H

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

void OffloadOpsLruCompactFusedMixedUbV2(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream);

void OffloadOpsLruCompactFusedMixedUbV2Warp(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream);

void OffloadOpsLruCompactFusedMixedUbV3(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream,
    uint32_t profile_enabled);

void OffloadOpsLruCompactFusedMixedUbV3Mte3(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
    uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
    uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens,
    uint64_t miss_slots, uint64_t token_mark_workspace,
    uint64_t token_pos_workspace, uint64_t epochs, int64_t row,
    int64_t topk, int64_t capacity, int64_t max_token, void *stream,
    uint32_t profile_enabled);

#ifdef __cplusplus
}
#endif

#endif // ACC_OFFLOAD_LRU_COMPACT_FUSED_UB_V2_H
