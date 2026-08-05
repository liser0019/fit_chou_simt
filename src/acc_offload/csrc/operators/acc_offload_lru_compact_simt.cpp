/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <cstdint>
#include "simt_api/asc_simt.h"

namespace {
constexpr uint32_t LRU_COMPACT_MAX_GRID_DIM = 8;
constexpr uint32_t LRU_COMPACT_MAX_THREADS_PER_BLOCK = 128;
constexpr int32_t LRU_INVALID_TOKEN = -1;
}

// Each SIMT thread owns one request row. The algorithm intentionally uses GM
// scalar loads/stores: LRU lookup and compaction are irregular and branch-heavy,
// which is the workload targeted by A5 SIMT. token_mark_workspace is reused as
// per-thread compaction scratch; token_pos_workspace and epochs remain in the
// ABI for compatibility with the AIV implementation.
extern "C" __global__ void OffloadLruCompactSimtOps(
    int64_t *req_ids, int64_t *last_req_ids, int32_t *topk_indices, int32_t *stable_prefix_lens,
    int32_t *slot_to_token, int32_t *lru_slots, int32_t *current_slots, int32_t *miss_count,
    int32_t *miss_tokens, int32_t *miss_slots, int32_t *token_mark_workspace, int32_t *token_pos_workspace,
    int32_t *epochs, int64_t num_reqs, int64_t topk, int64_t capacity, int64_t max_token)
{
    (void)token_pos_workspace;
    (void)epochs;

    int64_t row_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t row = static_cast<int64_t>(blockIdx.x) + static_cast<int64_t>(threadIdx.x) * gridDim.x;

    if (topk <= 0 || capacity <= 0 || max_token <= 0) {
        for (; row < num_reqs; row += row_stride) {
            miss_count[row] = 0;
        }
        return;
    }

    for (; row < num_reqs; row += row_stride) {
        int64_t topk_base = row * topk;
        int64_t slot_base = row * capacity;
        bool has_scratch = capacity <= max_token;
        int32_t *evictable_scratch = nullptr;
        if (has_scratch) {
            evictable_scratch = token_mark_workspace + static_cast<int64_t>(blockIdx.x) * max_token +
                                static_cast<int64_t>(threadIdx.x) * capacity;
        }

        for (int64_t pos = 0; pos < topk; ++pos) {
            current_slots[topk_base + pos] = LRU_INVALID_TOKEN;
            miss_tokens[topk_base + pos] = LRU_INVALID_TOKEN;
            miss_slots[topk_base + pos] = LRU_INVALID_TOKEN;
        }

        int64_t req_id = req_ids[row];
        if (last_req_ids[row] != req_id) {
            for (int64_t slot = 0; slot < capacity; ++slot) {
                slot_to_token[slot_base + slot] = LRU_INVALID_TOKEN;
                lru_slots[slot_base + slot] = static_cast<int32_t>(slot);
            }
            last_req_ids[row] = req_id;
        }

        int64_t stable_prefix_len = stable_prefix_lens[row];
        if (stable_prefix_len < 0) {
            stable_prefix_len = 0;
        } else if (stable_prefix_len > max_token) {
            stable_prefix_len = max_token;
        }

        // Invalidate cached speculative-suffix entries before hit detection.
        for (int64_t slot = 0; slot < capacity; ++slot) {
            int32_t token = slot_to_token[slot_base + slot];
            if (token >= 0 && token < max_token && token >= stable_prefix_len) {
                slot_to_token[slot_base + slot] = LRU_INVALID_TOKEN;
            }
        }

        // Scan in old LRU order, resolve all top-k hits, and retain evictable
        // slots in per-thread scratch when the caller's workspace permits it.
        int32_t evictable_count = 0;
        for (int64_t order = 0; order < capacity; ++order) {
            int32_t slot = lru_slots[slot_base + order];
            if (slot < 0 || slot >= capacity) {
                continue;
            }
            int32_t resident_token = slot_to_token[slot_base + slot];
            bool hit = false;
            if (resident_token >= 0 && resident_token < max_token) {
                for (int64_t pos = 0; pos < topk; ++pos) {
                    if (topk_indices[topk_base + pos] == resident_token) {
                        hit = true;
                        current_slots[topk_base + pos] = slot;
                    }
                }
            }
            if (!hit) {
                if (has_scratch) {
                    evictable_scratch[evictable_count] = slot;
                }
                ++evictable_count;
            }
        }

        // Collect unique misses. miss_slots is temporarily used to retain each
        // miss's top-k position until a resident slot has been assigned.
        int32_t local_miss_count = 0;
        for (int64_t pos = 0; pos < topk; ++pos) {
            int32_t token = topk_indices[topk_base + pos];
            if (token < 0 || token >= max_token || current_slots[topk_base + pos] >= 0) {
                continue;
            }
            bool duplicate = false;
            for (int64_t prior = 0; prior < pos; ++prior) {
                if (topk_indices[topk_base + prior] == token) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                miss_tokens[topk_base + local_miss_count] = token;
                miss_slots[topk_base + local_miss_count] = static_cast<int32_t>(pos);
                ++local_miss_count;
            }
        }

        // Allocate the oldest slot that is not protected by a top-k hit or by a
        // previously assigned miss.
        int32_t assign_count = 0;
        for (int32_t miss_idx = 0; miss_idx < local_miss_count; ++miss_idx) {
            int32_t chosen_slot = LRU_INVALID_TOKEN;
            if (has_scratch) {
                if (miss_idx < evictable_count) {
                    chosen_slot = evictable_scratch[miss_idx];
                }
            } else {
                for (int64_t order = 0; order < capacity; ++order) {
                    int32_t candidate = lru_slots[slot_base + order];
                    if (candidate < 0 || candidate >= capacity) {
                        continue;
                    }
                    bool protected_slot = false;
                    for (int64_t pos = 0; pos < topk; ++pos) {
                        if (current_slots[topk_base + pos] == candidate) {
                            protected_slot = true;
                            break;
                        }
                    }
                    if (!protected_slot) {
                        chosen_slot = candidate;
                        break;
                    }
                }
            }
            if (chosen_slot < 0) {
                break;
            }

            int32_t token = miss_tokens[topk_base + miss_idx];
            int32_t pos = miss_slots[topk_base + miss_idx];
            current_slots[topk_base + pos] = chosen_slot;
            miss_slots[topk_base + miss_idx] = chosen_slot;
            ++assign_count;
        }

        // Propagate the resolved slot to duplicate top-k positions.
        for (int64_t pos = 0; pos < topk; ++pos) {
            if (current_slots[topk_base + pos] >= 0) {
                continue;
            }
            int32_t token = topk_indices[topk_base + pos];
            for (int64_t prior = 0; prior < pos; ++prior) {
                if (topk_indices[topk_base + prior] == token && current_slots[topk_base + prior] >= 0) {
                    current_slots[topk_base + pos] = current_slots[topk_base + prior];
                    break;
                }
            }
        }

        for (int64_t i = assign_count; i < topk; ++i) {
            miss_tokens[topk_base + i] = LRU_INVALID_TOKEN;
            miss_slots[topk_base + i] = LRU_INVALID_TOKEN;
        }

        if (has_scratch) {
            // Write hit slots to the tail while scanning the old LRU order in
            // reverse. The destination is never before the unread source.
            int64_t write_pos = capacity - 1;
            for (int64_t order = capacity - 1; order >= 0; --order) {
                int32_t slot = lru_slots[slot_base + order];
                if (slot < 0 || slot >= capacity) {
                    continue;
                }
                int32_t token = slot_to_token[slot_base + slot];
                bool hit = false;
                for (int64_t pos = 0; pos < topk; ++pos) {
                    if (token >= 0 && token == topk_indices[topk_base + pos]) {
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    lru_slots[slot_base + write_pos] = slot;
                    --write_pos;
                }
            }
            int64_t output = 0;
            for (int32_t i = assign_count; i < evictable_count; ++i) {
                lru_slots[slot_base + output++] = evictable_scratch[i];
            }
            for (int32_t i = 0; i < assign_count; ++i) {
                lru_slots[slot_base + output++] = miss_slots[topk_base + i];
            }
        } else {
            // Defensive fallback for the nonsensical capacity > max_token case,
            // where the documented workspace cannot hold one row of scratch.
            for (int64_t i = 1; i < capacity; ++i) {
                int32_t key_slot = lru_slots[slot_base + i];
                int32_t key_category = 0;
                for (int32_t m = 0; m < assign_count; ++m) {
                    if (miss_slots[topk_base + m] == key_slot) {
                        key_category = 1;
                        break;
                    }
                }
                if (key_category == 0) {
                    for (int64_t pos = 0; pos < topk; ++pos) {
                        if (current_slots[topk_base + pos] == key_slot) {
                            key_category = 2;
                            break;
                        }
                    }
                }
                int64_t j = i - 1;
                while (j >= 0) {
                    int32_t prior_slot = lru_slots[slot_base + j];
                    int32_t prior_category = 0;
                    for (int32_t m = 0; m < assign_count; ++m) {
                        if (miss_slots[topk_base + m] == prior_slot) {
                            prior_category = 1;
                            break;
                        }
                    }
                    if (prior_category == 0) {
                        for (int64_t pos = 0; pos < topk; ++pos) {
                            if (current_slots[topk_base + pos] == prior_slot) {
                                prior_category = 2;
                                break;
                            }
                        }
                    }
                    if (prior_category <= key_category) {
                        break;
                    }
                    lru_slots[slot_base + j + 1] = prior_slot;
                    --j;
                }
                lru_slots[slot_base + j + 1] = key_slot;
            }
        }

        for (int32_t i = 0; i < assign_count; ++i) {
            slot_to_token[slot_base + miss_slots[topk_base + i]] = miss_tokens[topk_base + i];
        }

        miss_count[row] = assign_count;
    }
}

extern "C" void OffloadOpsLruCompact(
    uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices, uint64_t stable_prefix_lens,
    uint64_t slot_to_token, uint64_t lru_slots, uint64_t current_slots, uint64_t miss_count,
    uint64_t miss_tokens, uint64_t miss_slots, uint64_t token_mark_workspace, uint64_t token_pos_workspace,
    uint64_t epochs, int64_t num_reqs, int64_t topk, int64_t capacity, int64_t max_token, void *stream)
{
    uint32_t grid_dim = 1;
    if (num_reqs > LRU_COMPACT_MAX_GRID_DIM) {
        grid_dim = LRU_COMPACT_MAX_GRID_DIM;
    } else if (num_reqs > 0) {
        grid_dim = static_cast<uint32_t>(num_reqs);
    }
    uint32_t threads_per_block = 1;
    if (capacity > 0 && max_token >= capacity) {
        int64_t workspace_threads = max_token / capacity;
        threads_per_block = static_cast<uint32_t>(workspace_threads > LRU_COMPACT_MAX_THREADS_PER_BLOCK
                                                      ? LRU_COMPACT_MAX_THREADS_PER_BLOCK
                                                      : workspace_threads);
    }
    OffloadLruCompactSimtOps<<<grid_dim, threads_per_block, 0, stream>>>(
        reinterpret_cast<int64_t *>(req_ids), reinterpret_cast<int64_t *>(last_req_ids),
        reinterpret_cast<int32_t *>(topk_indices), reinterpret_cast<int32_t *>(stable_prefix_lens),
        reinterpret_cast<int32_t *>(slot_to_token), reinterpret_cast<int32_t *>(lru_slots),
        reinterpret_cast<int32_t *>(current_slots), reinterpret_cast<int32_t *>(miss_count),
        reinterpret_cast<int32_t *>(miss_tokens), reinterpret_cast<int32_t *>(miss_slots),
        reinterpret_cast<int32_t *>(token_mark_workspace), reinterpret_cast<int32_t *>(token_pos_workspace),
        reinterpret_cast<int32_t *>(epochs), num_reqs, topk, capacity, max_token);
}
