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

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acc_offload_operators.h"

#ifdef MF_ACC_OFFLOAD_HAS_MIXED_UB_PLAN
#include "acc_offload_lru_compact_fused_ub.h"
#include "acc_offload_lru_compact_fused_ub_v2.h"
#include "acc_offload_lru_compact_mixed_ub.h"
#endif

#ifdef MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS
#include "acc_offload_lru_resident_addrs_mixed_parallel.h"
#endif

namespace {
#ifdef MF_ACC_OFFLOAD_HAS_MIXED_UB_PLAN
enum class LruPlanBackend {
    SIMT_GM,
    MIXED_UB,
    MIXED_UB_PARALLEL,
    MIXED_UB_FUSED,
    MIXED_UB_FUSED_V2,
    MIXED_UB_FUSED_V2_WARP,
    MIXED_UB_FUSED_V3,
    MIXED_UB_FUSED_V3_MTE3,
};
#endif

enum class ResidentAddrsBackend {
    SIMT_SERIAL,
    MIXED_SIMT_PARALLEL,
};

ResidentAddrsBackend GetResidentAddrsBackend()
{
    // Cache the selector once, matching the LRU selector: getenv and string
    // parsing must not become part of every Sparse KV pipeline submission.
    static const ResidentAddrsBackend backend = []() {
        const char *value = std::getenv("MF_LRU_RESIDENT_ADDRS_IMPL");
        if (value == nullptr || std::strcmp(value, "simt_serial") == 0) {
            std::fprintf(stderr,
                "[RESIDENT_ADDRS_IMPL] backend=simt_serial\n");
            std::fflush(stderr);
            return ResidentAddrsBackend::SIMT_SERIAL;
        }
        if (std::strcmp(value, "mixed_simt_parallel") == 0) {
#ifdef MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS
            std::fprintf(stderr,
                "[RESIDENT_ADDRS_IMPL] backend=mixed_simt_parallel "
                "threads=1024 warp_size=32 warp_count=32 "
                "scan=warp_prefix input=direct_gm output=direct_gm "
                "dynamic_ub_bytes=288\n");
            std::fflush(stderr);
            return ResidentAddrsBackend::MIXED_SIMT_PARALLEL;
#else
            std::fprintf(stderr,
                "[RESIDENT_ADDRS_FALLBACK] mixed resident addrs backend "
                "not compiled; using simt_serial\n");
            std::fflush(stderr);
            return ResidentAddrsBackend::SIMT_SERIAL;
#endif
        }
        std::fprintf(stderr,
            "[RESIDENT_ADDRS_ERROR] unknown MF_LRU_RESIDENT_ADDRS_IMPL=%s; "
            "using simt_serial\n", value);
        std::fflush(stderr);
        return ResidentAddrsBackend::SIMT_SERIAL;
    }();
    return backend;
}

#ifdef MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS
bool IsResidentAddrsParallelShape(int64_t numReqs, int64_t topk)
{
    return numReqs == 1 && topk > 0 && topk <= 2048;
}

void LogResidentAddrsFallbackOnce(int64_t numReqs, int64_t topk)
{
    static std::atomic<bool> logged{false};
    bool expected = false;
    if (logged.compare_exchange_strong(expected, true)) {
        std::fprintf(stderr,
            "[RESIDENT_ADDRS_FALLBACK] mixed_simt_parallel supports "
            "num_reqs=1 and 0<topk<=2048; using simt_serial: "
            "num_reqs=%lld topk=%lld\n",
            static_cast<long long>(numReqs), static_cast<long long>(topk));
        std::fflush(stderr);
    }
}
#endif

#ifdef MF_ACC_OFFLOAD_HAS_MIXED_UB_PLAN
uint32_t GetLruV3ProfileEnabled()
{
    static const uint32_t enabled = []() {
        const char *value = std::getenv("MF_LRU_COMPACT_V3_PROFILE");
        return value != nullptr && std::strcmp(value, "1") == 0 ? 1U : 0U;
    }();
    return enabled;
}

int32_t GetLruParallelThreads()
{
    // Like the backend selector, cache once per EngineCore process so the hot
    // row loop never reparses environment strings.
    static const int32_t threads = []() {
        const char *value = std::getenv("MF_LRU_COMPACT_PARALLEL_THREADS");
        if (value == nullptr || std::strcmp(value, "128") == 0) {
            return 128;
        }
        if (std::strcmp(value, "64") == 0) {
            return 64;
        }
        if (std::strcmp(value, "256") == 0) {
            return 256;
        }
        if (std::strcmp(value, "512") == 0) {
            return 512;
        }
        if (std::strcmp(value, "1024") == 0) {
            return 1024;
        }
        std::fprintf(stderr,
            "[SIMT_LRU_PLAN_ERROR] invalid MF_LRU_COMPACT_PARALLEL_THREADS=%s; "
            "supported=64,128,256,512,1024; using simt_gm\n",
            value);
        std::fflush(stderr);
        return 0;
    }();
    return threads;
}

int32_t GetLruParallelDynamicUbBytes(int32_t threads)
{
    switch (threads) {
        case 64:
        case 128:
            return 94208;
        case 256:
            return 94240;
        case 512:
            return 98336;
        case 1024:
            return 106528;
        default:
            return 0;
    }
}

LruPlanBackend GetLruPlanBackend()
{
    // Parse once per EngineCore process; never call getenv in the row hot path.
    static const LruPlanBackend backend = []() {
        const char *value = std::getenv("MF_LRU_COMPACT_PLAN_IMPL");
        if (value == nullptr || std::strcmp(value, "simt") == 0 ||
            std::strcmp(value, "simt_gm") == 0) {
            std::fprintf(stderr, "[SIMT_LRU_PLAN] backend=simt_gm\n");
            std::fflush(stderr);
            return LruPlanBackend::SIMT_GM;
        }
        if (std::strcmp(value, "mixed_ub") == 0) {
            std::fprintf(stderr, "[SIMT_LRU_PLAN] backend=mixed_ub\n");
            std::fflush(stderr);
            return LruPlanBackend::MIXED_UB;
        }
        if (std::strcmp(value, "mixed_ub_parallel") == 0) {
            int32_t threads = GetLruParallelThreads();
            if (threads == 0) {
                return LruPlanBackend::SIMT_GM;
            }
            std::fprintf(stderr,
                "[SIMT_LRU_PLAN] backend=mixed_ub_parallel threads=%d "
                "dynamic_ub_bytes=%d\n",
                threads, GetLruParallelDynamicUbBytes(threads));
            std::fflush(stderr);
            return LruPlanBackend::MIXED_UB_PARALLEL;
        }
        if (std::strcmp(value, "mixed_ub_fused") == 0) {
            std::fprintf(stderr,
                "[SIMT_LRU_FUSED] backend=mixed_ub_fused threads=1024 "
                "dynamic_ub_bytes=114720 output=direct_gm mte3=false\n");
            std::fflush(stderr);
            return LruPlanBackend::MIXED_UB_FUSED;
        }
        if (std::strcmp(value, "mixed_ub_fused_v2") == 0) {
            std::fprintf(stderr,
                "[SIMT_LRU_FUSED_V2] backend=mixed_ub_fused_v2 threads=1024 "
                "dynamic_ub_bytes=114720 gm_input_bytes=40960 "
                "workspace_external=false reset_fast_path=true "
                "scan=hillis_steele output=direct_gm mte3=false\n");
            std::fflush(stderr);
            return LruPlanBackend::MIXED_UB_FUSED_V2;
        }
        if (std::strcmp(value, "mixed_ub_fused_v2_warp") == 0) {
            std::fprintf(stderr,
                "[SIMT_LRU_FUSED_V2] backend=mixed_ub_fused_v2_warp "
                "threads=1024 dynamic_ub_bytes=114720 gm_input_bytes=40960 "
                "workspace_external=false reset_fast_path=true "
                "scan=warp_prefix warp_size=32 warp_count=32 "
                "output=direct_gm mte3=false\n");
            std::fflush(stderr);
            return LruPlanBackend::MIXED_UB_FUSED_V2_WARP;
        }
        if (std::strcmp(value, "mixed_ub_fused_v3") == 0) {
            std::fprintf(stderr,
                "[SIMT_LRU_FUSED_V3] backend=mixed_ub_fused_v3 "
                "threads=1024 dynamic_ub_bytes=114720 gm_input_bytes=40960 "
                "topk_map=ub_atomic_min resident_owner=ub_atomic_max "
                "all_hit_fast_path=true scan=warp_prefix "
                "output=direct_gm mte3=false profile_stages=%s\n",
                GetLruV3ProfileEnabled() != 0 ? "true" : "false");
            std::fflush(stderr);
            return LruPlanBackend::MIXED_UB_FUSED_V3;
        }
        if (std::strcmp(value, "mixed_ub_fused_v3_mte3") == 0) {
            std::fprintf(stderr,
                "[SIMT_LRU_FUSED_V3] backend=mixed_ub_fused_v3_mte3 "
                "threads=1024 dynamic_ub_bytes=172064 gm_input_bytes=40960 "
                "topk_map=ub_atomic_min resident_owner=ub_atomic_max "
                "all_hit_fast_path=true scan=warp_prefix "
                "output=simd_staging_mte3 mte3=true profile_stages=%s\n",
                GetLruV3ProfileEnabled() != 0 ? "true" : "false");
            std::fflush(stderr);
            return LruPlanBackend::MIXED_UB_FUSED_V3_MTE3;
        }
        std::fprintf(stderr,
            "[SIMT_LRU_PLAN] unknown MF_LRU_COMPACT_PLAN_IMPL=%s; using simt_gm\n",
            value);
        std::fflush(stderr);
        return LruPlanBackend::SIMT_GM;
    }();
    return backend;
}

bool IsMixedUbProductionShape(int64_t numReqs, int64_t topk,
                              int64_t capacity, int64_t maxToken)
{
    return numReqs > 0 && topk == 2048 && capacity == 4096 && maxToken == 4096;
}

void LogMixedUbShapeFallbackOnce(LruPlanBackend backend, int64_t numReqs, int64_t topk,
                                 int64_t capacity, int64_t maxToken)
{
    static std::atomic<bool> logged{false};
    bool expected = false;
    if (logged.compare_exchange_strong(expected, true)) {
        const char *backendName = "mixed_ub";
        if (backend == LruPlanBackend::MIXED_UB_PARALLEL) {
            backendName = "mixed_ub_parallel";
        } else if (backend == LruPlanBackend::MIXED_UB_FUSED) {
            backendName = "mixed_ub_fused";
        } else if (backend == LruPlanBackend::MIXED_UB_FUSED_V2) {
            backendName = "mixed_ub_fused_v2";
        } else if (backend == LruPlanBackend::MIXED_UB_FUSED_V2_WARP) {
            backendName = "mixed_ub_fused_v2_warp";
        } else if (backend == LruPlanBackend::MIXED_UB_FUSED_V3) {
            backendName = "mixed_ub_fused_v3";
        } else if (backend == LruPlanBackend::MIXED_UB_FUSED_V3_MTE3) {
            backendName = "mixed_ub_fused_v3_mte3";
        }
        std::fprintf(stderr,
            "[SIMT_LRU_PLAN_FALLBACK] %s supports only production shape; "
            "using simt_gm: num_reqs=%lld topk=%lld capacity=%lld max_token=%lld\n",
            backendName, static_cast<long long>(numReqs), static_cast<long long>(topk),
            static_cast<long long>(capacity), static_cast<long long>(maxToken));
        std::fflush(stderr);
    }
}

void LaunchMixedUbCompact(
    uint64_t reqIds, uint64_t lastReqIds, uint64_t topkIndices,
    uint64_t stablePrefixLens, uint64_t slotToToken, uint64_t lruSlots,
    uint64_t currentSlots, uint64_t missCount, uint64_t missTokens,
    uint64_t missSlots, uint64_t tokenMarkWorkspace,
    uint64_t tokenPosWorkspace, uint64_t epochs, int64_t numReqs,
    int64_t topk, int64_t capacity, int64_t maxToken, void *stream,
    LruPlanBackend backend, int32_t parallelThreads)
{
    // NEEDS_SERVER_CONFIRMATION: validate GM/cache visibility for the same-
    // stream pure-SIMT -> dav-c310 mixed-vector -> pure-SIMT boundaries.
    for (int64_t row = 0; row < numReqs; ++row) {
        if (backend == LruPlanBackend::MIXED_UB_FUSED) {
            // Unlike the two Plan-only mixed backends, this is one device
            // launch: Reset/Prepare/Plan/Assign/Rebuild share one UB lifetime.
            OffloadOpsLruCompactFusedMixedUb(
                reqIds, lastReqIds, topkIndices, stablePrefixLens,
                slotToToken, lruSlots, currentSlots, missCount, missTokens,
                missSlots, tokenMarkWorkspace, tokenPosWorkspace, epochs,
                row, topk, capacity, maxToken, stream);
            continue;
        }
        if (backend == LruPlanBackend::MIXED_UB_FUSED_V2) {
            OffloadOpsLruCompactFusedMixedUbV2(
                reqIds, lastReqIds, topkIndices, stablePrefixLens,
                slotToToken, lruSlots, currentSlots, missCount, missTokens,
                missSlots, tokenMarkWorkspace, tokenPosWorkspace, epochs,
                row, topk, capacity, maxToken, stream);
            continue;
        }
        if (backend == LruPlanBackend::MIXED_UB_FUSED_V2_WARP) {
            OffloadOpsLruCompactFusedMixedUbV2Warp(
                reqIds, lastReqIds, topkIndices, stablePrefixLens,
                slotToToken, lruSlots, currentSlots, missCount, missTokens,
                missSlots, tokenMarkWorkspace, tokenPosWorkspace, epochs,
                row, topk, capacity, maxToken, stream);
            continue;
        }
        if (backend == LruPlanBackend::MIXED_UB_FUSED_V3) {
            OffloadOpsLruCompactFusedMixedUbV3(
                reqIds, lastReqIds, topkIndices, stablePrefixLens,
                slotToToken, lruSlots, currentSlots, missCount, missTokens,
                missSlots, tokenMarkWorkspace, tokenPosWorkspace, epochs,
                row, topk, capacity, maxToken, stream,
                GetLruV3ProfileEnabled());
            continue;
        }
        if (backend == LruPlanBackend::MIXED_UB_FUSED_V3_MTE3) {
            OffloadOpsLruCompactFusedMixedUbV3Mte3(
                reqIds, lastReqIds, topkIndices, stablePrefixLens,
                slotToToken, lruSlots, currentSlots, missCount, missTokens,
                missSlots, tokenMarkWorkspace, tokenPosWorkspace, epochs,
                row, topk, capacity, maxToken, stream,
                GetLruV3ProfileEnabled());
            continue;
        }
        OffloadOpsLruCompactBeforeMixedPlan(
            reqIds, lastReqIds, stablePrefixLens, slotToToken, lruSlots,
            currentSlots, missCount, missTokens, missSlots, row, topk,
            capacity, maxToken, stream);
        if (backend == LruPlanBackend::MIXED_UB_PARALLEL) {
            OffloadOpsLruCompactPlanMixedUbParallel(
                topkIndices, slotToToken, lruSlots, currentSlots, missCount,
                missTokens, tokenMarkWorkspace, tokenPosWorkspace, epochs,
                row, topk, capacity, maxToken, parallelThreads, stream);
        } else {
            OffloadOpsLruCompactPlanMixedUb(
                topkIndices, slotToToken, lruSlots, currentSlots, missCount,
                missTokens, tokenMarkWorkspace, tokenPosWorkspace, epochs,
                row, topk, capacity, maxToken, stream);
        }
        OffloadOpsLruCompactAfterMixedPlan(
            slotToToken, lruSlots, currentSlots, missCount, missTokens,
            missSlots, tokenMarkWorkspace, tokenPosWorkspace, row, topk,
            capacity, maxToken, stream);
    }
}
#endif
} // namespace

extern "C" {
void AccOffloadSparseCopy(uint64_t *srcPtrs, uint64_t *dstPtrs, uint32_t *lenPtrs, uint32_t *sizePtr, uint8_t devIdx)
{
    c10_npu::OptionalNPUGuard npuGuard;
    npuGuard.set_index(devIdx);

    auto stream = c10_npu::getCurrentNPUStream(devIdx);
    void *npuStream = stream.stream(false);

    auto callback = [srcPtrs, dstPtrs, lenPtrs, sizePtr, npuStream]() -> int {
        OffloadOpsSparseCopy(srcPtrs, dstPtrs, lenPtrs, sizePtr, npuStream);
        return 0;
    };

    at_npu::native::OpCommand::RunOpApiV2("acc_offload_sparse_copy", callback);
}

void AccOffloadLruCompact(uint64_t req_ids, uint64_t last_req_ids, uint64_t topk_indices,
                          uint64_t stable_prefix_lens, uint64_t slot_to_token, uint64_t lru_slots,
                          uint64_t current_slots, uint64_t miss_count, uint64_t miss_tokens, uint64_t miss_slots,
                          uint64_t token_mark_workspace, uint64_t token_pos_workspace, uint64_t epochs,
                          int64_t num_reqs, int64_t topk, int64_t capacity, int64_t max_token, uint8_t devIdx)
{
    c10_npu::OptionalNPUGuard npuGuard;
    npuGuard.set_index(devIdx);

    auto stream = c10_npu::getCurrentNPUStream(devIdx);
    void *npuStream = stream.stream(false);

    auto callback = [=]() -> int {
#ifdef MF_ACC_OFFLOAD_HAS_MIXED_UB_PLAN
        LruPlanBackend planBackend = GetLruPlanBackend();
        int32_t parallelThreads = planBackend == LruPlanBackend::MIXED_UB_PARALLEL ?
            GetLruParallelThreads() : 128;
        if (planBackend != LruPlanBackend::SIMT_GM) {
            if (IsMixedUbProductionShape(num_reqs, topk, capacity, max_token)) {
                LaunchMixedUbCompact(
                    req_ids, last_req_ids, topk_indices, stable_prefix_lens,
                    slot_to_token, lru_slots, current_slots, miss_count,
                    miss_tokens, miss_slots, token_mark_workspace,
                    token_pos_workspace, epochs, num_reqs, topk, capacity,
                    max_token, npuStream, planBackend, parallelThreads);
                return 0;
            }
            LogMixedUbShapeFallbackOnce(
                planBackend, num_reqs, topk, capacity, max_token);
        }
#endif
        OffloadOpsLruCompact(req_ids, last_req_ids, topk_indices, stable_prefix_lens, slot_to_token, lru_slots,
                              current_slots, miss_count, miss_tokens, miss_slots, token_mark_workspace,
                              token_pos_workspace, epochs, num_reqs, topk, capacity, max_token, npuStream);
        return 0;
    };

    at_npu::native::OpCommand::RunOpApiV2("acc_offload_lru_compact", callback);
}

void AccOffloadComputeLruResidentAddrs(uint64_t miss_count, uint64_t miss_tokens, uint64_t miss_slots,
                                       uint64_t block_table, uint64_t gvas_buffer, uint64_t addr_buffer,
                                       uint64_t size_buffer, uint64_t num_tokens_buffer, int32_t block_size,
                                       int32_t token_size_bytes_k, int32_t token_size_bytes_v, int64_t gvas_k_base,
                                       int64_t gvas_v_base, int64_t addr_k_base, int64_t addr_v_base,
                                       int32_t resident_capacity, int64_t num_reqs, int64_t topk,
                                       int64_t max_num_blocks, uint8_t devIdx)
{
    c10_npu::OptionalNPUGuard npuGuard;
    npuGuard.set_index(devIdx);

    auto stream = c10_npu::getCurrentNPUStream(devIdx);
    void *npuStream = stream.stream(false);

    auto callback = [=]() -> int {
#ifdef MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS
        if (GetResidentAddrsBackend() ==
            ResidentAddrsBackend::MIXED_SIMT_PARALLEL) {
            if (IsResidentAddrsParallelShape(num_reqs, topk)) {
                OffloadOpsComputeLruResidentAddrsMixedParallel(
                    miss_count, miss_tokens, miss_slots, block_table,
                    gvas_buffer, addr_buffer, size_buffer, num_tokens_buffer,
                    block_size, token_size_bytes_k, token_size_bytes_v,
                    gvas_k_base, gvas_v_base, addr_k_base, addr_v_base,
                    resident_capacity, num_reqs, topk, max_num_blocks,
                    npuStream);
                return 0;
            }
            LogResidentAddrsFallbackOnce(num_reqs, topk);
        }
#else
        // Parse the selector even in builds without the mixed symbol so an
        // explicit mixed request reports a safe fallback instead of silently
        // behaving like simt_serial.  With no selector, preserve the quiet
        // legacy path in aiv_all/simt_all packages.
        if (std::getenv("MF_LRU_RESIDENT_ADDRS_IMPL") != nullptr) {
            (void)GetResidentAddrsBackend();
        }
#endif
        OffloadOpsComputeLruResidentAddrs(miss_count, miss_tokens, miss_slots, block_table, gvas_buffer, addr_buffer,
                                          size_buffer, num_tokens_buffer, block_size, token_size_bytes_k,
                                          token_size_bytes_v, gvas_k_base, gvas_v_base, addr_k_base, addr_v_base,
                                          resident_capacity, num_reqs, topk, max_num_blocks, npuStream);
        return 0;
    };

    at_npu::native::OpCommand::RunOpApiV2("acc_offload_lru_resident_addrs", callback);
}
}
