#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

"""CPU reference and source-contract tests for the A5 SIMT offload kernels."""

from pathlib import Path
import random


def lru_compact(topk, req_id, last_req_id, stable_prefix_len, slot_to_token, lru_slots, max_token):
    """Compatibility oracle shared by the CPU and AIV implementations."""
    capacity = len(slot_to_token)
    if last_req_id != req_id:
        slot_to_token[:] = [-1] * capacity
        lru_slots[:] = list(range(capacity))
        last_req_id = req_id

    stable_prefix_len = min(max(stable_prefix_len, 0), max_token)
    for slot, token in enumerate(slot_to_token):
        if 0 <= token < max_token and token >= stable_prefix_len:
            slot_to_token[slot] = -1

    # The production CPU/AIV path records the first Top-K position.  If a
    # corrupted resident state contains duplicate tokens, old LRU order makes
    # the last matching slot win at that first position.
    token_positions = {}
    for pos, token in enumerate(topk):
        if 0 <= token < max_token and token not in token_positions:
            token_positions[token] = pos

    current_slots = [-1] * len(topk)
    hit_slots = []
    evictable_slots = []
    for slot in lru_slots:
        if not 0 <= slot < capacity:
            continue
        token = slot_to_token[slot]
        if token in token_positions:
            current_slots[token_positions[token]] = slot
            hit_slots.append(slot)
        else:
            evictable_slots.append(slot)

    misses = [
        (token, pos)
        for pos, token in enumerate(topk)
        if 0 <= token < max_token and current_slots[pos] < 0
    ]

    miss_tokens = []
    miss_slots = []
    for token, pos in misses[:len(evictable_slots)]:
        chosen = evictable_slots[len(miss_slots)]
        slot_to_token[chosen] = token
        current_slots[pos] = chosen
        miss_tokens.append(token)
        miss_slots.append(chosen)
    lru_slots[:] = evictable_slots[len(miss_slots):] + miss_slots + hit_slots
    return {
        "last_req_id": last_req_id,
        "current_slots": current_slots,
        "miss_count": len(miss_tokens),
        "miss_tokens": miss_tokens,
        "miss_slots": miss_slots,
        "slot_to_token": slot_to_token,
        "lru_slots": lru_slots,
    }


def phased_lru_compact_model(
    topk, req_id, last_req_id, stable_prefix_len, slot_to_token, lru_slots, max_token
):
    """CPU model of the production phased SIMT plan/assign/rebuild flow."""
    capacity = len(slot_to_token)
    if last_req_id != req_id:
        slot_to_token[:] = [-1] * capacity
        lru_slots[:] = list(range(capacity))
        last_req_id = req_id

    stable_prefix_len = min(max(stable_prefix_len, 0), max_token)
    current_slots = [-1] * len(topk)
    miss_tokens = [-1] * len(topk)
    miss_slots = [-1] * len(topk)
    for slot, token in enumerate(slot_to_token):
        if 0 <= token < max_token and token >= stable_prefix_len:
            slot_to_token[slot] = -1

    token_position = {}
    for pos, token in enumerate(topk):
        if 0 <= token < max_token and token not in token_position:
            token_position[token] = pos

    encoded_lru = []
    for slot in lru_slots:
        if not 0 <= slot < capacity:
            encoded_lru.append(-1)
            continue
        token = slot_to_token[slot]
        if token in token_position:
            current_slots[token_position[token]] = slot
            encoded_lru.append(-slot - 2)
        else:
            encoded_lru.append(slot)

    evictable = []
    hits = []
    for encoded in encoded_lru:
        if encoded <= -2:
            hits.append(-encoded - 2)
        elif encoded >= 0:
            evictable.append(encoded)

    miss_positions = []
    local_miss_count = 0
    for pos, token in enumerate(topk):
        if 0 <= token < max_token and current_slots[pos] < 0:
            miss_tokens[local_miss_count] = token
            miss_positions.append(pos)
            local_miss_count += 1

    assign_count = min(local_miss_count, len(evictable))
    for miss_idx in range(assign_count):
        slot = evictable[miss_idx]
        token = miss_tokens[miss_idx]
        pos = miss_positions[miss_idx]
        slot_to_token[slot] = token
        current_slots[pos] = slot
        miss_slots[miss_idx] = slot
    lru_slots[:] = evictable[assign_count:] + miss_slots[:assign_count] + hits
    return {
        "last_req_id": last_req_id,
        "current_slots": current_slots,
        "miss_count": assign_count,
        "miss_tokens": miss_tokens[:assign_count],
        "miss_slots": miss_slots[:assign_count],
        "slot_to_token": slot_to_token,
        "lru_slots": lru_slots,
    }


def tiled_parallel_lru_compact_model(
    topk, req_id, last_req_id, stable_prefix_len, slot_to_token, lru_slots,
    max_token, tile_size=128,
):
    """CPU model of the deterministic tiled parallel Plan V1."""
    capacity = len(slot_to_token)
    if last_req_id != req_id:
        slot_to_token[:] = [-1] * capacity
        lru_slots[:] = list(range(capacity))
        last_req_id = req_id

    stable_prefix_len = min(max(stable_prefix_len, 0), max_token)
    current_slots = [-1] * len(topk)
    miss_tokens = [-1] * len(topk)
    miss_slots = [-1] * len(topk)
    for slot, token in enumerate(slot_to_token):
        if 0 <= token < max_token and token >= stable_prefix_len:
            slot_to_token[slot] = -1

    token_position = {}
    for pos, token in enumerate(topk):
        if 0 <= token < max_token and token not in token_position:
            token_position[token] = pos

    encoded_lru = [-1] * capacity
    for tile in range(0, capacity, tile_size):
        tile_end = min(tile + tile_size, capacity)
        for order in range(tile, tile_end):
            slot = lru_slots[order]
            if not 0 <= slot < capacity:
                continue
            token = slot_to_token[slot]
            encoded_lru[order] = -slot - 2 if token in token_position else slot

        # Only the tile's last matching resident writes. Later tiles execute
        # in order and overwrite it, reproducing the serial last winner.
        for order in range(tile, tile_end):
            encoded = encoded_lru[order]
            if encoded > -2:
                continue
            slot = -encoded - 2
            token = slot_to_token[slot]
            if not any(
                encoded_lru[later] <= -2
                and slot_to_token[-encoded_lru[later] - 2] == token
                for later in range(order + 1, tile_end)
            ):
                current_slots[token_position[token]] = slot

    evictable = []
    hits = []
    for tile in range(0, capacity, tile_size):
        tile_values = encoded_lru[tile:min(tile + tile_size, capacity)]
        evictable.extend(value for value in tile_values if value >= 0)
        hits.extend(-value - 2 for value in tile_values if value <= -2)

    miss_positions = []
    for tile in range(0, len(topk), tile_size):
        tile_end = min(tile + tile_size, len(topk))
        for pos in range(tile, tile_end):
            token = topk[pos]
            if 0 <= token < max_token and current_slots[pos] < 0:
                output = len(miss_positions)
                miss_tokens[output] = token
                miss_positions.append(pos)

    assign_count = min(len(miss_positions), len(evictable))
    for miss_idx in range(assign_count):
        slot = evictable[miss_idx]
        token = miss_tokens[miss_idx]
        pos = miss_positions[miss_idx]
        slot_to_token[slot] = token
        current_slots[pos] = slot
        miss_slots[miss_idx] = slot
    lru_slots[:] = evictable[assign_count:] + miss_slots[:assign_count] + hits
    return {
        "last_req_id": last_req_id,
        "current_slots": current_slots,
        "miss_count": assign_count,
        "miss_tokens": miss_tokens[:assign_count],
        "miss_slots": miss_slots[:assign_count],
        "slot_to_token": slot_to_token,
        "lru_slots": lru_slots,
    }


def fused_v3_atomic_owner_model(
    topk, req_id, last_req_id, stable_prefix_len, slot_to_token, lru_slots,
    max_token,
):
    """CPU oracle for V3's associative first/last ownership maps."""
    capacity = len(slot_to_token)
    if last_req_id != req_id:
        return fused_v2_reset_fast_path_model(topk, req_id, capacity, max_token)

    stable_prefix_len = min(max(stable_prefix_len, 0), max_token)
    current_slots = [-1] * len(topk)
    miss_tokens = [-1] * len(topk)
    miss_slots = [-1] * len(topk)
    for slot, token in enumerate(slot_to_token):
        if 0 <= token < max_token and token >= stable_prefix_len:
            slot_to_token[slot] = -1

    # atomicMin/atomicMax are modeled as mathematical min/max so scheduling
    # cannot influence first Top-K or last old-LRU ownership.
    first_pos = [len(topk)] * max_token
    for pos, token in enumerate(topk):
        if 0 <= token < max_token:
            first_pos[token] = min(first_pos[token], pos)

    encoded_lru = [-1] * capacity
    last_order = [-1] * max_token
    for order, slot in enumerate(lru_slots):
        if not 0 <= slot < capacity:
            continue
        token = slot_to_token[slot]
        if 0 <= token < max_token and first_pos[token] < len(topk):
            encoded_lru[order] = -slot - 2
            last_order[token] = max(last_order[token], order)
        else:
            encoded_lru[order] = slot
    for order, encoded in enumerate(encoded_lru):
        if encoded <= -2:
            slot = -encoded - 2
            token = slot_to_token[slot]
            if last_order[token] == order:
                current_slots[first_pos[token]] = slot

    evictable = [value for value in encoded_lru if value >= 0]
    hits = [-value - 2 for value in encoded_lru if value <= -2]
    misses = [
        (token, pos) for pos, token in enumerate(topk)
        if 0 <= token < max_token and current_slots[pos] < 0
    ]
    assign_count = min(len(misses), len(evictable))
    for miss_index, (token, pos) in enumerate(misses[:assign_count]):
        slot = evictable[miss_index]
        slot_to_token[slot] = token
        current_slots[pos] = slot
        miss_tokens[miss_index] = token
        miss_slots[miss_index] = slot
    lru_slots[:] = evictable[assign_count:] + miss_slots[:assign_count] + hits
    return {
        "last_req_id": req_id,
        "current_slots": current_slots,
        "miss_count": assign_count,
        "miss_tokens": miss_tokens[:assign_count],
        "miss_slots": miss_slots[:assign_count],
        "slot_to_token": slot_to_token,
        "lru_slots": lru_slots,
    }


def fused_v2_reset_fast_path_model(topk, req_id, capacity, max_token):
    """Reference for the V2 new-request identity-LRU specialization."""
    current_slots = [-1] * len(topk)
    miss_tokens = [-1] * len(topk)
    miss_slots = [-1] * len(topk)
    slot_to_token = [-1] * capacity
    valid_positions = [
        pos for pos, token in enumerate(topk) if 0 <= token < max_token
    ]
    assign_count = min(len(valid_positions), capacity)
    for rank, pos in enumerate(valid_positions[:assign_count]):
        token = topk[pos]
        current_slots[pos] = rank
        miss_tokens[rank] = token
        miss_slots[rank] = rank
        slot_to_token[rank] = token
    lru_slots = list(range(assign_count, capacity)) + list(range(assign_count))
    return {
        "last_req_id": req_id,
        "current_slots": current_slots,
        "miss_count": assign_count,
        "miss_tokens": miss_tokens[:assign_count],
        "miss_slots": miss_slots[:assign_count],
        "slot_to_token": slot_to_token,
        "lru_slots": lru_slots,
    }


def warp_pair_prefix_model(evict_flags, hit_flags, warp_size=32):
    """Model the V2 warp-local inclusive ranks and warp-count prefix."""
    assert len(evict_flags) == len(hit_flags)
    assert len(evict_flags) % warp_size == 0
    evict_result = []
    hit_result = []
    evict_base = 0
    hit_base = 0
    for start in range(0, len(evict_flags), warp_size):
        local_evict = 0
        local_hit = 0
        for lane in range(warp_size):
            local_evict += evict_flags[start + lane]
            local_hit += hit_flags[start + lane]
            evict_result.append(evict_base + local_evict)
            hit_result.append(hit_base + local_hit)
        evict_base += local_evict
        hit_base += local_hit
    return evict_result, hit_result


def test_fused_v2_reset_fast_path_preserves_duplicate_and_invalid_semantics():
    rng = random.Random(20260811)
    cases = [
        [4, 4, -1, 8, 4096, 4],
        [-1, 4096, 4097, -2],
        list(range(32)),
    ]
    cases.extend(
        [rng.randrange(-2, 66) for _ in range(64)] for _ in range(20)
    )
    for topk in cases:
        capacity = max(1, len(topk) + 3)
        max_token = 64
        expected = lru_compact(
            topk.copy(), 19, -1, max_token,
            [-1] * capacity, list(range(capacity)), max_token,
        )
        actual = fused_v2_reset_fast_path_model(
            topk.copy(), 19, capacity, max_token
        )
        assert actual == expected


def test_fused_v2_warp_prefix_matches_stable_inclusive_scan():
    rng = random.Random(20260811)
    for _ in range(50):
        evict = [rng.randrange(2) for _ in range(1024)]
        hit = [rng.randrange(2) for _ in range(1024)]
        evict_result, hit_result = warp_pair_prefix_model(evict, hit)
        expected_evict = []
        expected_hit = []
        evict_total = 0
        hit_total = 0
        for evict_flag, hit_flag in zip(evict, hit):
            evict_total += evict_flag
            hit_total += hit_flag
            expected_evict.append(evict_total)
            expected_hit.append(hit_total)
        assert evict_result == expected_evict
        assert hit_result == expected_hit


def compute_addrs(miss_count, miss_tokens, miss_slots, block_table, block_size, token_size_k, token_size_v,
                  gvas_k_base, gvas_v_base, addr_k_base, addr_v_base, capacity):
    """Reference for the packed [all K][all V] descriptor layout."""
    valid = []
    topk = len(miss_tokens[0]) if miss_tokens else 0
    max_blocks = len(block_table[0]) if block_table else 0
    for req, raw_count in enumerate(miss_count):
        for idx in range(max(0, min(raw_count, topk))):
            token = miss_tokens[req][idx]
            slot = miss_slots[req][idx]
            if token < 0 or slot < 0 or slot >= capacity or block_size <= 0:
                continue
            block_id, offset = divmod(token, block_size)
            if block_id >= max_blocks or block_table[req][block_id] < 0:
                continue
            valid.append((req, token, slot, block_table[req][block_id], offset))

    src_k, src_v, dst_k, dst_v, size_k, size_v = [], [], [], [], [], []
    for req, _token, slot, physical_block, offset in valid:
        src_k.append(gvas_k_base + physical_block * block_size * token_size_k + offset * token_size_k)
        src_v.append(gvas_v_base + physical_block * block_size * token_size_v + offset * token_size_v)
        dst_k.append(addr_k_base + (req * capacity + slot) * token_size_k)
        dst_v.append(addr_v_base + (req * capacity + slot) * token_size_v)
        size_k.append(token_size_k)
        size_v.append(token_size_v)
    return src_k + src_v, dst_k + dst_v, size_k + size_v, len(valid) * 2


def parallel_two_tile_compute_addrs(
        miss_count, miss_tokens, miss_slots, block_table, block_size,
        token_size_k, token_size_v, gvas_k_base, gvas_v_base,
        addr_k_base, addr_v_base, capacity, threads=1024):
    """CPU model of Parallel V1: load once, two stable tile scans, publish.

    The model intentionally supports only one row and at most two 1024-item
    tiles, exactly matching the experimental shape gate.  Keeping both tiles'
    metadata until ``total_valid`` is known pins the ``[all K][all V]`` ABI.
    """
    assert len(miss_count) == 1
    assert len(miss_tokens) == len(miss_slots) == len(block_table) == 1
    topk = len(miss_tokens[0])
    assert topk <= 2 * threads
    count = max(0, min(miss_count[0], topk))
    max_blocks = len(block_table[0])
    metadata = []
    for index in range(2 * threads):
        valid = False
        item = None
        if index < count and block_size > 0:
            token = miss_tokens[0][index]
            slot = miss_slots[0][index]
            if 0 <= slot < capacity and token >= 0:
                block_id, offset = divmod(token, block_size)
                if 0 <= block_id < max_blocks:
                    physical_block = block_table[0][block_id]
                    if physical_block >= 0:
                        valid = True
                        item = (slot, physical_block, offset)
        metadata.append((valid, item))

    flags0 = [int(metadata[index][0]) for index in range(threads)]
    flags1 = [int(metadata[threads + index][0]) for index in range(threads)]
    inclusive0, _ = warp_pair_prefix_model(flags0, [0] * threads)
    inclusive1, _ = warp_pair_prefix_model(flags1, [0] * threads)
    total0 = inclusive0[-1]
    total1 = inclusive1[-1]
    total_valid = total0 + total1

    packed = [None] * total_valid
    for lane in range(threads):
        if flags0[lane]:
            packed[inclusive0[lane] - 1] = metadata[lane][1]
        if flags1[lane]:
            packed[total0 + inclusive1[lane] - 1] = metadata[threads + lane][1]

    src_k, src_v, dst_k, dst_v = [], [], [], []
    for slot, physical_block, offset in packed:
        src_k.append(
            gvas_k_base + physical_block * block_size * token_size_k
            + offset * token_size_k
        )
        src_v.append(
            gvas_v_base + physical_block * block_size * token_size_v
            + offset * token_size_v
        )
        dst_k.append(addr_k_base + slot * token_size_k)
        dst_v.append(addr_v_base + slot * token_size_v)
    return (
        src_k + src_v,
        dst_k + dst_v,
        [token_size_k] * total_valid + [token_size_v] * total_valid,
        total_valid * 2,
    )


def sparse_copy(memory, src_ptrs, dst_ptrs, lengths):
    for src, dst, length in zip(src_ptrs, dst_ptrs, lengths):
        memory[dst:dst + length] = memory[src:src + length]


def legacy_lru_compact(topk, stable_prefix_len, slot_to_token, lru_slots, max_token):
    """Behavioral model of the original AIV kernel for unique valid top-k."""
    current = [-1] * len(topk)
    hits, evictable = [], []
    position = {token: pos for pos, token in enumerate(topk)}
    for slot in lru_slots:
        token = slot_to_token[slot]
        if 0 <= token < max_token and token >= stable_prefix_len:
            slot_to_token[slot] = -1
            token = -1
        if token in position:
            current[position[token]] = slot
            hits.append(slot)
        else:
            evictable.append(slot)
    misses = [(token, pos) for pos, token in enumerate(topk) if current[pos] < 0]
    assign_count = min(len(misses), len(evictable))
    miss_tokens, miss_slots = [], []
    for idx in range(assign_count):
        token, pos = misses[idx]
        slot = evictable[idx]
        slot_to_token[slot] = token
        current[pos] = slot
        miss_tokens.append(token)
        miss_slots.append(slot)
    lru_slots[:] = evictable[assign_count:] + miss_slots + hits
    return current, miss_tokens, miss_slots, slot_to_token, lru_slots


def test_lru_hit_miss_and_recency_update():
    result = lru_compact(
        topk=[3, 6, 1], req_id=10, last_req_id=10, stable_prefix_len=100,
        slot_to_token=[1, 3, 5, -1], lru_slots=[0, 1, 2, 3], max_token=128,
    )
    assert result["current_slots"] == [1, 2, 0]
    assert result["miss_tokens"] == [6]
    assert result["miss_slots"] == [2]
    assert result["slot_to_token"] == [1, 3, 6, -1]
    assert result["lru_slots"] == [3, 2, 0, 1]


def test_lru_reset_stable_prefix_and_duplicate_topk():
    reset = lru_compact(
        topk=[4, 4], req_id=20, last_req_id=19, stable_prefix_len=8,
        slot_to_token=[1, 4], lru_slots=[0, 1], max_token=32,
    )
    assert reset["last_req_id"] == 20
    assert reset["miss_count"] == 2
    assert reset["current_slots"] == [0, 1]
    assert reset["slot_to_token"] == [4, 4]

    invalidated = lru_compact(
        topk=[3, 8], req_id=20, last_req_id=20, stable_prefix_len=8,
        slot_to_token=[3, 8], lru_slots=[0, 1], max_token=32,
    )
    assert invalidated["current_slots"] == [0, 1]
    assert invalidated["miss_tokens"] == [8]


def test_simt_lru_matches_legacy_aiv_semantics_for_unique_topk():
    rng = random.Random(20260805)
    for _ in range(200):
        capacity, max_token = 8, 32
        resident = rng.sample(range(max_token), capacity)
        # Include empty slots in some cases while keeping resident tokens unique.
        for slot in rng.sample(range(capacity), rng.randrange(4)):
            resident[slot] = -1
        lru = list(range(capacity))
        rng.shuffle(lru)
        topk = rng.sample(range(max_token), 6)
        stable_prefix = rng.randrange(max_token + 1)

        expected = legacy_lru_compact(
            topk, stable_prefix, resident.copy(), lru.copy(), max_token)
        actual = lru_compact(
            topk, req_id=1, last_req_id=1, stable_prefix_len=stable_prefix,
            slot_to_token=resident.copy(), lru_slots=lru.copy(), max_token=max_token,
        )
        assert actual["current_slots"] == expected[0]
        assert actual["miss_tokens"] == expected[1]
        assert actual["miss_slots"] == expected[2]
        assert actual["slot_to_token"] == expected[3]
        assert actual["lru_slots"] == expected[4]


def test_phased_simt_matches_cpu_aiv_compat_semantics_with_duplicates():
    rng = random.Random(20260806)
    for _ in range(10_000):
        capacity, max_token = 8, 32
        resident = [rng.randrange(-1, max_token) for _ in range(capacity)]
        lru = list(range(capacity))
        rng.shuffle(lru)
        topk = [rng.randrange(-1, max_token + 1) for _ in range(6)]
        req_id = rng.randrange(4)
        last_req_id = rng.randrange(4)
        stable_prefix = rng.randrange(-2, max_token + 3)

        expected = lru_compact(
            topk,
            req_id,
            last_req_id,
            stable_prefix,
            resident.copy(),
            lru.copy(),
            max_token,
        )
        actual = phased_lru_compact_model(
            topk,
            req_id,
            last_req_id,
            stable_prefix,
            resident.copy(),
            lru.copy(),
            max_token,
        )
        assert actual == expected
        parallel = tiled_parallel_lru_compact_model(
            topk,
            req_id,
            last_req_id,
            stable_prefix,
            resident.copy(),
            lru.copy(),
            max_token,
            tile_size=4,
        )
        assert parallel == expected


def test_parallel_thread_sweep_preserves_cross_tile_semantics():
    """Every production tile width must preserve the same ordered state."""
    topk_size = 2048
    capacity = max_token = 4096
    for threads in (64, 128, 256, 512, 1024):
        resident = [-1] * capacity
        lru = list(range(capacity))
        duplicate_token = 17
        # Put equal resident tokens immediately across this specialization's
        # tile boundary. The later old-LRU entry must win for every width.
        first_slot = threads - 1
        second_slot = threads
        resident[first_slot] = duplicate_token
        resident[second_slot] = duplicate_token
        resident[threads + 3] = 21
        resident[threads + 4] = 4000  # invalidated by stable prefix
        lru[threads * 2] = -9  # invalid old-LRU entry
        topk = [duplicate_token, duplicate_token, 21, -1, max_token]
        topk.extend(range(100, 100 + topk_size - len(topk)))

        expected = lru_compact(
            topk,
            req_id=55,
            last_req_id=55,
            stable_prefix_len=3500,
            slot_to_token=resident.copy(),
            lru_slots=lru.copy(),
            max_token=max_token,
        )
        actual = tiled_parallel_lru_compact_model(
            topk,
            req_id=55,
            last_req_id=55,
            stable_prefix_len=3500,
            slot_to_token=resident.copy(),
            lru_slots=lru.copy(),
            max_token=max_token,
            tile_size=threads,
        )
        assert actual == expected
        assert actual["current_slots"][0] == second_slot


def test_fused_v3_atomic_first_last_maps_match_compatibility_oracle():
    """Parallel min/max ownership preserves first-wins and last-wins."""
    rng = random.Random(20260811)
    explicit = [
        # duplicate Top-K at both ends and duplicate residents far apart
        ([4, 7, 4, -1, 32, 4], [4, 7, 4, -1, -1, 4], [0, 1, 2, 3, 4, 5]),
        ([3, 3, 3, 3, 3, 3], [3, -1, 3, -1, 3, -1], [5, 0, 4, 1, 3, 2]),
    ]
    cases = list(explicit)
    for _ in range(5000):
        capacity, max_token, topk_size = 16, 32, 12
        topk = [rng.randrange(-2, max_token + 2) for _ in range(topk_size)]
        resident = [rng.randrange(-1, max_token) for _ in range(capacity)]
        lru = list(range(capacity))
        rng.shuffle(lru)
        if rng.randrange(8) == 0:
            lru[rng.randrange(capacity)] = -7
        cases.append((topk, resident, lru))

    for topk, resident, lru in cases:
        max_token = 32
        expected = lru_compact(
            topk, 9, 9, 24, resident.copy(), lru.copy(), max_token
        )
        actual = fused_v3_atomic_owner_model(
            topk, 9, 9, 24, resident.copy(), lru.copy(), max_token
        )
        assert actual == expected


def test_address_generation_is_packed_and_filters_invalid_descriptors():
    src, dst, sizes, count = compute_addrs(
        miss_count=[2, 2], miss_tokens=[[5, -1], [3, 20]], miss_slots=[[2, 0], [1, 3]],
        block_table=[[4, 7, 0, 0], [11, 12, 13, 14]], block_size=4,
        token_size_k=8, token_size_v=16, gvas_k_base=1000, gvas_v_base=5000,
        addr_k_base=10000, addr_v_base=20000, capacity=4,
    )
    # Valid descriptors are req0/token5 and req1/token3. req0/-1 and
    # req1/token20 (block id out of range) are excluded.
    assert src == [1000 + 7 * 32 + 8, 1000 + 11 * 32 + 24,
                   5000 + 7 * 64 + 16, 5000 + 11 * 64 + 48]
    assert dst == [10000 + 2 * 8, 10000 + 5 * 8,
                   20000 + 2 * 16, 20000 + 5 * 16]
    assert sizes == [8, 8, 16, 16]
    assert count == 4


def test_parallel_two_tile_address_generation_matches_serial_reference():
    """Parallel V1 preserves stable filtering at warp and tile boundaries."""
    rng = random.Random(20260812)
    boundary_counts = (
        0, 1, 31, 32, 33, 511, 512, 513, 1023, 1024, 1025,
        1536, 2047, 2048,
    )
    for count in boundary_counts:
        topk = 2048
        tokens = [rng.randrange(-2, 4200) for _ in range(topk)]
        slots = [rng.randrange(-2, 4100) for _ in range(topk)]
        # Pin duplicates and valid/invalid entries around both important cuts.
        for index, token in ((0, 5), (31, 5), (32, 7), (1023, 9),
                             (1024, 9), (2047, 11)):
            tokens[index] = token
            slots[index] = index % 4096
        table = list(range(33))
        rng.shuffle(table)
        table[3] = -1
        kwargs = dict(
            miss_count=[count], miss_tokens=[tokens], miss_slots=[slots],
            block_table=[table], block_size=128, token_size_k=1024,
            token_size_v=128, gvas_k_base=100000, gvas_v_base=200000,
            addr_k_base=300000, addr_v_base=400000, capacity=4096,
        )
        expected = compute_addrs(**kwargs)
        actual = parallel_two_tile_compute_addrs(**kwargs)
        assert actual == expected


def test_sparse_kv_three_operator_reference_chain():
    """The real LRU outputs feed packed K/V descriptors and paired copies."""
    topk = [4, 4, -1, 7]
    capacity = max_token = 8
    result = lru_compact(
        topk=topk,
        req_id=31,
        last_req_id=-1,
        stable_prefix_len=max_token,
        slot_to_token=[-1] * capacity,
        lru_slots=list(range(capacity)),
        max_token=max_token,
    )
    assert result["miss_tokens"] == [4, 4, 7]
    assert result["miss_slots"] == [0, 1, 2]

    token_size_k, token_size_v = 4, 6
    src_k_base, src_v_base = 0, 64
    dst_k_base, dst_v_base = 128, 192
    memory = bytearray([0xD3] * 256)
    for token in range(max_token):
        for byte in range(token_size_k):
            memory[src_k_base + token * token_size_k + byte] = (
                token * 17 + byte * 3 + 11
            ) % 251
        for byte in range(token_size_v):
            memory[src_v_base + token * token_size_v + byte] = (
                token * 29 + byte * 5 + 97
            ) % 251

    src, dst, sizes, task_count = compute_addrs(
        miss_count=[result["miss_count"]],
        miss_tokens=[result["miss_tokens"] + [-1]],
        miss_slots=[result["miss_slots"] + [-1]],
        block_table=[list(range(4))],
        block_size=2,
        token_size_k=token_size_k,
        token_size_v=token_size_v,
        gvas_k_base=src_k_base,
        gvas_v_base=src_v_base,
        addr_k_base=dst_k_base,
        addr_v_base=dst_v_base,
        capacity=capacity,
    )
    assert task_count == 2 * result["miss_count"]
    assert task_count % 2 == 0
    sparse_copy(memory, src, dst, sizes)

    for token, slot in zip(result["miss_tokens"], result["miss_slots"]):
        actual_k = memory[
            dst_k_base + slot * token_size_k:dst_k_base + (slot + 1) * token_size_k
        ]
        expected_k = memory[
            src_k_base + token * token_size_k:src_k_base + (token + 1) * token_size_k
        ]
        actual_v = memory[
            dst_v_base + slot * token_size_v:dst_v_base + (slot + 1) * token_size_v
        ]
        expected_v = memory[
            src_v_base + token * token_size_v:src_v_base + (token + 1) * token_size_v
        ]
        assert actual_k == expected_k
        assert actual_v == expected_v


def test_sparse_copy_paired_task_contract_and_unaligned_ranges():
    """SparseCopy consumes [all K][all V], so its task count is always 2N."""
    memory = bytearray(range(80))
    expected = bytearray(memory)
    expected[32:37] = expected[1:6]
    expected[40:48] = expected[8:16]
    expected[50:53] = expected[20:23]
    expected[60:67] = expected[24:31]
    src_ptrs = [1, 8, 20, 24]
    dst_ptrs = [32, 40, 50, 60]
    lengths = [5, 8, 3, 7]
    assert len(src_ptrs) % 2 == 0
    sparse_copy(memory, src_ptrs, dst_ptrs, lengths)
    assert memory == expected


def test_production_shape_oracle_is_linear_and_deterministic():
    topk = list(range(2048))
    capacity = max_token = 4096
    expected_lru = list(range(2048, capacity)) + list(range(2048))

    baseline = None
    for _ in range(100):
        result = lru_compact(
            topk=topk,
            req_id=7,
            last_req_id=-1,
            stable_prefix_len=max_token,
            slot_to_token=[-1] * capacity,
            lru_slots=list(range(capacity)),
            max_token=max_token,
        )
        snapshot = (
            tuple(result["current_slots"]),
            result["miss_count"],
            tuple(result["miss_tokens"]),
            tuple(result["miss_slots"]),
            tuple(result["slot_to_token"]),
            tuple(result["lru_slots"]),
        )
        if baseline is None:
            baseline = snapshot
        assert snapshot == baseline

    assert baseline[0] == tuple(topk)
    assert baseline[1] == 2048
    assert baseline[2] == tuple(topk)
    assert baseline[3] == tuple(topk)
    assert baseline[4] == tuple(topk + [-1] * 2048)
    assert baseline[5] == tuple(expected_lru)


def test_production_simt_source_contract():
    repo = Path(__file__).resolve().parents[3]
    source = (repo / "src/acc_offload/csrc/operators/acc_offload_lru_compact_simt.cpp").read_text(
        encoding="utf-8"
    )
    production = source.split("// Legacy colleague implementation", maxsplit=1)[0]
    for symbol in (
        "OffloadLruCompactResetPhasedSimtOps",
        "OffloadLruCompactPreparePhasedSimtOps",
        "OffloadLruCompactSimtOps",
        "OffloadLruCompactAssignPhasedSimtOps",
        "OffloadLruCompactRebuildPhasedSimtOps",
    ):
        assert symbol in production
    assert "OffloadLruCompactLegacySimtOps" in source
    assert "OffloadOpsLruCompactLegacy" in source
    assert "[SIMT_LRU_FALLBACK]" in source
    assert "topk <= max_token - 2" in source
    assert "LRU_COMPACT_MAX_THREADS_PER_BLOCK" in source
    assert "for (int64_t prior" not in production
    assert "for (int64_t pos = 0; pos < topk; ++pos)" in production
    assert "for (int64_t order = 0; order < capacity; ++order)" in production


def test_mixed_ub_plan_source_contract():
    repo = Path(__file__).resolve().parents[3]
    operators = repo / "src/acc_offload/csrc/operators"
    mixed = (operators / "acc_offload_lru_compact_mixed_ub.cpp").read_text(
        encoding="utf-8"
    )
    mixed_header = (operators / "acc_offload_lru_compact_mixed_ub.h").read_text(
        encoding="utf-8"
    )
    host = (repo / "src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp").read_text(
        encoding="utf-8"
    )
    simt = (operators / "acc_offload_lru_compact_simt.cpp").read_text(encoding="utf-8")

    assert 'extern "C" __global__ __vector__ void OffloadLruCompactPlanMixedUbKernel' in mixed
    assert "__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_MIXED_SIMT_THREADS)" in mixed
    assert "if (blockIdx.x != 0 || threadIdx.x != 0)" in mixed
    assert "HardEvent::MTE2_V" in mixed
    assert "HardEvent::V_MTE3" not in mixed
    assert "AscendC::DataSyncBarrier<" not in mixed
    assert "AscendC::InitSocState();" in mixed
    assert "constexpr event_t MTE2_V_EVENT = static_cast<event_t>(0);" in mixed
    assert "AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);" in mixed
    assert "AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);" in mixed
    assert "LRU_MIXED_UB_PAYLOAD_BYTES == 88U * 1024U" in mixed
    assert "extern __ubuf__ int32_t workspace[]" in mixed
    assert "<<<1, LRU_MIXED_UB_PAYLOAD_BYTES, stream>>>" in mixed
    assert "TQue<" not in mixed
    assert "TBuf<" not in mixed
    assert "TPipe" not in mixed
    assert "InitBuffer(" not in mixed
    assert "LocalMemAllocator" not in mixed
    assert "GetTPipePtr" not in mixed
    assert "FetchEventID" not in mixed
    assert "copy_gm_to_ubuf(" in mixed
    assert "copy_ubuf_to_gm(" not in mixed
    assert "asc_copy_ub2gm" not in mixed
    assert "workspace + CURRENT_SLOTS_OFFSET" in mixed
    assert "currentSlotsOut[pos] = slot;" in mixed
    assert "tokenMarkOut[output] = slot;" in mixed
    assert "tokenMarkOut[evictableCount] = encoded;" in mixed
    assert "missTokensOut[localMissCount] = token;" in mixed
    assert "tokenPosOut[localMissCount] = static_cast<int32_t>(pos);" in mixed
    assert "*missCountOut = assignCount;" in mixed
    assert "*epochOut = currentEpoch;" in mixed
    assert "tokenPosOut[LRU_MIXED_MAX_TOKEN - 2] = evictableCount;" in mixed
    assert "tokenPosOut[LRU_MIXED_MAX_TOKEN - 1] = hitCount;" in mixed
    assert "auto *markBytes = reinterpret_cast<uint8_t *>(markRow);" in mixed
    assert "auto *posBytes = reinterpret_cast<uint8_t *>(posRow);" in mixed
    assert "auto *epochBytes = reinterpret_cast<uint8_t *>(epoch);" in mixed
    assert "reinterpret_cast<GM_ADDR>(markRow)" not in mixed
    assert "reinterpret_cast<GM_ADDR>(posRow)" not in mixed
    assert "reinterpret_cast<GM_ADDR>(epoch)" not in mixed
    assert "markBytes, posBytes, epochBytes, row" in mixed
    assert "NEEDS_SERVER_CONFIRMATION" in mixed
    parallel = mixed.split(
        "LruCompactPlanUbParallelBody(", maxsplit=1
    )[1].split("__aicore__ inline void CopyGmToUb", maxsplit=1)[0]
    assert "template <uint32_t THREADS>" in mixed
    assert "InclusiveScanPair" in mixed
    assert (
        "__simt_callee__ __aicore__ inline void InclusiveScanPair(" in mixed
    )
    assert "__simt_callee__ __aicore__ inline void LruCompactPlanUbParallelBody(" in mixed
    for threads in (64, 128, 256, 512, 1024):
        assert (
            f"DEFINE_LRU_COMPACT_PARALLEL_VF(LruCompactPlanUbParallelVf{threads}, "
            f"{threads})" in mixed
        )
        assert f"case {threads}:" in mixed
        assert f"dim3({threads})" in mixed
        assert f"ParallelUbLayout<{threads}>::DYNAMIC_UB_BYTES" in mixed
    assert "asc_syncthreads();" in parallel
    assert "SCAN_RESULT_IN_B = THREADS == 128U || THREADS == 512U" in mixed
    assert "scanEvictResult[thread] - evictFlag" in parallel
    assert "REQUIRED_SCRATCH_BYTES" in mixed
    assert "CONTROL_ELEMENTS_ALIGNED = 8" in mixed
    for scratch, dynamic in (
        ("ParallelUbLayout<64>::SCRATCH_BYTES == 4096U", "DYNAMIC_UB_BYTES == 94208U"),
        ("ParallelUbLayout<128>::SCRATCH_BYTES == 4096U", "DYNAMIC_UB_BYTES == 94208U"),
        ("ParallelUbLayout<256>::SCRATCH_BYTES == 4128U", "DYNAMIC_UB_BYTES == 94240U"),
        ("ParallelUbLayout<512>::SCRATCH_BYTES == 8224U", "DYNAMIC_UB_BYTES == 98336U"),
        ("ParallelUbLayout<1024>::SCRATCH_BYTES == 16416U", "DYNAMIC_UB_BYTES == 106528U"),
    ):
        assert scratch in mixed
        assert dynamic in mixed
    assert "tile += THREADS" in parallel
    assert "offset < THREADS" in mixed
    assert "isLastMatchingHitInTile" in parallel
    assert "LRU_MIXED_MAX_TOKEN - 1 - hitBase - hitRank" in parallel
    assert "tokenMark[output] = slot;" in parallel
    assert "currentSlotsOut[pos] = slot;" in parallel
    assert "tokenMarkOut[output] = encoded;" in parallel
    assert "tokenMarkOut[output] = slot;" in parallel
    assert "missTokensOut[output] = token;" in parallel
    assert "tokenPosOut[output] = static_cast<int32_t>(pos);" in parallel
    assert "tokenMarkOut[index] = tokenMark[index];" not in parallel
    assert "tokenPosOut[index] = tokenPos[index];" not in parallel
    assert "atomic" not in parallel.lower()
    assert "HardEvent::V_MTE3" not in parallel
    assert (
        'extern "C" __global__ __vector__ void '
        "OffloadLruCompactPlanMixedUbParallelKernel" in mixed
    )
    assert "OffloadOpsLruCompactPlanMixedUbParallel" in mixed
    assert "1, dynamicUbBytes, stream" in mixed
    serial_decl = mixed_header.split(
        "void OffloadOpsLruCompactPlanMixedUb(", maxsplit=1
    )[1].split(");", maxsplit=1)[0]
    parallel_decl = mixed_header.split(
        "void OffloadOpsLruCompactPlanMixedUbParallel(", maxsplit=1
    )[1].split(");", maxsplit=1)[0]
    assert "parallel_threads" not in serial_decl
    assert "int32_t parallel_threads" in parallel_decl
    for ordered_loop in (
        "for (uint32_t pos = 0; pos < LRU_MIXED_TOPK; ++pos)",
        "for (uint32_t order = 0; order < LRU_MIXED_CAPACITY; ++order)",
    ):
        assert ordered_loop in mixed

    assert "MF_LRU_COMPACT_PLAN_IMPL" in host
    assert 'std::strcmp(value, "mixed_ub")' in host
    assert 'std::strcmp(value, "mixed_ub_parallel")' in host
    assert "MF_LRU_COMPACT_PARALLEL_THREADS" in host
    assert '"[SIMT_LRU_PLAN] backend=mixed_ub_parallel threads=%d "' in host
    assert "supported=64,128,256,512,1024" in host
    assert "GetLruParallelDynamicUbBytes" in host
    assert "IsMixedUbProductionShape" in host
    assert "OffloadOpsLruCompactBeforeMixedPlan" in host
    assert "OffloadOpsLruCompactPlanMixedUb" in host
    assert "OffloadOpsLruCompactPlanMixedUbParallel" in host
    assert "OffloadOpsLruCompactAfterMixedPlan" in host
    assert "NEEDS_SERVER_CONFIRMATION" in host
    assert "OffloadOpsLruCompactBeforeMixedPlan" in simt
    assert "OffloadOpsLruCompactAfterMixedPlan" in simt

    probe = (repo / "test/simt_probe/mixed_vf_ub_88k_probe.cpp").read_text(
        encoding="utf-8"
    )
    assert "PROBE_UB_BYTES == 88U * 1024U" in probe
    assert 'extern "C" __global__ __vector__ void MixedVfUb88kProbeKernel' in probe
    assert "HardEvent::MTE2_V" in probe
    assert "HardEvent::V_MTE3" in probe
    assert "AscendC::InitSocState();" in probe
    assert "constexpr event_t MTE2_V_EVENT = static_cast<event_t>(0);" in probe
    assert "constexpr event_t V_MTE3_EVENT = static_cast<event_t>(1);" in probe
    assert "AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);" in probe
    assert "AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(MTE2_V_EVENT);" in probe
    assert "AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT);" in probe
    assert "AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_EVENT);" in probe
    assert "TQue" not in probe
    assert "TBuf" not in probe
    assert "TPipe" not in probe
    assert ".InitBuffer(" not in probe
    assert "LocalMemAllocator" not in probe
    assert "GetTPipePtr" not in probe
    assert "FetchEventID" not in probe
    assert "extern __ubuf__ int32_t workspace[]" in probe
    assert "copy_gm_to_ubuf(workspace" in probe
    assert "copy_ubuf_to_gm(" not in probe
    assert '#include "c_api/asc_simd.h"' in probe
    assert "inline void IncrementAllProductionRegions(" in probe
    assert "__ubuf__ int32_t *workspace" in probe
    assert "__gm__ int32_t *output" not in probe.split(
        "inline void IncrementAllProductionRegions(", maxsplit=1
    )[1].split("} // namespace MemFabricProbe", maxsplit=1)[0]
    assert "workspace[TOPK_OFFSET + pos] += 1" in probe
    for region in (
        "SLOT_TO_TOKEN",
        "LRU_SLOTS",
        "CURRENT_SLOTS",
        "MISS_TOKENS",
        "TOKEN_MARK",
        "TOKEN_POS",
    ):
        assert f"workspace[{region}_OFFSET + pos] += 1" in probe
    assert (
        "asc_copy_ub2gm_align(outputPtr, workspace, "
        "MemFabricProbe::PROBE_UB_BYTES)" in probe
    )
    assert "asc_copy_ub2gm_align_sync(" not in probe
    assert "asc_store_l2_cache_mode" not in probe
    assert "asc_sync();" not in probe
    assert "AscendC::PipeBarrier<PIPE_ALL>();" in probe
    assert "<<<1, MemFabricProbe::PROBE_UB_BYTES, stream>>>" in probe
    assert "reinterpret_cast<GM_ADDR>(input)" not in probe
    assert "auto inputBytes = reinterpret_cast<uint8_t *>(input)" in probe


def test_fused_mixed_ub_source_contract():
    """Fused V1 changes phase residency, not the validated Plan algorithm."""
    repo = Path(__file__).resolve().parents[3]
    operators = repo / "src/acc_offload/csrc/operators"
    fused = (operators / "acc_offload_lru_compact_fused_ub.cpp").read_text(
        encoding="utf-8"
    )
    fused_header = (
        operators / "acc_offload_lru_compact_fused_ub.h"
    ).read_text(encoding="utf-8")
    host = (
        repo / "src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp"
    ).read_text(encoding="utf-8")

    assert 'extern "C" __global__ __vector__ void OffloadLruCompactFusedMixedUbKernel' in fused
    assert "__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_FUSED_THREADS)" in fused
    for helper in (
        "InclusiveScanPair1024",
        "FusedResetPrepareUb",
        "FusedPlanUb1024",
        "FusedAssignRebuildUb",
        "PublishFusedStateDirectGm",
    ):
        assert f"__simt_callee__ __aicore__ inline void {helper}(" in fused
    assert "LRU_FUSED_THREADS = 1024" in fused
    assert "GOLDEN_PAYLOAD_BYTES == 88U * 1024U" in fused
    assert "MISS_SLOTS_OFFSET = GOLDEN_PAYLOAD_ELEMENTS" in fused
    assert "FUSED_DYNAMIC_UB_BYTES == 114720U" in fused
    assert "extern __ubuf__ int32_t workspace[]" in fused
    assert "<<<1, FUSED_DYNAMIC_UB_BYTES, stream>>>" in fused
    assert "HardEvent::MTE2_V" in fused
    assert "HardEvent::V_MTE3" not in fused
    assert "copy_gm_to_ubuf(" in fused
    assert "copy_ubuf_to_gm(" not in fused
    assert "asc_copy_ub2gm" not in fused
    assert "TPipe" not in fused
    assert "TBuf<" not in fused
    assert "LocalMemAllocator" not in fused
    assert "atomic" not in fused.lower()
    assert "ballot" not in fused.lower()
    assert "InclusiveScanPair1024(" in fused
    assert "for (uint32_t pos = 0; pos < LRU_FUSED_TOPK; ++pos)" in fused
    assert "isLastMatchingHitInTile" in fused
    assert "*lastReqIdOut = *reqId;" in fused
    assert "*missCountOut = control[CONTROL_MISS_COUNT];" in fused
    assert "*epochOut = control[CONTROL_CURRENT_EPOCH];" in fused
    for output in (
        "slotToTokenOut[index] = slotToToken[index];",
        "lruSlotsOut[index] = lruSlots[index];",
        "currentSlotsOut[index] = currentSlots[index];",
        "missTokensOut[index] = missTokens[index];",
        "missSlotsOut[index] = missSlots[index];",
        "tokenMarkOut[index] = tokenMark[index];",
        "tokenPosOut[index] = tokenPos[index];",
    ):
        assert output in fused
    assert "OffloadOpsLruCompactFusedMixedUb" in fused_header
    assert '#include "acc_offload_lru_compact_fused_ub.h"' in host
    assert "MIXED_UB_FUSED" in host
    assert 'std::strcmp(value, "mixed_ub_fused")' in host
    assert "[SIMT_LRU_FUSED] backend=mixed_ub_fused threads=1024" in host
    fused_dispatch = host.split(
        "if (backend == LruPlanBackend::MIXED_UB_FUSED)", maxsplit=1
    )[1].split("OffloadOpsLruCompactBeforeMixedPlan", maxsplit=1)[0]
    assert "OffloadOpsLruCompactFusedMixedUb(" in fused_dispatch
    assert "continue;" in fused_dispatch


def test_fused_mixed_ub_v2_source_contract():
    """V2 localizes workspace, specializes reset, and isolates warp scan."""
    repo = Path(__file__).resolve().parents[3]
    operators = repo / "src/acc_offload/csrc/operators"
    fused = (
        operators / "acc_offload_lru_compact_fused_ub_v2.cpp"
    ).read_text(encoding="utf-8")
    header = (
        operators / "acc_offload_lru_compact_fused_ub_v2.h"
    ).read_text(encoding="utf-8")
    host = (
        repo / "src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp"
    ).read_text(encoding="utf-8")

    assert "FUSED_V2_DYNAMIC_UB_BYTES == 114720U" in fused
    assert "LRU_FUSED_V2_GM_INPUT_BYTES == 40960U" in fused
    assert "LRU_FUSED_V2_GM_OUTPUT_BYTES == 57360U" in fused
    assert "extern __ubuf__ int32_t workspace[]" in fused
    v2_outer = fused.split(
        'extern "C" __global__ __vector__ void OffloadLruCompactFusedMixedUbV2Kernel',
        maxsplit=1,
    )[1].split(
        'extern "C" __global__ __vector__ void OffloadLruCompactFusedMixedUbV3Kernel',
        maxsplit=1,
    )[0]
    assert v2_outer.count("CopyGmToUb(") == 3
    copy_section = fused.split(
        "// V1 copied seven arrays (88 KiB).", maxsplit=1
    )[1].split("HardEvent::MTE2_V", maxsplit=1)[0]
    for offset in ("TOPK_OFFSET", "SLOT_TO_TOKEN_OFFSET", "LRU_SLOTS_OFFSET"):
        assert f"workspace + {offset}" in copy_section
    for offset in (
        "CURRENT_SLOTS_OFFSET", "MISS_TOKENS_OFFSET", "TOKEN_MARK_OFFSET",
        "TOKEN_POS_OFFSET",
    ):
        assert f"workspace + {offset}" not in copy_section
    assert "(void)tokenMarkWorkspace;" in fused
    assert "(void)tokenPosWorkspace;" in fused
    assert "*epochOut = LRU_FUSED_V2_EPOCH;" in fused
    assert "FusedV2ResetFastPath" in fused
    assert "rank < static_cast<int32_t>(LRU_FUSED_V2_CAPACITY)" in fused
    assert "lruSlots[output] = static_cast<int32_t>(output) < remainingCount" in fused
    assert "FusedV2NormalPlan" in fused
    assert "for (uint32_t pos = 0; pos < LRU_FUSED_V2_TOPK; ++pos)" in fused
    assert "isLastMatchingHitInTile" in fused
    assert "HillisSteeleScanPair1024" in fused
    assert "WarpScanPair1024" in fused
    assert '#include "simt_api/device_warp_functions.h"' in fused
    assert "asc_shfl_up(" in fused
    assert "LRU_FUSED_V2_WARP_SIZE = 32" in fused
    assert "LRU_FUSED_V2_WARP_COUNT == 32U" in fused
    v2_only = fused.split("RecordV3Stage", maxsplit=1)[0]
    assert "HardEvent::V_MTE3" not in v2_only
    assert "asc_atomic_" not in v2_only
    assert "__popc" not in fused
    assert "asc_ballot" not in fused
    assert "OffloadOpsLruCompactFusedMixedUbV2(" in header
    assert "OffloadOpsLruCompactFusedMixedUbV2Warp(" in header
    assert '#include "acc_offload_lru_compact_fused_ub_v2.h"' in host
    for backend in ("mixed_ub_fused_v2", "mixed_ub_fused_v2_warp"):
        assert f'std::strcmp(value, "{backend}")' in host
    assert "scan=hillis_steele" in host
    assert "scan=warp_prefix warp_size=32 warp_count=32" in host
    assert "OffloadOpsLruCompactFusedMixedUbV2(" in host
    assert "OffloadOpsLruCompactFusedMixedUbV2Warp(" in host


def test_fused_mixed_ub_v3_source_contract():
    """V3 isolates deterministic atomics and SIMD-staged MTE3 publication."""
    repo = Path(__file__).resolve().parents[3]
    operators = repo / "src/acc_offload/csrc/operators"
    fused = (
        operators / "acc_offload_lru_compact_fused_ub_v2.cpp"
    ).read_text(encoding="utf-8")
    header = (
        operators / "acc_offload_lru_compact_fused_ub_v2.h"
    ).read_text(encoding="utf-8")
    host = (
        repo / "src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp"
    ).read_text(encoding="utf-8")

    assert '#include "simt_api/device_atomic_functions.h"' in fused
    assert "asc_atomic_min(tokenPos + token" in fused
    assert "asc_atomic_max(tokenMark + token" in fused
    assert "FusedV3NormalPlan" in fused
    assert "BlockAny1024" in fused
    assert "if (hasMiss != 0)" in fused
    assert "for (uint32_t later = thread + 1" in fused  # frozen V2 only
    v3_normal = fused.split("FusedV3NormalPlan", maxsplit=1)[1].split(
        "PublishFusedV3ScalarsDirectGm", maxsplit=1
    )[0]
    assert "for (uint32_t later = thread + 1" not in v3_normal
    assert "for (uint32_t pos = 0; pos < LRU_FUSED_V2_TOPK" not in v3_normal
    assert "FUSED_V3_MTE3_DYNAMIC_UB_BYTES == 172064U" in fused
    assert "__simd_vf__ inline void StageInt32ForMte3" in fused
    assert "Reg::LoadAlign" in fused
    assert "Reg::StoreAlign" in fused
    assert "HardEvent::V_MTE3" in fused
    assert "asc_copy_ub2gm_align(" in fused
    assert "RecordV3Stage" in fused and "profileOut[stage] = clock();" in fused
    for symbol in (
        "OffloadOpsLruCompactFusedMixedUbV3",
        "OffloadOpsLruCompactFusedMixedUbV3Mte3",
    ):
        assert symbol in fused
        assert symbol in header
        assert symbol in host
    for backend in ("mixed_ub_fused_v3", "mixed_ub_fused_v3_mte3"):
        assert f'std::strcmp(value, "{backend}")' in host
    assert "topk_map=ub_atomic_min resident_owner=ub_atomic_max" in host
    assert "output=simd_staging_mte3 mte3=true" in host


def test_sparse_kv_pipeline_source_contract():
    """Pin the K/V pairing and same-stream device-to-device handoff contract."""
    repo = Path(__file__).resolve().parents[3]
    operators = repo / "src/acc_offload/csrc/operators"
    sparse = (operators / "acc_offload_sparse_copy.h").read_text(encoding="utf-8")
    addrs = (
        operators / "acc_offload_lru_resident_addrs_simt.cpp"
    ).read_text(encoding="utf-8")
    launch = (
        repo / "src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp"
    ).read_text(encoding="utf-8")
    npu_test = (
        repo / "test/python/acc_offload/test_simt_operators_npu.py"
    ).read_text(encoding="utf-8")

    assert "size_ = oriSize / 2;" in sparse
    assert "uint32_t vStart = size_ + kStart;" in sparse
    assert "*num_tokens_buffer = static_cast<int32_t>(total_valid * 2);" in addrs
    assert "int64_t k_pos = packed_index;" in addrs
    assert "int64_t v_pos = total_valid + packed_index;" in addrs
    for function_name in (
        "AccOffloadSparseCopy", "AccOffloadLruCompact",
        "AccOffloadComputeLruResidentAddrs",
    ):
        function_body = launch.split(f"void {function_name}", maxsplit=1)[1].split(
            "\n}", maxsplit=1
        )[0]
        assert "c10_npu::getCurrentNPUStream(devIdx)" in function_body
        assert "stream.stream(false)" in function_body

    pipeline_submit = npu_test.split(
        "def submit_sparse_kv_pipeline", maxsplit=1
    )[1].split("def pipeline_destination_cpu", maxsplit=1)[0]
    assert "submit_sparse_kv_lru" in pipeline_submit
    assert "submit_sparse_kv_addrs" in pipeline_submit
    assert "submit_sparse_kv_copy" in pipeline_submit
    assert ".cpu()" not in pipeline_submit
    assert "torch.npu.synchronize()" not in pipeline_submit


def test_resident_addrs_parallel_v1_source_contract():
    """Pin the isolated mixed symbol, convergent scans and serial fallback."""
    repo = Path(__file__).resolve().parents[3]
    operators = repo / "src/acc_offload/csrc/operators"
    source = (
        operators / "acc_offload_lru_resident_addrs_mixed_parallel.cpp"
    ).read_text(encoding="utf-8")
    header = (
        operators / "acc_offload_lru_resident_addrs_mixed_parallel.h"
    ).read_text(encoding="utf-8")
    host = (
        repo / "src/acc_offload/csrc/launch/acc_offload_operators_launch.cpp"
    ).read_text(encoding="utf-8")
    build = (repo / "script/build_acc_offload_simt.sh").read_text(
        encoding="utf-8"
    )
    install = (repo / "script/run_pkg_maker/install.sh").read_text(
        encoding="utf-8"
    )

    assert "RESIDENT_ADDRS_THREADS = 1024" in source
    assert "RESIDENT_ADDRS_WARP_SIZE = 32" in source
    assert "RESIDENT_ADDRS_DYNAMIC_UB_BYTES == 288U" in source
    assert '#include "simt_api/device_sync_functions.h"' in source
    assert "__simt_callee__ __aicore__ inline int32_t WarpExclusiveScan1024" in source
    assert "asc_shfl_up(" in source and "asc_syncthreads();" in source
    assert "index1" in source and "+ RESIDENT_ADDRS_THREADS" in source
    assert "const int32_t token = missTokens[index0]" in source
    assert "const int32_t token = missTokens[index1]" in source
    assert source.count("missTokens[index0]") == 1
    assert source.count("missTokens[index1]") == 1
    assert "int32_t offsetInBlock0 = 0" in source
    assert "int32_t offsetInBlock1 = 0" in source
    assert "int64_t offsetInBlock0" not in source
    assert "int64_t offsetInBlock1" not in source
    assert "const int64_t blockBytesK" in source
    assert "const int64_t blockBytesV" in source
    publish_body = source.split(
        "inline void PublishResidentAddressItem(", maxsplit=1
    )[1].split("__simt_vf__", maxsplit=1)[0]
    assert "blockSize" not in publish_body
    assert "rank1 = total0 + rank1Local" in source
    assert "vPos = static_cast<int64_t>(totalValid) + rank" in source
    assert "totalValid * 2" in source
    assert "atomicAdd" not in source and "asc_atomic_add" not in source
    vf_body = source.split("ResidentAddrsParallelVf(", maxsplit=1)[1].split(
        "} // namespace", maxsplit=1
    )[0]
    assert "return;" not in vf_body
    symbol = "OffloadOpsComputeLruResidentAddrsMixedParallel"
    assert symbol in source and symbol in header and symbol in host
    assert "MF_LRU_RESIDENT_ADDRS_IMPL" in host
    assert "MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS" in host
    assert 'std::strcmp(value, "mixed_simt_parallel")' in host
    assert "IsResidentAddrsParallelShape" in host
    assert "LogResidentAddrsFallbackOnce" in host
    assert "mixed resident addrs backend " in host
    assert "not compiled; using simt_serial" in host
    assert "numReqs == 1 && topk > 0 && topk <= 2048" in host
    assert "MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS=1" in install
    assert "actual_sha256" in (
        repo / "test/python/acc_offload/test_simt_operators_npu.py"
    ).read_text(encoding="utf-8")
    assert "test_resident_addresses_parallel_unsupported_shape_fallback" in (
        repo / "test/python/acc_offload/test_simt_operators_npu.py"
    ).read_text(encoding="utf-8")
    for packaging in (build, install):
        assert "acc_offload_lru_resident_addrs_mixed_parallel.cpp" in packaging
        assert symbol in packaging
        assert "resident_addrs_parallel_dynamic_ub_bytes=288" in packaging


def test_a5_build_selects_per_operator_modes_and_launch_shape():
    repo = Path(__file__).resolve().parents[3]
    install = (repo / "script/run_pkg_maker/install.sh").read_text(encoding="utf-8")
    assert "MF_ACC_OFFLOAD_KERNEL_IMPL" in install
    assert 'selected_kernel_impl="aiv_all"' in install
    assert "ASCEND_AIV_NPU_ARCH" in install
    assert "SOC_VERSION" in install
    assert 'cce_param="--cce-aicore-arch=${aiv_npu_arch}"' in install
    assert "Cannot determine AIV architecture" in install
    assert "acc_offload_kernel_impl.info" in install
    for mode in ("aiv_all", "simt_lru", "simt_all"):
        assert mode in install
    for implementation in ("aiv_datacopypad", "simt_ldst"):
        assert implementation in install
    assert 'lru_compact_impl="simt_phased_linear"' in install
    for marker in (
        'echo "aiv_npu_arch=${aiv_npu_arch}"',
        'echo "simt_npu_arch=${simt_npu_arch}"',
        'echo "lru_resident_compact=${lru_compact_impl}"',
        'echo "compute_lru_resident_addrs=${resident_addrs_impl}"',
        'echo "sparse_copy=${sparse_copy_impl}"',
        'echo "lru_resident_compact_legacy=simt_thread_per_row"',
        'echo "kernel_library_aiv=${aiv_kernel_library}"',
        'echo "kernel_library_simt=${simt_kernel_library}"',
    ):
        assert marker in install
    assert "--enable-simt" in install
    assert "--npu-arch=${simt_npu_arch}" in install
    assert 'sparse_copy_source="acc_offload_sparse_copy.cpp"' in install
    assert 'sparse_copy_source="acc_offload_sparse_copy_simt.cpp"' in install
    assert "build_acc_offload_device_library" in install
    assert 'aiv_kernel_library="libmf_hybm_accoffload_kernel_aiv.so"' in install
    assert 'simt_kernel_library="libmf_hybm_accoffload_kernel_simt.so"' in install
    assert 'mixed_plan_source="acc_offload_lru_compact_mixed_ub.cpp"' in install
    assert 'fused_plan_source="acc_offload_lru_compact_fused_ub.cpp"' in install
    assert 'fused_plan_v2_source="acc_offload_lru_compact_fused_ub_v2.cpp"' in install
    assert "OffloadOpsLruCompactPlanMixedUb" in install
    assert "OffloadOpsLruCompactPlanMixedUbParallel" in install
    assert "OffloadOpsLruCompactBeforeMixedPlan" in install
    assert "OffloadOpsLruCompactAfterMixedPlan" in install
    assert "MF_ACC_OFFLOAD_HAS_MIXED_UB_PLAN" in install
    assert "MF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS" in install
    assert 'echo "mixed_ub_payload_bytes=90112"' in install
    assert 'echo "mixed_ub_allocation=extern_dynamic_ub"' in install
    assert 'echo "mixed_ub_double_buffer=false"' in install
    assert 'echo "mixed_ub_output_path=simt_direct_gm"' in install
    assert 'echo "mixed_ub_mte3=false"' in install
    assert (
        'echo "lru_plan_backends=simt_gm,mixed_ub,mixed_ub_parallel,'
        'mixed_ub_fused,mixed_ub_fused_v2,mixed_ub_fused_v2_warp,'
        'mixed_ub_fused_v3,mixed_ub_fused_v3_mte3"' in install
    )
    assert 'echo "mixed_ub_parallel_payload_bytes=90112"' in install
    assert 'echo "mixed_ub_parallel_supported_threads=64,128,256,512,1024"' in install
    assert 'echo "mixed_ub_parallel_default_threads=128"' in install
    assert 'echo "mixed_ub_parallel_tile_elements=threads"' in install
    assert (
        'echo "mixed_ub_parallel_scratch_bytes_by_threads='
        '64:4096,128:4096,256:4128,512:8224,1024:16416"' in install
    )
    assert (
        'echo "mixed_ub_parallel_dynamic_ub_bytes_by_threads='
        '64:94208,128:94208,256:94240,512:98336,1024:106528"' in install
    )
    assert 'echo "mixed_ub_parallel_output_path=simt_direct_gm"' in install
    assert 'echo "mixed_ub_parallel_mte3=false"' in install
    assert 'echo "mixed_ub_fused_threads=1024"' in install
    assert 'echo "mixed_ub_fused_payload_bytes=98304"' in install
    assert 'echo "mixed_ub_fused_scratch_bytes=16416"' in install
    assert 'echo "mixed_ub_fused_dynamic_ub_bytes=114720"' in install
    assert 'echo "mixed_ub_fused_launches_per_row=1"' in install
    assert 'echo "mixed_ub_fused_output_path=simt_direct_gm"' in install
    assert 'echo "mixed_ub_fused_mte3=false"' in install
    assert 'echo "mixed_ub_fused_v2_input_bytes=40960"' in install
    assert 'echo "mixed_ub_fused_v2_output_bytes=57360"' in install
    assert 'echo "mixed_ub_fused_v2_workspace_external=false"' in install
    assert 'echo "mixed_ub_fused_v2_epoch_compat=fixed_minus_two"' in install
    assert 'echo "mixed_ub_fused_v2_reset_fast_path=true"' in install
    assert 'echo "mixed_ub_fused_v2_scan=hillis_steele"' in install
    assert 'echo "mixed_ub_fused_v2_warp_size=32"' in install
    assert 'echo "mixed_ub_fused_v2_warp_count=32"' in install
    assert 'echo "mixed_ub_fused_v2_warp_scan=warp_prefix"' in install
    assert 'echo "mixed_ub_fused_v3_topk_map=ub_atomic_min"' in install
    assert 'echo "mixed_ub_fused_v3_resident_owner=ub_atomic_max"' in install
    assert 'echo "mixed_ub_fused_v3_all_hit_fast_path=true"' in install
    assert 'echo "mixed_ub_fused_v3_mte3_dynamic_ub_bytes=172064"' in install
    assert 'echo "mixed_ub_fused_v3_mte3_staging_bytes=57344"' in install
    assert "OffloadOpsLruCompactFusedMixedUbV2" in install
    assert "OffloadOpsLruCompactFusedMixedUbV2Warp" in install
    assert "OffloadOpsLruCompactFusedMixedUbV3" in install
    assert "OffloadOpsLruCompactFusedMixedUbV3Mte3" in install
    assert "OffloadOpsLruCompactFusedMixedUb" in install
    assert "-Wl,--no-as-needed ${host_kernel_link_args} -Wl,--as-needed" in install
    assert "require_device_symbol" in install
    assert "reject_device_symbol" in install
    assert "has_exact_device_symbol" in install
    assert 'nm -D --defined-only "${library}"' in install
    assert '$NF == expected' in install
    assert "readelf -d libmf_hybm_accoffload.so" in install
    for required_artifact in (
        "libmf_hybm_accoffload.so",
        "libmf_hybm_accoffload_kernel.so",
        "acc_offload_kernel_impl.info",
    ):
        assert required_artifact in install

    npu_test = (repo / "test/python/acc_offload/test_simt_operators_npu.py").read_text(
        encoding="utf-8"
    )
    assert "test_sparse_copy_registered_host_unaligned_addresses" in npu_test
    assert "cases = [(1, 8), (1, 32), (3, 128), (5, 257)]" in npu_test
    assert "test_sparse_copy_kv_pair_contract" in npu_test
    assert "test_sparse_copy_with_odd_task_count" not in npu_test
    assert "test_sparse_kv_three_operator_pipeline" in npu_test
    assert "test_sparse_kv_pipeline_shuffled_state" in npu_test
    assert "test_sparse_kv_pipeline_duplicate_and_invalid_topk" in npu_test
    assert "test_sparse_kv_pipeline_latency" in npu_test
    assert "SPARSE_KV_PIPELINE_END_TO_END_PERF_PASS" in npu_test
    assert "SPARSE_KV_PIPELINE_TIMING_COMPARISON" in npu_test
    assert "MF_A5_SPARSE_KV_PIPELINE_WARMUP" in npu_test
    assert "pipeline_minus_stage_sync_sum_ms" in npu_test
    assert "random.Random(20260812)" in npu_test
    assert "MF_RUN_A5_SPARSE_KV_PIPELINE" in npu_test
    assert "MF_A5_SPARSE_KV_TOKEN_BYTES_K" in npu_test
    assert "MF_A5_SPARSE_KV_TOKEN_BYTES_V" in npu_test
    assert "address + offset" in npu_test
    assert 'if self.kernel_mode == "simt_all"' in npu_test
    assert "SIMT scalar LD/ST to registered Host DVA is unsupported" in npu_test
    assert "new_production_lru_state" in npu_test
    assert "snapshot_external_lru_state" in npu_test
    assert "PRODUCTION_SIMT_LRU_FRESH_DETERMINISM_PASS" in npu_test
    assert "MF_A5_SIMT_REPEATS" in npu_test
    assert "test_lru_compact_production_shape_semantic_matrix" in npu_test
    assert "test_lru_compact_production_shape_reset_fast_path_matrix" in npu_test
    assert "PRODUCTION_SIMT_LRU_RESET_FAST_PATH_MATRIX_PASS" in npu_test
    assert "PRODUCTION_SIMT_LRU_SEMANTIC_MATRIX_PASS" in npu_test
    assert "external_state_sha256=" in npu_test
    assert "test_lru_compact_production_shape_all_hit_performance" in npu_test
    assert "test_lru_compact_production_shape_partial_hit_performance" in npu_test
    assert "test_lru_compact_production_shape_hit_ratio_performance" in npu_test
    assert "test_lru_compact_v3_stage_profile" in npu_test
    assert "MF_RUN_A5_SIMT_HIT_RATIO_SWEEP" in npu_test
    assert "MF_LRU_COMPACT_V3_PROFILE" in npu_test
    for percentile in ("mean", "min", "p50", "p95", "p99", "max"):
        assert f'"{percentile}"' in npu_test
    assert "Later old-LRU duplicate must win" in npu_test
    for external_state in (
        "last_req_ids",
        "slot_to_token",
        "lru_slots",
        "current_slots",
        "miss_count",
        "miss_tokens",
        "miss_slots",
    ):
        assert f'"{external_state}"' in npu_test

    operators = repo / "src/acc_offload/csrc/operators"
    for name in ("acc_offload_lru_compact_simt.cpp", "acc_offload_lru_resident_addrs_simt.cpp",
                 "acc_offload_sparse_copy_simt.cpp"):
        source = (operators / name).read_text(encoding="utf-8")
        assert "threadIdx.x" in source
        assert "blockIdx.x" in source
        assert ", 0, stream>>>" in source


if __name__ == "__main__":
    # Keep the reference suite runnable on minimal build hosts that do not ship
    # pytest; pytest will discover the same test_* functions in CI.
    test_lru_hit_miss_and_recency_update()
    test_lru_reset_stable_prefix_and_duplicate_topk()
    test_simt_lru_matches_legacy_aiv_semantics_for_unique_topk()
    test_phased_simt_matches_cpu_aiv_compat_semantics_with_duplicates()
    test_parallel_thread_sweep_preserves_cross_tile_semantics()
    test_fused_v3_atomic_first_last_maps_match_compatibility_oracle()
    test_fused_v2_reset_fast_path_preserves_duplicate_and_invalid_semantics()
    test_fused_v2_warp_prefix_matches_stable_inclusive_scan()
    test_address_generation_is_packed_and_filters_invalid_descriptors()
    test_parallel_two_tile_address_generation_matches_serial_reference()
    test_sparse_kv_three_operator_reference_chain()
    test_sparse_copy_paired_task_contract_and_unaligned_ranges()
    test_production_shape_oracle_is_linear_and_deterministic()
    test_production_simt_source_contract()
    test_mixed_ub_plan_source_contract()
    test_fused_mixed_ub_source_contract()
    test_fused_mixed_ub_v2_source_contract()
    test_fused_mixed_ub_v3_source_contract()
    test_sparse_kv_pipeline_source_contract()
    test_resident_addrs_parallel_v1_source_contract()
    test_a5_build_selects_per_operator_modes_and_launch_shape()
