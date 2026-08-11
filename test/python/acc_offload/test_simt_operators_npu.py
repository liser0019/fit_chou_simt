#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

"""On-device A5 SIMT validation.

Run explicitly on an A5 machine after installing the package:

    MF_RUN_A5_SIMT_TESTS=1 python3 \
        test/python/acc_offload/test_simt_operators_npu.py -v
"""

import hashlib
import json
import os
import statistics
import time
import unittest


RUN_A5_TESTS = os.getenv("MF_RUN_A5_SIMT_TESTS") == "1"


def load_installed_kernel_manifest():
    extend_lib_path = os.getenv("MEMFABRIC_HYBRID_EXTEND_LIB_PATH")
    if not extend_lib_path:
        raise RuntimeError(
            "MEMFABRIC_HYBRID_EXTEND_LIB_PATH is unset; source the selected "
            "MemFabric installation's set_env.sh before running NPU tests"
        )
    manifest_path = os.path.join(extend_lib_path, "acc_offload_kernel_impl.info")
    values = {}
    with open(manifest_path, encoding="utf-8") as manifest:
        for line in manifest:
            key, separator, value = line.strip().partition("=")
            if separator:
                values[key] = value
    if values.get("mode") not in {"aiv_all", "simt_lru", "simt_all"}:
        raise RuntimeError(f"invalid or missing kernel mode in {manifest_path}: {values}")
    return manifest_path, values

if RUN_A5_TESTS:
    import torch
    import torch_npu  # noqa: F401
    import memfabric_hybrid as mf
    from memfabric_hybrid import offload


@unittest.skipUnless(RUN_A5_TESTS, "set MF_RUN_A5_SIMT_TESTS=1 on an A5 host")
class TestA5SimtOperators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest_path, cls.kernel_manifest = load_installed_kernel_manifest()
        cls.kernel_mode = cls.kernel_manifest["mode"]
        print(
            f"[KERNEL_IMPLEMENTATION] path={cls.manifest_path} "
            f"values={cls.kernel_manifest}",
            flush=True,
        )
        torch.npu.set_device(0)
        cls.device = torch.device("npu:0")
        config = offload.OffloadConfig()
        config.device_id = 0
        config.reserve_size = 64 << 20
        config.alloc_size = 64 << 20
        config.world_size = 1
        config.rank_id = 0
        config.scene = offload.Scene.LOCAL
        config.register_host_memory = True
        if offload.initialize(config) != 0:
            raise RuntimeError("offload.initialize failed")

    @classmethod
    def tearDownClass(cls):
        offload.uninitialize()

    def npu_tensor(self, data, dtype):
        return torch.tensor(data, dtype=dtype, device=self.device)

    def new_production_lru_state(self):
        """Create a completely independent production-shape input state."""
        num_reqs, topk, capacity, max_token = 1, 2048, 4096, 4096
        return {
            "num_reqs": num_reqs,
            "topk": topk,
            "capacity": capacity,
            "max_token": max_token,
            "req_ids": self.npu_tensor([20260806], torch.int64),
            "last_req_ids": self.npu_tensor([-1], torch.int64),
            "topk_indices": torch.arange(topk, dtype=torch.int32).view(1, -1).to(self.device),
            "stable_prefix": self.npu_tensor([max_token], torch.int32),
            "slot_to_token": torch.full(
                (num_reqs, capacity), -1, dtype=torch.int32, device=self.device
            ),
            "lru_slots": torch.arange(capacity, dtype=torch.int32).view(1, -1).to(self.device),
            "current_slots": torch.full(
                (num_reqs, topk), -1, dtype=torch.int32, device=self.device
            ),
            "miss_count": torch.zeros(num_reqs, dtype=torch.int32, device=self.device),
            "miss_tokens": torch.full(
                (num_reqs, topk), -1, dtype=torch.int32, device=self.device
            ),
            "miss_slots": torch.full(
                (num_reqs, topk), -1, dtype=torch.int32, device=self.device
            ),
            "token_mark": torch.zeros((8, max_token), dtype=torch.int32, device=self.device),
            "token_pos": torch.full(
                (8, max_token), -1, dtype=torch.int32, device=self.device
            ),
            "epochs": torch.zeros(8, dtype=torch.int32, device=self.device),
        }

    def run_production_lru(self, state):
        return offload.lru_resident_compact(
            state["req_ids"],
            state["last_req_ids"],
            state["topk_indices"],
            state["stable_prefix"],
            state["slot_to_token"],
            state["lru_slots"],
            state["current_slots"],
            state["miss_count"],
            state["miss_tokens"],
            state["miss_slots"],
            state["token_mark"],
            state["token_pos"],
            state["epochs"],
            state["num_reqs"],
            state["topk"],
            state["capacity"],
            state["max_token"],
            self.device,
        )

    @staticmethod
    def latency_summary(latencies_ms):
        """Return stable small-sample percentile fields for server A/B logs."""
        ordered = sorted(latencies_ms)

        def percentile(percent):
            index = round((len(ordered) - 1) * percent / 100.0)
            return ordered[index]

        return {
            "mean": statistics.fmean(ordered),
            "min": ordered[0],
            "p50": percentile(50),
            "p95": percentile(95),
            "p99": percentile(99),
            "max": ordered[-1],
        }

    @staticmethod
    def format_latency_summary(summary):
        return " ".join(
            f"{name}_submit_sync_ms={summary[name]:.3f}"
            for name in ("mean", "min", "p50", "p95", "p99", "max")
        )

    def new_production_partial_hit_state(self):
        """Production shape with exactly half resident hits and half misses."""
        return self.new_production_hit_count_state(1024)

    def new_production_hit_count_state(self, hit_count):
        """Production shape with an exact resident-hit prefix."""
        state = self.new_production_lru_state()
        topk = state["topk"]
        capacity = state["capacity"]
        if not 0 <= hit_count <= topk:
            raise ValueError("hit_count must be within the production Top-K")
        state["last_req_ids"].fill_(20260806)
        resident = torch.cat(
            (
                torch.arange(hit_count, dtype=torch.int32),
                torch.full((capacity - hit_count,), -1, dtype=torch.int32),
            )
        ).view(1, -1).to(self.device)
        state["slot_to_token"].copy_(resident)
        return state

    @staticmethod
    def snapshot_external_lru_state(state):
        """Copy every externally visible Compact output after NPU sync."""
        names = (
            "last_req_ids",
            "slot_to_token",
            "lru_slots",
            "current_slots",
            "miss_count",
            "miss_tokens",
            "miss_slots",
        )
        return {name: state[name].cpu().tolist() for name in names}

    @staticmethod
    def external_lru_digest(snapshot):
        payload = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def test_lru_compact(self):
        num_reqs, topk, capacity, max_token = 1, 3, 4, 128
        req_ids = self.npu_tensor([10], torch.int64)
        last_req_ids = self.npu_tensor([10], torch.int64)
        topk_indices = self.npu_tensor([[3, 6, 1]], torch.int32)
        stable_prefix = self.npu_tensor([100], torch.int32)
        slot_to_token = self.npu_tensor([[1, 3, 5, -1]], torch.int32)
        lru_slots = self.npu_tensor([[0, 1, 2, 3]], torch.int32)
        current_slots = torch.full((1, topk), -1, dtype=torch.int32, device=self.device)
        miss_count = torch.zeros(1, dtype=torch.int32, device=self.device)
        miss_tokens = torch.full((1, topk), -1, dtype=torch.int32, device=self.device)
        miss_slots = torch.full((1, topk), -1, dtype=torch.int32, device=self.device)
        token_mark = torch.zeros((8, max_token), dtype=torch.int32, device=self.device)
        token_pos = torch.zeros_like(token_mark)
        epochs = torch.zeros(8, dtype=torch.int32, device=self.device)

        self.assertEqual(offload.lru_resident_compact(
            req_ids, last_req_ids, topk_indices, stable_prefix, slot_to_token, lru_slots,
            current_slots, miss_count, miss_tokens, miss_slots, token_mark, token_pos, epochs,
            num_reqs, topk, capacity, max_token, self.device), 0)
        torch.npu.synchronize()

        self.assertEqual(current_slots.cpu().tolist(), [[1, 2, 0]])
        self.assertEqual(miss_count.cpu().tolist(), [1])
        self.assertEqual(miss_tokens.cpu().tolist()[0][0], 6)
        self.assertEqual(miss_slots.cpu().tolist()[0][0], 2)
        self.assertEqual(slot_to_token.cpu().tolist(), [[1, 3, 6, -1]])
        self.assertEqual(lru_slots.cpu().tolist(), [[3, 2, 0, 1]])

    def test_lru_compact_production_shape(self):
        if self.kernel_manifest.get("lru_resident_compact") != "simt_phased_linear":
            self.skipTest("install simt_lru/simt_all with the production phased Compact")

        num_reqs, topk, capacity, max_token = 1, 2048, 4096, 4096
        expected_lru = torch.cat(
            (torch.arange(topk, capacity, dtype=torch.int32), torch.arange(topk, dtype=torch.int32))
        ).view(1, -1)
        expected_slot_to_token = torch.cat(
            (torch.arange(topk, dtype=torch.int32), torch.full((capacity - topk,), -1, dtype=torch.int32))
        ).view(1, -1)
        default_repeats = 100 if os.getenv("MF_RUN_A5_SIMT_STRESS") == "1" else 2
        repeats = int(os.getenv("MF_A5_SIMT_REPEATS", str(default_repeats)))
        if repeats <= 0:
            self.fail("MF_A5_SIMT_REPEATS must be a positive integer")
        synchronized_latencies_ms = []
        baseline = None

        for repeat in range(repeats):
            # Recreate every input, output, and workspace.  Reusing the prior
            # result would turn repetitions 2..N into all-hit state transitions
            # and would not test same-input device determinism.
            state = self.new_production_lru_state()
            started = time.perf_counter()
            self.assertEqual(self.run_production_lru(state), 0)
            # Device execution is asynchronous.  A timeout must be attributed
            # to this exact invocation before any following test can run.
            torch.npu.synchronize()
            synchronized_latencies_ms.append((time.perf_counter() - started) * 1000.0)

            snapshot = self.snapshot_external_lru_state(state)
            self.assertEqual(snapshot["last_req_ids"], [20260806])
            self.assertEqual(snapshot["current_slots"], [list(range(topk))])
            self.assertEqual(snapshot["slot_to_token"], expected_slot_to_token.tolist())
            self.assertEqual(snapshot["lru_slots"], expected_lru.tolist())
            self.assertEqual(snapshot["miss_count"], [topk])
            self.assertEqual(snapshot["miss_tokens"], [list(range(topk))])
            self.assertEqual(snapshot["miss_slots"], [list(range(topk))])
            if baseline is None:
                baseline = snapshot
            else:
                self.assertEqual(snapshot, baseline)

        summary = self.latency_summary(synchronized_latencies_ms)
        print(
            "PRODUCTION_SIMT_LRU_FRESH_DETERMINISM_PASS "
            f"num_reqs={num_reqs} topk={topk} capacity={capacity} "
            f"max_token={max_token} repeats={repeats} "
            f"{self.format_latency_summary(summary)}",
            flush=True,
        )

    def test_lru_compact_production_shape_all_hit_performance(self):
        """Prime outside the timer, then measure the resident steady state."""
        if self.kernel_manifest.get("lru_resident_compact") != "simt_phased_linear":
            self.skipTest("install simt_lru with the production phased Compact")
        default_repeats = 100 if os.getenv("MF_RUN_A5_SIMT_STRESS") == "1" else 2
        repeats = int(os.getenv("MF_A5_SIMT_PERF_REPEATS", str(default_repeats)))
        state = self.new_production_lru_state()
        self.assertEqual(self.run_production_lru(state), 0)
        torch.npu.synchronize()  # Prime call is deliberately not timed.

        latencies = []
        for _ in range(repeats):
            started = time.perf_counter()
            self.assertEqual(self.run_production_lru(state), 0)
            torch.npu.synchronize()
            latencies.append((time.perf_counter() - started) * 1000.0)
            self.assertEqual(state["miss_count"].cpu().tolist(), [0])
        print(
            "PRODUCTION_SIMT_LRU_ALL_HIT_PERF_PASS "
            f"repeats={repeats} "
            f"{self.format_latency_summary(self.latency_summary(latencies))}",
            flush=True,
        )

    def test_lru_compact_production_shape_partial_hit_performance(self):
        """Measure reproducible 50% hit/50% miss states at production size."""
        if self.kernel_manifest.get("lru_resident_compact") != "simt_phased_linear":
            self.skipTest("install simt_lru with the production phased Compact")
        default_repeats = 100 if os.getenv("MF_RUN_A5_SIMT_STRESS") == "1" else 2
        repeats = int(os.getenv("MF_A5_SIMT_PERF_REPEATS", str(default_repeats)))
        expected_misses = 1024
        latencies = []
        baseline = None
        for _ in range(repeats):
            # State construction is outside the timed submit+sync interval.
            state = self.new_production_partial_hit_state()
            started = time.perf_counter()
            self.assertEqual(self.run_production_lru(state), 0)
            torch.npu.synchronize()
            latencies.append((time.perf_counter() - started) * 1000.0)
            snapshot = self.snapshot_external_lru_state(state)
            self.assertEqual(snapshot["miss_count"], [expected_misses])
            if baseline is None:
                baseline = snapshot
            else:
                self.assertEqual(snapshot, baseline)
        print(
            "PRODUCTION_SIMT_LRU_PARTIAL_HIT_PERF_PASS "
            f"repeats={repeats} hits=1024 misses=1024 "
            f"{self.format_latency_summary(self.latency_summary(latencies))}",
            flush=True,
        )

    def test_lru_compact_production_shape_hit_ratio_performance(self):
        """Optional 25%/75% steady-state points for V3 bottleneck analysis."""
        if os.getenv("MF_RUN_A5_SIMT_HIT_RATIO_SWEEP") != "1":
            self.skipTest("set MF_RUN_A5_SIMT_HIT_RATIO_SWEEP=1")
        repeats = int(os.getenv("MF_A5_SIMT_PERF_REPEATS", "100"))
        for hit_count in (512, 1536):
            expected_misses = 2048 - hit_count
            latencies = []
            baseline = None
            for _ in range(repeats):
                state = self.new_production_hit_count_state(hit_count)
                started = time.perf_counter()
                self.assertEqual(self.run_production_lru(state), 0)
                torch.npu.synchronize()
                latencies.append((time.perf_counter() - started) * 1000.0)
                snapshot = self.snapshot_external_lru_state(state)
                self.assertEqual(snapshot["miss_count"], [expected_misses])
                if baseline is None:
                    baseline = snapshot
                else:
                    self.assertEqual(snapshot, baseline)
            print(
                "PRODUCTION_SIMT_LRU_HIT_RATIO_PERF_PASS "
                f"repeats={repeats} hits={hit_count} misses={expected_misses} "
                f"{self.format_latency_summary(self.latency_summary(latencies))}",
                flush=True,
            )

    def test_lru_compact_v3_stage_profile(self):
        """Read V3's opt-in device clock stamps from internal workspace."""
        if os.getenv("MF_LRU_COMPACT_V3_PROFILE") != "1":
            self.skipTest("set MF_LRU_COMPACT_V3_PROFILE=1")
        backend = os.getenv("MF_LRU_COMPACT_PLAN_IMPL", "")
        if backend != "mixed_ub_fused_v3":
            self.skipTest("stage stamps currently cover V3 direct-GM only")
        state = self.new_production_lru_state()
        self.assertEqual(self.run_production_lru(state), 0)
        torch.npu.synchronize()  # untimed prime creates the all-hit state
        state["token_mark"].zero_()
        self.assertEqual(self.run_production_lru(state), 0)
        torch.npu.synchronize()
        stamps = state["token_mark"][0, :16].cpu().view(torch.int64).tolist()
        deltas = [stamps[index + 1] - stamps[index] for index in range(7)]
        self.assertTrue(all(delta >= 0 for delta in deltas))
        print(
            "PRODUCTION_SIMT_LRU_V3_STAGE_PROFILE_PASS "
            "stages=reset_prepare,topk_map,resident_owner,stable_compact,"
            "miss_or_all_hit,assign_rebuild,publication "
            f"cycle_deltas={','.join(str(delta) for delta in deltas)}",
            flush=True,
        )

    def test_lru_compact_production_shape_all_miss_then_hit(self):
        if self.kernel_manifest.get("lru_resident_compact") != "simt_phased_linear":
            self.skipTest("install simt_lru/simt_all with the production phased Compact")

        state = self.new_production_lru_state()
        topk = state["topk"]
        capacity = state["capacity"]
        expected_lru = [list(range(topk, capacity)) + list(range(topk))]
        expected_slot_to_token = [list(range(topk)) + [-1] * (capacity - topk)]

        self.assertEqual(self.run_production_lru(state), 0)
        torch.npu.synchronize()
        first = self.snapshot_external_lru_state(state)
        self.assertEqual(first["last_req_ids"], [20260806])
        self.assertEqual(first["slot_to_token"], expected_slot_to_token)
        self.assertEqual(first["lru_slots"], expected_lru)
        self.assertEqual(first["current_slots"], [list(range(topk))])
        self.assertEqual(first["miss_count"], [topk])
        self.assertEqual(first["miss_tokens"], [list(range(topk))])
        self.assertEqual(first["miss_slots"], [list(range(topk))])

        self.assertEqual(self.run_production_lru(state), 0)
        torch.npu.synchronize()
        second = self.snapshot_external_lru_state(state)
        self.assertEqual(second["last_req_ids"], [20260806])
        self.assertEqual(second["slot_to_token"], expected_slot_to_token)
        self.assertEqual(second["lru_slots"], expected_lru)
        self.assertEqual(second["current_slots"], [list(range(topk))])
        self.assertEqual(second["miss_count"], [0])
        self.assertEqual(second["miss_tokens"], [[-1] * topk])
        self.assertEqual(second["miss_slots"], [[-1] * topk])

    def test_lru_compact_production_shape_reset_fast_path_matrix(self):
        """Production-gated reset case with duplicate and invalid Top-K."""
        if self.kernel_manifest.get("lru_resident_compact") != "simt_phased_linear":
            self.skipTest("install simt_lru with the production phased Compact")
        state = self.new_production_lru_state()
        topk_values = [4, 4, -1, 4096, 8] + list(range(100, 2143))
        self.assertEqual(len(topk_values), state["topk"])
        state["topk_indices"].copy_(self.npu_tensor([topk_values], torch.int32))

        valid = [token for token in topk_values if 0 <= token < state["max_token"]]
        assign_count = len(valid)
        expected_current = []
        rank = 0
        for token in topk_values:
            if 0 <= token < state["max_token"]:
                expected_current.append(rank)
                rank += 1
            else:
                expected_current.append(-1)
        expected_slot_to_token = valid + [-1] * (state["capacity"] - assign_count)
        expected_lru = (
            list(range(assign_count, state["capacity"]))
            + list(range(assign_count))
        )

        self.assertEqual(self.run_production_lru(state), 0)
        torch.npu.synchronize()
        actual = self.snapshot_external_lru_state(state)
        self.assertEqual(actual["last_req_ids"], [20260806])
        self.assertEqual(actual["current_slots"], [expected_current])
        self.assertEqual(actual["miss_count"], [assign_count])
        self.assertEqual(actual["miss_tokens"], [valid + [-1] * (state["topk"] - assign_count)])
        self.assertEqual(actual["miss_slots"], [list(range(assign_count)) + [-1] * (state["topk"] - assign_count)])
        self.assertEqual(actual["slot_to_token"], [expected_slot_to_token])
        self.assertEqual(actual["lru_slots"], [expected_lru])
        self.assertEqual(state["epochs"][0].cpu().item(), -2)
        print(
            "PRODUCTION_SIMT_LRU_RESET_FAST_PATH_MATRIX_PASS "
            f"external_state_sha256={self.external_lru_digest(actual)}",
            flush=True,
        )

    def test_lru_compact_production_shape_semantic_matrix(self):
        """Exercise mixed backends without falling through their shape gate."""
        if self.kernel_manifest.get("lru_resident_compact") != "simt_phased_linear":
            self.skipTest("install simt_lru/simt_all with the production phased Compact")

        topk, capacity, max_token = 2048, 4096, 4096
        topk_values = [5, 8, 5, -1, max_token, 9] + list(range(100, 2142))
        self.assertEqual(len(topk_values), topk)
        resident = [-1] * capacity
        resident[0] = 5
        resident[1] = 8
        resident[2] = 5  # Later old-LRU duplicate must win at first Top-K position.
        resident[3] = 9
        resident[4] = 4000  # Invalidated by stable_prefix_len.
        resident[5] = 777
        old_lru = list(range(capacity))
        old_lru[-1] = -7  # Preserve the serial invalid-LRU-entry behavior.

        # Small in-test compatibility oracle. It intentionally mirrors public
        # Reset/Prepare/Plan/Assign/Rebuild semantics rather than device code.
        expected_resident = resident.copy()
        for slot, token in enumerate(expected_resident):
            if 0 <= token < max_token and token >= 3500:
                expected_resident[slot] = -1
        first_pos = {}
        for pos, token in enumerate(topk_values):
            if 0 <= token < max_token and token not in first_pos:
                first_pos[token] = pos
        expected_current = [-1] * topk
        hits = []
        evictable = []
        for slot in old_lru:
            if not 0 <= slot < capacity:
                continue
            token = expected_resident[slot]
            if token in first_pos:
                expected_current[first_pos[token]] = slot
                hits.append(slot)
            else:
                evictable.append(slot)
        misses = [
            (token, pos)
            for pos, token in enumerate(topk_values)
            if 0 <= token < max_token and expected_current[pos] < 0
        ]
        assign_count = min(len(misses), len(evictable))
        expected_miss_tokens = [-1] * topk
        expected_miss_slots = [-1] * topk
        for miss_index, (token, pos) in enumerate(misses[:assign_count]):
            slot = evictable[miss_index]
            expected_resident[slot] = token
            expected_current[pos] = slot
            expected_miss_tokens[miss_index] = token
            expected_miss_slots[miss_index] = slot
        expected_lru = (
            evictable[assign_count:]
            + expected_miss_slots[:assign_count]
            + hits
            + [-1] * (capacity - len(evictable) - len(hits))
        )

        state = {
            "num_reqs": 1,
            "topk": topk,
            "capacity": capacity,
            "max_token": max_token,
            "req_ids": self.npu_tensor([99], torch.int64),
            "last_req_ids": self.npu_tensor([99], torch.int64),
            "topk_indices": self.npu_tensor([topk_values], torch.int32),
            "stable_prefix": self.npu_tensor([3500], torch.int32),
            "slot_to_token": self.npu_tensor([resident], torch.int32),
            "lru_slots": self.npu_tensor([old_lru], torch.int32),
            "current_slots": torch.full((1, topk), -1, dtype=torch.int32,
                                        device=self.device),
            "miss_count": torch.zeros(1, dtype=torch.int32, device=self.device),
            "miss_tokens": torch.full((1, topk), -1, dtype=torch.int32,
                                      device=self.device),
            "miss_slots": torch.full((1, topk), -1, dtype=torch.int32,
                                     device=self.device),
            "token_mark": torch.zeros((8, max_token), dtype=torch.int32,
                                      device=self.device),
            "token_pos": torch.full((8, max_token), -1, dtype=torch.int32,
                                    device=self.device),
            "epochs": torch.full((8,), 1 - (1 << 30), dtype=torch.int32,
                                 device=self.device),
        }
        self.assertEqual(self.run_production_lru(state), 0)
        torch.npu.synchronize()
        actual = self.snapshot_external_lru_state(state)
        self.assertEqual(actual["last_req_ids"], [99])
        self.assertEqual(actual["slot_to_token"], [expected_resident])
        self.assertEqual(actual["lru_slots"], [expected_lru])
        self.assertEqual(actual["current_slots"], [expected_current])
        self.assertEqual(actual["miss_count"], [assign_count])
        self.assertEqual(actual["miss_tokens"], [expected_miss_tokens])
        self.assertEqual(actual["miss_slots"], [expected_miss_slots])
        self.assertEqual(state["epochs"][0].cpu().item(), -2)
        print(
            "PRODUCTION_SIMT_LRU_SEMANTIC_MATRIX_PASS "
            f"external_state_sha256={self.external_lru_digest(actual)}",
            flush=True,
        )

    def test_lru_compact_duplicate_compat_semantics(self):
        if self.kernel_manifest.get("lru_resident_compact") != "simt_phased_linear":
            self.skipTest("install the production phased SIMT Compact")
        num_reqs, topk, capacity, max_token = 1, 2, 2, 32
        req_ids = self.npu_tensor([20], torch.int64)
        last_req_ids = self.npu_tensor([19], torch.int64)
        topk_indices = self.npu_tensor([[4, 4]], torch.int32)
        stable_prefix = self.npu_tensor([8], torch.int32)
        slot_to_token = self.npu_tensor([[1, 4]], torch.int32)
        lru_slots = self.npu_tensor([[0, 1]], torch.int32)
        current_slots = torch.full((1, topk), -1, dtype=torch.int32, device=self.device)
        miss_count = torch.zeros(1, dtype=torch.int32, device=self.device)
        miss_tokens = torch.full((1, topk), -1, dtype=torch.int32, device=self.device)
        miss_slots = torch.full_like(miss_tokens, -1)
        token_mark = torch.zeros((8, max_token), dtype=torch.int32, device=self.device)
        token_pos = torch.full_like(token_mark, -1)
        epochs = torch.zeros(8, dtype=torch.int32, device=self.device)

        self.assertEqual(
            offload.lru_resident_compact(
                req_ids,
                last_req_ids,
                topk_indices,
                stable_prefix,
                slot_to_token,
                lru_slots,
                current_slots,
                miss_count,
                miss_tokens,
                miss_slots,
                token_mark,
                token_pos,
                epochs,
                num_reqs,
                topk,
                capacity,
                max_token,
                self.device,
            ),
            0,
        )
        torch.npu.synchronize()
        self.assertEqual(current_slots.cpu().tolist(), [[0, 1]])
        self.assertEqual(miss_count.cpu().tolist(), [2])
        self.assertEqual(miss_tokens.cpu().tolist(), [[4, 4]])
        self.assertEqual(miss_slots.cpu().tolist(), [[0, 1]])
        self.assertEqual(slot_to_token.cpu().tolist(), [[4, 4]])

    def test_resident_addresses(self):
        miss_count = self.npu_tensor([1], torch.int32)
        miss_tokens = self.npu_tensor([[5, -1]], torch.int32)
        miss_slots = self.npu_tensor([[2, -1]], torch.int32)
        block_table = self.npu_tensor([[4, 7, 0, 0]], torch.int32)
        gvas = torch.zeros(4, dtype=torch.int64, device=self.device)
        addrs = torch.zeros(4, dtype=torch.int64, device=self.device)
        sizes = torch.zeros(4, dtype=torch.int32, device=self.device)
        task_count = torch.zeros(1, dtype=torch.int32, device=self.device)

        self.assertEqual(offload.compute_lru_resident_addrs(
            miss_count, miss_tokens, miss_slots, block_table, gvas, addrs, sizes, task_count,
            4, 8, 16, 1000, 5000, 10000, 20000, 4, 1, 2, 4, self.device), 0)
        torch.npu.synchronize()

        self.assertEqual(task_count.cpu().tolist(), [2])
        self.assertEqual(gvas.cpu().tolist()[:2], [1232, 5464])
        self.assertEqual(addrs.cpu().tolist()[:2], [10016, 20032])
        self.assertEqual(sizes.cpu().tolist()[:2], [8, 16])

    def test_sparse_copy_with_odd_task_count(self):
        sources = [self.npu_tensor(list(range(5)), torch.uint8),
                   self.npu_tensor(list(range(8)), torch.uint8),
                   self.npu_tensor(list(range(3)), torch.uint8)]
        destinations = [torch.zeros_like(item) for item in sources]
        src_ptrs = self.npu_tensor([item.data_ptr() for item in sources], torch.int64)
        dst_ptrs = self.npu_tensor([item.data_ptr() for item in destinations], torch.int64)
        lengths = self.npu_tensor([item.numel() for item in sources], torch.int32)
        task_count = self.npu_tensor([3], torch.int32)

        self.assertEqual(offload.sparse_copy(src_ptrs, dst_ptrs, lengths, task_count, self.device), 0)
        torch.npu.synchronize()
        for source, destination in zip(sources, destinations):
            self.assertTrue(torch.equal(source.cpu(), destination.cpu()))

    def test_sparse_copy_registered_host_bidirectional_matrix(self):
        if self.kernel_mode == "simt_all":
            self.skipTest(
                "SIMT scalar LD/ST to registered Host DVA is unsupported in the "
                "validated A5/CANN environment; use simt_lru"
            )
        sizes = [1, 7, 8, 31, 32, 33, 128, 257, 1024]
        repeats = 3
        hosts = [offload.empty([size], dtype=torch.uint8).zero_() for size in sizes]
        host_device_addresses = [int(offload.get_device_address(host)) for host in hosts]
        self.assertTrue(all(address != 0 for address in host_device_addresses))

        lengths = self.npu_tensor(sizes, torch.int32)
        task_count = self.npu_tensor([len(sizes)], torch.int32)
        for repeat in range(repeats):
            sources = [
                (torch.arange(size, dtype=torch.int32, device=self.device) + 17 * repeat + index)
                .remainder(251)
                .to(torch.uint8)
                for index, size in enumerate(sizes)
            ]
            destinations = [torch.zeros_like(source) for source in sources]
            for host in hosts:
                host.zero_()

            # One SparseCopy submission covers every requested byte boundary.
            # synchronize() is deliberately before any CPU-side verification.
            src_ptrs = self.npu_tensor([source.data_ptr() for source in sources], torch.int64)
            dst_ptrs = self.npu_tensor(host_device_addresses, torch.int64)
            self.assertEqual(
                offload.sparse_copy(src_ptrs, dst_ptrs, lengths, task_count, self.device),
                0,
            )
            torch.npu.synchronize()
            for size, host, source in zip(sizes, hosts, sources):
                with self.subTest(direction="npu_to_host", repeat=repeat, size=size):
                    torch.npu.synchronize()
                    self.assertTrue(torch.equal(host, source.cpu()))

            src_ptrs = self.npu_tensor(host_device_addresses, torch.int64)
            dst_ptrs = self.npu_tensor(
                [destination.data_ptr() for destination in destinations], torch.int64
            )
            self.assertEqual(
                offload.sparse_copy(src_ptrs, dst_ptrs, lengths, task_count, self.device),
                0,
            )
            torch.npu.synchronize()
            for size, destination, host in zip(sizes, destinations, hosts):
                with self.subTest(direction="host_to_npu", repeat=repeat, size=size):
                    torch.npu.synchronize()
                    self.assertTrue(torch.equal(destination.cpu(), host))

    def test_sparse_copy_registered_host_unaligned_addresses(self):
        if self.kernel_mode == "simt_all":
            self.skipTest(
                "SIMT scalar LD/ST to registered Host DVA is unsupported in the "
                "validated A5/CANN environment; use simt_lru"
            )
        cases = [(1, 8), (1, 32), (3, 128)]
        repeats = 3
        guard_bytes = 5
        hosts = [
            offload.empty([offset + size + guard_bytes], dtype=torch.uint8).zero_()
            for offset, size in cases
        ]
        host_device_addresses = [int(offload.get_device_address(host)) for host in hosts]
        self.assertTrue(all(address != 0 for address in host_device_addresses))
        lengths = self.npu_tensor([size for _, size in cases], torch.int32)
        task_count = self.npu_tensor([len(cases)], torch.int32)

        for repeat in range(repeats):
            sources = [
                (
                    torch.arange(offset + size + guard_bytes, dtype=torch.int32,
                                 device=self.device)
                    + 29 * repeat
                    + index
                ).remainder(251).to(torch.uint8)
                for index, (offset, size) in enumerate(cases)
            ]
            destinations = [torch.zeros_like(source) for source in sources]
            for host in hosts:
                host.zero_()

            src_ptrs = self.npu_tensor(
                [source.data_ptr() + offset for source, (offset, _) in zip(sources, cases)],
                torch.int64,
            )
            dst_ptrs = self.npu_tensor(
                [address + offset for address, (offset, _) in zip(host_device_addresses, cases)],
                torch.int64,
            )
            self.assertEqual(
                offload.sparse_copy(src_ptrs, dst_ptrs, lengths, task_count, self.device),
                0,
            )
            torch.npu.synchronize()
            for (offset, size), host, source in zip(cases, hosts, sources):
                with self.subTest(direction="npu_to_host", repeat=repeat,
                                  offset=offset, size=size):
                    torch.npu.synchronize()
                    expected = source.cpu()[offset:offset + size]
                    self.assertTrue(torch.equal(host[offset:offset + size], expected))
                    torch.npu.synchronize()
                    self.assertTrue(torch.equal(host[:offset], torch.zeros_like(host[:offset])))
                    torch.npu.synchronize()
                    self.assertTrue(torch.equal(
                        host[offset + size:], torch.zeros_like(host[offset + size:])
                    ))

            src_ptrs = self.npu_tensor(
                [address + offset for address, (offset, _) in zip(host_device_addresses, cases)],
                torch.int64,
            )
            dst_ptrs = self.npu_tensor(
                [destination.data_ptr() + offset
                 for destination, (offset, _) in zip(destinations, cases)],
                torch.int64,
            )
            self.assertEqual(
                offload.sparse_copy(src_ptrs, dst_ptrs, lengths, task_count, self.device),
                0,
            )
            torch.npu.synchronize()
            for (offset, size), destination, host in zip(cases, destinations, hosts):
                with self.subTest(direction="host_to_npu", repeat=repeat,
                                  offset=offset, size=size):
                    torch.npu.synchronize()
                    actual = destination.cpu()
                    self.assertTrue(
                        torch.equal(actual[offset:offset + size], host[offset:offset + size])
                    )
                    torch.npu.synchronize()
                    self.assertTrue(
                        torch.equal(actual[:offset], torch.zeros_like(actual[:offset]))
                    )
                    torch.npu.synchronize()
                    self.assertTrue(torch.equal(
                        actual[offset + size:], torch.zeros_like(actual[offset + size:])
                    ))


if __name__ == "__main__":
    unittest.main()
