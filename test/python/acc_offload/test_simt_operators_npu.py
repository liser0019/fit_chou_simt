#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

"""On-device A5 SIMT validation.

Run explicitly on an A5 machine after installing the package:

    MF_RUN_A5_SIMT_TESTS=1 python3 \
        test/python/acc_offload/test_simt_operators_npu.py -v
"""

import os
import unittest


RUN_A5_TESTS = os.getenv("MF_RUN_A5_SIMT_TESTS") == "1"

if RUN_A5_TESTS:
    import torch
    import torch_npu  # noqa: F401
    import memfabric_hybrid as mf
    from memfabric_hybrid import offload


@unittest.skipUnless(RUN_A5_TESTS, "set MF_RUN_A5_SIMT_TESTS=1 on an A5 host")
class TestA5SimtOperators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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

    def test_sparse_copy_registered_host_round_trip(self):
        byte_count = 257
        host = offload.empty([byte_count], dtype=torch.uint8).zero_()
        host_device_address = int(offload.get_device_address(host))
        source = torch.arange(byte_count, dtype=torch.int32, device=self.device)
        source = source.remainder(251).to(torch.uint8)
        destination = torch.zeros_like(source)
        lengths = self.npu_tensor([byte_count], torch.int32)
        task_count = self.npu_tensor([1], torch.int32)

        src_ptrs = self.npu_tensor([source.data_ptr()], torch.int64)
        dst_ptrs = self.npu_tensor([host_device_address], torch.int64)
        self.assertEqual(
            offload.sparse_copy(
                src_ptrs, dst_ptrs, lengths, task_count, self.device
            ),
            0,
        )
        torch.npu.synchronize()
        self.assertTrue(torch.equal(host, source.cpu()))

        src_ptrs = self.npu_tensor([host_device_address], torch.int64)
        dst_ptrs = self.npu_tensor([destination.data_ptr()], torch.int64)
        self.assertEqual(
            offload.sparse_copy(
                src_ptrs, dst_ptrs, lengths, task_count, self.device
            ),
            0,
        )
        torch.npu.synchronize()
        self.assertTrue(torch.equal(destination.cpu(), host))


if __name__ == "__main__":
    unittest.main()
