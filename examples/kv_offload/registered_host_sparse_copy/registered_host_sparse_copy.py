#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

"""A5 single-rank registered Host DDR sparse-copy round-trip test.

Run this test before starting vLLM. A 507035/vector-core exception poisons the
current device process; stop and restart the container before another test.
"""

import argparse

import torch
import torch_npu
import memfabric_hybrid as mf
from memfabric_hybrid import offload


ONE_GIB = 1 << 30
COPY_BYTES = 4096


def _copy(
    source: int,
    destination: int,
    length: int,
    device: torch.device,
) -> None:
    sources = torch.tensor([source], dtype=torch.int64, device=device)
    destinations = torch.tensor([destination], dtype=torch.int64, device=device)
    lengths = torch.tensor([length], dtype=torch.int32, device=device)
    count = torch.tensor([1], dtype=torch.int32, device=device)
    result = offload.sparse_copy(
        sources,
        destinations,
        lengths,
        count,
        device,
    )
    if result not in (None, 0):
        raise RuntimeError(f"offload.sparse_copy returned {result}")
    torch.npu.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    mf.set_log_level(3)
    config = offload.OffloadConfig()
    config.device_id = args.device
    config.reserve_size = ONE_GIB
    config.alloc_size = ONE_GIB
    config.world_size = 1
    config.rank_id = 0
    config.scene = offload.Scene.SHARED
    config.register_host_memory = True
    if offload.initialize(config) != 0:
        raise RuntimeError("offload.initialize failed")

    try:
        host = offload.empty([COPY_BYTES], dtype=torch.uint8).zero_()
        host_device_address = int(offload.get_device_address(host))
        device = torch.device("npu", args.device)
        source = (
            torch.arange(COPY_BYTES, dtype=torch.int32, device=device)
            .remainder_(251)
            .to(torch.uint8)
        )
        destination = torch.zeros(COPY_BYTES, dtype=torch.uint8, device=device)

        print(
            "[REGISTERED_HOST] "
            f"cpu=0x{host.data_ptr():x} device=0x{host_device_address:x} "
            f"size={host.numel()} device_id={args.device}",
            flush=True,
        )

        _copy(source.data_ptr(), host_device_address, COPY_BYTES, device)
        if not torch.equal(host, source.cpu()):
            raise AssertionError("NPU to registered Host DDR comparison failed")
        print("[PASS] NPU -> registered Host DDR", flush=True)

        _copy(host_device_address, destination.data_ptr(), COPY_BYTES, device)
        if not torch.equal(destination.cpu(), host):
            raise AssertionError("registered Host DDR to NPU comparison failed")
        print("[PASS] registered Host DDR -> NPU", flush=True)
        print("REGISTERED_HOST_SPARSE_COPY_PASS", flush=True)
    finally:
        offload.uninitialize()


if __name__ == "__main__":
    main()
