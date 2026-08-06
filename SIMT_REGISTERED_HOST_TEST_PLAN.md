# A5 SIMT + Registered Host Test Plan

This tree combines:

- the A5 registered-Host framework proven with the original AIV operators;
- SIMT operator commit `194fbf5f`;
- an install-time three-mode, per-operator selector;
- a registered-Host bidirectional SparseCopy size/multi-descriptor/repeat test.

The public operator ABI is unchanged. The paired vLLM-Ascend tree does not
need another code change.

## Build once, install each operator combination separately

```bash
cd memfabric-full-npu-simt-v1
export MF_BUILD_JOBS=16
bash script/build_and_pack_run.sh \
  --build_mode RELEASE \
  --build_python ON \
  --xpu_type NPU \
  --build_test OFF

export MF_ACC_OFFLOAD_KERNEL_IMPL=simt_all
# Use this only if the server's Bisheng requires a different A5 alias:
# export ASCEND_SIMT_NPU_ARCH=dav-c310

bash "$(find output -maxdepth 1 -name 'memfabric_hybrid-*.run' -print -quit)" \
  --install-path=/workspace/opt/memfabric-a5-simt-all
```

Repeat installation with distinct paths for the two controls:

```bash
export MF_ACC_OFFLOAD_KERNEL_IMPL=simt_lru
bash memfabric_hybrid-*.run --install-path=/workspace/opt/memfabric-a5-simt-lru

export MF_ACC_OFFLOAD_KERNEL_IMPL=aiv_all
bash memfabric_hybrid-*.run --install-path=/workspace/opt/memfabric-a5-aiv-all
```

Verify each install's actual per-operator implementation:

```bash
cat /workspace/opt/memfabric-a5-simt-all/memfabric_hybrid/latest/\
x86_64-linux/lib64/acc_offload_kernel_impl.info
```

For `simt_all`, the output must be:

```text
mode=simt_all
lru_resident_compact=simt
compute_lru_resident_addrs=simt
sparse_copy=simt_ldst
```

The other expected SparseCopy entries are `aiv_datacopypad` for both
`aiv_all` and `simt_lru`.

## Test order

Use a new process/container after any 507035 or vector-core exception.

1. CPU semantic/source contract:

   ```bash
   python3 test/python/acc_offload/test_simt_operators.py
   ```

2. In a fresh process for each installed mode, run NPU-only operator checks
   plus the registered-Host copy matrix:

   ```bash
   MF_RUN_A5_SIMT_TESTS=1 \
   python3 test/python/acc_offload/test_simt_operators_npu.py -v
   ```

   This covers 1, 7, 8, 31, 32, 33, 128, 257 and 1024 bytes in one
   multi-descriptor submission, both directions, for three repeats. It obtains
   every Host DVA with `offload.get_device_address()` and synchronizes before
   each comparison.

3. Dedicated registered Host D2H/H2D matrix:

   ```bash
   python3 \
     examples/kv_offload/registered_host_sparse_copy/registered_host_sparse_copy.py \
     --device 0
   ```

   Required marker: `REGISTERED_HOST_SPARSE_COPY_PASS`.

4. Standalone three-operator chain:

   ```bash
   python3 \
     examples/kv_offload/full_three_ops_registered/full_three_ops_registered.py \
     --device 0
   ```

   Required marker: `FULL_THREE_OPS_REGISTERED_PASS`.

5. Start the already-integrated vLLM-Ascend with:

   ```bash
   export VLLM_ASCEND_SPARSE_KV_LRU_BACKEND=npu
   export VLLM_ASCEND_SPARSE_KV_COPY_BACKEND=sparse_copy
   ```

Keep TP=1 and `--enforce-eager` for the first comparison.

## Interpretation

- If NPU-to-NPU SIMT SparseCopy passes but registered-Host round trip fails,
  the likely boundary is SIMT scalar LD/ST access to Host DVA, not Host
  registration or the two LRU operators.
- If registered-Host round trip passes but the standalone three-op test fails,
  investigate Compact/Addrs semantics and same-stream descriptor visibility.
- If all minimal tests pass but vLLM fails, compare runtime descriptors and
  state lifetimes against the original AIV control.

## Roll back within this tree

Reinstall with:

```bash
export MF_ACC_OFFLOAD_KERNEL_IMPL=aiv_all
bash memfabric_hybrid-*.run --install-path=/workspace/opt/memfabric-a5-aiv-control
```

The original `memfabric-full-npu@1690bd54` tree remains unchanged.
