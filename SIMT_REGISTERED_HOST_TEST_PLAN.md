# A5 SIMT + Registered Host Test Plan

This tree combines:

- the A5 registered-Host framework proven with the original AIV operators;
- SIMT operator commit `194fbf5f`;
- an install-time `aiv`/`simt` selector and registered-Host SIMT copy test.

The public operator ABI is unchanged. The paired vLLM-Ascend tree does not
need another code change.

## Build and install SIMT explicitly

```bash
cd memfabric-full-npu-simt-v1
export MF_BUILD_JOBS=16
bash script/build_and_pack_run.sh \
  --build_mode RELEASE \
  --build_python ON \
  --xpu_type NPU \
  --build_test OFF

export MF_ACC_OFFLOAD_KERNEL_IMPL=simt
# Use this only if the server's Bisheng requires a different A5 alias:
# export ASCEND_SIMT_NPU_ARCH=dav-c310

bash "$(find output -maxdepth 1 -name 'memfabric_hybrid-*.run' -print -quit)" \
  --install-path=/workspace/opt/memfabric-a5-simt-v1
```

Verify the install did not silently select AIV:

```bash
cat /workspace/opt/memfabric-a5-simt-v1/memfabric_hybrid/latest/\
x86_64-linux/lib64/acc_offload_kernel_impl.info
```

The output must be exactly `simt`.

## Test order

Use a new process/container after any 507035 or vector-core exception.

1. CPU semantic/source contract:

   ```bash
   python3 test/python/acc_offload/test_simt_operators.py
   ```

2. NPU-only operator checks plus registered-Host SIMT copy round trip:

   ```bash
   MF_RUN_A5_SIMT_TESTS=1 \
   python3 test/python/acc_offload/test_simt_operators_npu.py -v
   ```

3. Dedicated registered Host D2H/H2D round trip:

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
export MF_ACC_OFFLOAD_KERNEL_IMPL=aiv
bash memfabric_hybrid-*.run --install-path=/workspace/opt/memfabric-a5-aiv-control
```

The original `memfabric-full-npu@1690bd54` tree remains unchanged.
