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
export SOC_VERSION=ascend950pr_957b
export ASCEND_AIV_NPU_ARCH=dav-c310
export ASCEND_SIMT_NPU_ARCH=dav-3510
bash script/build_and_pack_run.sh \
  --build_mode RELEASE \
  --build_python ON \
  --xpu_type NPU \
  --build_test OFF

RUN_PKG="$(find "$PWD/output" -maxdepth 1 -type f \
  -name 'memfabric_hybrid-*.run' -print -quit)"
test -n "${RUN_PKG}" && test -f "${RUN_PKG}"
RUN_PKG="$(readlink -f "${RUN_PKG}")"

export MF_ACC_OFFLOAD_KERNEL_IMPL=aiv_all
bash "${RUN_PKG}" --install-path=/workspace/opt/memfabric-a5-aiv-all

export MF_ACC_OFFLOAD_KERNEL_IMPL=simt_lru
bash "${RUN_PKG}" --install-path=/workspace/opt/memfabric-a5-simt-lru

export MF_ACC_OFFLOAD_KERNEL_IMPL=simt_all
bash "${RUN_PKG}" --install-path=/workspace/opt/memfabric-a5-simt-all
```

`ASCEND_AIV_NPU_ARCH` is deliberately explicit. `SOC_VERSION` is also exported
so the run package can independently infer `dav-c310` if the explicit variable
is omitted. `lspci` is only the final fallback and is not required in the
container.

Verify all three manifests before running code:

```bash
cat /workspace/opt/memfabric-a5-aiv-all/memfabric_hybrid/latest/\
x86_64-linux/lib64/acc_offload_kernel_impl.info
cat /workspace/opt/memfabric-a5-simt-lru/memfabric_hybrid/latest/\
x86_64-linux/lib64/acc_offload_kernel_impl.info
cat /workspace/opt/memfabric-a5-simt-all/memfabric_hybrid/latest/\
x86_64-linux/lib64/acc_offload_kernel_impl.info
```

For `simt_all`, the output must be:

```text
mode=simt_all
aiv_npu_arch=dav-c310
simt_npu_arch=dav-3510
lru_resident_compact=simt
compute_lru_resident_addrs=simt
sparse_copy=simt_ldst
```

The other expected SparseCopy entries are `aiv_datacopypad` for both
`aiv_all` and `simt_lru`.

## Select exactly one installed mode per fresh shell

Do not source multiple installations in the same shell. Open a fresh shell for
each mode and first run the corresponding block below.

### aiv_all shell

```bash
source /workspace/opt/memfabric-a5-aiv-all/memfabric_hybrid/set_env.sh
echo "${MEMFABRIC_HYBRID_EXTEND_LIB_PATH}"
cat "${MEMFABRIC_HYBRID_EXTEND_LIB_PATH}/acc_offload_kernel_impl.info"
python3 - <<'PY'
import os
import memfabric_hybrid
print("memfabric module:", memfabric_hybrid.__file__)
print("extend lib:", os.environ.get("MEMFABRIC_HYBRID_EXTEND_LIB_PATH"))
PY
```

### simt_lru shell

```bash
source /workspace/opt/memfabric-a5-simt-lru/memfabric_hybrid/set_env.sh
echo "${MEMFABRIC_HYBRID_EXTEND_LIB_PATH}"
cat "${MEMFABRIC_HYBRID_EXTEND_LIB_PATH}/acc_offload_kernel_impl.info"
python3 - <<'PY'
import os
import memfabric_hybrid
print("memfabric module:", memfabric_hybrid.__file__)
print("extend lib:", os.environ.get("MEMFABRIC_HYBRID_EXTEND_LIB_PATH"))
PY
```

### simt_all shell

```bash
source /workspace/opt/memfabric-a5-simt-all/memfabric_hybrid/set_env.sh
echo "${MEMFABRIC_HYBRID_EXTEND_LIB_PATH}"
cat "${MEMFABRIC_HYBRID_EXTEND_LIB_PATH}/acc_offload_kernel_impl.info"
python3 - <<'PY'
import os
import memfabric_hybrid
print("memfabric module:", memfabric_hybrid.__file__)
print("extend lib:", os.environ.get("MEMFABRIC_HYBRID_EXTEND_LIB_PATH"))
PY
```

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
   each comparison. It additionally tests unaligned starting addresses with
   `(offset, size)` pairs `(1, 8)`, `(1, 32)`, and `(3, 128)` in both
   directions.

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

Run the modes in this order, with a fresh EngineCore process after each mode:

```text
aiv_all -> simt_lru -> simt_all registered-Host Copy
        -> simt_all three-op chain -> simt_all vLLM
```

## Interpretation

- If NPU-to-NPU SIMT SparseCopy passes but registered-Host round trip fails,
  the likely boundary is SIMT scalar LD/ST access to Host DVA, not Host
  registration or the two LRU operators.
- If registered-Host round trip passes but the standalone three-op test fails,
  investigate Compact/Addrs semantics and same-stream descriptor visibility.
- If all minimal tests pass but vLLM fails, compare runtime descriptors and
  state lifetimes against the original AIV control.
- `simt_lru` is also the first server-side mixed-link check: one `dav-c310`
  AIV object and two `dav-3510 --enable-simt` objects are linked into one
  kernel library. If only this mode fails to link, investigate Bisheng mixed
  object support before changing either algorithm.

## Known semantic and performance boundaries

- The randomized SIMT/AIV LRU equivalence test covers unique Top-K values.
  The current SIMT model deduplicates repeated Top-K tokens and propagates the
  first assigned slot; the original AIV miss loop may emit one miss per
  repeated position. Full integration currently assumes upstream Top-K values
  are unique. Validate that invariant before treating duplicate inputs as
  equivalent.
- The SIMT resident-address implementation repeatedly scans request prefixes.
  It is a correctness prototype and may approach `O(num_reqs^2 * topk)` work.
  Record Compact and Addrs latency separately after correctness is established;
  do not infer a speedup merely from the SIMT implementation name.

## Roll back within this tree

Reinstall with:

```bash
export MF_ACC_OFFLOAD_KERNEL_IMPL=aiv_all
bash "${RUN_PKG}" --install-path=/workspace/opt/memfabric-a5-aiv-control
```

The original `memfabric-full-npu@1690bd54` tree remains unchanged.
