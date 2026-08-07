# A5 SIMT + Registered Host Test Plan

This tree combines:

- the A5 registered-Host framework proven with the original AIV operators;
- SIMT operator commit `194fbf5f`;
- an install-time three-mode, per-operator selector;
- a registered-Host bidirectional SparseCopy size/multi-descriptor/repeat test.

The public operator ABI is unchanged. The paired vLLM-Ascend tree does not
need another code change.

## Confirmed A5 behavior

Server testing established the following boundary:

```text
SIMT lru_resident_compact                         PASS
SIMT compute_lru_resident_addrs                   PASS
AIV/DataCopyPad SparseCopy <-> registered Host   PASS
SIMT scalar LD/ST SparseCopy <-> registered Host FAIL (invalid GM access)
```

Consequently, `simt_lru` is the production experiment. `simt_all` remains
available for NPU-to-NPU testing only and must not be used for registered-Host
KV Offload. After any 507035/vector-core error, run the recovery check in a new
process before continuing:

```bash
python3 - <<'PY'
import torch
import torch_npu
x = torch.arange(8, dtype=torch.int32, device="npu:0")
torch.npu.synchronize()
print("result:", x.cpu().tolist())
print("NPU_RECOVERY_CHECK=PASS")
PY
```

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
lru_resident_compact=simt_phased_linear
lru_resident_compact_legacy=simt_thread_per_row
compute_lru_resident_addrs=simt
sparse_copy=simt_ldst
kernel_library=libmf_hybm_accoffload_kernel.so
```

For `simt_lru`, the output must include:

```text
mode=simt_lru
aiv_npu_arch=dav-c310
simt_npu_arch=dav-3510
lru_resident_compact=simt_phased_linear
lru_resident_compact_legacy=simt_thread_per_row
compute_lru_resident_addrs=simt
sparse_copy=aiv_datacopypad
kernel_library_aiv=libmf_hybm_accoffload_kernel_aiv.so
kernel_library_simt=libmf_hybm_accoffload_kernel_simt.so
```

Verify symbol ownership and Host-library dependencies:

```bash
LIB_DIR=/workspace/opt/memfabric-a5-simt-lru/memfabric_hybrid/latest/\
x86_64-linux/lib64

nm -D "${LIB_DIR}/libmf_hybm_accoffload_kernel_aiv.so" | \
  grep OffloadOps
nm -D "${LIB_DIR}/libmf_hybm_accoffload_kernel_simt.so" | \
  grep OffloadOps
readelf -d "${LIB_DIR}/libmf_hybm_accoffload.so" | \
  grep -E 'NEEDED|RPATH|RUNPATH'
ldd "${LIB_DIR}/libmf_hybm_accoffload.so" | \
  grep libmf_hybm_accoffload_kernel
```

Expected ownership is SparseCopy only in the AIV library and Compact/Addrs
only in the SIMT library. Both device libraries must appear as resolved Host
library dependencies.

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

2. In fresh `aiv_all` and `simt_lru` processes, run NPU operator checks plus
   the registered-Host copy matrix:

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

   Under `simt_all`, the same test file runs the two LRU tests and NPU-to-NPU
   SparseCopy, but explicitly skips both registered-Host SparseCopy methods.

   The `simt_lru` run now includes the exact production shape
   `num_reqs=1, topk=2048, capacity=4096, max_token=4096`.  One test verifies
   an all-miss to all-hit state transition and checks every external output.
   The determinism test creates fresh inputs, outputs, and workspaces for each
   invocation, synchronizes, and compares all seven external state tensors.
   After the normal run passes, enable its 100-independent-run gate:

   ```bash
   MF_RUN_A5_SIMT_TESTS=1 MF_RUN_A5_SIMT_STRESS=1 \
   python3 test/python/acc_offload/test_simt_operators_npu.py \
     TestA5SimtOperators.test_lru_compact_production_shape -v
   ```

   Required marker:
   `PRODUCTION_SIMT_LRU_FRESH_DETERMINISM_PASS ... repeats=100`.

3. Under `aiv_all` and then `simt_lru`, run the dedicated registered Host
   D2H/H2D matrix:

   ```bash
   python3 \
     examples/kv_offload/registered_host_sparse_copy/registered_host_sparse_copy.py \
     --device 0
   ```

   Required marker: `REGISTERED_HOST_SPARSE_COPY_PASS`.

   This script refuses to run when the installed manifest says `simt_all`.

4. Only after the production-shape Compact test and its 100-repeat gate pass,
   run the standalone
   three-operator chain:

   ```bash
   python3 \
     examples/kv_offload/full_three_ops_registered/full_three_ops_registered.py \
     --device 0
   ```

   Required marker: `FULL_THREE_OPS_REGISTERED_PASS`.

5. Only after the `simt_lru` three-operator chain passes, start the
   already-integrated vLLM-Ascend with:

   ```bash
   export VLLM_ASCEND_SPARSE_KV_LRU_BACKEND=npu
   export VLLM_ASCEND_SPARSE_KV_COPY_BACKEND=sparse_copy
   ```

Keep TP=1 and `--enforce-eager` for the first comparison.

Run the modes in this order, with a fresh EngineCore process after each mode:

```text
aiv_all baseline
  -> simt_lru compile/symbol/dependency checks
  -> simt_lru registered-Host Copy
  -> simt_lru three-op chain
  -> simt_lru vLLM
```

## Interpretation

- If registered-Host round trip passes but the standalone three-op test fails,
  investigate Compact/Addrs semantics and same-stream descriptor visibility.
- If all minimal tests pass but vLLM fails, compare runtime descriptors and
  state lifetimes against the original AIV control.
- `simt_lru` no longer performs a mixed device link. Its AIV and SIMT objects
  are linked into two independent device libraries, and only the Host library
  depends on both.

## Known semantic and performance boundaries

- The optimized Compact deliberately follows the CPU/AIV compatibility
  behavior for duplicate Top-K values: the first occurrence owns a resident
  hit, while later unresolved occurrences can be independent misses.  The
  offline model compares the phased algorithm against that oracle in 10,000
  randomized cases, and the NPU suite contains a direct duplicate case.
- The old colleague implementation is still exported as
  `OffloadOpsLruCompactLegacy` for rollback/A-B, but the default
  `OffloadOpsLruCompact` selects the phased linear path for production shapes.
  Any unsupported shape that selects the legacy algorithm writes an explicit
  `[SIMT_LRU_FALLBACK]` diagnostic with all dispatch dimensions to stderr.
- The phased implementation uses separate same-stream kernel launches as
  synchronization boundaries. Bisheng compilation and exact A5 cross-kernel
  DCache visibility remain server gates; a local workstation result is not a
  substitute.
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
