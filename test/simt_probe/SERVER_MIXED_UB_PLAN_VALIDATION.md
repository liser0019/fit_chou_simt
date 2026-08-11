# A5 mixed-UB Compact Plan server validation

The production candidate now follows the A5-validated mixed Gather-style
path:

```text
GM -> MTE2 -> 88 KiB explicit dynamic UB -> MTE2_V
   -> one ordering SIMT thread -> direct SIMT GM stores
```

It deliberately does not depend on a SIMT-written-UB-to-MTE3 transfer. The
MTE3 probe is retained as failure evidence, but it is no longer a prerequisite
for production validation.

## Confirmed A5 evidence

On Ascend950PR with CANN 9.1.0 and Bisheng 15.0.5:

- the small mixed VF/UB Probe C passed 1000 cases;
- an `extern __ubuf__` workspace launched with `dyn_ub_size=90112` allowed
  SIMT to read all seven production regions over the complete 0-88 KiB range;
- the full-range dynamic-UB/direct-SIMT-GM-output probe passed 1 and 100
  repetitions;
- earlier 88 KiB `TPipe::InitBuffer` variants without launch-time dynamic UB
  raised 507035 when a nonzero region was accessed;
- the latest explicit-event MTE3 probe built and ran without a device
  exception, but its copied output remained zero at index 0.

The last result leaves SIMT-written dynamic UB -> MTE3 visibility unresolved.
Do not resume offset, multi-pointer, barrier, or MTE3 API bisections as part of
this Plan experiment.

## Candidate implementation

The mixed kernel is `dav-c310`, `__global__ __vector__`, and uses:

```cpp
extern __ubuf__ int32_t workspace[];
Kernel<<<1, 90112, stream>>>(...);
```

It performs seven aligned MTE2 copies, waits on the explicit `MTE2_V` event,
then launches a 128-lane VF in which only logical thread zero executes the
existing ordered Plan. Hot membership, classification, and miss planning use
UB. The thread writes only state consumed by Assign/Rebuild directly to GM:

- hit entries in `current_slots`;
- the evictable/hit lists in `token_mark`;
- miss tokens and miss positions;
- `miss_count`, the two Plan counts, and `epoch`.

The encoded Plan-local `lru_slots` is not copied out: Rebuild overwrites every
entry from the classification lists. Prepare has already initialized the
remaining public output positions to `-1`.

The stable `simt_gm` backend remains the default. Select the candidate with:

```bash
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub
```

The deterministic parallel V1 is a third, independent backend:

```bash
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel
```

Only `topk=2048`, `capacity=4096`, `max_token=4096` enters either mixed
backend. Other shapes log a fallback and use `simt_gm`.

The parallel V1 leaves the seven 88 KiB payload regions unchanged and appends
a 4 KiB scan/control tail, so its launch-time dynamic UB is 94208 bytes. One
128-lane block performs parallel reset, 128-element tiled LRU classification,
stable predicate scans/scatters, tiled miss generation, and direct GM
publication. Thread zero retains epoch control, Top-K first-occurrence index
construction, and scalar finalization. Resident duplicates are deterministic:
only the last matching hit in a tile writes `current_slots`, and later tiles
overwrite earlier tiles in old-LRU order, matching the serial last-wins rule.

## 1. Build and install `simt_lru`

Start with a healthy device context and load CANN 9.1.0:

```bash
cd /workspace/src/fit_chou_simt_test_7d48d38
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export CANN_ROOT=/usr/local/Ascend/cann-9.1.0
export CANN_ARCH_ROOT=/usr/local/Ascend/cann-9.1.0/x86_64-linux
export SOC_VERSION=ascend950pr_957b
export ASCEND_AIV_NPU_ARCH=dav-c310
export ASCEND_SIMT_NPU_ARCH=dav-3510

bash script/build_and_pack_run.sh \
  --build_mode RELEASE \
  --build_python ON \
  --xpu_type NPU \
  --build_test OFF

RUN_PKG=$(find "$PWD/output" -maxdepth 1 -type f \
  -name 'memfabric_hybrid-*.run' -print -quit)
test -n "$RUN_PKG"

MF_ACC_OFFLOAD_KERNEL_IMPL=simt_lru \
bash "$RUN_PKG" --install-path=/workspace/opt/simt_lru_mixed_ub_direct_gm
```

This build and all following device results are `NEEDS_SERVER_CONFIRMATION`.

## 2. Inspect libraries and manifest

```bash
source /workspace/opt/simt_lru_mixed_ub_direct_gm/memfabric_hybrid/set_env.sh
cat "$MEMFABRIC_HYBRID_EXTEND_LIB_PATH/acc_offload_kernel_impl.info"

nm -D --defined-only \
  "$MEMFABRIC_HYBRID_EXTEND_LIB_PATH/libmf_hybm_accoffload_kernel_aiv.so" |
  awk '$NF ~ /OffloadOps(SparseCopy|LruCompactPlanMixedUb)/'

nm -D --defined-only \
  "$MEMFABRIC_HYBRID_EXTEND_LIB_PATH/libmf_hybm_accoffload_kernel_simt.so" |
  awk '$NF ~ /OffloadOps(LruCompact|ComputeLruResidentAddrs)/'

readelf -d "$MEMFABRIC_HYBRID_EXTEND_LIB_PATH/libmf_hybm_accoffload.so"
ldd "$MEMFABRIC_HYBRID_EXTEND_LIB_PATH/libmf_hybm_accoffload.so"
```

Require both device libraries as `DT_NEEDED`, `$ORIGIN`, no `not found`, and:

```text
mixed_ub_allocation=extern_dynamic_ub
mixed_ub_output_path=simt_direct_gm
mixed_ub_mte3=false
mixed_ub_parallel_payload_bytes=90112
mixed_ub_parallel_scratch_bytes=4096
mixed_ub_parallel_dynamic_ub_bytes=94208
mixed_ub_parallel_threads=128
mixed_ub_parallel_tile_elements=128
mixed_ub_parallel_output_path=simt_direct_gm
mixed_ub_parallel_mte3=false
```

Both mixed Plan symbols must exist only in the dav-c310 library.

## 3. Correctness backend matrix in separate processes

The selector is cached once per process. Run the full-state suite once per
backend; do not change the selector inside one Python process:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SIMT_STRESS=1 \
MF_LRU_COMPACT_PLAN_IMPL=simt_gm \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_simt_gm.log

MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SIMT_STRESS=1 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub_direct_gm.log

MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SIMT_STRESS=1 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub_parallel.log
```

For `1/2048/4096/4096`, either mixed mode must not print
`SIMT_LRU_PLAN_FALLBACK`. Compare every public state tensor, including fresh
state, state continuation, duplicates, invalid tokens, epoch reset, all-hit,
all-miss, and partial overlap cases.

The parallel candidate must be bitwise compatible with both validated
backends. Its first server gates are 100 fresh-state repetitions, then 1000
only after the 100-run test is stable. The critical server questions are the
128-lane barrier contract and whether same-stream boundaries make direct VF GM
stores visible to the following pure-SIMT Assign/Rebuild kernels. A mismatch
must be diagnosed before changing algorithm semantics.

For the second gate, rerun only after the 100-repeat matrix is clean:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
MF_A5_SIMT_REPEATS=1000 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub_parallel_1000.log
```

## 4. Registered-Host chain and vLLM

Only after all three full-state suites pass, run the existing registered-Host
three-operator chain and vLLM once per backend, changing only:

```bash
export MF_LRU_COMPACT_PLAN_IMPL=simt_gm
# versus
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub

export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel
```

Keep SparseCopy on AIV/DataCopyPad. Do not use `simt_all` for registered Host
DVA. Require HTTP 200, a live EngineCore after subsequent requests, and no
507034/507035.

## 5. Submit/synchronize performance matrix

The already measured production-shape baselines are:

```text
simt_gm:  mean 2.325 ms, max 3.144 ms
mixed_ub: mean 1.508 ms, max 3.056 ms
```

These are whole Compact submit+synchronize measurements, not kernel-only
profiles. Record the same metric for `mixed_ub_parallel` before making any
further algorithm or storage changes.

## 6. Deferred profiler A/B

Use identical model, prompt (2048 tokens), completion length, warmup,
profiling window, and process lifecycle. Record:

- old `OffloadLruCompactSimtOps` Plan duration (previously about 2.0-2.2 ms);
- new `OffloadLruCompactPlanMixedUbKernel` duration;
- total Compact duration;
- end-to-end request latency.

Do not attribute whole-Compact submit/synchronize speedup to one kernel until a
kernel-level profile is collected.

## Failure handling

After any 507034/507035 or vector-core exception, stop later NPU tests, save
the first-fault log, and restore the container/device before retrying.
Cross-library same-stream visibility, production correctness, and performance
remain `NEEDS_SERVER_CONFIRMATION` until the steps above pass.
