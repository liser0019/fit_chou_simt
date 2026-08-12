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

The deterministic parallel V1 is a third, independent backend. Its lane
selector is also cached once per process:

```bash
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel
export MF_LRU_COMPACT_PARALLEL_THREADS=128  # 64/128/256/512/1024
```

Only `topk=2048`, `capacity=4096`, `max_token=4096` enters either mixed
backend. Other shapes log a fallback and use `simt_gm`.

The parallel V1 leaves the seven 88 KiB payload regions unchanged. One block
uses 64, 128, 256, 512, or 1024 lanes, with tile width equal to lane count.
Thread zero retains epoch control, Top-K first-occurrence index construction,
and scalar finalization. Resident duplicates are deterministic: only the last
matching hit in a tile writes `current_slots`, and later tiles overwrite
earlier tiles in old-LRU order, matching the serial last-wins rule.

```text
threads  LRU tiles  TopK tiles  scratch bytes  dynamic UB bytes
64       64         32          4096           94208
128      32         16          4096           94208
256      16         8           4128           94240
512      8          4           8224           98336
1024     4          2           16416          106528
```

## Fused V1 candidate

`mixed_ub_fused` is a separate structural experiment. It fixes the validated
parallel Plan width at 1024 lanes and replaces the five per-row launches with
one dav-c310 mixed launch:

```text
GM -> MTE2 -> dynamic UB
   -> Reset -> Prepare -> Plan -> Assign -> Rebuild
   -> parallel direct SIMT GM publication
```

The original seven-region 88 KiB layout is unchanged. V1 appends an 8 KiB
`miss_slots` region, four 1024-element scan arrays, and eight aligned control
integers:

```text
region                         offset       bytes
topk_indices                       0         8192
slot_to_token                   8192        16384
lru_slots                      24576        16384
current_slots                  40960         8192
miss_tokens                    49152         8192
token_mark                     57344        16384
token_pos                      73728        16384
miss_slots                     90112         8192
scan/control                   98304        16416
end                           114720
```

Select it in a fresh process with:

```bash
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused
```

For the supported production shape, the log must contain:

```text
[SIMT_LRU_FUSED] backend=mixed_ub_fused threads=1024 dynamic_ub_bytes=114720 output=direct_gm mte3=false
```

It must not print `SIMT_LRU_PLAN_FALLBACK`, and the host must issue only
`OffloadOpsLruCompactFusedMixedUb` for each row; it must not issue the old
Before/Plan/After launch sequence. The existing Plan scan, thread-zero Top-K
first-occurrence build, and duplicate-resident last-wins rule are unchanged.
MTE3, atomics, warp scans, and fast paths remain outside V1.

Fused V1 has passed A5 production, all-miss-to-all-hit, semantic-matrix, and
1000-repeat tests. Its measured fresh-state mean submit+synchronize latency is
0.244 ms; retain it as the rollback and differential golden.

## Fused V2 candidates

`mixed_ub_fused_v2` retains V1's offsets, 114720-byte dynamic UB, 1024 lanes,
Hillis-Steele scan, and direct-GM publication. It removes the overwritten
`current_slots/miss_tokens` MTE2 inputs and makes `token_mark/token_pos`
invocation-local UB workspace. Large-array input is therefore 40960 bytes:

```text
topk_indices       8192
slot_to_token     16384
lru_slots         16384
total             40960
```

Final direct-GM publication is 57360 bytes including scalar state. On a new
request, V2 stably ranks every valid Top-K position (duplicates are independent
misses), assigns slot equal to rank, and produces
`[assign_count..4095] + [0..assign_count-1]` as the final LRU.

`mixed_ub_fused_v2_warp` changes only the scan primitive: 32-lane
`asc_shfl_up` prefixes feed a prefix over 32 warp totals. Each stable pair scan
uses three full-block barriers instead of the Hillis helper's eleven.

Both V2 backends are `NEEDS_SERVER_CONFIRMATION` for Bisheng compilation and
A5 execution. V1 is not changed by these candidates.

The NPU suite prints `external_state_sha256` for the production semantic and
reset-fast-path matrices. Since the selector is cached, compare those hashes
from the three separate-process logs; V1, V2, and V2-warp must match for the
same matrix.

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
  awk '$NF ~ /OffloadOps(SparseCopy|LruCompactPlanMixedUb|LruCompactFusedMixedUb)/'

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
mixed_ub_parallel_supported_threads=64,128,256,512,1024
mixed_ub_parallel_default_threads=128
mixed_ub_parallel_tile_elements=threads
mixed_ub_parallel_scratch_bytes_by_threads=64:4096,128:4096,256:4128,512:8224,1024:16416
mixed_ub_parallel_dynamic_ub_bytes_by_threads=64:94208,128:94208,256:94240,512:98336,1024:106528
mixed_ub_parallel_output_path=simt_direct_gm
mixed_ub_parallel_mte3=false
mixed_ub_fused_threads=1024
mixed_ub_fused_payload_bytes=98304
mixed_ub_fused_scratch_bytes=16416
mixed_ub_fused_dynamic_ub_bytes=114720
mixed_ub_fused_stages=reset,prepare,plan,assign,rebuild
mixed_ub_fused_launches_per_row=1
mixed_ub_fused_output_path=simt_direct_gm
mixed_ub_fused_mte3=false
mixed_ub_fused_v2_threads=1024
mixed_ub_fused_v2_dynamic_ub_bytes=114720
mixed_ub_fused_v2_input_bytes=40960
mixed_ub_fused_v2_output_bytes=57360
mixed_ub_fused_v2_workspace_external=false
mixed_ub_fused_v2_epoch_compat=fixed_minus_two
mixed_ub_fused_v2_reset_fast_path=true
mixed_ub_fused_v2_scan=hillis_steele
mixed_ub_fused_v2_output_path=simt_direct_gm
mixed_ub_fused_v2_mte3=false
mixed_ub_fused_v2_warp_threads=1024
mixed_ub_fused_v2_warp_dynamic_ub_bytes=114720
mixed_ub_fused_v2_warp_size=32
mixed_ub_fused_v2_warp_count=32
mixed_ub_fused_v2_warp_scan=warp_prefix
mixed_ub_fused_v2_warp_block_barriers_per_scan=3
```

All mixed Plan/fused symbols must exist only in the dav-c310 library.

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
MF_LRU_COMPACT_PARALLEL_THREADS=128 \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub_parallel.log

MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SIMT_STRESS=1 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub_fused.log

MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SIMT_STRESS=1 \
MF_A5_SIMT_PERF_REPEATS=100 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v2 \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub_fused_v2.log

MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SIMT_STRESS=1 \
MF_A5_SIMT_PERF_REPEATS=100 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v2_warp \
python3 test/python/acc_offload/test_simt_operators_npu.py -v \
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub_fused_v2_warp.log
```

Compare the differential fingerprints and the three workload summaries:

```bash
grep -h 'external_state_sha256=' \
  /workspace/logs/lru_plan_mixed_ub_fused*.log

grep -h 'PRODUCTION_SIMT_LRU_.*_PERF_PASS\|FRESH_DETERMINISM_PASS' \
  /workspace/logs/lru_plan_mixed_ub_fused*.log
```

Each performance line reports mean/min/p50/p95/p99/max. Fresh measures the
new-request path; all-hit is primed outside the timer; partial-hit reconstructs
an equivalent 1024-hit/1024-miss state before every timed invocation.

For `1/2048/4096/4096`, either mixed mode must not print
`SIMT_LRU_PLAN_FALLBACK`. Compare every public state tensor, including fresh
state, state continuation, duplicates, invalid tokens, epoch reset, all-hit,
all-miss, and partial overlap cases.

The 128-lane path remains the first validated parallel baseline. The 1024-lane
path is the current frozen performance baseline for fused V1. For each value,
start a new process, require semantic-matrix correctness, then run 100
fresh-state repetitions. Only stable candidates proceed to 1000. The critical
server questions are Bisheng specialization support and each lane count's
convergent barrier behavior; a mismatch must be diagnosed before changing
algorithm semantics.

After the package builds, the controlled 100-repeat sweep is:

```bash
for threads in 64 128 256 512 1024; do
  MF_RUN_A5_SIMT_TESTS=1 \
  MF_RUN_A5_SIMT_STRESS=1 \
  MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel \
  MF_LRU_COMPACT_PARALLEL_THREADS="$threads" \
  python3 test/python/acc_offload/test_simt_operators_npu.py -v \
    2>&1 | tee "/workspace/logs/lru_plan_parallel_${threads}.log"
done
```

For fused V1, correctness gates precede timing. In a fresh process require:

1. the production-shape semantic matrix;
2. fresh-state 100 repetitions;
3. all-miss followed by all-hit state continuation;
4. duplicate Top-K and duplicate-resident cases;
5. invalid token/LRU and epoch-reset cases;
6. 1000 repetitions only after all prior checks pass.

Compare all externally visible tensors against both `simt_gm` and the frozen
1024-lane `mixed_ub_parallel` backend, including `last_req_ids`,
`slot_to_token`, `lru_slots`, `current_slots`, `miss_count`, `miss_tokens`,
`miss_slots`, `token_mark`, `token_pos`, and `epochs`.

Each loop body starts a distinct Python process, which is required because
both selectors are cached. Stop the sweep immediately after any device error.

For the second gate, rerun only after the 100-repeat matrix is clean:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
MF_A5_SIMT_REPEATS=1000 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel \
MF_LRU_COMPACT_PARALLEL_THREADS=128 \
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

export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused

export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v2

export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v2_warp
```

Keep SparseCopy on AIV/DataCopyPad. Do not use `simt_all` for registered Host
DVA. Require HTTP 200, a live EngineCore after subsequent requests, and no
507034/507035.

### SparseCopy K/V-pair contract

`ComputeLruResidentAddrs` packs the descriptors as all K tasks followed by all
V tasks and produces `task_count = 2 * total_valid_misses`. AIV SparseCopy
consumes exactly this paired layout (`size_ = task_count / 2`). Odd standalone
task lists are outside the production contract and must not be used as
correctness expectations.

A5 has validated even-task NPU-to-NPU, NPU-to-registered-Host,
registered-Host-to-NPU, and unaligned NPU-to-registered-Host copies. Run the
real three-operator correctness chain in both directions with:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SPARSE_KV_PIPELINE=1 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v3 \
python3 test/python/acc_offload/test_simt_operators_npu.py \
  TestA5SimtOperators.test_sparse_kv_three_operator_pipeline \
  TestA5SimtOperators.test_sparse_kv_pipeline_shuffled_state \
  TestA5SimtOperators.test_sparse_kv_pipeline_duplicate_and_invalid_topk -v
```

The tests pass the device `miss_count`, descriptor arrays, and device
`task_count` directly between kernels. Python does not reconstruct the
addresses. Cases cover fresh, 25/50/75/100% hit, duplicate Top-K positions,
invalid Top-K, K/V distinction, slot selection, and zero-copy all-hit.

The shuffled case uses fixed seed `20260812`, shuffled Top-K, 1024 resident
tokens in non-prefix slots, and a shuffled old LRU. It must report 1024 misses
and 2048 paired copy tasks in both directions.

For the 1000-repeat stage and end-to-end latency matrix:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_SPARSE_KV_PIPELINE_PERF=1 \
MF_A5_SPARSE_KV_PIPELINE_WARMUP=10 \
MF_A5_SPARSE_KV_PIPELINE_REPEATS=1000 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v3 \
python3 test/python/acc_offload/test_simt_operators_npu.py \
  TestA5SimtOperators.test_sparse_kv_pipeline_latency -v \
  2>&1 | tee /workspace/logs/sparse_kv_pipeline_v3_1000.log
```

The first timing mode synchronizes after each stage and reports LRU, address,
and copy latency separately. The end-to-end mode submits all three operations
and synchronizes only once. State preparation and registered-memory setup are
outside both timing intervals. Every record includes miss count, even task
count, K/V token byte sizes, and copied bytes. The defaults are 32/48 bytes for
lightweight correctness. Set `MF_A5_SPARSE_KV_TOKEN_BYTES_K` and
`MF_A5_SPARSE_KV_TOKEN_BYTES_V` to production values before drawing copy
bandwidth conclusions. Set
`MF_A5_SPARSE_KV_PIPELINE_DIRECTIONS=host_to_npu` or `npu_to_host` to restrict
the default bidirectional matrix.

Each workload additionally prints `SPARSE_KV_PIPELINE_TIMING_COMPARISON` with:

```text
stage_sync_sum_mean_ms
pipeline_mean_ms
pipeline_minus_stage_sync_sum_ms
```

The first value is the sum of three separate submit+synchronize diagnostics.
It is not a device-only stage estimate, so the delta must not be labelled as
kernel execution overhead. It quantifies the observed difference between
three independent synchronization boundaries and the real one-final-sync
pipeline timing policy.

### Host/device synchronization audit

The current source path is fully device-side between the three submissions:

1. `mf_acc_offload.py::lru_resident_compact` forwards tensor `data_ptr()` values;
   it does not call `.cpu()`, `.item()`, or synchronize.
2. `acc_offload_operators_launch.cpp::AccOffloadLruCompact` obtains
   `c10_npu::getCurrentNPUStream(devIdx)` and submits Compact through
   `RunOpApiV2`.
3. `mf_acc_offload.py::compute_lru_resident_addrs` forwards the device
   `miss_count/miss_tokens/miss_slots` storage directly. The C++ launcher uses
   the same current stream.
4. `OffloadComputeLruResidentAddrsSimtOps` writes descriptor arrays and
   `num_tokens_buffer` on device. No Host code reads the count.
5. `mf_acc_offload.py::sparse_copy` forwards those four device buffers. The AIV
   SparseCopy kernel reads `task_count` from GM in `OffloadSparseCopyKernel::Init`.
6. `AccOffloadSparseCopy` again submits on the same current NPU stream. Stream
   ordering supplies LRU-to-Addr and Addr-to-Copy dependencies; this path adds
   no explicit event or intermediate synchronize.

Registered Host buffers are registered during setup, and
`get_device_address()` produces the DVA placed into descriptors. SparseCopy's
AIV/DataCopyPad kernel accesses that DVA directly. The audited submission path
contains no per-task Host callback or D2H scalar round trip. `RunOpApiV2` still
contributes normal framework dispatch cost; only A5 timing/profiling can
quantify any implicit runtime overhead beyond the explicit source path.

### ResidentAddrs Parallel V1 validation

`mixed_simt_parallel` is an opt-in production-shape backend. Its 1024-lane
mixed VF performs one validation pass and two stable warp-prefix scans; the
generic pure-SIMT implementation remains `simt_serial`. Because the selector is
cached per process, run the same boundary matrix in two fresh processes and
compare `oracle_sha256`:

```bash
for backend in simt_serial mixed_simt_parallel; do
  MF_RUN_A5_SIMT_TESTS=1 \
  MF_RUN_A5_RESIDENT_ADDRS_MATRIX=1 \
  MF_LRU_RESIDENT_ADDRS_IMPL=${backend} \
  python3 test/python/acc_offload/test_simt_operators_npu.py \
    TestA5SimtOperators.test_resident_addresses_parallel_boundary_matrix -v
done
```

The matrix covers 0/1, warp boundaries 31/32/33, 512, tile boundaries
1023/1024/1025, 1536, and 2047/2048, with duplicate tokens, shuffled slots,
non-identity block table, and interleaved invalid token/slot/block entries.

Run the isolated 1000-repeat A/B similarly:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
MF_RUN_A5_RESIDENT_ADDRS_PERF=1 \
MF_A5_RESIDENT_ADDRS_WARMUP=10 \
MF_A5_RESIDENT_ADDRS_REPEATS=1000 \
MF_LRU_RESIDENT_ADDRS_IMPL=mixed_simt_parallel \
python3 test/python/acc_offload/test_simt_operators_npu.py \
  TestA5SimtOperators.test_resident_addresses_production_performance -v
```

Finally rerun the existing bidirectional three-operator pipeline with
`MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v3` and
`MF_LRU_RESIDENT_ADDRS_IMPL=mixed_simt_parallel`. Production logs must contain
`[RESIDENT_ADDRS_IMPL] backend=mixed_simt_parallel` and no
`[RESIDENT_ADDRS_FALLBACK]`; a fallback timing is not a Parallel V1 result.

### vLLM regression checklist

The A5 V3 integration milestone has observed all of the following in one
successful request log:

```text
Sparse KV offload registered layers
host_pool_mapping kind=halHostRegister_dva
sparse_copy_d2h
lru_resident_compact
compute_lru_resident_addrs
sparse_copy_h2d
[SIMT_LRU_FUSED_V3] backend=mixed_ub_fused_v3
POST /v1/completions 200 OK
```

Archive the log and require no `SIMT_LRU_PLAN_FALLBACK` before declaring an E2E
regression pass. This checklist proves routing and stability, not language
quality or throughput; deterministic output parity and full vLLM performance
remain separate measurements.

## 5. Submit/synchronize performance matrix

The already measured production-shape baselines are:

```text
simt_gm:  mean 2.325 ms, max 3.144 ms
mixed_ub: mean 1.508 ms, max 3.056 ms
mixed_ub_parallel/128: mean 0.463 ms over 1000 repetitions
mixed_ub_parallel/1024: mean about 0.439-0.444 ms over 1000 repetitions
aiv_all: mean about 0.368 ms in the same submit+synchronize harness
```

These are whole Compact submit+synchronize measurements, not kernel-only
profiles. Record the same metric in separate processes for 64/256/512/1024;
do not make any algorithm or storage change during the sweep.

## 6. Fused V3 steady-state and publication experiment

V2-warp is the frozen comparison point. V3 direct-GM changes three normal-path
operations: parallel first-position `atomicMin`, global resident-owner
`atomicMax`, and an all-hit continuation that avoids miss scans. V3-MTE3 has
identical business logic and changes only final publication through a disjoint
SIMD-produced 57344-byte staging tail.

Build and install once with the same A5 architecture settings used by V2. In
fresh processes, run the complete suite for each backend:

```bash
for backend in mixed_ub_fused_v2_warp mixed_ub_fused_v3 mixed_ub_fused_v3_mte3; do
  MF_RUN_A5_SIMT_TESTS=1 \
  MF_RUN_A5_SIMT_STRESS=1 \
  MF_A5_SIMT_REPEATS=1000 \
  MF_A5_SIMT_PERF_REPEATS=1000 \
  MF_LRU_COMPACT_PLAN_IMPL="$backend" \
  python3 test/python/acc_offload/test_simt_operators_npu.py -v \
    2>&1 | tee "/workspace/logs/lru_${backend}_1000.log"
done
```

Require matching `external_state_sha256` values for reset and semantic
matrices. Compare every external tensor for fresh, all-hit, partial-hit,
duplicates, invalid Top-K/LRU, and epoch cases. A compile or runtime failure in
V3-MTE3 must not block validation of direct-GM V3.

The optional 25%/75% hit sweep is:

```bash
for backend in mixed_ub_fused_v2_warp mixed_ub_fused_v3; do
  MF_RUN_A5_SIMT_TESTS=1 \
  MF_RUN_A5_SIMT_HIT_RATIO_SWEEP=1 \
  MF_A5_SIMT_PERF_REPEATS=1000 \
  MF_LRU_COMPACT_PLAN_IMPL="$backend" \
  python3 test/python/acc_offload/test_simt_operators_npu.py -v \
    2>&1 | tee "/workspace/logs/lru_${backend}_ratio.log"
done
```

For low-intrusion direct-GM stage timing, use a separate process. Eight
`clock()` stamps are written into V3's otherwise internal token-mark workspace;
the test prints seven cycle deltas:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v3 \
MF_LRU_COMPACT_V3_PROFILE=1 \
python3 test/python/acc_offload/test_simt_operators_npu.py \
  TestA5SimtOperators.test_lru_compact_v3_stage_profile -v
```

`clock()` instrumentation is diagnostic and must remain disabled for latency
comparisons. The MTE3 experiment still requires explicit confirmation of
SIMD-staging visibility, five aligned copies, and completion at kernel return.

## 7. Deferred profiler A/B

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
