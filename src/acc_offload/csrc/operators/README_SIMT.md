# A5 SIMT acc-offload kernels

The A5 package path can build the original AIV operators, the three colleague-
provided SIMT operators, or the mixed SIMT-LRU/AIV-SparseCopy combination.
The two SparseCopy implementations remain separate source files: the original
AIV implementation uses `DataCopyPad`; the SIMT implementation uses scalar
global LD/ST. Neither implementation is rewritten by the selector.

## Build

Source the CANN 9.x environment, then run:

```bash
bash script/build_acc_offload_simt.sh
```

The default architecture is `dav-3510`. Toolchains that expose a different A5
architecture alias can override it:

```bash
ASCEND_SIMT_NPU_ARCH=dav-c310 bash script/build_acc_offload_simt.sh
```

The registered-host integration adds a per-operator selector so A/B testing
does not require another source checkout:

```bash
# Safe default/auto: keep the registered-host-proven aiv_all combination.
MF_ACC_OFFLOAD_KERNEL_IMPL=auto bash memfabric_hybrid-*.run ...

# Original LRU/Addrs and original AIV/DataCopyPad SparseCopy.
MF_ACC_OFFLOAD_KERNEL_IMPL=aiv_all bash memfabric_hybrid-*.run ...

# SIMT LRU/Addrs with proven AIV/DataCopyPad SparseCopy.
MF_ACC_OFFLOAD_KERNEL_IMPL=simt_lru bash memfabric_hybrid-*.run ...

# SIMT LRU/Addrs and colleague-provided SIMT LD/ST SparseCopy.
MF_ACC_OFFLOAD_KERNEL_IMPL=simt_all bash memfabric_hybrid-*.run ...
```

The installer writes an architecture and per-operator manifest to
`lib64/acc_offload_kernel_impl.info`, for example:

```text
mode=simt_lru
aiv_npu_arch=dav-c310
simt_npu_arch=dav-3510
lru_resident_compact=simt
compute_lru_resident_addrs=simt
sparse_copy=aiv_datacopypad
kernel_library_aiv=libmf_hybm_accoffload_kernel_aiv.so
kernel_library_simt=libmf_hybm_accoffload_kernel_simt.so
```

`simt_lru` deliberately uses two device libraries. The dav-c310 library contains
SparseCopy plus the experimental mixed-vector UB Plan; the pure-SIMT library
contains phased Compact and Resident Addrs and is compiled for
`dav-3510 --enable-simt`.
The Host launch library retains both as `DT_NEEDED` dependencies with
`--no-as-needed` and loads them from `$ORIGIN`. AIV and SIMT objects are never
passed to the same device-library link operation.

An explicit mode fails the install instead of silently omitting the operator
library when Bisheng compilation fails.

The Plan backend is selected internally without changing the public ABI:

```bash
# Stable default: existing scalar-GM pure-SIMT Plan.
export MF_LRU_COMPACT_PLAN_IMPL=simt_gm

# Experimental production-shape mixed-vector UB Plan.
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub

# Experimental deterministic thread-sweep mixed-UB Plan.
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_parallel

# Experimental single-kernel Reset/Prepare/Plan/Assign/Rebuild fusion.
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused

# Fused V2: 40 KiB input, UB-local token workspace, reset fast path.
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v2

# Fused V2 plus 32-lane warp-prefix stable scans.
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v2_warp

# Fused V3: deterministic UB atomics plus all-hit continuation.
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v3

# V3 publication experiment: SIMD staging followed by MTE3.
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub_fused_v3_mte3

# Optional compile-time-specialized lane count; defaults to the validated 128.
export MF_LRU_COMPACT_PARALLEL_THREADS=256
```

Both mixed backends are gated to `topk=2048`, `capacity=4096`, and
`max_token=4096`; other shapes log a fallback and use `simt_gm`. The serial
`mixed_ub` backend uses one contiguous 88 KiB dynamic-UB workspace. The
`mixed_ub_parallel` keeps the seven payload offsets unchanged and supports
compile-time-specialized 64, 128, 256, 512, and 1024-lane VFs. The default is
the validated 128-lane path. Tile width equals lane count; every specialization
uses the same deterministic tiled scan and no atomics, double buffering, or
MTE3. Scratch and total dynamic UB are:

```text
threads  scratch bytes  dynamic UB bytes
64       4096           94208
128      4096           94208
256      4128           94240
512      8224           98336
1024     16416          106528
```

Both selectors are cached once per process, so thread sweeps require one
process per value. An unsupported thread string logs an explicit error and
uses `simt_gm`; it is never silently changed to another parallel width.

`mixed_ub_fused` is the A5-validated 1024-lane fused golden. It
preserves the seven golden 88 KiB region offsets, appends an 8 KiB
`miss_slots` region and 16416 bytes of scan/control scratch, and launches one
114720-byte dynamic-UB mixed kernel per row. Reset, Prepare, the validated
Hillis-Steele Plan, Assign, and Rebuild communicate only through that UB
lifetime. Final externally visible state is published with parallel SIMT
direct-GM stores; V1 deliberately does not use MTE3, atomics, warp scans,
double buffering, or a new-request fast path. A5 production, continuation, and
semantic-matrix tests passed; its measured mean submit+synchronize latency was
0.244 ms over 1000 fresh-state repetitions.

`mixed_ub_fused_v2` preserves V1's 114720-byte layout and direct-GM output but
copies only the true input arrays (`topk_indices`, `slot_to_token`, and
`lru_slots`), reducing large-array MTE2 input from 90112 to 40960 bytes.
`token_mark/token_pos` remain ABI parameters but are rebuilt in UB and never
read or published by V2. Epoch compatibility is published as `-2`. A
new-request path stably ranks valid Top-K positions, keeps duplicate positions
as independent misses, and directly constructs the identity-LRU rotation.

`mixed_ub_fused_v2_warp` shares all V2 business logic and changes only the
stable scan. Thirty-two 32-lane warps use `asc_shfl_up`; warp 0 prefixes the 32
warp totals. This reduces each scan from eleven to three full-block barriers.
Both V2 backends have passed A5 correctness and 1000-repeat performance runs.
The warp backend measured 0.018 ms fresh, 0.469 ms all-hit, and 0.335 ms at
50% hit/50% miss. The existing
`simt_gm`, serial `mixed_ub`, and `mixed_ub_parallel` backends are unchanged and
remain available as rollback/parity references.

`mixed_ub_fused_v3` keeps the V2-warp layout and reset path. It uses UB
`asc_atomic_min` to build the duplicate-safe first Top-K position in parallel,
and UB `asc_atomic_max` to elect the global last old-LRU resident owner. The
latter removes V2's quadratic later-lane search. A block-wide any-miss
reduction skips the two miss scans and miss-only work when all valid Top-K
positions are resident. `MF_LRU_COMPACT_V3_PROFILE=1` records eight device
clock stamps in the otherwise internal `token_mark` workspace.

`mixed_ub_fused_v3_mte3` is deliberately separate. It expands dynamic UB from
114720 to 172064 bytes, copies 57344 bytes of final array state through a SIMD
identity VF into a disjoint staging tail, then uses `V_MTE3` and five aligned
UB-to-GM copies. Scalars remain direct GM. This follows the documented
SIMT-VF-to-SIMD-VF sequencing and does not retry the failed direct
SIMT-produced-dynamic-UB-to-MTE3 path. Both V3 backends are
independently selectable. Direct-GM V3 has passed A5 correctness and
1000-repeat performance runs. The MTE3 publication experiment reached runtime
but failed output correctness and is not a production candidate.

The serial `mixed_ub` and 128-thread `mixed_ub_parallel` production shapes have
been built and validated on A5. Bisheng acceptance, correctness, and
performance for 64/256/512/1024 remain `NEEDS_SERVER_CONFIRMATION`.

For A5 run-package installation, set the architecture explicitly even if the
container provides `lspci`:

```bash
export SOC_VERSION=ascend950pr_957b
export ASCEND_AIV_NPU_ARCH=dav-c310
export ASCEND_SIMT_NPU_ARCH=dav-3510
```

Resolution order for the AIV architecture is `ASCEND_AIV_NPU_ARCH`, then
`SOC_VERSION`, then PCI detection. Installation stops if none determines an
architecture. The same AIV setting is used by `copy_extend` and every selected
AIV operator translation unit.

## Tests

CPU reference and build-contract tests require only Python:

```bash
python3 test/python/acc_offload/test_simt_operators.py
```

After installing the package on an A5 host, run the device tests explicitly:

```bash
MF_RUN_A5_SIMT_TESTS=1 \
python3 test/python/acc_offload/test_simt_operators_npu.py -v
```

The public C/Python ABI is unchanged. The SIMT LRU implementation reuses
`token_mark_workspace` as per-thread compaction scratch. `token_pos_workspace`
and `epochs` remain present for compatibility with existing callers.

For `aiv_all` and `simt_lru`, the device test submits the byte sizes
`1, 7, 8, 31, 32, 33, 128, 257, 1024, 2049`
as one multi-descriptor batch, repeats it three times in both directions, and
synchronizes before every comparison.

SparseCopy has a paired K/V descriptor contract, not an arbitrary byte-copy
list contract. `ComputeLruResidentAddrs` emits descriptors as:

```text
[K0, K1, ... K(N-1), V0, V1, ... V(N-1)]
```

and writes `task_count = 2 * total_valid_misses`. The AIV SparseCopy divides
that count by two and partitions the K and V halves together. Therefore every
valid production submission has an even task count. Standalone tests also use
even task counts; an odd count is outside this internal operator contract.

The three-operator device test submits the real chain on one current NPU
stream:

```text
LruCompact -> ComputeLruResidentAddrs -> SparseCopy -> one synchronize
```

Neither `miss_count` nor `task_count` is read by the Host between submissions.
Enable the correctness chain with `MF_RUN_A5_SPARSE_KV_PIPELINE=1`. Enable the
stage-sync and single-final-sync latency matrix with
`MF_RUN_A5_SPARSE_KV_PIPELINE_PERF=1`. The lightweight correctness defaults are
32 bytes per K token and 48 bytes per V token. Set
`MF_A5_SPARSE_KV_TOKEN_BYTES_K` and `MF_A5_SPARSE_KV_TOKEN_BYTES_V` to the
actual workload sizes for copy-bandwidth measurements; every result prints
both sizes and the resulting total bytes.

The correctness matrix also includes a fixed-seed production case with shuffled
Top-K order, sparse resident slots, and a non-identity LRU permutation. This
prevents the integration test from passing merely because token, slot, and LRU
indices happen to be identical. The performance runner supports an untimed
warmup through `MF_A5_SPARSE_KV_PIPELINE_WARMUP` and reports both the sum of
three diagnostic submit+synchronize means and the real one-final-sync pipeline
mean. Their delta is a timing-policy comparison, not a pure device-overhead
measurement, because the diagnostic sum includes three separate synchronizes.

True A5/CANN testing established that the two SIMT LRU operators run, but the
colleague-provided SIMT SparseCopy raises an invalid GM/cross-device access
when scalar LD/ST targets registered Host DVA. Therefore `simt_all` is retained
only for NPU-to-NPU experiments. Its registered-Host tests are skipped before
kernel launch; registered-Host KV Offload must use `aiv_all` or `simt_lru`.

The randomized SIMT/AIV semantic comparison covers unique Top-K values only.
Repeated Top-K values currently differ: SIMT deduplicates them, while the
original AIV miss collection may retain repeated positions. The SIMT address
kernel is also retained as the generic serial reference.

### ResidentAddrs Parallel V1

In the serial SIMT implementation a lane owns a request. At production
`num_reqs=1`, lane 0 consequently scans all 2048 misses twice while the other
127 lanes return. The opt-in `mixed_simt_parallel` backend changes only the
production `num_reqs=1, 0<topk<=2048` path:

```text
1024 SIMT lanes
lane t -> miss t and miss t+1024
single load/validation/block-table lookup per item
two deterministic 32-lane warp-prefix scans
stable [all K][all V] direct-GM publication
```

The two item metadata records remain in scalar registers until both scans have
produced the final valid count; otherwise the V half cannot know its base
without rereading the input. A 288-byte dynamic UB contains only 32 warp
totals, 32 warp bases, and aligned control. Inactive lanes contribute a zero
flag but never return before `asc_syncthreads()`. Other shapes explicitly fall
back to the unchanged `simt_serial` implementation.

Select the experiment in a fresh process with:

```bash
export MF_LRU_RESIDENT_ADDRS_IMPL=mixed_simt_parallel
```

The default remains `simt_serial` until A5 Bisheng correctness and performance
are confirmed. LRU Compact, SparseCopy, registered Host DVA, and the public ABI
are unchanged.
