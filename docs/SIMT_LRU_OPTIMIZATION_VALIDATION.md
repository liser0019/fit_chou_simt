# SIMT LRU optimization validation

## Local environment

```text
CANN/Bisheng: unavailable
torch/torch_npu: unavailable
NPU: unavailable
Python: 3.14.6
```

Consequently this is an offline validation report, not an A5 pass report.

## Static and semantic results

| check | result |
|---|---|
| Python AST compile for CPU and NPU tests | PASS |
| package install script `bash -n` | PASS |
| `git diff --check` | PASS |
| CPU/AIV compatibility oracle vs phased model, duplicate/invalid inputs | PASS, 10,000 randomized cases |
| production-shape CPU oracle determinism | PASS, 100/100 identical states |
| production source has no predecessor-scan loop in default phased section | PASS |
| original colleague kernel retained | PASS, `OffloadOpsLruCompactLegacy` |
| exact dynamic-symbol validation | PASS, `nm --defined-only` plus exact final-field match |
| legacy fallback diagnostic | PASS, `[SIMT_LRU_FALLBACK]` with all dimensions |
| public `OffloadOpsLruCompact` ABI | unchanged |
| AIV/DataCopyPad SparseCopy and registered Host mapping | unchanged |
| SIMT Resident Addrs source | unchanged |

The local executable command was:

```bash
python3 test/python/acc_offload/test_simt_operators.py
python3 -m py_compile \
  test/python/acc_offload/test_simt_operators.py \
  test/python/acc_offload/test_simt_operators_npu.py
bash -n script/run_pkg_maker/install.sh
git diff --check
```

## Complexity change

For `topk=2048`, `capacity=4096`, `max_token=4096`:

```text
legacy colleague path:
  roughly 20,969,472 serial comparisons in the worst case

phased default path:
  reset (only on request change): capacity
  prepare: topk + capacity, shared across 128 threads
  ordered plan: max_token clear only on epoch reset,
                topk mark + capacity classify + capacity compact + topk miss
  assign/rebuild: topk + capacity, shared across 128 threads
```

There is no `capacity*topk`, `topk^2`, or `capacity^2` loop in the new default
plan.  The order-sensitive thread still performs linear scalar GM work.  This
is a deliberate correctness/performance compromise until an installed CANN
barrier/scan primitive is proven on the target server.

## Code-review findings

### Fixed

- Removed the production one-thread-per-row nested lookup bottleneck.
- Restored CPU/AIV duplicate Top-K compatibility instead of silently using the
  colleague kernel's deduplicate-and-propagate behavior.
- Uses `int64_t` for row/slot/top-k address products.
- Guards the optimized scratch contract (`capacity <= max_token`,
  `topk <= max_token - 2`) and checked index products before dispatch.
- Avoids signed epoch underflow and separates negative epoch marks from
  non-negative slot scratch values.
- Submits rows one at a time so separate private SIMT DCaches do not write
  adjacent request rows concurrently.
- Rejects prefix-only `nm` matches, so `OffloadOpsLruCompactLegacy` can no
  longer satisfy the required `OffloadOpsLruCompact` installation check.
- The production device stress test now recreates every tensor and workspace
  for each iteration and compares all seven external outputs, instead of
  turning repetitions 2..100 into all-hit state transitions.
- Unsupported production shapes emit `[SIMT_LRU_FALLBACK]` before launching
  the retained thread-per-row implementation.

### Server confirmation required

- Bisheng acceptance of multiple phased `__global__` kernels in this TU.
- Same-stream kernel-boundary visibility for direct SIMT GM/DCache stores.
- Exact latency and launch overhead of five phases per request row.
- 100-run bitwise device determinism at the production shape.
- End-to-end vLLM HTTP 200 and continued EngineCore health.

The server commands and pass markers are in
`SIMT_REGISTERED_HOST_TEST_PLAN.md`.  A 507034/507035 must terminate the test
process; recover/restart the device environment before running another case.
