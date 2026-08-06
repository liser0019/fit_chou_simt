# SIMT LRU production-scale audit

## Scope and evidence

Baseline: `95338a8478545649db2a466e13c8ddf24cc388b7`.

Target server shape:

```text
num_reqs=1, topk=2048, capacity=4096, max_token=4096
```

The local workstation has no CANN, Bisheng, torch-npu, or A5 device.  Device
compile, correctness, and timing claims in this document therefore remain
server validation items.  The reported production failure is the server log
for `OffloadLruCompactSimtOps`: error 507034, Vector Core execution timeout.

## Implementations compared

| implementation | location | provenance | row parallelism | lookup/compaction complexity | device evidence |
|---|---|---|---|---|---|
| colleague SIMT | `src/acc_offload/csrc/operators/acc_offload_lru_compact_simt.cpp` | tracked in the current baseline | one thread owns one row | `O(capacity*topk + topk^2)` | small test passed; production timed out |
| earlier AI SIMT proposal | `/home/welt/workspace/op_simt/memfabric-hybrid_kvoffload/src/acc_offload/csrc/generated/` | untracked files in `release_kv_miss@f2698786`; no Git commit | multiple VF threads cooperate on one row | uses mark/position, but stable ranks are `O(capacity^2 + topk^2)` | proposal explicitly says not compiled/run |
| AIV reference | `src/acc_offload/csrc/operators/acc_offload_lru_compact.h` | tracked production reference | one AIV owns one row | `O(capacity + topk + max_token-on-rollover)` | existing fallback |
| CPU oracle | vLLM-Ascend `sparse_kv_offload.cpp` | running CPU reference | CPU thread owns one row | `O(capacity + topk + max_token-on-rollover)` | established semantic oracle |

Provenance fingerprints used for this comparison:

```text
colleague Compact at baseline 95338a84:
  227e71afbe006dba95e28b479d8592c8bc37a2effcf9572df8b67829bba9e4e8
colleague Addrs at baseline 95338a84:
  838fa779424f2387e6c1ebef1ad9992834ad2b12ebd52b3eed45030c1de8a046
old AI generated Compact .cpp/.h:
  ae34fefe84d6259821a4818ff2a518e018158be211e8e3d14734ffaaf5fb1cff
  9289af1d3067b9e9f677097415078d5df6c0208638afcabbf4231a94d85a1058
old AI generated Addrs .cpp/.h:
  8f1a8d99fef551750eba0e070ef319b233f011ed8484b507c5ff01c247af5448
  20c905c06d7f86145e49781bbcc6ed8314d085068610b07337a46b0bce909935
```

## Confirmed production root cause

The colleague Host launcher computes:

```text
threads_per_block = min(128, max_token / capacity)
```

For the target shape this is one thread.  Its row kernel scans every Top-K
token for every resident slot twice and scans Top-K prefixes to deduplicate and
propagate duplicates.  The dominant worst-case comparison count is roughly:

```text
2 * 4096 * 2048 + 2 * (2048 * 2047 / 2) ~= 20,969,472
```

Changing only `threads_per_block` cannot help because additional threads own
different request rows.  With `num_reqs=1`, they exit without helping row zero.

## Why the earlier AI proposal is not the drop-in fix

The proposal correctly introduced per-row SIMT phases and used
`token_mark_workspace`, `token_pos_workspace`, and `epochs`.  It is useful as
an ABI and phase-ownership reference.  Its deterministic stable compaction,
however, computes every element's rank by scanning all predecessors.  The
proposal's own design document labels this an `O(N^2)` correctness prototype
and explicitly records that no CANN 9.1 compile or Ascend 950 run occurred.

## Semantic oracle

The optimized default must reproduce the current CPU/AIV compatibility
semantics:

- the first Top-K occurrence is stored in `token_pos`;
- resident hits update that first position in old LRU order, so the last
  matching resident slot wins if resident state contains duplicate tokens;
- every valid Top-K position whose `current_slots` entry is negative becomes a
  miss, including later duplicate positions;
- miss rank `m` receives evictable rank `m`;
- final order is `unassigned evictable + assigned miss + hit`.

This differs from the colleague kernel, which deduplicates misses and propagates
one assigned slot to later duplicate Top-K positions.

## Optimization plan

Keep the public ABI, AIV SparseCopy, registered Host mapping, and split device
libraries unchanged.  Replace only the SIMT Compact default with a phased,
linear-complexity implementation:

1. a one-thread reset phase handles request-ID changes;
2. 128 threads initialize outputs and invalidate speculative suffix slots;
3. one ordering thread builds the epoch mark/position index, classifies the old
   LRU exactly once, and constructs stable hit/evictable/miss plans;
4. 128 threads commit independent miss assignments;
5. 128 threads rebuild the final LRU from the stable plan.

The order-sensitive portion remains serial by design, but its work is linear:
approximately `O(max_token + capacity + topk)`, not tens of millions of nested
GM comparisons.  Independent initialization, invalidation, assignment, and
scatter work is shared by the block.  Separate same-stream kernel launches are
used as phase boundaries so the implementation does not invent an unverified
CUDA-style block barrier API.

The original colleague kernel remains available as a legacy device symbol for
rollback/source-level A/B.  Shapes that do not satisfy the optimized scratch
contract fall back to it rather than risking an out-of-bounds workspace access.

## Server gates

Before vLLM, the server must prove:

1. Bisheng accepts all phased kernels with `dav-3510 --enable-simt`;
2. the target shape completes without 507034;
3. every external state tensor exactly matches the CPU/AIV oracle;
4. 100 repeated target-shape runs are bitwise deterministic;
5. the registered Host three-op chain still uses SIMT Compact/Addrs plus
   AIV/DataCopyPad SparseCopy;
6. only then run vLLM first with CPU copy, then with sparse copy.
