# Ascend950 SIMD+SIMT UB Probes

This directory is an isolated compiler/runtime probe. It does not change the
production LRU, resident-address, SparseCopy, public ABI, vLLM integration, or
the dual-device-library build.

## What it proves

The small Probe C exercises one mixed translation unit:

```text
GM input
  -> AscendC DataCopyPad (MTE2)
  -> TBuf / LocalTensor in UB
  -> asc_vf_call<__simt_vf__ callee>
  -> 128 SIMT threads add one in UB
  -> AscendC DataCopyPad (MTE3)
  -> GM output
```

The runtime test checks ten element counts, including non-block-aligned tails,
and repeats the complete test 100 times by default. Success is reported only
after stream synchronization and byte-for-byte value validation.

## Why the function declarations look this way

The declarations intentionally follow CANN arch35 built-in operators rather
than CUDA conventions:

```cpp
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void SimtFunction(
    __ubuf__ int32_t *data, uint32_t count);

extern "C" __global__ __vector__ void OuterKernel(...);
```

The closest installed/official references are:

- `erfinv/arch35/erfinv_dag.h`, which declares `ErfinvSimtCompute` with
  `__simt_vf__ __aicore__ LAUNCH_BOUND(...)` and invokes it with
  `asc_vf_call` over `LocalTensor::GetPhyAddr()`.
- `pool_3d_common/op_kernel/arch35/avg_pool_3d_simt.h`, which calls
  `DataSyncBarrier<MemDsbT::UB>()` before passing `__ubuf__` storage to
  `asc_vf_call`.
- `sparse_softmax_cross_entropy_with_logits/arch35/`, which passes several
  `TBuf`/`LocalTensor` physical addresses to an `asc_vf_call` callee.

The literal `__simt_vf__` not appearing in `asc/include` is not evidence that
it is unavailable. It is a compiler language qualifier used directly by CANN
arch35 operator sources, not an ordinary declaration expected in that include
tree.

## Compilation model

This is not a pure-SIMT global kernel. The outer launch is a vector kernel,
and the SIMT vector function is invoked from inside it. Therefore the default
device compilation is:

```bash
--cce-aicore-arch=dav-c310
```

It intentionally does not use:

```bash
--npu-arch=dav-3510 --enable-simt
```

Those flags are used by this repository's pure-SIMT global kernels. The local
CANN `common_functions.h` enables `asc_vf_call` for the dav-3510 vector context
through `SPLIT_CORE_VEC`; the mixed CANN production operators likewise use an
AIV outer kernel. This compiler choice still requires confirmation with the
exact Bisheng 15.0.5 installation on the A5 server.

Probe C uses `TPipe::InitBuffer` for a fixed 1024-byte UB allocation. It does
not request Host-supplied dynamic UB. Consequently its launch is
`<<<1, nullptr, stream>>>`, matching existing AIV operators in this project;
the second argument is not being used as a pure-SIMT dynamic-UB size.

## Build and static verification on the A5 server

Start from a clean shell with the CANN environment loaded, then run:

```bash
cd /workspace/src/fit_chou_simt_test_7d48d38
git switch perf/simt-lru-plan-opt

source /usr/local/Ascend/cann-9.1.0/set_env.sh
export CANN_ROOT=/usr/local/Ascend/cann-9.1.0
export CANN_ARCH_ROOT=/usr/local/Ascend/cann-9.1.0/x86_64-linux
export ASCEND_MIXED_AIV_ARCH=dav-c310

bash test/simt_probe/build_probe.sh \
  /workspace/build/mixed_vf_ub_probe
```

The script performs, in order:

1. one-TU mixed device compilation;
2. device-library link;
3. ACL runtime-runner compilation;
4. exact exported-symbol validation;
5. launch-kind diagnostic symbol printing;
6. `readelf -d` and `ldd` checks.

Expected terminal marker:

```text
MIXED_VF_UB_PROBES_BUILD_PASS
```

Do not proceed to runtime if compilation, linking, or dependency checks fail.
In particular, save the complete Bisheng/cce-ld output if it reports multiple
launch kinds.

## Runtime verification

After the build passes, use a fresh NPU process/context:

```bash
export PROBE_OUTPUT_DIR=/workspace/build/mixed_vf_ub_probe
bash test/simt_probe/run_probe.sh 0 100
```

Expected terminal marker:

```text
MIXED_VF_UB_PROBE_PASS device=0 repetitions=100 cases_per_repetition=10
MIXED_VF_UB_88K_PROBE_PASS device=0 repetitions=100 payload_bytes=90112
```

The tested counts are `1, 7, 8, 31, 32, 33, 127, 128, 255, 256` int32
elements. Every kernel invocation is synchronized before its output is copied
to the CPU and checked.

If a device exception such as 507034/507035 occurs, stop subsequent NPU tests,
save the log, and restore the device/container before retrying.

## Production-shape 88 KiB capacity/copy probe

The second probe allocates one contiguous 88 KiB `TBuf`. Threads in the one
SIMT VF invocation share this workspace; it is not replicated per thread. This
iteration asks the outer AscendC kernel to create only the `slot_to_token`
sub-LocalTensor at the nonzero 8 KiB offset and pass its `GetPhyAddr()` value as
the VF's only UB pointer. The VF performs no UB pointer arithmetic. All seven
regions still participate in MTE2/MTE3 copies, but only `slot_to_token` is
expected to change. There is
deliberately no `TQue` and no double buffering.

| Buffer | UB range | Payload |
| --- | ---: | ---: |
| `topk_indices` | 0-8 KiB | 8 KiB |
| `slot_to_token` | 8-24 KiB | 16 KiB |
| `lru_slots` | 24-40 KiB | 16 KiB |
| `current_slots` | 40-48 KiB | 8 KiB |
| `miss_tokens` | 48-56 KiB | 8 KiB |
| `token_mark` | 56-72 KiB | 16 KiB |
| `token_pos` | 72-88 KiB | 16 KiB |

The hardware UB total being 256 KiB does not prove that all 256 KiB is
available to user LocalTensor payloads. Compiler bookkeeping, alignment,
temporary resources, and SIMT DCache sharing still apply. Consequently the
88 KiB probe's Bisheng resource allocation and runtime result are
`NEEDS_SERVER_CONFIRMATION`.

## Result status

The small Probe C pattern (`MTE2_V -> asc_vf_call -> V_MTE3`) was reported as
passing 1000 cases on the target A5 server. A subsequent seven-`TBuf` 88 KiB
experiment compiled, and succeeded when the VF touched only the first buffer,
but raised 507035 when it also touched another independent `TBuf`. A following
single-allocation/two-outer-derived-address test also raised 507035. The current
single nonzero-offset address variant distinguishes an address-range problem
from a multiple-UB-argument problem; its runtime status is
`NEEDS_SERVER_CONFIRMATION`. Production Plan remains unchanged.
