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

Probe C uses `TPipe::InitBuffer` for a fixed 1024-byte UB allocation. The
production-shape probe deliberately uses a different, documented mixed-kernel
allocation model: one `extern __ubuf__` dynamic array sized by the second
kernel-launch argument. The two allocation methods are not mixed in one
kernel.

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

## Runtime status

After the build passes, use a fresh NPU process/context:

```bash
export PROBE_OUTPUT_DIR=/workspace/build/mixed_vf_ub_probe
bash test/simt_probe/run_probe.sh 0 100
```

The small Probe C remains expected to pass:

```text
MIXED_VF_UB_PROBE_PASS device=0 repetitions=100 cases_per_repetition=10
```

The tested counts are `1, 7, 8, 31, 32, 33, 127, 128, 255, 256` int32
elements. Every kernel invocation is synchronized before its output is copied
to the CPU and checked.

The current 88 KiB MTE3 probe is retained as unresolved failure evidence. On
the target server it built and completed without 507035, but validation
reported:

```text
ERROR: iteration=0 index=0 expected=1 actual=0
```

It is not a gate for the production mixed Plan, whose output path now uses
direct SIMT GM stores rather than MTE3.

If a device exception such as 507034/507035 occurs, stop subsequent NPU tests,
save the log, and restore the device/container before retrying.

## Production-shape 88 KiB dynamic-UB and MTE3 history

The second probe no longer allocates its workspace with `TPipe::InitBuffer`.
It follows the CANN mixed SIMD+SIMT dynamic-memory model directly:

```cpp
extern __ubuf__ int32_t workspace[];

MixedVfUb88kProbeKernel<<<1, 88 * 1024, stream>>>(...);
```

There is exactly one dynamic-UB allocation method, one UB base passed to the
VF, and no `TBuf`, `TQue`, `LocalMemAllocator`, or double buffering. Because
the 88 KiB GM and UB payloads are contiguous and 32-byte aligned, the probe
uses one raw MTE2 `copy_gm_to_ubuf`; padding is unnecessary. After `MTE2_V`,
the VF updates all seven production regions in place from offset 0 through the
end of the 88 KiB workspace. After the already validated `V_MTE3` dependency,
the probe copies the full workspace back to GM with the arch3510 SIMD C API:

```cpp
asc_copy_ub2gm_align(output, workspace, 88 * 1024);
AscendC::PipeBarrier<PIPE_ALL>();
```

This is intentionally not the rejected low-level `copy_ubuf_to_gm` intrinsic.
The candidate is declared for `int32_t` in
`c_api/vector_datamove/vector_datamove.h`, is exposed through
`c_api/asc_simd.h`, and is the aligned UB-to-GM API for the vector target used
by this mixed translation unit. Whether the exact CANN 9.1.0/Bisheng 15.0.5
installation accepts and executes this 88 KiB call remains
`NEEDS_SERVER_CONFIRMATION`.

| Buffer | UB range | Payload |
| --- | ---: | ---: |
| `topk_indices` | 0-8 KiB | 8 KiB |
| `slot_to_token` | 8-24 KiB | 16 KiB |
| `lru_slots` | 24-40 KiB | 16 KiB |
| `current_slots` | 40-48 KiB | 8 KiB |
| `miss_tokens` | 48-56 KiB | 8 KiB |
| `token_mark` | 56-72 KiB | 16 KiB |
| `token_pos` | 72-88 KiB | 16 KiB |

The mixed-programming UB model reserves 8 KiB and requires at least 32 KiB for
SIMT Data Cache. The explicit 88 KiB dynamic-UB allocation, full-range VF
access, and direct SIMT GM output passed 1 and 100 repetitions on the target
A5 server. The later MTE3 output path did not expose the VF-updated contents;
manual event IDs, `InitSocState`, and additional barriers did not change the
zero output. MTE3 investigation is therefore frozen for this experiment.

## Result status

The small Probe C pattern (`MTE2_V -> asc_vf_call -> V_MTE3`) passed 1000 cases
on the target A5 server. Later 88 KiB variants that used
`TPipe::InitBuffer` while launching with a null dynamic-UB argument raised
507035 when the VF accessed a nonzero region. Those pointer/offset bisections
are closed: they did not first establish the documented 88 KiB dynamic-UB
launch allocation. The first explicit-dynamic-UB attempt then stopped at
compile time because `copy_ubuf_to_gm` was unsupported for the target feature;
it never tested dynamic UB at runtime. The direct-SIMT-GM-store revision then
passed both 1 and 100 repetitions while reading all seven regions across the
complete 0-88 KiB range. Dynamic-UB declaration and addressing are therefore
server-confirmed and no further offset, pointer, or `TBuf` bisection is planned.

The retained probe source exercises the unresolved MTE3 path so that the
failure remains reproducible. Production now uses the already validated
Gather-style route instead: MTE2 inputs into explicit dynamic UB, ordered SIMT
planning in UB, and direct SIMT GM stores for state consumed by the following
phases. Production compilation, correctness, cross-library same-stream
visibility, and performance remain `NEEDS_SERVER_CONFIRMATION`.
