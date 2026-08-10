# A5 mixed-UB Compact Plan server validation

The dynamic-UB addressing facts below were confirmed on the target A5 server.
The new `asc_copy_ub2gm_align` MTE3 path remains
`NEEDS_SERVER_CONFIRMATION`: this implementation was prepared without local
CANN/Bisheng or an Ascend device and must not be described as compiled or
runtime-correct until the server records the results below.

The current 88 KiB probe uses the documented mixed-kernel dynamic-UB contract:
one `extern __ubuf__` workspace and a launch-time `dyn_ub_size` of 90112 bytes.
It deliberately does not use `TPipe::InitBuffer` or `LocalMemAllocator`, because
those dynamic-memory allocation approaches share a base and must not be mixed.
The VF receives one UB base and accesses all seven production regions across
the complete 0-88 KiB range. A direct-SIMT-GM-store revision passed 1 and 100
repetitions on A5. This closes the earlier pointer/offset bisections, which had
not first declared the 88 KiB launch-time dynamic-UB allocation.

An earlier revision did not reach runtime: Bisheng rejected
`copy_ubuf_to_gm` for the dav-c310 target feature. That does not determine
whether UB-to-GM MTE3 works through the supported arch3510 API. The current
probe instead uses `asc_copy_ub2gm_align`, as declared by the official SIMD C
API for `int32_t` on the vector target.

The MTE3 probe keeps the already proven allocation and address path. It changes
only the output mechanism: SIMT modifies the full workspace in place,
`V_MTE3` establishes the dependency, and `asc_copy_ub2gm_align` copies the
complete 88 KiB to GM. Do not resume 8 KiB/40 KiB, multiple-pointer, or
`TPipe`-workspace bisections.

## 1. Start with the UB probes

Use a fresh device process/context and load CANN 9.1.0:

```bash
cd /workspace/src/fit_chou_simt_test_7d48d38
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export CANN_ROOT=/usr/local/Ascend/cann-9.1.0
export CANN_ARCH_ROOT=/usr/local/Ascend/cann-9.1.0/x86_64-linux
export ASCEND_MIXED_AIV_ARCH=dav-c310

bash test/simt_probe/build_probe.sh /workspace/build/mixed_vf_ub_probe
export PROBE_OUTPUT_DIR=/workspace/build/mixed_vf_ub_probe
bash test/simt_probe/run_probe.sh 0 100
```

Required markers are:

```text
MIXED_VF_UB_PROBES_BUILD_PASS
MIXED_VF_UB_PROBE_PASS
MIXED_VF_UB_88K_PROBE_PASS
```

Stop if this explicitly sized dynamic-UB probe fails to compile, reports a UB resource error, or
raises a device exception. Save the complete Bisheng/runtime log. Do not run
the production mixed Plan in the same failed device context.

On success, verify the marker also records:

```text
modified_regions=all_seven_production_regions
output_path=asc_copy_ub2gm_align
```

This proves the isolated path:

```text
GM -> MTE2 -> 88 KiB dynamic UB -> MTE2_V
   -> SIMT in-place update -> V_MTE3
   -> asc_copy_ub2gm_align -> GM
```

If compilation reports that `asc_copy_ub2gm_align` or `c_api/asc_simd.h` is
not available in the installed CANN 9.1.0 package, save the exact header and
target-feature diagnostics. Do not restore `copy_ubuf_to_gm` and do not modify
the production Plan in response to this isolated failure.

## 2. Build and install `simt_lru`

```bash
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
bash "$RUN_PKG" --install-path=/workspace/opt/simt_lru_mixed_ub
```

Source the generated `set_env.sh`, then inspect the manifest and linkage:

```bash
source /workspace/opt/simt_lru_mixed_ub/memfabric_hybrid/set_env.sh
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

Confirm there is no `not found`, both device libraries are `DT_NEEDED`, and
the mixed Plan symbol exists only in the dav-c310 library.

## 3. Correctness A/B in separate processes

The selector is cached once per process. Run the existing full-state suite in
two new Python processes:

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
  2>&1 | tee /workspace/logs/lru_plan_mixed_ub.log
```

Do not enable the production `mixed_ub` backend merely because this probe was
built. First require runtime PASS. The production mixed Plan still uses its
previous `TPipe::InitBuffer` implementation and is intentionally unchanged in
this commit; converting it to explicit dynamic UB is a separate, evidence-based
follow-up.

The production-shape tests compare all public outputs over fresh and stateful
runs. Mixed mode must not print `SIMT_LRU_PLAN_FALLBACK` for
`1/2048/4096/4096`. Small-shape tests are expected to fall back by design.

The internal Plan post-state (`token_mark`, `token_pos`, encoded `lru_slots`,
and `epoch` before Assign/Rebuild) is not exposed through the public API. If
full-pipeline results diverge, add a dedicated internal runner before changing
the algorithm; do not infer which phase failed from asynchronous submission
logs alone.

## 4. Registered-Host chain and vLLM

Only after both suites pass, run the existing registered-Host three-operator
test and then the existing vLLM launch twice, changing only:

```bash
export MF_LRU_COMPACT_PLAN_IMPL=simt_gm
# versus
export MF_LRU_COMPACT_PLAN_IMPL=mixed_ub
```

Keep SparseCopy on AIV/DataCopyPad. Do not use `simt_all` for registered Host
DVA. Verify HTTP 200, a live EngineCore after subsequent requests, and absence
of 507034/507035.

## 5. Profiler A/B

Use the same model, prompt (`2048` tokens), completion length, warmup, profiling
window, and process lifecycle for both selectors. Record separately:

- old `OffloadLruCompactSimtOps` Plan duration;
- new `OffloadLruCompactPlanMixedUbKernel` duration;
- total Compact duration;
- end-to-end request latency.

The first experiment answers only how much scalar-GM traffic contributed to
the old ~2.2 ms Plan. Do not introduce parallel scan/prefix-sum changes until
this controlled result is recorded.

## Failure handling

After any 507034/507035 or vector-core exception, stop all later NPU tests,
save the first-fault log, and restore the container/device before retrying.
Cross-library same-stream visibility and mixed/AIV device-link compatibility
remain `NEEDS_SERVER_CONFIRMATION` until these steps pass.
