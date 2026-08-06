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

The installer writes a four-line manifest to
`lib64/acc_offload_kernel_impl.info`, for example:

```text
mode=simt_lru
lru_resident_compact=simt
compute_lru_resident_addrs=simt
sparse_copy=aiv_datacopypad
```

An explicit mode fails the install instead of silently omitting the operator
library when Bisheng compilation fails.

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

The device test submits the byte sizes `1, 7, 8, 31, 32, 33, 128, 257, 1024`
as one multi-descriptor batch, repeats it three times in both directions, and
synchronizes before every comparison. Run it separately for `aiv_all`,
`simt_lru`, and `simt_all`; success of AIV/DataCopyPad does not by itself prove
SIMT scalar LD/ST access to registered Host DVA.
