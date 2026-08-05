# A5 SIMT acc-offload kernels

The A5 package path builds the three `*_simt.cpp` translation units with the
Ascend C SIMT compiler. A2/A3 packages continue to build the existing AIV
implementations.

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

The package installer selects the same SIMT sources automatically when PCI
device `d806` is detected as A5.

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
