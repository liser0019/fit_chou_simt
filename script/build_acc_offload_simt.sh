#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=$(cd "${script_dir}/.." && pwd)
operator_dir="${project_dir}/src/acc_offload/csrc/operators"
output_dir=${1:-"${project_dir}/output/acc_offload/simt"}
simt_npu_arch=${ASCEND_SIMT_NPU_ARCH:-dav-3510}

if ! command -v bisheng >/dev/null 2>&1; then
    echo "ERROR: bisheng not found; source the CANN environment first." >&2
    exit 1
fi

mkdir -p "${output_dir}"

sources=(
    "${operator_dir}/acc_offload_sparse_copy_simt.cpp"
    "${operator_dir}/acc_offload_lru_compact_simt.cpp"
    "${operator_dir}/acc_offload_lru_resident_addrs_simt.cpp"
)

echo "Building A5 SIMT kernels for ${simt_npu_arch}"
bisheng -x asc "${sources[@]}" -fPIC -shared -O2 \
    --npu-arch="${simt_npu_arch}" --enable-simt \
    -o "${output_dir}/libmf_hybm_accoffload_kernel.so"

if command -v nm >/dev/null 2>&1; then
    exported_symbols=$(nm -D "${output_dir}/libmf_hybm_accoffload_kernel.so")
    for symbol in OffloadOpsSparseCopy OffloadOpsLruCompact OffloadOpsComputeLruResidentAddrs; do
        if ! grep -q "${symbol}" <<<"${exported_symbols}"; then
            echo "ERROR: missing exported symbol ${symbol}" >&2
            exit 1
        fi
    done
fi

python3 "${project_dir}/test/python/acc_offload/test_simt_operators.py"
echo "A5 SIMT kernel build and CPU reference tests passed."
