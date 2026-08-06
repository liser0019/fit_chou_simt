#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=$(cd "${script_dir}/.." && pwd)
operator_dir="${project_dir}/src/acc_offload/csrc/operators"
output_dir=${1:-"${project_dir}/output/acc_offload/simt"}
simt_npu_arch=${ASCEND_SIMT_NPU_ARCH:-dav-3510}
aiv_npu_arch=${ASCEND_AIV_NPU_ARCH:-dav-c310}
selected_kernel_impl=${MF_ACC_OFFLOAD_KERNEL_IMPL:-simt_all}

if ! command -v bisheng >/dev/null 2>&1; then
    echo "ERROR: bisheng not found; source the CANN environment first." >&2
    exit 1
fi

mkdir -p "${output_dir}"

case "${selected_kernel_impl}" in
    aiv_all)
        sources=(
            "acc_offload_sparse_copy.cpp"
            "acc_offload_lru_compact.cpp"
            "acc_offload_lru_resident_addrs.cpp"
        )
        implementations=("aiv_datacopypad" "aiv" "aiv")
        ;;
    simt_lru)
        sources=(
            "acc_offload_sparse_copy.cpp"
            "acc_offload_lru_compact_simt.cpp"
            "acc_offload_lru_resident_addrs_simt.cpp"
        )
        implementations=("aiv_datacopypad" "simt" "simt")
        ;;
    simt_all)
        sources=(
            "acc_offload_sparse_copy_simt.cpp"
            "acc_offload_lru_compact_simt.cpp"
            "acc_offload_lru_resident_addrs_simt.cpp"
        )
        implementations=("simt_ldst" "simt" "simt")
        ;;
    *)
        echo "ERROR: MF_ACC_OFFLOAD_KERNEL_IMPL must be aiv_all, simt_lru, or simt_all" >&2
        exit 1
        ;;
esac

objects=()
has_simt=0
for source in "${sources[@]}"; do
    object="${output_dir}/${source%.cpp}.o"
    if [[ "${source}" == *_simt.cpp ]]; then
        flags=(--npu-arch="${simt_npu_arch}" --enable-simt)
        has_simt=1
    else
        flags=(--cce-aicore-arch="${aiv_npu_arch}")
    fi
    echo "Building ${source} (${flags[*]})"
    bisheng -x asc "${operator_dir}/${source}" -fPIC -c -O2 \
        "${flags[@]}" -o "${object}"
    objects+=("${object}")
done

link_flags=()
if [[ ${has_simt} -eq 1 ]]; then
    link_flags=(--npu-arch="${simt_npu_arch}" --enable-simt)
fi
bisheng -shared -fPIC -O2 "${objects[@]}" "${link_flags[@]}" \
    -o "${output_dir}/libmf_hybm_accoffload_kernel.so"
rm -f "${objects[@]}"

{
    echo "mode=${selected_kernel_impl}"
    echo "aiv_npu_arch=${aiv_npu_arch}"
    echo "simt_npu_arch=${simt_npu_arch}"
    echo "lru_resident_compact=${implementations[1]}"
    echo "compute_lru_resident_addrs=${implementations[2]}"
    echo "sparse_copy=${implementations[0]}"
} > "${output_dir}/acc_offload_kernel_impl.info"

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
echo "A5 ${selected_kernel_impl} kernel build and CPU reference tests passed."
