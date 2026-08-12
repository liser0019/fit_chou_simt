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
        implementations=("aiv_datacopypad" "aiv" "aiv")
        ;;
    simt_lru)
        implementations=("aiv_datacopypad" "simt" "simt")
        ;;
    simt_all)
        implementations=("simt_ldst" "simt" "simt")
        ;;
    *)
        echo "ERROR: MF_ACC_OFFLOAD_KERNEL_IMPL must be aiv_all, simt_lru, or simt_all" >&2
        exit 1
        ;;
esac

build_device_library() {
    local output_library=$1
    local kernel_kind=$2
    shift 2
    local sources=("$@")
    local flags=()
    local link_flags=()
    local objects=()
    local source
    local object

    if [[ "${kernel_kind}" == "simt" ]]; then
        flags=(--npu-arch="${simt_npu_arch}" --enable-simt)
        link_flags=("${flags[@]}")
    else
        flags=(--cce-aicore-arch="${aiv_npu_arch}")
    fi

    for source in "${sources[@]}"; do
        object="${output_dir}/${output_library%.so}_${source%.cpp}.o"
        echo "Building ${source} -> ${output_library} (${flags[*]})"
        bisheng -x asc "${operator_dir}/${source}" -fPIC -c -O2 \
            "${flags[@]}" -o "${object}"
        objects+=("${object}")
    done
    bisheng -shared -fPIC -O2 "${objects[@]}" "${link_flags[@]}" \
        -o "${output_dir}/${output_library}"
    rm -f "${objects[@]}"
}

single_kernel_library="libmf_hybm_accoffload_kernel.so"
aiv_kernel_library="libmf_hybm_accoffload_kernel_aiv.so"
simt_kernel_library="libmf_hybm_accoffload_kernel_simt.so"
rm -f "${output_dir}/${single_kernel_library}" \
    "${output_dir}/${aiv_kernel_library}" "${output_dir}/${simt_kernel_library}"

case "${selected_kernel_impl}" in
    aiv_all)
        kernel_libraries=("${single_kernel_library}")
        build_device_library "${single_kernel_library}" aiv \
            acc_offload_sparse_copy.cpp \
            acc_offload_lru_compact.cpp \
            acc_offload_lru_resident_addrs.cpp
        ;;
    simt_lru)
        kernel_libraries=("${aiv_kernel_library}" "${simt_kernel_library}")
        build_device_library "${aiv_kernel_library}" aiv \
            acc_offload_sparse_copy.cpp \
            acc_offload_lru_compact_mixed_ub.cpp \
            acc_offload_lru_compact_fused_ub.cpp \
            acc_offload_lru_compact_fused_ub_v2.cpp \
            acc_offload_lru_resident_addrs_mixed_parallel.cpp
        build_device_library "${simt_kernel_library}" simt \
            acc_offload_lru_compact_simt.cpp \
            acc_offload_lru_resident_addrs_simt.cpp
        ;;
    simt_all)
        kernel_libraries=("${single_kernel_library}")
        build_device_library "${single_kernel_library}" simt \
            acc_offload_sparse_copy_simt.cpp \
            acc_offload_lru_compact_simt.cpp \
            acc_offload_lru_resident_addrs_simt.cpp
        ;;
esac

{
    echo "mode=${selected_kernel_impl}"
    echo "aiv_npu_arch=${aiv_npu_arch}"
    echo "simt_npu_arch=${simt_npu_arch}"
    echo "lru_resident_compact=${implementations[1]}"
    echo "compute_lru_resident_addrs=${implementations[2]}"
    echo "sparse_copy=${implementations[0]}"
    if [[ "${selected_kernel_impl}" == "simt_lru" ]]; then
        echo "kernel_library_aiv=${aiv_kernel_library}"
        echo "kernel_library_simt=${simt_kernel_library}"
        echo "lru_plan_backends=simt_gm,mixed_ub,mixed_ub_parallel,mixed_ub_fused,mixed_ub_fused_v2,mixed_ub_fused_v2_warp,mixed_ub_fused_v3,mixed_ub_fused_v3_mte3"
        echo "lru_plan_default=simt_gm"
        echo "mixed_ub_payload_bytes=90112"
        echo "mixed_ub_workspace_buffers=1"
        echo "mixed_ub_double_buffer=false"
        echo "mixed_ub_fused_threads=1024"
        echo "mixed_ub_fused_dynamic_ub_bytes=114720"
        echo "mixed_ub_fused_output_path=simt_direct_gm"
        echo "mixed_ub_fused_mte3=false"
        echo "mixed_ub_fused_v2_threads=1024"
        echo "mixed_ub_fused_v2_dynamic_ub_bytes=114720"
        echo "mixed_ub_fused_v2_input_bytes=40960"
        echo "mixed_ub_fused_v2_output_bytes=57360"
        echo "mixed_ub_fused_v2_workspace_external=false"
        echo "mixed_ub_fused_v2_epoch_compat=fixed_minus_two"
        echo "mixed_ub_fused_v2_reset_fast_path=true"
        echo "mixed_ub_fused_v2_scan=hillis_steele"
        echo "mixed_ub_fused_v2_output_path=simt_direct_gm"
        echo "mixed_ub_fused_v2_mte3=false"
        echo "mixed_ub_fused_v2_warp_threads=1024"
        echo "mixed_ub_fused_v2_warp_dynamic_ub_bytes=114720"
        echo "mixed_ub_fused_v2_warp_size=32"
        echo "mixed_ub_fused_v2_warp_count=32"
        echo "mixed_ub_fused_v2_warp_scan=warp_prefix"
        echo "mixed_ub_fused_v2_warp_block_barriers_per_scan=3"
        echo "mixed_ub_fused_v3_threads=1024"
        echo "mixed_ub_fused_v3_dynamic_ub_bytes=114720"
        echo "mixed_ub_fused_v3_input_bytes=40960"
        echo "mixed_ub_fused_v3_output_bytes=57360"
        echo "mixed_ub_fused_v3_topk_map=ub_atomic_min"
        echo "mixed_ub_fused_v3_resident_owner=ub_atomic_max"
        echo "mixed_ub_fused_v3_all_hit_fast_path=true"
        echo "mixed_ub_fused_v3_scan=warp_prefix"
        echo "mixed_ub_fused_v3_output_path=simt_direct_gm"
        echo "mixed_ub_fused_v3_mte3=false"
        echo "mixed_ub_fused_v3_mte3_dynamic_ub_bytes=172064"
        echo "mixed_ub_fused_v3_mte3_staging_bytes=57344"
        echo "mixed_ub_fused_v3_mte3_output_path=simd_staging_mte3"
        echo "resident_addrs_backends=simt_serial,mixed_simt_parallel"
        echo "resident_addrs_default=simt_serial"
        echo "resident_addrs_parallel_threads=1024"
        echo "resident_addrs_parallel_warp_size=32"
        echo "resident_addrs_parallel_warp_count=32"
        echo "resident_addrs_parallel_scan=warp_prefix"
        echo "resident_addrs_parallel_input_path=simt_direct_gm"
        echo "resident_addrs_parallel_output_path=simt_direct_gm"
        echo "resident_addrs_parallel_duplicate_scan=false"
        echo "resident_addrs_parallel_max_topk=2048"
        echo "resident_addrs_parallel_num_reqs=1"
        echo "resident_addrs_parallel_dynamic_ub_bytes=288"
    else
        echo "kernel_library=${single_kernel_library}"
    fi
} > "${output_dir}/acc_offload_kernel_impl.info"

if ! command -v nm >/dev/null 2>&1; then
    echo "ERROR: nm not found; cannot verify device symbols." >&2
    exit 1
fi
has_exact_symbol() {
    local library=$1
    local expected=$2
    nm -D --defined-only "${library}" | awk -v expected="${expected}" '
        NF > 0 && $NF == expected { found = 1 }
        END { exit(found ? 0 : 1) }
    '
}
if [[ "${selected_kernel_impl}" == "simt_lru" ]]; then
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsSparseCopy
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsLruCompactPlanMixedUb
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUb
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV2
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV2Warp
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV3
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV3Mte3
    has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsComputeLruResidentAddrsMixedParallel
    ! has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsLruCompact
    ! has_exact_symbol "${output_dir}/${aiv_kernel_library}" OffloadOpsComputeLruResidentAddrs
    has_exact_symbol "${output_dir}/${simt_kernel_library}" OffloadOpsLruCompact
    has_exact_symbol "${output_dir}/${simt_kernel_library}" OffloadOpsLruCompactBeforeMixedPlan
    has_exact_symbol "${output_dir}/${simt_kernel_library}" OffloadOpsLruCompactAfterMixedPlan
    has_exact_symbol "${output_dir}/${simt_kernel_library}" OffloadOpsComputeLruResidentAddrs
    ! has_exact_symbol "${output_dir}/${simt_kernel_library}" OffloadOpsSparseCopy
else
    exported_symbols=$(nm -D "${output_dir}/${single_kernel_library}")
    for symbol in OffloadOpsSparseCopy OffloadOpsLruCompact \
        OffloadOpsComputeLruResidentAddrs; do
        if [[ "${exported_symbols}" != *"${symbol}"* ]]; then
            echo "ERROR: missing exported symbol ${symbol}" >&2
            exit 1
        fi
    done
fi

python3 "${project_dir}/test/python/acc_offload/test_simt_operators.py"
echo "A5 ${selected_kernel_impl} kernel build and CPU reference tests passed."
