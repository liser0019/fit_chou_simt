#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
output_dir=${1:-"${script_dir}/output"}
cann_root=${CANN_ROOT:-/usr/local/Ascend/cann-9.1.0}
cann_arch_root=${CANN_ARCH_ROOT:-"${cann_root}/x86_64-linux"}
mixed_aiv_arch=${ASCEND_MIXED_AIV_ARCH:-dav-c310}
device_source="${script_dir}/mixed_vf_ub_probe.cpp"
runner_source="${script_dir}/mixed_vf_ub_probe_runner.cpp"
device_object="${output_dir}/mixed_vf_ub_probe.o"
device_library="${output_dir}/libmixed_vf_ub_probe.so"
runner="${output_dir}/mixed_vf_ub_probe_runner"
capacity_source="${script_dir}/mixed_vf_ub_88k_probe.cpp"
capacity_runner_source="${script_dir}/mixed_vf_ub_88k_probe_runner.cpp"
capacity_object="${output_dir}/mixed_vf_ub_88k_probe.o"
capacity_library="${output_dir}/libmixed_vf_ub_88k_probe.so"
capacity_runner="${output_dir}/mixed_vf_ub_88k_probe_runner"

if ! command -v bisheng >/dev/null 2>&1; then
    echo "ERROR: bisheng not found; source the CANN environment first." >&2
    exit 1
fi
if ! command -v g++ >/dev/null 2>&1; then
    echo "ERROR: g++ not found." >&2
    exit 1
fi
if [[ ! -f "${cann_arch_root}/asc/include/simt_api/asc_simt.h" ]]; then
    echo "ERROR: missing ${cann_arch_root}/asc/include/simt_api/asc_simt.h" >&2
    exit 1
fi
if [[ ! -f "${cann_arch_root}/asc/include/c_api/asc_simd.h" ]]; then
    echo "ERROR: missing ${cann_arch_root}/asc/include/c_api/asc_simd.h" >&2
    exit 1
fi
if [[ ! -f "${cann_arch_root}/include/acl/acl.h" ]]; then
    echo "ERROR: missing ${cann_arch_root}/include/acl/acl.h" >&2
    exit 1
fi
if [[ ! -d "${cann_arch_root}/lib64" ]]; then
    echo "ERROR: missing ${cann_arch_root}/lib64" >&2
    exit 1
fi

mkdir -p "${output_dir}"

echo "[Probe C] compiling the server-validated mixed AscendC translation unit"
echo "  outer launch: __global__ __vector__"
echo "  inner VF:     __simt_vf__ __aicore__ LAUNCH_BOUND(128)"
echo "  architecture: --cce-aicore-arch=${mixed_aiv_arch}"

# Deliberately do not use --npu-arch=dav-3510 --enable-simt here. Those flags
# select the pure-SIMT global-launch path. The CANN arch35 mixed examples use a
# vector outer kernel and asc_vf_call in the same translation unit; dav-c310 maps
# to __NPU_ARCH__ == 3510 in the AIV/vector compiler context.
bisheng -x asc "${device_source}" -fPIC -c -O2 \
    --cce-aicore-arch="${mixed_aiv_arch}" \
    -I"${cann_arch_root}/asc/include" \
    -o "${device_object}"

bisheng -shared -fPIC -O2 "${device_object}" -o "${device_library}"

echo "[88 KiB Probe] compiling an explicitly sized extern dynamic-UB workspace"
bisheng -x asc "${capacity_source}" -fPIC -c -O2 \
    --cce-aicore-arch="${mixed_aiv_arch}" \
    -I"${cann_arch_root}/asc/include" \
    -o "${capacity_object}"
bisheng -shared -fPIC -O2 "${capacity_object}" -o "${capacity_library}"

g++ -std=c++17 -O2 "${runner_source}" \
    -I"${cann_arch_root}/include" \
    -L"${output_dir}" -lmixed_vf_ub_probe \
    -L"${cann_arch_root}/lib64" -lascendcl \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"${cann_arch_root}/lib64" \
    -o "${runner}"

g++ -std=c++17 -O2 "${capacity_runner_source}" \
    -I"${cann_arch_root}/include" \
    -L"${output_dir}" -lmixed_vf_ub_88k_probe \
    -L"${cann_arch_root}/lib64" -lascendcl \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"${cann_arch_root}/lib64" \
    -o "${capacity_runner}"

if ! nm -D --defined-only "${device_library}" | awk '
    NF > 0 && $NF == "LaunchMixedVfUbProbe" { found = 1 }
    END { exit(found ? 0 : 1) }
'; then
    echo "ERROR: LaunchMixedVfUbProbe is not exported by ${device_library}" >&2
    exit 1
fi
if ! nm -D --defined-only "${capacity_library}" | awk '
    NF > 0 && $NF == "LaunchMixedVfUb88kProbe" { found = 1 }
    END { exit(found ? 0 : 1) }
'; then
    echo "ERROR: LaunchMixedVfUb88kProbe is not exported by ${capacity_library}" >&2
    exit 1
fi

echo "[Probe A] exported launch symbol"
nm -D --defined-only "${device_library}" | awk 'NF {print $NF}' | \
    grep -Fx -- LaunchMixedVfUbProbe

echo "[Probe A] launch-kind diagnostics (informational)"
nm -D "${device_library}" | grep -E \
    'LaunchMixedVfUbProbe|MixedVfUbProbeKernel|__cce_rtKernelLaunch|__gAscCompile' || true

echo "[Probe A] device library dynamic section"
readelf -d "${device_library}"

echo "[Probe A] runner dependencies"
ldd "${runner}"
if ldd "${runner}" | grep 'not found' >/dev/null; then
    echo "ERROR: runner has unresolved shared-library dependencies." >&2
    exit 1
fi
echo "[88 KiB Probe] exported launch symbol and runner dependencies"
nm -D --defined-only "${capacity_library}" | awk '$NF == "LaunchMixedVfUb88kProbe"'
ldd "${capacity_runner}"
if ldd "${capacity_runner}" | grep 'not found' >/dev/null; then
    echo "ERROR: 88 KiB runner has unresolved shared-library dependencies." >&2
    exit 1
fi

printf '%s\n' \
    "probe=mixed_vf_ub" \
    "outer_launch=vector" \
    "inner_execution=asc_vf_call" \
    "mixed_aiv_arch=${mixed_aiv_arch}" \
    "simt_threads=128" \
    "ub_bytes=1024" \
    "pure_simt_flags_used=false" \
    "device_library=${device_library}" \
    "runner=${runner}" \
    "capacity_probe_payload_bytes=90112" \
    "capacity_probe_allocation=extern_dynamic_ub" \
    "capacity_probe_launch_dyn_ub_bytes=90112" \
    "capacity_probe_workspace_buffers=0" \
    "capacity_probe_vf_addresses=one_dynamic_ub_base" \
    "capacity_probe_modified_regions=all_seven_production_regions" \
    "capacity_probe_output_path=asc_copy_ub2gm_align" \
    "capacity_probe_mte3_copy=true" \
    "capacity_probe_double_buffer=false" \
    "capacity_probe_library=${capacity_library}" \
    "capacity_probe_runner=${capacity_runner}" \
    > "${output_dir}/probe_build.info"

echo "MIXED_VF_UB_PROBES_BUILD_PASS"
