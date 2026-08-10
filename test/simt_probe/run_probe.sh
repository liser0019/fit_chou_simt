#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.

set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
output_dir=${PROBE_OUTPUT_DIR:-"${script_dir}/output"}
device_id=${1:-0}
repetitions=${2:-100}
cann_root=${CANN_ROOT:-/usr/local/Ascend/cann-9.1.0}
cann_arch_root=${CANN_ARCH_ROOT:-"${cann_root}/x86_64-linux"}
runner="${output_dir}/mixed_vf_ub_probe_runner"
capacity_runner="${output_dir}/mixed_vf_ub_88k_probe_runner"

if [[ ! -x "${runner}" ]]; then
    echo "ERROR: ${runner} does not exist; run build_probe.sh first." >&2
    exit 1
fi
if [[ ! -x "${capacity_runner}" ]]; then
    echo "ERROR: ${capacity_runner} does not exist; run build_probe.sh first." >&2
    exit 1
fi

export LD_LIBRARY_PATH="${output_dir}:${cann_arch_root}/lib64:${LD_LIBRARY_PATH:-}"
"${runner}" "${device_id}" "${repetitions}"
"${capacity_runner}" "${device_id}" "${repetitions}"
