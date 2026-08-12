#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
install_flag=y
uninstall_flag=n
install_path_flag=n
install_for_all_flag=n
nocheck=n
script_dir=$(dirname $(readlink -f "$0"))
version1="none"
pkg_arch="none"
os1="none"
default_install_dir="/usr/local/memfabric_hybrid"
ascend_version="none"

function print_help() {
    echo "--install-path=<path>             Install to specific dir"
    echo "--uninstall                       Uninstall product"
    echo "--install-for-all                 Install for all user"
    echo "--no-check                        Skip check during installation"
}

function print()
{
    echo "[${1}] ${2}"
}

function get_version_in_file()
{
    if [ -f ${script_dir}/../version.info ]; then
        version1=$(awk -F ':' '$1=="Version" {gsub(/^[ \t]+|[ \t\r\n]+$/, "", $2); print $2}' ${script_dir}/../version.info)
        pkg_arch=$(awk -F ':' '$1=="Platform" {gsub(/^[ \t]+|[ \t\r\n]+$/, "", $2); print $2}' ${script_dir}/../version.info)
        os1=$(awk -F ':' '$1=="Kernel" {gsub(/^[ \t]+|[ \t\r\n]+$/, "", $2); print $2}' ${script_dir}/../version.info)
    fi
    print "INFO" "memfabric_hybrid version: ${version1} arch: ${pkg_arch} os: ${os1}"
}

function chmod_authority()
{
    chmod_file ${default_install_dir}
    chmod_file ${install_dir}
    local file_rights=$([ "${install_for_all_flag}" == "y" ] && echo 555 || echo 550)
    chmod ${file_rights} ${install_dir}/uninstall.sh
    chmod_dir ${default_install_dir} "550"
    chmod_dir ${install_dir} "550"
    local path_rights=$([ "${install_for_all_flag}" == "y" ] && echo 755 || echo 750)
    chmod ${path_rights} ${default_install_dir}
    chmod ${path_rights} ${install_dir}
}

function chmod_file()
{
    chmod_recursion ${1} "550" "file" "*.sh"
    chmod_recursion ${1} "440" "file" "*.bin"
    chmod_recursion ${1} "440" "file" "*.h"
    chmod_recursion ${1} "440" "file" "*.info"
    chmod_recursion ${1} "440" "file" "*.so"
    chmod_recursion ${1} "440" "file" "*.a"
    chmod_recursion ${1} "640" "file" "*.conf"
}

function chmod_dir()
{
    chmod_recursion ${1} ${2} "dir"
}

function chmod_recursion()
{
    local parameter2=$2
    local rights="$(echo ${parameter2:0:2})""$(echo ${parameter2:1:1})"
    rights=$([ "${install_for_all_flag}" == "y" ] && echo ${rights} || echo $2)
    if [ "$3" = "dir" ]; then
        find $1 -type d -exec chmod ${rights} {} \; 2>/dev/null
    elif [ "$3" = "file" ]; then
        find $1 -type f -name "$4" -exec chmod ${rights} {} \; 2>/dev/null
    fi
}

function parse_script_args()
{
    while true
    do
        case "$1" in
        --install-path=*)
            install_path_flag=y
            target_dir=$(echo $1 | cut -d"=" -f2-)
            target_dir=${target_dir}/memfabric_hybrid
            shift
        ;;
        --uninstall)
            uninstall_flag=y
            shift
        ;;
        --install-for-all)
            install_for_all_flag=y
            shift
        ;;
        --help)
            print_help
            exit 0
        ;;
        --no-check)
            nocheck=y
            shift
        ;;
        --*)
            shift
        ;;
        *)
            break
        ;;
        esac
    done
}

function check_owner()
{
    local cur_owner=$(whoami)
    if [ "<<XPU_TYPE>>" == "NPU" ]; then
        print "INFO" "Check ASCEND_TOOLKIT_HOME env..."
        if [ "${ASCEND_TOOLKIT_HOME}" == "" ]; then
            print "ERROR" "please check env ASCEND_TOOLKIT_HOME is set"
            exit 1
        fi

        if [ "${ASCEND_HOME_PATH}" == "" ]; then
            print "ERROR" "please check env ASCEND_HOME_PATH is set"
            exit 1
        else
            cann_path=${ASCEND_HOME_PATH}
        fi

        if [ ! -d "${cann_path}" ]; then
            print "ERROR" "can not find ${cann_path}"
            exit 1
        fi

        cann_owner=$(stat -c %U "${cann_path}")
        if [ "${cann_owner}" != "${cur_owner}" ]; then
            print "ERROR" "cur_owner is not same with CANN"
            exit 1
        fi
    fi

    if [[ "${cur_owner}" != "root" && "${install_flag}" == "y" ]]; then
        default_install_dir="${HOME}/memfabric_hybrid"
    fi

    if [ "${install_path_flag}" == "y" ]; then
        default_install_dir="${target_dir}"
    fi

    print "INFO" "Check owner success, XPU_TYPE is <<XPU_TYPE>>."
}

function delete_install_files()
{
    if [ -z "$1" ]; then
        return 0
    fi

    install_dir=$1
    print "INFO" "memfabric_hybrid $(basename $1) delete install files!"
    if [ -d ${install_dir} ]; then
        chmod -R 700 ${install_dir}
        rm -rf ${install_dir}
    elif [ -f ${install_dir} ]; then
        chmod 700 ${install_dir}
        rm -f ${install_dir}
    fi
}

function delete_latest()
{
    cd $1/..
    print "INFO" "memfabric_hybrid delete latest!"
    if [ -d "latest" ]; then
        chmod -R 700 latest
        rm -rf latest
    fi
    if [ -f "set_env.sh" ]; then
        chmod 500 set_env.sh
        rm -rf set_env.sh
    fi
}

function uninstall_process()
{
    if [ ! -d $1 ]; then
        return 0
    fi
    print "INFO" "memfabric_hybrid $(basename $1) uninstall start!"
    mf_dir=$(cd $1/..;pwd)
    delete_latest $1
    delete_install_files $1
    if [ "$2" == "y" -a -z "$(ls $mf_dir)" ]; then
        chmod -R 700 $mf_dir
        rm -rf $mf_dir
    fi
    print "INFO" "memfabric_hybrid $(basename $1) uninstall success!"
}

function uninstall()
{
    install_dir=${default_install_dir}/${version1}
    uninstall_process ${install_dir} y
}

function check_arch()
{
    # get arch
    if [ $( uname -m | grep -c -i "x86_64" ) -ne 0 ]; then
        local_arch="x86_64"
    elif [ $( uname -m | grep -c -i "aarch64" ) -ne 0 ]; then
        local_arch="aarch64"
    else
        print "ERROR" "it is not system of x86_64 or aarch64"
        exit 1
    fi

    if [ "${local_arch}" != "${pkg_arch}" ]; then
        print "ERROR" "Install failed, pkg_arch: ${pkg_arch}, os arch: ${local_arch}"
        exit 1
    fi

    local_os=$(uname -s | awk '{print tolower($0)}')
    if [ "${local_os}" != "${os1}" ]; then
        print "ERROR" "Install failed, pkg_os: ${os1}, os arch: ${local_os}"
        exit 1
    fi
}

function check_path()
{
    parentPath=$(dirname $(dirname ${default_install_dir}))
    if [ ! -d "${parentPath}" ];then
        print "ERROR" "install path ${parentPath} not exists, runpackage only support create one level of directory,need create $parentPath."
        exit 1
    fi
    username=$(whoami)
    # Run permission check as current user: $(whoami)
    if [ ! -x "${parentPath}" ]; then
        print "ERROR" "The ${username} do not have the permission to access ${parentPath}, please reset the directory to a right permission."
        exit 1
    fi

    install_dir=$1
    if [ ! -d ${install_dir} ]; then
        mkdir -p ${install_dir}
        if [ ! -d ${install_dir} ]; then
            print "ERROR" "Install failed, create ${install_dir} failed"
            exit 1
        fi
    fi
}

function get_ascend_version() {
    if ! command -v lspci >/dev/null 2>&1; then
        print "WARNING" "lspci not found; use ASCEND_AIV_NPU_ARCH or SOC_VERSION to select the AIV architecture."
        return
    fi

    cnt=$(lspci | grep Processing | grep Huawei | grep d802 -c)
    if [ "${cnt}" -gt 0 ]; then
        ascend_version="A2"
        return
    fi

    cnt=$(lspci | grep Processing | grep Huawei | grep d803 -c)
    if [ "${cnt}" -gt 0 ]; then
        ascend_version="A3"
        return
    fi

    cnt=$(lspci | grep Processing | grep Huawei | grep d806 -c)
    if [ "${cnt}" -gt 0 ]; then
        ascend_version="A5"
        return
    fi
}

function install_wheel_package() {
    wheel_dir="$1"
    wheel_name="$2"
    python_version="$3"
    if [ -z ${wheel_dir} ]; then
        print "ERROR" "invalid wheel package directory, skip install wheel."
        return
    fi
    if [ -z "${wheel_name}" ]; then
        print "ERROR" "empty wheel package name, skip install wheel."
        return
    fi
    if [ -z "${python_version}" ]; then
        print "ERROR" "empty python version, skip install wheel."
        return
    fi

    wheel_package=$(find "${wheel_dir}" -name "${wheel_name}-${version1}-cp${python_version}*" -print -quit 2>/dev/null)
    if [ -z "${wheel_package}" ]; then
        # Fallback to same Python ABI even if version string in wheel does not exactly match version.info.
        wheel_package=$(find "${wheel_dir}" -name "${wheel_name}-*-cp${python_version}*" -print -quit 2>/dev/null)
    fi
    if [ -z "${wheel_package}" ]; then
        print "WARNING" "not found wheel package ${wheel_name} for python-${python_version}, skip install wheel."
        print "INFO" "available wheel packages:"
        find "${wheel_dir}" -maxdepth 1 -name "${wheel_name}-*.whl" -printf "  %f\n" 2>/dev/null
        return
    fi

    print "INFO" "install wheel package: $(basename "${wheel_package}")"
    pip3 install "${wheel_package}" --force-reinstall
}

function build_acc_offload_device_library()
{
    local output_library=$1
    local kernel_kind=$2
    shift 2
    local kernel_sources="$*"
    local compile_params="${cce_param}"
    local link_params=""
    local kernel_objects=""
    local kernel_source
    local kernel_object

    if [ "${kernel_kind}" == "simt" ]; then
        compile_params="${simt_compile_params}"
        link_params="${simt_compile_params}"
    fi

    rm -f "${output_library}"
    for kernel_source in ${kernel_sources}; do
        kernel_object="${output_library%.so}_${kernel_source%.cpp}.o"
        print "INFO" "building ${kernel_source} for ${output_library} with ${compile_params}"
        if ! bisheng -x asc "${kernel_source}" -fPIC -c -g -o "${kernel_object}" \
            ${compile_params}; then
            rm -f ${kernel_objects} "${kernel_object}" "${output_library}"
            return 1
        fi
        kernel_objects="${kernel_objects} ${kernel_object}"
    done

    if ! bisheng -shared -fPIC -g -o "${output_library}" ${kernel_objects} \
        ${link_params}; then
        rm -f ${kernel_objects} "${output_library}"
        return 1
    fi
    rm -f ${kernel_objects}
    return 0
}

function has_exact_device_symbol()
{
    local library=$1
    local symbol=$2
    nm -D --defined-only "${library}" 2>/dev/null |
        awk -v expected="${symbol}" '
            NF > 0 && $NF == expected { found = 1 }
            END { exit(found ? 0 : 1) }
        '
}

function require_device_symbol()
{
    has_exact_device_symbol "$1" "$2"
}

function reject_device_symbol()
{
    ! has_exact_device_symbol "$1" "$2"
}

function try_install_extend()
{
    requested_kernel_impl=${MF_ACC_OFFLOAD_KERNEL_IMPL:-aiv_all}
    case "${requested_kernel_impl}" in
        auto)
            # Preserve the registered-host configuration that has already run
            # successfully. Experimental SIMT modes require an explicit opt-in.
            selected_kernel_impl="aiv_all"
            ;;
        aiv_all|simt_lru|simt_all)
            selected_kernel_impl="${requested_kernel_impl}"
            ;;
        *)
            print "ERROR" "MF_ACC_OFFLOAD_KERNEL_IMPL must be auto, aiv_all, simt_lru, or simt_all; got ${requested_kernel_impl}"
            exit 1
            ;;
    esac
    print "INFO" "selected accoffload kernel mode: ${selected_kernel_impl}"

    # Resolve the AIV architecture independently from PCI visibility. Docker
    # images frequently omit lspci even when the host device is Ascend 950.
    aiv_npu_arch=${ASCEND_AIV_NPU_ARCH:-}
    if [ -z "${aiv_npu_arch}" ]; then
        case "${SOC_VERSION:-}" in
            ascend950*|Ascend950*|ASCEND950*)
                aiv_npu_arch="dav-c310"
                ;;
        esac
    fi
    if [ -z "${aiv_npu_arch}" ]; then
        case "${ascend_version}" in
            A5)
                aiv_npu_arch="dav-c310"
                ;;
            A2|A3)
                aiv_npu_arch="dav-c220"
                ;;
        esac
    fi
    if [ -z "${aiv_npu_arch}" ]; then
        print "ERROR" "Cannot determine AIV architecture. Set ASCEND_AIV_NPU_ARCH (A5: dav-c310) or SOC_VERSION (A5: ascend950pr_957b)."
        exit 1
    fi
    if [[ ! "${aiv_npu_arch}" =~ ^[A-Za-z0-9._-]+$ ]]; then
        print "ERROR" "Invalid ASCEND_AIV_NPU_ARCH value: ${aiv_npu_arch}"
        exit 1
    fi
    cce_param="--cce-aicore-arch=${aiv_npu_arch}"
    print "INFO" "selected AIV architecture: ${aiv_npu_arch}"

    bisheng_path=$(which bisheng 2>/dev/null)
    if [ -z "${bisheng_path}" ]; then
        print "ERROR" "bisheng Not Found; cannot build requested ${selected_kernel_impl} accoffload kernels."
        exit 1
    fi

    cd ${script_dir}/../copy_extend
    bisheng -x asc hybm_copy_kernel.cpp -fPIC -shared -g -o libmf_hybm_copy_extend.so ${cce_param}
    exit_code=$?

    if [ $exit_code -eq 0 ]; then
        cp ./*.so ${install_dir}//${pkg_arch}-${os1}/lib64
        print "INFO" "install hybm extend lib success"
    else
        print "WARNING" "install extend lib failed, maybe cann version is old, least 8.3.RC1"
    fi

    if [ ! -d "${script_dir}/../accoffload_operators" ]; then
        print "ERROR" "accoffload_operators not found; cannot install requested ${selected_kernel_impl} mode."
        exit 1
    fi

    cd ${script_dir}/../accoffload_operators

    # Select each operator independently.  In particular, simt_lru preserves
    # the proven AIV/DataCopyPad SparseCopy while using the production-scale
    # phased SIMT Compact and the SIMT address kernel.
    case "${selected_kernel_impl}" in
        aiv_all)
            sparse_copy_source="acc_offload_sparse_copy.cpp"
            lru_compact_source="acc_offload_lru_compact.cpp"
            resident_addrs_source="acc_offload_lru_resident_addrs.cpp"
            sparse_copy_impl="aiv_datacopypad"
            lru_compact_impl="aiv"
            resident_addrs_impl="aiv"
            ;;
        simt_lru)
            sparse_copy_source="acc_offload_sparse_copy.cpp"
            mixed_plan_source="acc_offload_lru_compact_mixed_ub.cpp"
            fused_plan_source="acc_offload_lru_compact_fused_ub.cpp"
            fused_plan_v2_source="acc_offload_lru_compact_fused_ub_v2.cpp"
            resident_addrs_parallel_source="acc_offload_lru_resident_addrs_mixed_parallel.cpp"
            lru_compact_source="acc_offload_lru_compact_simt.cpp"
            resident_addrs_source="acc_offload_lru_resident_addrs_simt.cpp"
            sparse_copy_impl="aiv_datacopypad"
            lru_compact_impl="simt_phased_linear"
            resident_addrs_impl="simt"
            ;;
        simt_all)
            sparse_copy_source="acc_offload_sparse_copy_simt.cpp"
            lru_compact_source="acc_offload_lru_compact_simt.cpp"
            resident_addrs_source="acc_offload_lru_resident_addrs_simt.cpp"
            sparse_copy_impl="simt_ldst"
            lru_compact_impl="simt_phased_linear"
            resident_addrs_impl="simt"
            ;;
    esac

    simt_npu_arch=${ASCEND_SIMT_NPU_ARCH:-dav-3510}
    if [[ ! "${simt_npu_arch}" =~ ^[A-Za-z0-9._-]+$ ]]; then
        print "ERROR" "Invalid ASCEND_SIMT_NPU_ARCH value: ${simt_npu_arch}"
        exit 1
    fi
    simt_compile_params="--npu-arch=${simt_npu_arch} --enable-simt"
    single_kernel_library="libmf_hybm_accoffload_kernel.so"
    aiv_kernel_library="libmf_hybm_accoffload_kernel_aiv.so"
    simt_kernel_library="libmf_hybm_accoffload_kernel_simt.so"
    rm -f "${single_kernel_library}" "${aiv_kernel_library}" "${simt_kernel_library}"

    case "${selected_kernel_impl}" in
        aiv_all)
            kernel_libraries="${single_kernel_library}"
            host_kernel_link_args="-L. -lmf_hybm_accoffload_kernel"
            if ! build_acc_offload_device_library "${single_kernel_library}" aiv \
                "${sparse_copy_source}" "${lru_compact_source}" "${resident_addrs_source}"; then
                print "ERROR" "build aiv_all device kernel library failed."
                exit 1
            fi
            ;;
        simt_lru)
            kernel_libraries="${aiv_kernel_library} ${simt_kernel_library}"
            host_kernel_link_args="-L. -lmf_hybm_accoffload_kernel_aiv -lmf_hybm_accoffload_kernel_simt"
            if ! build_acc_offload_device_library "${aiv_kernel_library}" aiv \
                "${sparse_copy_source}" "${mixed_plan_source}" \
                "${fused_plan_source}" "${fused_plan_v2_source}" \
                "${resident_addrs_parallel_source}"; then
                print "ERROR" "build simt_lru AIV SparseCopy/mixed-UB device library failed."
                exit 1
            fi
            if ! build_acc_offload_device_library "${simt_kernel_library}" simt \
                "${lru_compact_source}" "${resident_addrs_source}"; then
                print "ERROR" "build simt_lru SIMT LRU device library failed."
                rm -f "${aiv_kernel_library}"
                exit 1
            fi
            ;;
        simt_all)
            kernel_libraries="${single_kernel_library}"
            host_kernel_link_args="-L. -lmf_hybm_accoffload_kernel"
            if ! build_acc_offload_device_library "${single_kernel_library}" simt \
                "${sparse_copy_source}" "${lru_compact_source}" "${resident_addrs_source}"; then
                print "ERROR" "build simt_all device kernel library failed."
                exit 1
            fi
            ;;
    esac

    if ! command -v nm >/dev/null 2>&1; then
        print "ERROR" "nm not found; cannot verify accoffload device symbols."
        rm -f ${kernel_libraries}
        exit 1
    fi
    if [ "${selected_kernel_impl}" == "simt_lru" ]; then
        if ! require_device_symbol "${aiv_kernel_library}" OffloadOpsSparseCopy ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompactPlanMixedUb ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompactPlanMixedUbParallel ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUb ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV2 ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV2Warp ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV3 ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompactFusedMixedUbV3Mte3 ||
            ! require_device_symbol "${aiv_kernel_library}" OffloadOpsComputeLruResidentAddrsMixedParallel ||
            ! reject_device_symbol "${aiv_kernel_library}" OffloadOpsLruCompact ||
            ! reject_device_symbol "${aiv_kernel_library}" OffloadOpsComputeLruResidentAddrs ||
            ! require_device_symbol "${simt_kernel_library}" OffloadOpsLruCompact ||
            ! require_device_symbol "${simt_kernel_library}" OffloadOpsLruCompactBeforeMixedPlan ||
            ! require_device_symbol "${simt_kernel_library}" OffloadOpsLruCompactAfterMixedPlan ||
            ! require_device_symbol "${simt_kernel_library}" OffloadOpsComputeLruResidentAddrs ||
            ! reject_device_symbol "${simt_kernel_library}" OffloadOpsSparseCopy; then
            print "ERROR" "simt_lru device symbols are not isolated in the expected libraries."
            rm -f ${kernel_libraries}
            exit 1
        fi
    else
        for required_symbol in OffloadOpsSparseCopy OffloadOpsLruCompact \
            OffloadOpsComputeLruResidentAddrs; do
            if ! require_device_symbol "${single_kernel_library}" "${required_symbol}"; then
                print "ERROR" "${single_kernel_library} is missing ${required_symbol}."
                rm -f ${kernel_libraries}
                exit 1
            fi
        done
    fi
    if [ "${selected_kernel_impl}" != "aiv_all" ]; then
        legacy_library="${single_kernel_library}"
        if [ "${selected_kernel_impl}" == "simt_lru" ]; then
            legacy_library="${simt_kernel_library}"
        fi
        if ! require_device_symbol "${legacy_library}" OffloadOpsLruCompactLegacy; then
            print "ERROR" "${legacy_library} is missing OffloadOpsLruCompactLegacy."
            rm -f ${kernel_libraries}
            exit 1
        fi
    fi

    python_bin=python3
    torch_dir=$(${python_bin} -c "import torch; import os; print(os.path.dirname(torch.__file__))" 2>/dev/null)
    torch_npu_dir=$(${python_bin} -c "import torch_npu; import os; print(os.path.dirname(torch_npu.__file__))" 2>/dev/null)
    if [ -z "${torch_dir}" ] || [ -z "${torch_npu_dir}" ]; then
        print "ERROR" "torch/torch_npu not found; cannot build accoffload host launch library."
        rm -f ${kernel_libraries}
        exit 1
    fi
    ascend_home=${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}

    abi_flag="-D_GLIBCXX_USE_CXX11_ABI=0"
    abi_val=$(${python_bin} -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))" 2>/dev/null)
    if [ "${abi_val}" == "1" ]; then
        abi_flag="-D_GLIBCXX_USE_CXX11_ABI=1"
    fi

    host_mixed_plan_flag=""
    host_mixed_resident_addrs_flag=""
    if [ "${selected_kernel_impl}" == "simt_lru" ]; then
        host_mixed_plan_flag="-DMF_ACC_OFFLOAD_HAS_MIXED_UB_PLAN=1"
        host_mixed_resident_addrs_flag="-DMF_ACC_OFFLOAD_HAS_MIXED_RESIDENT_ADDRS=1"
    fi

    g++ -c -fPIC -std=c++17 -O3 -fstack-protector-strong \
        -Wno-unused-parameter -Wno-unused-function -Wunused-value -Wcast-align \
        -Wcast-qual -Wwrite-strings -Wsign-compare -Wextra \
        -fvisibility-inlines-hidden -ftrapv \
        ${abi_flag} ${host_mixed_plan_flag} ${host_mixed_resident_addrs_flag} \
        -isystem ${ascend_home}/include \
        -isystem ${ascend_home}/include/experiment/runtime/runtime/ \
        -isystem ${torch_dir}/include \
        -isystem ${torch_dir}/include/torch/csrc/api/include \
        -isystem ${torch_dir}/include/torch/csrc/utils \
        -isystem ${torch_dir}/include/c10/util \
        -isystem ${torch_dir}/include/c10/core \
        -isystem ${torch_dir}/include/ATen \
        -isystem ${torch_dir}/include/ATen/detail \
        -isystem ${torch_npu_dir}/include \
        -isystem ${torch_npu_dir}/include/torch_npu/csrc/aten \
        -isystem ${torch_npu_dir}/include/torch_npu/csrc/core/npu \
        acc_offload_operators_launch.cpp -o acc_offload_operators_launch.o
    if [ $? -ne 0 ]; then
        print "ERROR" "g++ compile acc_offload_operators_launch.cpp failed."
        rm -f ${kernel_libraries} acc_offload_operators_launch.o
        exit 1
    fi

    g++ -shared -fPIC -o libmf_hybm_accoffload.so \
        acc_offload_operators_launch.o \
        -Wl,--no-as-needed ${host_kernel_link_args} -Wl,--as-needed \
        -L${torch_dir}/lib -ltorch -lc10 -ltorch_python \
        -L${torch_npu_dir}/lib -ltorch_npu \
        -L${ascend_home}/lib64 -lopapi \
        -Wl,-z,noexecstack -Wl,-z,relro -Wl,-z,now \
        -Wl,-rpath,\$ORIGIN -Wl,-rpath,${torch_dir}/lib -Wl,-rpath,${torch_npu_dir}/lib -Wl,-rpath,${ascend_home}/lib64
    if [ $? -ne 0 ]; then
        print "ERROR" "link libmf_hybm_accoffload.so failed."
        rm -f ${kernel_libraries} acc_offload_operators_launch.o
        exit 1
    fi

    if ! command -v readelf >/dev/null 2>&1; then
        print "ERROR" "readelf not found; cannot verify host library dependencies."
        rm -f libmf_hybm_accoffload.so ${kernel_libraries} acc_offload_operators_launch.o
        exit 1
    fi
    host_dynamic_section=$(readelf -d libmf_hybm_accoffload.so 2>/dev/null)
    if [ $? -ne 0 ]; then
        print "ERROR" "readelf failed for libmf_hybm_accoffload.so."
        rm -f libmf_hybm_accoffload.so ${kernel_libraries} acc_offload_operators_launch.o
        exit 1
    fi
    for kernel_library in ${kernel_libraries}; do
        case "${host_dynamic_section}" in
            *"${kernel_library}"*) ;;
            *)
                print "ERROR" "Host library is missing NEEDED dependency ${kernel_library}."
                rm -f libmf_hybm_accoffload.so ${kernel_libraries} \
                    acc_offload_operators_launch.o
                exit 1
                ;;
        esac
    done
    case "${host_dynamic_section}" in
        *"\$ORIGIN"*) ;;
        *)
            print "ERROR" "Host library has no \$ORIGIN runtime search path."
            rm -f libmf_hybm_accoffload.so ${kernel_libraries} \
                acc_offload_operators_launch.o
            exit 1
            ;;
    esac

    accoffload_lib_dir=${install_dir}/${pkg_arch}-${os1}/lib64
    if ! \cp libmf_hybm_accoffload.so ${kernel_libraries} \
        "${accoffload_lib_dir}"; then
        print "ERROR" "copy accoffload libraries into ${accoffload_lib_dir} failed."
        rm -f libmf_hybm_accoffload.so ${kernel_libraries} \
            acc_offload_operators_launch.o
        exit 1
    fi
    impl_info=${accoffload_lib_dir}/acc_offload_kernel_impl.info
    {
        echo "mode=${selected_kernel_impl}"
        echo "aiv_npu_arch=${aiv_npu_arch}"
        echo "simt_npu_arch=${simt_npu_arch}"
        echo "lru_resident_compact=${lru_compact_impl}"
        echo "compute_lru_resident_addrs=${resident_addrs_impl}"
        echo "sparse_copy=${sparse_copy_impl}"
        if [ "${selected_kernel_impl}" != "aiv_all" ]; then
            echo "lru_resident_compact_legacy=simt_thread_per_row"
        fi
        if [ "${selected_kernel_impl}" == "simt_lru" ]; then
            echo "kernel_library_aiv=${aiv_kernel_library}"
            echo "kernel_library_simt=${simt_kernel_library}"
            echo "lru_plan_backends=simt_gm,mixed_ub,mixed_ub_parallel,mixed_ub_fused,mixed_ub_fused_v2,mixed_ub_fused_v2_warp,mixed_ub_fused_v3,mixed_ub_fused_v3_mte3"
            echo "lru_plan_default=simt_gm"
            echo "mixed_ub_payload_bytes=90112"
            echo "mixed_ub_allocation=extern_dynamic_ub"
            echo "mixed_ub_double_buffer=false"
            echo "mixed_ub_output_path=simt_direct_gm"
            echo "mixed_ub_mte3=false"
            echo "mixed_ub_parallel_payload_bytes=90112"
            echo "mixed_ub_parallel_supported_threads=64,128,256,512,1024"
            echo "mixed_ub_parallel_default_threads=128"
            echo "mixed_ub_parallel_tile_elements=threads"
            echo "mixed_ub_parallel_scratch_bytes_by_threads=64:4096,128:4096,256:4128,512:8224,1024:16416"
            echo "mixed_ub_parallel_dynamic_ub_bytes_by_threads=64:94208,128:94208,256:94240,512:98336,1024:106528"
            echo "mixed_ub_parallel_output_path=simt_direct_gm"
            echo "mixed_ub_parallel_mte3=false"
            echo "mixed_ub_fused_threads=1024"
            echo "mixed_ub_fused_payload_bytes=98304"
            echo "mixed_ub_fused_scratch_bytes=16416"
            echo "mixed_ub_fused_dynamic_ub_bytes=114720"
            echo "mixed_ub_fused_stages=reset,prepare,plan,assign,rebuild"
            echo "mixed_ub_fused_launches_per_row=1"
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
    } > "${impl_info}"
    installed_artifacts="${accoffload_lib_dir}/libmf_hybm_accoffload.so ${impl_info}"
    for kernel_library in ${kernel_libraries}; do
        installed_artifacts="${installed_artifacts} ${accoffload_lib_dir}/${kernel_library}"
    done
    for installed_artifact in ${installed_artifacts}; do
        if [ ! -s "${installed_artifact}" ]; then
            print "ERROR" "required accoffload install artifact missing or empty: ${installed_artifact}"
            rm -f libmf_hybm_accoffload.so ${kernel_libraries} \
                acc_offload_operators_launch.o
            exit 1
        fi
    done
    for expected_manifest_line in \
        "mode=${selected_kernel_impl}" \
        "aiv_npu_arch=${aiv_npu_arch}" \
        "simt_npu_arch=${simt_npu_arch}" \
        "lru_resident_compact=${lru_compact_impl}" \
        "compute_lru_resident_addrs=${resident_addrs_impl}" \
        "sparse_copy=${sparse_copy_impl}"; do
        if ! grep -Fqx "${expected_manifest_line}" "${impl_info}"; then
            print "ERROR" "acc_offload_kernel_impl.info is missing: ${expected_manifest_line}"
            exit 1
        fi
    done
    if [ "${selected_kernel_impl}" != "aiv_all" ] &&
        ! grep -Fqx "lru_resident_compact_legacy=simt_thread_per_row" "${impl_info}"; then
        print "ERROR" "acc_offload_kernel_impl.info has no legacy SIMT Compact entry."
        exit 1
    fi
    if [ "${selected_kernel_impl}" == "simt_lru" ]; then
        for expected_manifest_line in \
            "kernel_library_aiv=${aiv_kernel_library}" \
            "kernel_library_simt=${simt_kernel_library}" \
            "lru_plan_backends=simt_gm,mixed_ub,mixed_ub_parallel,mixed_ub_fused,mixed_ub_fused_v2,mixed_ub_fused_v2_warp,mixed_ub_fused_v3,mixed_ub_fused_v3_mte3" \
            "lru_plan_default=simt_gm" \
            "mixed_ub_payload_bytes=90112" \
            "mixed_ub_allocation=extern_dynamic_ub" \
            "mixed_ub_double_buffer=false" \
            "mixed_ub_output_path=simt_direct_gm" \
            "mixed_ub_mte3=false" \
            "mixed_ub_parallel_payload_bytes=90112" \
            "mixed_ub_parallel_supported_threads=64,128,256,512,1024" \
            "mixed_ub_parallel_default_threads=128" \
            "mixed_ub_parallel_tile_elements=threads" \
            "mixed_ub_parallel_scratch_bytes_by_threads=64:4096,128:4096,256:4128,512:8224,1024:16416" \
            "mixed_ub_parallel_dynamic_ub_bytes_by_threads=64:94208,128:94208,256:94240,512:98336,1024:106528" \
            "mixed_ub_parallel_output_path=simt_direct_gm" \
            "mixed_ub_parallel_mte3=false" \
            "mixed_ub_fused_threads=1024" \
            "mixed_ub_fused_payload_bytes=98304" \
            "mixed_ub_fused_scratch_bytes=16416" \
            "mixed_ub_fused_dynamic_ub_bytes=114720" \
            "mixed_ub_fused_stages=reset,prepare,plan,assign,rebuild" \
            "mixed_ub_fused_launches_per_row=1" \
            "mixed_ub_fused_output_path=simt_direct_gm" \
            "mixed_ub_fused_mte3=false" \
            "mixed_ub_fused_v2_threads=1024" \
            "mixed_ub_fused_v2_dynamic_ub_bytes=114720" \
            "mixed_ub_fused_v2_input_bytes=40960" \
            "mixed_ub_fused_v2_output_bytes=57360" \
            "mixed_ub_fused_v2_workspace_external=false" \
            "mixed_ub_fused_v2_epoch_compat=fixed_minus_two" \
            "mixed_ub_fused_v2_reset_fast_path=true" \
            "mixed_ub_fused_v2_scan=hillis_steele" \
            "mixed_ub_fused_v2_output_path=simt_direct_gm" \
            "mixed_ub_fused_v2_mte3=false" \
            "mixed_ub_fused_v2_warp_threads=1024" \
            "mixed_ub_fused_v2_warp_dynamic_ub_bytes=114720" \
            "mixed_ub_fused_v2_warp_size=32" \
            "mixed_ub_fused_v2_warp_count=32" \
            "mixed_ub_fused_v2_warp_scan=warp_prefix" \
            "mixed_ub_fused_v2_warp_block_barriers_per_scan=3" \
            "mixed_ub_fused_v3_threads=1024" \
            "mixed_ub_fused_v3_dynamic_ub_bytes=114720" \
            "mixed_ub_fused_v3_input_bytes=40960" \
            "mixed_ub_fused_v3_output_bytes=57360" \
            "mixed_ub_fused_v3_topk_map=ub_atomic_min" \
            "mixed_ub_fused_v3_resident_owner=ub_atomic_max" \
            "mixed_ub_fused_v3_all_hit_fast_path=true" \
            "mixed_ub_fused_v3_scan=warp_prefix" \
            "mixed_ub_fused_v3_output_path=simt_direct_gm" \
            "mixed_ub_fused_v3_mte3=false" \
            "mixed_ub_fused_v3_mte3_dynamic_ub_bytes=172064" \
            "mixed_ub_fused_v3_mte3_staging_bytes=57344" \
            "mixed_ub_fused_v3_mte3_output_path=simd_staging_mte3" \
            "resident_addrs_backends=simt_serial,mixed_simt_parallel" \
            "resident_addrs_default=simt_serial" \
            "resident_addrs_parallel_threads=1024" \
            "resident_addrs_parallel_warp_size=32" \
            "resident_addrs_parallel_warp_count=32" \
            "resident_addrs_parallel_scan=warp_prefix" \
            "resident_addrs_parallel_input_path=simt_direct_gm" \
            "resident_addrs_parallel_output_path=simt_direct_gm" \
            "resident_addrs_parallel_duplicate_scan=false" \
            "resident_addrs_parallel_max_topk=2048" \
            "resident_addrs_parallel_num_reqs=1" \
            "resident_addrs_parallel_dynamic_ub_bytes=288"; do
            if ! grep -Fqx "${expected_manifest_line}" "${impl_info}"; then
                print "ERROR" "acc_offload_kernel_impl.info is missing: ${expected_manifest_line}"
                exit 1
            fi
        done
    elif ! grep -Fqx "kernel_library=${single_kernel_library}" "${impl_info}"; then
        print "ERROR" "acc_offload_kernel_impl.info has no single-kernel library entry."
        exit 1
    fi
    rm -f libmf_hybm_accoffload.so ${kernel_libraries} acc_offload_operators_launch.o
    print "INFO" "install accoffload extend lib success"
}

function install_to_path()
{
    install_dir=${default_install_dir}/${version1}
    if [ -d ${install_dir} ]; then
        print "INFO" "The installation directory exists, uninstall first"
    fi
    uninstall_process ${install_dir}
    check_path ${install_dir}

    cd ${install_dir}
    cp -r ${script_dir}/../${pkg_arch}-${os1} ${install_dir}/
    cp -r ${script_dir}/../include ${install_dir}/
    cp -r ${script_dir}/uninstall.sh ${install_dir}/
    cp -r ${script_dir}/../version.info ${install_dir}/

    cd ${default_install_dir}
    ln -snf ${version1} latest

    pip_path=$(which pip3 2>/dev/null)
    if [ -z "$pip_path" ]; then
        print "WARNING" "pip3 Not Found, skip install wheel package."
        return
    fi

    wheel_dir="${install_dir}"/"${pkg_arch}"-"${os1}"/wheel
    python_version=$(python3 -c "import sys; print(''.join(map(str, sys.version_info[:2])))")

    install_wheel_package "${wheel_dir}" memfabric_hybrid "${python_version}"
}

function generate_set_env()
{
    local env_file="${default_install_dir}/set_env.sh"
    local test_dir="${default_install_dir}/latest/${pkg_arch}-${os1}/test"
    cat >"${env_file}" <<EOF
export MEMFABRIC_HYBRID_HOME_PATH=${default_install_dir}/latest
export MEMFABRIC_HYBRID_EXTEND_LIB_PATH=${default_install_dir}/latest/${pkg_arch}-${os1}/lib64
export LD_LIBRARY_PATH=${default_install_dir}/latest/${pkg_arch}-${os1}/lib64:\$LD_LIBRARY_PATH
export PATH=${default_install_dir}/latest/${pkg_arch}-${os1}/bin:\$PATH
EOF
    if [ -d "${test_dir}" ]; then
        echo "export PATH=${test_dir}:\$PATH" >>"${env_file}"
    fi
}

function install_process()
{
    if [ -n "${target_dir}" ]; then
        if [[ ! "${target_dir}" = /* ]]; then
            print "ERROR" "Install failed, [ERROR] use absolute path for --install-path argument"
            exit 1
        fi
    fi

    print "INFO" "memfabric_hybrid start install into ${default_install_dir}"
    install_to_path
    try_install_extend
    generate_set_env
}

function main()
{
    parse_script_args $*
    get_version_in_file
    get_ascend_version
    print "INFO" "found ascend env is ${ascend_version}."

    if [ "$uninstall_flag" == "y" ]; then
        uninstall
    elif [ "$install_flag" == "y" ] || [ "$install_path_flag" == "y" ]; then
        if [ "$nocheck" == "y" ]; then
            print "INFO" "skip check arch and owner."
        else
            check_arch
            check_owner
        fi

        install_process
        chmod_authority
        print "INFO" "memfabric_hybrid install success"
    fi
}

main $*
exit 0
