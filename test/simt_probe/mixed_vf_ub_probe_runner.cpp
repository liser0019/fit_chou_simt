/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 */

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"

extern "C" void LaunchMixedVfUbProbe(
    uint64_t *input, uint64_t *output, uint32_t count, void *stream);

namespace {

constexpr uint32_t PROBE_MAX_ELEMENTS = 256;

bool CheckAcl(aclError result, const char *operation)
{
    if (result == ACL_SUCCESS) {
        return true;
    }
    std::cerr << "ERROR: " << operation << " failed, aclError=" << result << std::endl;
    return false;
}

bool RunCase(void *deviceInput, void *deviceOutput, aclrtStream stream,
             uint32_t count, uint32_t iteration)
{
    const size_t bytes = static_cast<size_t>(count) * sizeof(int32_t);
    std::vector<int32_t> input(count);
    std::vector<int32_t> output(count, 0);
    for (uint32_t index = 0; index < count; ++index) {
        input[index] = static_cast<int32_t>(iteration * 1009U + index);
    }

    if (!CheckAcl(aclrtMemcpy(deviceInput, bytes, input.data(), bytes,
                              ACL_MEMCPY_HOST_TO_DEVICE),
                  "aclrtMemcpy(H2D)")) {
        return false;
    }
    if (!CheckAcl(aclrtMemset(deviceOutput, bytes, 0, bytes), "aclrtMemset")) {
        return false;
    }

    LaunchMixedVfUbProbe(reinterpret_cast<uint64_t *>(deviceInput),
                         reinterpret_cast<uint64_t *>(deviceOutput), count, stream);
    if (!CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream")) {
        return false;
    }
    if (!CheckAcl(aclrtMemcpy(output.data(), bytes, deviceOutput, bytes,
                              ACL_MEMCPY_DEVICE_TO_HOST),
                  "aclrtMemcpy(D2H)")) {
        return false;
    }

    for (uint32_t index = 0; index < count; ++index) {
        const int32_t expected = input[index] + 1;
        if (output[index] != expected) {
            std::cerr << "ERROR: count=" << count << " iteration=" << iteration
                      << " index=" << index << " expected=" << expected
                      << " actual=" << output[index] << std::endl;
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    int32_t deviceId = 0;
    uint32_t repetitions = 100;
    if (argc > 1) {
        deviceId = std::stoi(argv[1]);
    }
    if (argc > 2) {
        repetitions = static_cast<uint32_t>(std::stoul(argv[2]));
    }
    if (repetitions == 0) {
        std::cerr << "ERROR: repetitions must be positive" << std::endl;
        return EXIT_FAILURE;
    }

    bool aclInitialized = false;
    bool deviceSelected = false;
    aclrtStream stream = nullptr;
    void *deviceInput = nullptr;
    void *deviceOutput = nullptr;
    int exitCode = EXIT_FAILURE;

    do {
        if (!CheckAcl(aclInit(nullptr), "aclInit")) {
            break;
        }
        aclInitialized = true;
        if (!CheckAcl(aclrtSetDevice(deviceId), "aclrtSetDevice")) {
            break;
        }
        deviceSelected = true;
        if (!CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream")) {
            break;
        }

        const size_t maxBytes = PROBE_MAX_ELEMENTS * sizeof(int32_t);
        if (!CheckAcl(aclrtMalloc(&deviceInput, maxBytes, ACL_MEM_MALLOC_HUGE_FIRST),
                      "aclrtMalloc(input)")) {
            break;
        }
        if (!CheckAcl(aclrtMalloc(&deviceOutput, maxBytes, ACL_MEM_MALLOC_HUGE_FIRST),
                      "aclrtMalloc(output)")) {
            break;
        }

        const std::vector<uint32_t> counts{1, 7, 8, 31, 32, 33, 127, 128, 255, 256};
        bool passed = true;
        for (uint32_t iteration = 0; iteration < repetitions && passed; ++iteration) {
            for (uint32_t count : counts) {
                if (!RunCase(deviceInput, deviceOutput, stream, count, iteration)) {
                    passed = false;
                    break;
                }
            }
        }
        if (!passed) {
            break;
        }

        std::cout << "MIXED_VF_UB_PROBE_PASS device=" << deviceId
                  << " repetitions=" << repetitions
                  << " cases_per_repetition=" << counts.size() << std::endl;
        exitCode = EXIT_SUCCESS;
    } while (false);

    if (deviceOutput != nullptr) {
        (void)aclrtFree(deviceOutput);
    }
    if (deviceInput != nullptr) {
        (void)aclrtFree(deviceInput);
    }
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    if (deviceSelected) {
        (void)aclrtResetDevice(deviceId);
    }
    if (aclInitialized) {
        (void)aclFinalize();
    }
    return exitCode;
}
