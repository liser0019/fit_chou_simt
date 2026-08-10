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

extern "C" void LaunchMixedVfUb88kProbe(
    uint64_t *input, uint64_t *output, void *stream);

namespace {
constexpr size_t PROBE_ELEMENTS = 22528;
constexpr size_t PROBE_BYTES = PROBE_ELEMENTS * sizeof(int32_t);
constexpr size_t TOPK_BEGIN = 0;
constexpr size_t TOPK_END = TOPK_BEGIN + 2048;
constexpr size_t SLOT_TO_TOKEN_BEGIN = 2048;
constexpr size_t SLOT_TO_TOKEN_END = SLOT_TO_TOKEN_BEGIN + 4096;

bool CheckAcl(aclError result, const char *operation)
{
    if (result == ACL_SUCCESS) {
        return true;
    }
    std::cerr << "ERROR: " << operation << " failed, aclError=" << result << std::endl;
    return false;
}
} // namespace

int main(int argc, char **argv)
{
    int32_t deviceId = argc > 1 ? std::stoi(argv[1]) : 0;
    uint32_t repetitions = argc > 2 ? static_cast<uint32_t>(std::stoul(argv[2])) : 10;
    if (repetitions == 0) {
        std::cerr << "ERROR: repetitions must be positive" << std::endl;
        return EXIT_FAILURE;
    }

    std::vector<int32_t> input(PROBE_ELEMENTS);
    std::vector<int32_t> output(PROBE_ELEMENTS);
    bool aclInitialized = false;
    bool deviceSelected = false;
    aclrtStream stream = nullptr;
    void *deviceInput = nullptr;
    void *deviceOutput = nullptr;
    int exitCode = EXIT_FAILURE;

    do {
        if (!CheckAcl(aclInit(nullptr), "aclInit")) break;
        aclInitialized = true;
        if (!CheckAcl(aclrtSetDevice(deviceId), "aclrtSetDevice")) break;
        deviceSelected = true;
        if (!CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream")) break;
        if (!CheckAcl(aclrtMalloc(&deviceInput, PROBE_BYTES, ACL_MEM_MALLOC_HUGE_FIRST),
                      "aclrtMalloc(input)")) break;
        if (!CheckAcl(aclrtMalloc(&deviceOutput, PROBE_BYTES, ACL_MEM_MALLOC_HUGE_FIRST),
                      "aclrtMalloc(output)")) break;

        bool passed = true;
        for (uint32_t iteration = 0; iteration < repetitions && passed; ++iteration) {
            for (size_t index = 0; index < PROBE_ELEMENTS; ++index) {
                input[index] = static_cast<int32_t>(iteration * 100003U + index);
                output[index] = 0;
            }
            passed = CheckAcl(aclrtMemcpy(deviceInput, PROBE_BYTES, input.data(), PROBE_BYTES,
                                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(H2D)") &&
                     CheckAcl(aclrtMemset(deviceOutput, PROBE_BYTES, 0, PROBE_BYTES), "aclrtMemset");
            if (!passed) break;
            LaunchMixedVfUb88kProbe(reinterpret_cast<uint64_t *>(deviceInput),
                                     reinterpret_cast<uint64_t *>(deviceOutput), stream);
            passed = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream") &&
                     CheckAcl(aclrtMemcpy(output.data(), PROBE_BYTES, deviceOutput, PROBE_BYTES,
                                          ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy(D2H)");
            if (!passed) break;
            for (size_t index = 0; index < PROBE_ELEMENTS; ++index) {
                const bool topk = index >= TOPK_BEGIN && index < TOPK_END;
                const bool slotToToken =
                    index >= SLOT_TO_TOKEN_BEGIN && index < SLOT_TO_TOKEN_END;
                const int32_t expected = input[index] + (topk || slotToToken ? 1 : 0);
                if (output[index] != expected) {
                    std::cerr << "ERROR: iteration=" << iteration << " index=" << index
                              << " expected=" << expected
                              << " actual=" << output[index] << std::endl;
                    passed = false;
                    break;
                }
            }
        }
        if (!passed) break;
        std::cout << "MIXED_VF_UB_88K_PROBE_PASS device=" << deviceId
                  << " repetitions=" << repetitions
                  << " payload_bytes=" << PROBE_BYTES
                  << " touched_regions=topk,slot_to_token"
                  << " allocation=extern_dynamic_ub" << std::endl;
        exitCode = EXIT_SUCCESS;
    } while (false);

    if (deviceOutput != nullptr) (void)aclrtFree(deviceOutput);
    if (deviceInput != nullptr) (void)aclrtFree(deviceInput);
    if (stream != nullptr) (void)aclrtDestroyStream(stream);
    if (deviceSelected) (void)aclrtResetDevice(deviceId);
    if (aclInitialized) (void)aclFinalize();
    return exitCode;
}
