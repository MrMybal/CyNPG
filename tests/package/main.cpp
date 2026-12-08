// SPDX-License-Identifier: MIT
// Installed-package smoke test: headers, libraries and (Vulkan builds) the embedded consumer
// shader.
#include <cynpg/core/session.hpp>
#include <iostream>
#ifdef CYNPG_CONSUMER_VK
#include "consumer_kernel_spv.hpp"
#include <cynpg/vk/session.hpp>
#include <cynpg/vk/shader_source.hpp>
#endif

int main() {
    cynpg::NpgConfig config;
    config.maxInferBatchSize = 4;
    config.maxTrainBatchSize = 4;
    auto session = cynpg::CpuNpgSession::create(config);
    if (!session) {
        std::cerr << "CpuNpgSession::create: " << session.status().message << '\n';
        return 1;
    }
    std::array<cynpg::GuideQuery, 1> queries{};
    std::array<cynpg::VmfMixture, 1> guides;
    if (!session.value().queryGuide(queries, guides)) {
        std::cerr << "queryGuide failed\n";
        return 1;
    }
#ifdef CYNPG_CONSUMER_VK
    if (consumer::getConsumerKernelSpv().empty() || cynpg::vk::VkNpgSession{}.valid()) {
        std::cerr << "Vulkan package check failed\n";
        return 1;
    }
    // The installed SPIR-V directory holds every program of the package.
    cynpg::vk::SpirvLibrary spirv;
    auto loaded = spirv.loadDirectory(CYNPG_CONSUMER_SPIRV_DIR, true);
    if (!loaded || loaded.value() != cynpg::vk::spirvPrograms().size()) {
        std::cerr << "installed SPIR-V: "
                  << (loaded ? "incomplete" : loaded.status().message.c_str()) << '\n';
        return 1;
    }
#endif
    std::cout << "CyNPG package consumer OK (" << guides[0].count << " lobes)\n";
    return 0;
}
