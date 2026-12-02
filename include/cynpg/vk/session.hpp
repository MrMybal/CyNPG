// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/network.hpp>
#include <cynpg/core/session.hpp>

namespace cynpg::vk {
using cynnl::vk::BufferSlice;
struct VkNpgCreateInfo {
    NpgConfig config{};
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
};
struct InlineBuffers {
    BufferSlice slices, gridLevels, encodingHalf, layers, weightsHalf;
    uint32_t inputDim = 0, encodedDim = 0, sliceCount = 0, numLayers = 0, lobeCount = 0;
};
class VkNpgSession {
  public:
    VkNpgSession();
    ~VkNpgSession();
    VkNpgSession(const VkNpgSession&) = delete;
    VkNpgSession& operator=(const VkNpgSession&) = delete;
    VkNpgSession(VkNpgSession&&) noexcept;
    VkNpgSession& operator=(VkNpgSession&&) noexcept;
    static cynnl::Result<VkNpgSession> create(const cynnl::vk::VkContext&,
                                              const VkNpgCreateInfo& info = {});
    // Explicit, synchronous bootstrap using host-provided queue/pool. No ownership.
    cynnl::Status initialize(VkQueue, VkCommandPool);
    cynnl::Status recordQueryGuide(VkCommandBuffer, BufferSlice queries, BufferSlice lobes,
                                   uint32_t count);
    cynnl::Status recordQueryGuideIndirect(VkCommandBuffer, BufferSlice queries, BufferSlice lobes,
                                           BufferSlice count, uint32_t maxCount = 0);
    cynnl::Status recordTrainStep(VkCommandBuffer, BufferSlice samples, uint32_t count);
    cynnl::Status recordTrainStep(VkCommandBuffer, BufferSlice samples, BufferSlice count,
                                  uint32_t maxCount = 0);
    // Call only after a fence covering all previous session commands has signaled.
    cynnl::Status resetRecordingResources();
    [[nodiscard]] InlineBuffers inlineBuffers(bool useEma = true) const;
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const;
    [[nodiscard]] const NpgConfig& config() const;
    [[nodiscard]] BufferSlice pseudoTargetsBuffer() const;
    cynnl::Status downloadToCpu(VkQueue, VkCommandPool, cynnl::CpuNetwork&) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cynpg::vk
