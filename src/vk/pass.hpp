// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/buffer.hpp>
#include <span>

namespace cynpg::vk::detail {
class ComputePass {
  public:
    ComputePass() = default;
    ~ComputePass();
    ComputePass(const ComputePass&) = delete;
    ComputePass& operator=(const ComputePass&) = delete;
    ComputePass(ComputePass&&) noexcept;
    ComputePass& operator=(ComputePass&&) noexcept;
    static cynnl::Result<ComputePass> create(const cynnl::vk::VkContext&,
                                             std::span<const uint32_t> spv, const char* entry,
                                             uint32_t bindings, uint32_t pushBytes,
                                             uint32_t subgroup = 0);
    cynnl::Status record(VkCommandBuffer, std::span<const cynnl::vk::BufferSlice>, const void* push,
                         uint32_t groups);
    cynnl::Status reset(); // Only after every prior use has completed on the GPU.
  private:
    void destroy();
    const cynnl::vk::VkContext* ctx_ = nullptr;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    uint32_t bindings_ = 0, pushBytes_ = 0;
};
} // namespace cynpg::vk::detail
