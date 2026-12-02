// SPDX-License-Identifier: MIT
#include "pass.hpp"
#include <utility>
#include <vector>
namespace cynpg::vk::detail {
namespace {
cynnl::Status error(const char* msg) {
    return cynnl::Status::error(cynnl::StatusCode::IoError, msg);
}
} // namespace
ComputePass::~ComputePass() {
    destroy();
}
ComputePass::ComputePass(ComputePass&& o) noexcept {
    *this = std::move(o);
}
ComputePass& ComputePass::operator=(ComputePass&& o) noexcept {
    if (this != &o) {
        destroy();
        ctx_ = std::exchange(o.ctx_, nullptr);
        setLayout_ = std::exchange(o.setLayout_, VK_NULL_HANDLE);
        layout_ = std::exchange(o.layout_, VK_NULL_HANDLE);
        pipeline_ = std::exchange(o.pipeline_, VK_NULL_HANDLE);
        pool_ = std::exchange(o.pool_, VK_NULL_HANDLE);
        bindings_ = o.bindings_;
        pushBytes_ = o.pushBytes_;
    }
    return *this;
}
void ComputePass::destroy() {
    if (!ctx_)
        return;
    const auto& t = ctx_->table();
    auto d = ctx_->device();
    if (pool_)
        t.vkDestroyDescriptorPool(d, pool_, nullptr);
    if (pipeline_)
        t.vkDestroyPipeline(d, pipeline_, nullptr);
    if (layout_)
        t.vkDestroyPipelineLayout(d, layout_, nullptr);
    if (setLayout_)
        t.vkDestroyDescriptorSetLayout(d, setLayout_, nullptr);
    ctx_ = nullptr;
}
cynnl::Result<ComputePass> ComputePass::create(const cynnl::vk::VkContext& ctx,
                                               std::span<const uint32_t> spv, const char* entry,
                                               uint32_t bindings, uint32_t pushBytes,
                                               uint32_t subgroup) {
    ComputePass p;
    p.ctx_ = &ctx;
    p.bindings_ = bindings;
    p.pushBytes_ = pushBytes;
    const auto& t = ctx.table();
    auto d = ctx.device();
    std::vector<VkDescriptorSetLayoutBinding> bs(bindings);
    for (uint32_t i = 0; i < bindings; ++i)
        bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.bindingCount = bindings;
    si.pBindings = bs.data();
    if (t.vkCreateDescriptorSetLayout(d, &si, nullptr, &p.setLayout_) != VK_SUCCESS)
        return error("create descriptor layout failed");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &p.setLayout_;
    li.pushConstantRangeCount = pushBytes ? 1 : 0;
    li.pPushConstantRanges = &range;
    if (t.vkCreatePipelineLayout(d, &li, nullptr, &p.layout_) != VK_SUCCESS)
        return error("create pipeline layout failed");
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = spv.size_bytes();
    mi.pCode = spv.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (t.vkCreateShaderModule(d, &mi, nullptr, &module) != VK_SUCCESS)
        return error("create shader module failed");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    sg.requiredSubgroupSize = subgroup;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = p.layout_;
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = entry;
    if (subgroup && ctx.capabilities().supportsSubgroupSizeControl)
        ci.stage.pNext = &sg;
    auto result = t.vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline_);
    t.vkDestroyShaderModule(d, module, nullptr);
    if (result != VK_SUCCESS)
        return error("create compute pipeline failed");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings * 256};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 256;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    if (t.vkCreateDescriptorPool(d, &pi, nullptr, &p.pool_) != VK_SUCCESS)
        return error("create descriptor pool failed");
    return p;
}
cynnl::Status ComputePass::reset() {
    if (ctx_->table().vkResetDescriptorPool(ctx_->device(), pool_, 0) != VK_SUCCESS)
        return error("reset descriptor pool failed");
    return {};
}
cynnl::Status ComputePass::record(VkCommandBuffer cmd,
                                  std::span<const cynnl::vk::BufferSlice> slices, const void* push,
                                  uint32_t groups) {
    if (!groups)
        return {};
    if (slices.size() != bindings_ || !cmd)
        return error("invalid compute record arguments");
    const auto& t = ctx_->table();
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &setLayout_;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (t.vkAllocateDescriptorSets(ctx_->device(), &ai, &set) != VK_SUCCESS)
        return error("descriptor pool exhausted; fence then resetRecordingResources");
    std::vector<VkDescriptorBufferInfo> infos(bindings_);
    std::vector<VkWriteDescriptorSet> writes(bindings_);
    for (uint32_t i = 0; i < bindings_; ++i) {
        infos[i] = {slices[i].buffer, slices[i].offset, slices[i].size};
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    t.vkUpdateDescriptorSets(ctx_->device(), bindings_, writes.data(), 0, nullptr);
    t.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    t.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    if (pushBytes_)
        t.vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes_, push);
    t.vkCmdDispatch(cmd, groups, 1, 1);
    return {};
}
} // namespace cynpg::vk::detail
