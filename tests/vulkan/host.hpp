// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <cynnl/vk/allocator.hpp>
#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/network.hpp>
#include <cynpg/vk/shader_source.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
namespace cynpg::test {
inline void must(cynnl::Status s) {
    if (!s)
        throw std::runtime_error(s.message);
}
template <class T> T take(cynnl::Result<T> r) {
    if (!r)
        throw std::runtime_error(r.status().message);
    return std::move(r).value();
}
// SPIR-V of a test/benchmark program (tests/vulkan/programs.inc), read from CYNPG_TEST_SPIRV_DIR
// (environment) or the build's directory (compile definition of the same name).
std::vector<uint32_t> testSpirv(const char* name);

// A host-visible staging range the host owns (record* forms), persistently mapped.
struct Staging {
    cynnl::vk::GpuBuffer buffer;
    cynnl::vk::StagingRange range() const { return {buffer.slice(), buffer.mappedData()}; }
};

// Validation host: one device, one compute queue, one shared cynnl::vk::VkContext (as an engine).
// Environment:
//   CYNPG_VK_DEVICE=<substring>        device name filter
//   CYNPG_VK_DISABLE=coopvec,coopmat,push,bda
//                                      coopvec/coopmat: ExternalVkContext::disableCooperative*
//                                      (forced common path; the device keeps the extension),
//                                      push: VK_KHR_push_descriptor left disabled (descriptor
//                                      arenas), bda: no buffer device address (no inline-by-address
//                                      test)
//   CYNPG_NO_PUSH_DESCRIPTOR=1         same as push (CyNPG 0.1 name)
//   CYNPG_SPIRV_FROM_DIRECTORY=1       give CyNPG's and CyNNL's programs through one shared
//                                      IShaderBinarySource loaded from their SPIR-V directories
//                                      (always done for a library built without embedded SPIR-V)
//   CYNPG_PIPELINE_CACHE=<file>        pipeline cache loaded at start and saved at exit
// Every Vulkan object CyNNL and CyNPG create goes through counting VkAllocationCallbacks
// (ExternalVkContext::allocationCallbacks): vulkanAllocationsAlive() after the context is gone.
class Host {
  public:
    Host();
    ~Host();
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
    const cynnl::vk::VkContext& ctx() const { return *context_; }
    VkQueue queue() const { return queue_; }
    VkCommandPool pool() const { return pool_; }
    // The device enabled VK_NV_cooperative_vector (CoopVec SPIR-V can run, even when the host
    // disabled CyNNL's CoopVec path).
    bool coopVecDevice() const { return coopVecDevice_; }
    // Buffer device address + shaderInt64 enabled (inline by device addresses).
    bool addressDevice() const;
    cynnl::vk::GpuBuffer buffer(uint64_t bytes, VkBufferUsageFlags extra = 0) const;
    Staging staging(uint64_t bytes, bool upload) const;
    template <class T> cynnl::vk::GpuBuffer upload(const std::vector<T>& data) const {
        auto b = buffer(data.size() * sizeof(T));
        must(b.uploadHost(data.data(), data.size() * sizeof(T)));
        return b;
    }
    template <class T> std::vector<T> read(const cynnl::vk::GpuBuffer& b, size_t count) const {
        std::vector<T> out(count);
        must(b.downloadHost(out.data(), count * sizeof(T)));
        return out;
    }
    void submit(const std::function<void(VkCommandBuffer)>& fn) const;
    // Submits fn and returns the compute shader invocations it caused (pipeline statistics query),
    // nullopt, without submitting anything, when the device has no pipelineStatisticsQuery.
    std::optional<uint64_t>
    computeInvocations(const std::function<void(VkCommandBuffer)>& fn) const;
    // Destroys the context and the host's own CyNNL objects (saving the pipeline cache); every
    // CyNNL/CyNPG object must be gone. Then returns the allocations still alive through the
    // callbacks (0 expected) and the total made.
    std::pair<int64_t, int64_t> releaseContext();

  private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    std::string cachePath_;
    bool coopVecDevice_ = false;
    bool pipelineStatistics_ = false;
    std::unique_ptr<cynnl::vk::SpirvLibrary> cynnlSpirv_;
    std::unique_ptr<cynpg::vk::SpirvLibrary> cynpgSpirv_;
    std::unique_ptr<cynnl::vk::VkContext> context_;
    std::unique_ptr<cynnl::vk::DeviceAllocator> stagingAllocator_;
    void cleanup();
};
} // namespace cynpg::test
