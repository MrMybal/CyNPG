// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cynnl/vk/inline_eval.hpp>
#include <cynnl/vk/network.hpp>
#include <cynpg/core/session.hpp>

namespace cynpg::vk {
using cynnl::vk::BufferSlice;
struct VkNpgCreateInfo {
    NpgConfig config{};
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
    // Frames the host keeps in flight. 0: descriptor sets are recycled implicitly (no beginFrame
    // needed, the default). N > 0: call beginFrame(slot) once per frame (see below). Only matters
    // when VK_KHR_push_descriptor is not enabled on the device.
    uint32_t maxFramesInFlight = 0;
    // Optional host pipeline cache for every CyNPG and CyNNL pipeline of the session (not owned).
    // VK_NULL_HANDLE: ExternalVkContext::pipelineCache.
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
};
// Everything an inline shader needs to evaluate the guide (cynpgEncodeInlineInput then
// cynpgQueryInlineFp16 in cynpg.slang): the CynnlInlineEvalDesc buffer plus the five FP16 network
// buffers in InlinePath::Fp16 order, and the session's lobe count, kappaMax and scene bounds.
// Live views of the network: they follow training without copies.
struct InlineBindings {
    BufferSlice desc; // StructuredBuffer<CynnlInlineEvalDesc> (or ConstantBuffer), one element
    BufferSlice slices, gridLevels, encodingHalf, layers, weightsHalf;
    uint32_t lobeCount = 0;
    float kappaMax = 0;
    Aabb bounds{}; // NpgConfig::bounds: lower/upper of cynpgEncodeInlineInput
    [[nodiscard]] std::array<BufferSlice, 6> all() const {
        return {desc, slices, gridLevels, encodingHalf, layers, weightsHalf};
    }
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
    // Every record* call returns a Status and records nothing when it fails. Calls on one queue
    // need no host barrier between them; the host's own passes that write the inputs (queries,
    // samples, counts) must be visible to compute, and the session ends with a compute->compute
    // barrier for the passes that read the lobes or the inline network buffers.
    cynnl::Status recordQueryGuide(VkCommandBuffer, BufferSlice queries, BufferSlice lobes,
                                   uint32_t count);
    cynnl::Status recordQueryGuideIndirect(VkCommandBuffer, BufferSlice queries, BufferSlice lobes,
                                           BufferSlice count, uint32_t maxCount = 0);
    // A step with zero samples (direct 0 or GPU count 0) or with non-finite gradients is skipped
    // on the GPU: weights, Adam moments, EMA and step counters do not change.
    cynnl::Status recordTrainStep(VkCommandBuffer, BufferSlice samples, uint32_t count);
    cynnl::Status recordTrainStep(VkCommandBuffer, BufferSlice samples, BufferSlice count,
                                  uint32_t maxCount = 0);
    // With maxFramesInFlight > 0: once per frame, after the frame that last used `slot` has
    // completed on the GPU. No-op otherwise.
    void beginFrame(uint32_t slot) noexcept;
    [[nodiscard]] InlineBindings inlineBindings(bool useEma = true) const;
    // False for a default-constructed or moved-from session. Every call is safe on such a session:
    // record*/initialize/read* return InvalidArgument, the buffer accessors return empty slices,
    // and network()/config() return an empty network / the default configuration.
    [[nodiscard]] bool valid() const noexcept { return impl_ != nullptr; }
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const;
    [[nodiscard]] const NpgConfig& config() const;
    // dL/dOutput of the last recorded training step, FP32 [count][outputDim], batch-mean scaled.
    [[nodiscard]] BufferSlice outputGradientsBuffer() const;
    // Network outputs of the last training forward (VkNetwork::trainOutputsBuffer()).
    [[nodiscard]] BufferSlice trainOutputsBuffer() const;
    cynnl::Result<uint64_t> readStepCount(VkQueue, VkCommandPool) const;
    cynnl::Status downloadToCpu(VkQueue, VkCommandPool, cynnl::CpuNetwork&) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cynpg::vk
