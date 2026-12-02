// SPDX-License-Identifier: MIT
#include "coop_forward.hpp"
#include "kl_targets.hpp"
#include "master_forward.hpp"
#include "pass.hpp"
#include "prepare_queries.hpp"
#include "unpack_lobes.hpp"
#include <cynpg/vk/session.hpp>

namespace cynpg::vk {
using namespace cynnl;
using namespace cynnl::vk;
using detail::ComputePass;
namespace {
Status invalid(const char* s) {
    return Status::error(StatusCode::InvalidArgument, s);
}
struct QueryPC {
    uint32_t capacity, indirect, inputDim, outputDim, lobeCount, training;
    float kmax;
    uint32_t pad;
    Vec3 lower;
    float pad1;
    Vec3 upper;
    float pad2;
};
struct KlPC {
    uint32_t capacity, outputDim, lobeCount, stride, layerOffset, halfPredictions;
    float clip, maxWeight, kmax, epsilon;
    uint32_t pad0, pad1;
};
struct TrainPC {
    uint32_t count, indirect, maxSamples, inputDim, width, outputDim, layers, offset, loss,
        needDEncoded, countOffset, pad;
    float epsilon, huber, lossScale, leaky, softplus, safeExp;
};
struct CoopPC {
    uint32_t count, indirect, maxSamples, inputDim, paddedIn, width, outputDim, layers, woff, boff,
        moff, loss, needDEncoded, splitK, countOffset, pad;
    float epsilon, huber, lossScale, leaky, softplus, safeExp;
};
static_assert(sizeof(QueryPC) == 64 && sizeof(KlPC) == 48 && sizeof(TrainPC) == 72 &&
              sizeof(CoopPC) == 88);
} // namespace
struct VkNpgSession::Impl {
    const VkContext* ctx = nullptr;
    NpgConfig config;
    VkNetwork net;
    ComputePass prepare, unpack, kl, forward;
    GpuBuffer queryFeatures, predictions, trainFeatures, encoded, targets, preActs, postActs,
        encodedHalf, countQuery, countTrain, dummy;
    uint32_t maxTrain = 0, stride = 0, operations = 0;
    bool initialized = false, coop = false;
    Status check(BufferSlice b, uint64_t bytes) const {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx->physicalDevice(), &props);
        if (!b.valid() || b.size < bytes ||
            b.offset % props.limits.minStorageBufferOffsetAlignment ||
            b.size > props.limits.maxStorageBufferRange)
            return invalid("invalid storage BufferSlice: size, alignment or device range limit");
        return {};
    }
    Status ready(VkCommandBuffer cmd) {
        if (!initialized || !cmd)
            return invalid("initialize the session and provide a command buffer before recording");
        if (operations >= 64)
            return invalid("64 session operations recorded: fence then resetRecordingResources");
        return {};
    }
    QueryPC pc(uint32_t n, bool indirect, bool train) const {
        return {n,
                uint32_t(indirect),
                net.inputDim(),
                net.outputDim(),
                config.lobeCount(),
                uint32_t(train),
                config.kappaMax,
                0,
                config.bounds.lower,
                0,
                config.bounds.upper,
                0};
    }
    Status query(VkCommandBuffer cmd, BufferSlice in, BufferSlice out, BufferSlice count,
                 uint32_t n, bool indirect) {
        if (auto s = ready(cmd); !s)
            return s;
        if (n > config.maxInferBatchSize)
            return invalid("query capacity exceeded");
        if (!n)
            return {};
        if (auto s = check(in, uint64_t(n) * sizeof(GuideQuery)); !s)
            return s;
        if (auto s = check(out, uint64_t(n) * config.lobeCount() * sizeof(VmfLobe)); !s)
            return s;
        if (indirect) {
            if (auto s = check(count, 4); !s)
                return s;
        }
        ++operations;
        auto p = pc(n, indirect, false);
        ctx->barrierComputeToCompute(cmd);
        const std::array<BufferSlice, 6> b{in,
                                           queryFeatures.slice(),
                                           indirect ? count : dummy.slice(),
                                           countQuery.slice(),
                                           predictions.slice(),
                                           out};
        if (auto s = prepare.record(cmd, b, &p, (n + 63) / 64); !s)
            return s;
        ctx->barrierComputeToCompute(cmd);
        if (indirect)
            net.recordInferIndirect(cmd, queryFeatures.slice(), predictions.slice(),
                                    countQuery.slice(), n, true);
        else
            net.recordInfer(cmd, queryFeatures.slice(), predictions.slice(), n, true);
        ctx->barrierComputeToCompute(cmd);
        if (auto s = unpack.record(cmd, b, &p, (n + 63) / 64); !s)
            return s;
        ctx->barrierComputeToCompute(cmd);
        return {};
    }
    Status train(VkCommandBuffer cmd, BufferSlice samples, BufferSlice count, uint32_t n,
                 bool indirect) {
        if (auto s = ready(cmd); !s)
            return s;
        if (n > config.maxTrainBatchSize)
            return invalid("training capacity exceeded");
        if (!n)
            return {};
        if (auto s = check(samples, uint64_t(n) * sizeof(TrainingSample)); !s)
            return s;
        if (indirect) {
            if (auto s = check(count, 4); !s)
                return s;
        }
        ++operations;
        auto p = pc(n, indirect, true);
        ctx->barrierComputeToCompute(cmd);
        const std::array<BufferSlice, 6> b{samples,
                                           trainFeatures.slice(),
                                           indirect ? count : dummy.slice(),
                                           countTrain.slice(),
                                           targets.slice(),
                                           dummy.slice()};
        if (auto s = prepare.record(cmd, b, &p, (n + 63) / 64); !s)
            return s;
        ctx->barrierComputeToCompute(cmd);
        net.recordEncode(cmd, trainFeatures.slice(), encoded.slice(), n, false);
        ctx->barrierComputeToCompute(cmd);
        // Reuse the exact CyNNL training-forward shader and its own live weights.
        // Inference uses EMA/FP16; pseudo-targets must use the training precision.
        if (!coop) {
            TrainPC tp{n,
                       1,
                       maxTrain,
                       net.encodedDim(),
                       stride,
                       net.outputDim(),
                       net.config().mlp.hiddenLayers + 1,
                       0,
                       0,
                       0,
                       0,
                       0,
                       1e-12f,
                       1,
                       1,
                       .01f,
                       1,
                       10};
            const std::array<BufferSlice, 10> fb{net.mlpLayerDescsBuffer(),
                                                 net.mlpFloatParamsBuffer(false),
                                                 encoded.slice(),
                                                 targets.slice(),
                                                 preActs.slice(),
                                                 postActs.slice(),
                                                 dummy.slice(),
                                                 dummy.slice(),
                                                 dummy.slice(),
                                                 countTrain.slice()};
            if (auto s = forward.record(cmd, fb, &tp, (n + 63) / 64); !s)
                return s;
        } else {
            CoopPC cp{n,
                      1,
                      maxTrain,
                      net.encodedDim(),
                      net.encodedDim(),
                      stride,
                      net.outputDim(),
                      net.config().mlp.hiddenLayers + 1,
                      0,
                      0,
                      0,
                      0,
                      0,
                      1,
                      0,
                      0,
                      1e-12f,
                      1,
                      1,
                      .01f,
                      1,
                      10};
            const std::array<BufferSlice, 13> fb{net.mlpCoopVecLayerDescsBuffer(),
                                                 net.mlpCoopVecWeightsBuffer(false),
                                                 net.mlpCoopVecBiasesBuffer(false),
                                                 encoded.slice(),
                                                 dummy.slice(),
                                                 targets.slice(),
                                                 encodedHalf.slice(),
                                                 preActs.slice(),
                                                 postActs.slice(),
                                                 dummy.slice(),
                                                 dummy.slice(),
                                                 dummy.slice(),
                                                 countTrain.slice()};
            if (auto s = forward.record(cmd, fb, &cp, (n + 31) / 32); !s)
                return s;
        }
        ctx->barrierComputeToCompute(cmd);
        KlPC kp{n,
                net.outputDim(),
                config.lobeCount(),
                stride,
                net.config().mlp.hiddenLayers * maxTrain * stride,
                uint32_t(coop),
                config.gradientClip,
                config.maxTrainingWeight,
                config.kappaMax,
                1e-12f,
                0,
                0};
        const std::array<BufferSlice, 4> kb{postActs.slice(), samples, targets.slice(),
                                            countTrain.slice()};
        if (auto s = kl.record(cmd, kb, &kp, (n + 63) / 64); !s)
            return s;
        ctx->barrierComputeToCompute(cmd);
        // CyNNL handles the count without CPU readback. Its optimizer still
        // advances on an empty GPU batch (documented dependency behavior).
        net.recordTrainStepIndirect(cmd, trainFeatures.slice(), targets.slice(), countTrain.slice(),
                                    n);
        ctx->barrierComputeToCompute(cmd);
        return {};
    }
};
VkNpgSession::VkNpgSession() = default;
VkNpgSession::~VkNpgSession() = default;
VkNpgSession::VkNpgSession(VkNpgSession&&) noexcept = default;
VkNpgSession& VkNpgSession::operator=(VkNpgSession&&) noexcept = default;
Result<VkNpgSession> VkNpgSession::create(const VkContext& ctx, const VkNpgCreateInfo& info) {
    if (auto s = validateConfig(info.config); !s)
        return s;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice(), &props);
    const auto& c = info.config;
    if ((uint64_t(c.maxInferBatchSize) + 63) / 64 > props.limits.maxComputeWorkGroupCount[0] ||
        uint64_t(c.maxInferBatchSize) * c.lobeCount() * 32 > props.limits.maxStorageBufferRange ||
        uint64_t(c.maxInferBatchSize) * c.outputDim() * 4 > props.limits.maxStorageBufferRange)
        return invalid("batch capacity exceeds Vulkan dispatch/storage limits; split queries into "
                       "smaller batches");
    auto p = std::make_unique<Impl>();
    p->ctx = &ctx;
    p->config = c;
    VkNetworkCreateInfo ni;
    ni.config = makeNetworkConfig(c);
    ni.maxInferBatchSize = c.maxInferBatchSize;
    ni.maxTrainBatchSize = c.maxTrainBatchSize;
    ni.enableFusedInference = true;
    ni.inferBackend = info.inferBackend;
    ni.trainBackend = info.trainBackend;
    auto nr = VkNetwork::create(ctx, ni);
    if (!nr)
        return nr.status();
    p->net = std::move(nr).value();
    p->coop = p->net.activeTrainBackend() == ExecutionBackend::GpuCoopMat;
    p->maxTrain = p->coop ? alignUp(c.maxTrainBatchSize, 32) : c.maxTrainBatchSize;
    p->stride = ni.config.mlp.hiddenWidth;
    auto pass = [&](ComputePass& out, std::span<const uint32_t> spv, const char* entry,
                    uint32_t bindings, uint32_t bytes, uint32_t subgroup = 0) -> Status {
        auto r = ComputePass::create(ctx, spv, entry, bindings, bytes, subgroup);
        if (!r)
            return r.status();
        out = std::move(r).value();
        return {};
    };
    if (auto s = pass(p->prepare, prepare_queries, "PrepareGuideQueries", 6, sizeof(QueryPC)); !s)
        return s;
    if (auto s = pass(p->unpack, unpack_lobes, "UnpackVmfLobes", 6, sizeof(QueryPC)); !s)
        return s;
    if (auto s = pass(p->kl, kl_targets, "ComputeKlPseudoTargets", 4, sizeof(KlPC)); !s)
        return s;
    if (auto s =
            p->coop
                ? pass(p->forward, coop_forward, "mainTrainForwardCoopMat", 13, sizeof(CoopPC), 32)
                : pass(p->forward, master_forward, "mainTrainForward", 10, sizeof(TrainPC));
        !s)
        return s;
    auto alloc = [&](GpuBuffer& b, uint64_t bytes) -> Status {
        auto r = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r)
            return r.status();
        b = std::move(r).value();
        return {};
    };
    if (auto s = alloc(p->queryFeatures, uint64_t(c.maxInferBatchSize) * p->net.inputDim() * 4); !s)
        return s;
    if (auto s = alloc(p->predictions, uint64_t(c.maxInferBatchSize) * c.outputDim() * 4); !s)
        return s;
    if (auto s = alloc(p->trainFeatures, uint64_t(c.maxTrainBatchSize) * p->net.inputDim() * 4); !s)
        return s;
    if (auto s = alloc(p->encoded, uint64_t(p->maxTrain) * p->net.encodedDim() * 4); !s)
        return s;
    if (auto s = alloc(p->targets, uint64_t(c.maxTrainBatchSize) * c.outputDim() * 4); !s)
        return s;
    const uint64_t acts =
        uint64_t(ni.config.mlp.hiddenLayers + 1) * p->maxTrain * p->stride * (p->coop ? 2 : 4);
    if (auto s = alloc(p->preActs, acts); !s)
        return s;
    if (auto s = alloc(p->postActs, acts); !s)
        return s;
    if (auto s = alloc(p->encodedHalf, uint64_t(p->maxTrain) * p->net.encodedDim() * 2); !s)
        return s;
    if (auto s = alloc(p->countQuery, 16); !s)
        return s;
    if (auto s = alloc(p->countTrain, 16); !s)
        return s;
    if (auto s = alloc(p->dummy, 16); !s)
        return s;
    VkNpgSession session;
    session.impl_ = std::move(p);
    return session;
}
Status VkNpgSession::initialize(VkQueue q, VkCommandPool pool) {
    if (!q || !pool)
        return invalid("initialize requires a queue and command pool");
    if (impl_->initialized)
        return invalid("session is already initialized");
    auto cpu = makeInitialNetwork(impl_->config);
    if (!cpu)
        return cpu.status();
    if (auto s = impl_->net.uploadFromCpu(q, pool, cpu.value()); !s)
        return s;
    impl_->initialized = true;
    return {};
}
Status VkNpgSession::recordQueryGuide(VkCommandBuffer cmd, BufferSlice q, BufferSlice l,
                                      uint32_t n) {
    return impl_->query(cmd, q, l, {}, n, false);
}
Status VkNpgSession::recordQueryGuideIndirect(VkCommandBuffer cmd, BufferSlice q, BufferSlice l,
                                              BufferSlice count, uint32_t max) {
    return impl_->query(cmd, q, l, count, max ? max : impl_->config.maxInferBatchSize, true);
}
Status VkNpgSession::recordTrainStep(VkCommandBuffer cmd, BufferSlice samples, uint32_t n) {
    return impl_->train(cmd, samples, {}, n, false);
}
Status VkNpgSession::recordTrainStep(VkCommandBuffer cmd, BufferSlice samples, BufferSlice count,
                                     uint32_t max) {
    return impl_->train(cmd, samples, count, max ? max : impl_->config.maxTrainBatchSize, true);
}
Status VkNpgSession::resetRecordingResources() {
    for (auto* p : {&impl_->prepare, &impl_->unpack, &impl_->kl, &impl_->forward})
        if (auto s = p->reset(); !s)
            return s;
    impl_->operations = 0;
    return {};
}
InlineBuffers VkNpgSession::inlineBuffers(bool ema) const {
    const auto& n = impl_->net;
    return {n.encodingSlicesBuffer(),
            n.gridLevelsBuffer(),
            n.encodingParamsHalfBuffer(ema),
            n.mlpLayerDescsBuffer(),
            n.mlpFp16WeightsBuffer(ema),
            n.inputDim(),
            n.encodedDim(),
            uint32_t(n.config().encoding.slices.size()),
            n.config().mlp.hiddenLayers + 1,
            impl_->config.lobeCount()};
}
const VkNetwork& VkNpgSession::network() const {
    return impl_->net;
}
const NpgConfig& VkNpgSession::config() const {
    return impl_->config;
}
BufferSlice VkNpgSession::pseudoTargetsBuffer() const {
    return impl_->targets.slice();
}
Status VkNpgSession::downloadToCpu(VkQueue q, VkCommandPool pool, CpuNetwork& cpu) const {
    return impl_->net.downloadToCpu(q, pool, cpu);
}
} // namespace cynpg::vk
