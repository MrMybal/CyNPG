// SPDX-License-Identifier: MIT
#include "door_runner.hpp"
#include "host.hpp"
#include "inline_parity_spv.hpp"
#include "math_parity_spv.hpp"
#include "pass.hpp"
#include <cstdlib>
#include <cynpg/core/scene.hpp>
#include <cynpg/vk/session.hpp>
#include <iostream>
#include <limits>

using namespace cynpg;
using namespace cynpg::test;
using cynpg::vk::detail::ComputePass;
namespace {
void require(bool b, const char* s) {
    if (!b)
        throw std::runtime_error(s);
}
void near(double a, double b, double tol, const char* msg) {
    if (!std::isfinite(a) || std::abs(a - b) > tol * std::max({1., std::abs(a), std::abs(b)}))
        throw std::runtime_error(std::string(msg) + ": " + std::to_string(a) + " vs " +
                                 std::to_string(b));
}
void mathTest(Host& h) {
    constexpr uint32_t n = 64, dim = 48, k = 8;
    std::vector<float> raw(n * dim);
    std::vector<TrainingSample> samples(n);
    Rng rng(398);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            auto off = i * dim + 5 * j;
            raw[off] = (rng.uniform() - .5f) * 8;
            raw[off + 1] = rng.uniform() - .5f;
            raw[off + 2] = rng.uniform() - .5f;
            raw[off + 3] = rng.uniform() - .5f;
            float kap = std::array<float, 8>{0, 1e-5f, 1e-4f, .001f, .1f, 5, 50, 500}[i % 8];
            if (i == 45)
                raw[off] = 1e30f;
            raw[off + 4] = kap > 20 ? kap : std::log(std::expm1(std::max(kap, 1e-8f)));
        }
        samples[i].direction =
            normalize({rng.uniform() - .5f, rng.uniform() - .5f, rng.uniform() - .5f});
        samples[i].generatingPdf = .3f;
        samples[i].incidentRadiance = {.2f, .4f, .1f};
    }
    auto rb = h.upload(raw), sb = h.upload(samples), out = h.buffer(n * (dim + 6) * 4);
    auto pass =
        take(ComputePass::create(h.ctx(), cynpg::shaders::getMathParitySpv(), "MathParity", 3, 16));
    std::array<uint32_t, 4> pc{n, k, dim, 37};
    h.submit([&](VkCommandBuffer cmd) {
        std::array<cynnl::vk::BufferSlice, 3> b{rb.slice(), sb.slice(), out.slice()};
        must(pass.record(cmd, b, pc.data(), 1));
    });
    auto values = h.read<float>(out, n * (dim + 6));
    for (uint32_t i = 0; i < n; ++i) {
        auto r = std::span<const float>(raw).subspan(i * dim, dim);
        auto m = decodeVmf(r, k);
        Rng cpu(37 + i);
        auto sample = cynpgSampleVmfMixture(m, cpu);
        const uint32_t base = i * (dim + 6);
        near(values[base], cynpgEvalVmfMixturePdf(m, samples[i].direction), 3e-4, "GPU vMF PDF");
        near(values[base + 1], sample.direction.x, 3e-4, "GPU sample x");
        near(values[base + 2], sample.direction.y, 3e-4, "GPU sample y");
        near(values[base + 3], sample.direction.z, 3e-4, "GPU sample z");
        near(values[base + 4], sample.pdf, 5e-4, "GPU sampled PDF");
        double w = trainingWeight(samples[i].incidentRadiance, samples[i].generatingPdf);
        auto kl = computeKlGradient(r, k, samples[i].direction, w);
        near(values[base + 5], kl.loss, 3e-4, "GPU KL loss");
        std::vector<float> gradient(dim);
        computeKlOutputGradient(r, k, samples[i].direction, w, gradient);
        for (uint32_t j = 0; j < dim; ++j)
            near(values[base + 6 + j], gradient[j], 3e-4, "GPU KL output gradient");
    }
    std::cout << "PASS CPU/GPU PDF, exact samples, KL loss and output gradient\n";
}
void sessionTest(Host& h, cynnl::ExecutionBackend train) {
    NpgConfig c;
    c.preset = Preset::Balanced;
    c.maxInferBatchSize = 128;
    c.maxTrainBatchSize = 64;
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), {c, train, train}));
    must(session.initialize(h.queue(), h.pool()));
    require(session.network().isFusedInferenceActive(), "fused inference enabled");
    require(session.network().maxInferBatchSize() == 128 &&
                session.network().maxTrainBatchSize() == 64,
            "separate inference/train capacities");
    std::vector<GuideQuery> q(128);
    for (uint32_t i = 0; i < q.size(); ++i)
        q[i] = {{-1.9f + 3.8f * i / 128, 1, .25f}, 0, {0, 1, 0}, 1};
    auto qb = h.buffer(256 + q.size() * sizeof(GuideQuery));
    must(qb.uploadHost(q.data(), q.size() * sizeof(GuideQuery), 256));
    auto querySlice = qb.slice(256, q.size() * sizeof(GuideQuery));
    auto lb = h.buffer(q.size() * c.lobeCount() * sizeof(VmfLobe)),
         ib = h.buffer(q.size() * c.lobeCount() * sizeof(VmfLobe)),
         count = h.upload(std::vector<uint32_t>{17});
    h.submit([&](VkCommandBuffer cmd) {
        must(session.recordQueryGuide(cmd, querySlice, lb.slice(), 128));
    });
    auto direct = h.read<VmfLobe>(lb, 128 * c.lobeCount());
    h.submit([&](VkCommandBuffer cmd) {
        h.ctx().table().vkCmdFillBuffer(cmd, ib.handle(), 0, ib.size(), 0);
        h.ctx().barrierTransferToCompute(cmd);
        must(session.recordQueryGuideIndirect(cmd, querySlice, ib.slice(), count.slice(), 128));
    });
    auto indirect = h.read<VmfLobe>(ib, 128 * c.lobeCount());
    for (uint32_t i = 0; i < 128 * c.lobeCount(); ++i) {
        if (i < 17 * c.lobeCount())
            near(indirect[i].concentration, direct[i].concentration, 1e-6,
                 "indirect active parity");
        else
            near(indirect[i].weight, 0, 0, "indirect untouched tail");
    }
    const uint32_t oversized = UINT32_MAX;
    must(count.uploadHost(&oversized, sizeof(oversized)));
    h.submit([&](VkCommandBuffer cmd) {
        must(session.recordQueryGuideIndirect(cmd, querySlice, ib.slice(), count.slice(), 128));
    });
    auto clamped = h.read<VmfLobe>(ib, 128 * c.lobeCount());
    for (size_t i = 0; i < clamped.size(); ++i)
        near(clamped[i].weight, direct[i].weight, 1e-6, "GPU count clamps to capacity");
    // Inline binds exactly the network's live EMA slices through the CyNNL 0.3 inline contract.
    const auto b = session.inlineBindings();
    const uint32_t inputDim = session.network().inputDim();
    std::vector<float> features(q.size() * inputDim);
    for (size_t i = 0; i < q.size(); ++i)
        must(encodeQuery(c, q[i], std::span<float>(features).subspan(i * inputDim, inputDim)));
    auto fb = h.upload(features);
    auto inlinePass = take(
        ComputePass::create(h.ctx(), cynpg::shaders::getInlineParitySpv(), "InlineParity", 8, 16));
    struct IPC {
        uint32_t count, lobes;
        float kmax;
        uint32_t pad;
    };
    IPC ipc{128, b.lobeCount, b.kappaMax, 0};
    h.submit([&](VkCommandBuffer cmd) {
        std::array<cynnl::vk::BufferSlice, 8> slices{b.desc,         b.slices,  b.gridLevels,
                                                     b.encodingHalf, b.layers,  b.weightsHalf,
                                                     fb.slice(),     ib.slice()};
        must(inlinePass.record(cmd, slices, &ipc, 2));
    });
    auto inlined = h.read<VmfLobe>(ib, 128 * c.lobeCount());
    auto cpu = take(makeInitialNetwork(c));
    std::vector<float> predictions(128 * c.outputDim());
    cpu.infer(features, predictions, 128, true);
    const double inferenceTol =
        session.network().activeInferBackend() == cynnl::ExecutionBackend::GpuCoopMat ? 2e-3 : 2e-4;
    for (uint32_t i = 0; i < 128; ++i) {
        auto cm =
            decodeVmf(std::span<const float>(predictions).subspan(i * c.outputDim(), c.outputDim()),
                      c.lobeCount());
        for (uint32_t k = 0; k < c.lobeCount(); ++k) {
            auto idx = i * c.lobeCount() + k;
            near(inlined[idx].concentration, direct[idx].concentration, inferenceTol,
                 "inline concentration");
            near(inlined[idx].weight, direct[idx].weight, inferenceTol, "inline weights");
            near(direct[idx].direction.x, cm.lobes[k].direction.x, 3e-3,
                 "CPU/GPU session direction");
        }
    }
    std::vector<TrainingSample> ts(64);
    for (uint32_t i = 0; i < 64; ++i)
        ts[i] = {q[i], normalize({.3f, .6f, .2f}), .2f, {1, 1, 1}, 0};
    auto tb = h.upload(ts);
    auto before = cpu.mlpMasterParams();
    for (int step = 0; step < 6; ++step) {
        h.submit([&](VkCommandBuffer cmd) { must(session.recordTrainStep(cmd, tb.slice(), 64)); });
        if (step == 0) {
            // recordTrainForward outputs (master weights, training precision) and the KL dL/dOutput
            // against the CPU reference. CoopMat trains with FP16 activations: looser tolerance.
            const uint32_t od = c.outputDim();
            auto staging = h.buffer(2ull * 64 * od * 4);
            h.submit([&](VkCommandBuffer cmd) {
                h.ctx().barrierComputeToTransfer(cmd);
                VkBufferCopy outputs{session.trainOutputsBuffer().offset, 0, 64ull * od * 4};
                VkBufferCopy grads{session.outputGradientsBuffer().offset, 64ull * od * 4,
                                   64ull * od * 4};
                h.ctx().table().vkCmdCopyBuffer(cmd, session.trainOutputsBuffer().buffer,
                                                staging.handle(), 1, &outputs);
                h.ctx().table().vkCmdCopyBuffer(cmd, session.outputGradientsBuffer().buffer,
                                                staging.handle(), 1, &grads);
            });
            auto actual = h.read<float>(staging, 2ull * 64 * od);
            std::vector<float> fp(64 * od);
            cpu.infer(std::span<const float>(features).first(64 * cpu.inputDim()), fp, 64, false);
            const bool fp16 =
                session.network().activeTrainBackend() == cynnl::ExecutionBackend::GpuFp16;
            const double outTol = fp16 ? 2e-4 : 3e-2, gradTol = fp16 ? 8e-4 : 5e-2;
            for (uint32_t i = 0; i < 64; ++i) {
                std::vector<float> expected(od);
                computeKlOutputGradient(std::span<const float>(fp).subspan(i * od, od),
                                        c.lobeCount(), ts[i].direction,
                                        trainingWeight(ts[i].incidentRadiance, ts[i].generatingPdf),
                                        expected, c.gradientClip);
                for (uint32_t j = 0; j < od; ++j) {
                    near(actual[i * od + j], fp[i * od + j], outTol, "split forward outputs");
                    // GPU writes the batch mean: 64 * dL/dOutput is the per-sample gradient.
                    near(64.0 * actual[64 * od + i * od + j], expected[j], gradTol,
                         "split KL output gradient");
                }
            }
        }
    }
    require(take(session.readStepCount(h.queue(), h.pool())) == 6, "six optimizer steps");
    must(session.downloadToCpu(h.queue(), h.pool(), cpu));
    bool changed = false;
    for (size_t j = 0; j < before.size(); ++j) {
        require(std::isfinite(cpu.mlpMasterParams()[j]), "finite trained weights");
        changed = changed || before[j] != cpu.mlpMasterParams()[j];
    }
    require(changed, "GPU training changed weights");
    // Oversized GPU count is clamped, zero count leaves output untouched.
    uint32_t zero = 0;
    must(count.uploadHost(&zero, 4));
    cynnl::CpuNetwork beforeEmpty = take(makeInitialNetwork(c));
    must(session.downloadToCpu(h.queue(), h.pool(), beforeEmpty));
    h.submit([&](VkCommandBuffer cmd) {
        h.ctx().table().vkCmdFillBuffer(cmd, ib.handle(), 0, ib.size(), 0);
        h.ctx().barrierTransferToCompute(cmd);
        must(session.recordQueryGuideIndirect(cmd, querySlice, ib.slice(), count.slice(), 128));
        for (int step = 0; step < 3; ++step)
            must(session.recordTrainStep(cmd, tb.slice(), count.slice(), 64));
    });
    auto empty = h.read<VmfLobe>(ib, 128 * c.lobeCount());
    for (auto l : empty)
        near(l.weight, 0, 0, "zero count no output writes");
    // CyNNL 0.3 skips empty steps on the GPU: no host guard, nothing moves.
    require(take(session.readStepCount(h.queue(), h.pool())) == 6, "empty steps are skipped");
    cynnl::CpuNetwork afterEmpty = take(makeInitialNetwork(c));
    must(session.downloadToCpu(h.queue(), h.pool(), afterEmpty));
    require(afterEmpty.mlpMasterParams() == beforeEmpty.mlpMasterParams() &&
                afterEmpty.mlpEmaParams() == beforeEmpty.mlpEmaParams() &&
                afterEmpty.encMasterParams() == beforeEmpty.encMasterParams(),
            "empty steps leave weights and EMA bit-identical");
    std::cout << "PASS session direct/indirect/inline and training backend="
              << int(session.network().activeTrainBackend()) << '\n';
}
// Ultra (8 lobes, 48 outputs), explicit frames in flight (beginFrame), non-finite inputs and the
// invalid-session guards.
void robustnessTest(Host& h) {
    cynpg::vk::VkNpgSession none;
    require(!none.valid(), "default session is invalid");
    require(!none.recordQueryGuide(VK_NULL_HANDLE, {}, {}, 1) &&
                !none.recordTrainStep(VK_NULL_HANDLE, {}, 1) &&
                !none.readStepCount(h.queue(), h.pool()),
            "invalid session refuses every call");
    require(none.config().lobeCount() == NpgConfig{}.lobeCount() &&
                none.inlineBindings().lobeCount == 0 &&
                none.outputGradientsBuffer().buffer == VK_NULL_HANDLE,
            "invalid session accessors are safe");
    none.beginFrame(0);
    NpgConfig c;
    c.preset = Preset::Ultra;
    c.maxInferBatchSize = 96;
    c.maxTrainBatchSize = 64;
    cynpg::vk::VkNpgCreateInfo info{c};
    info.maxFramesInFlight = 2;
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), info));
    require(session.valid(), "Ultra session");
    must(session.initialize(h.queue(), h.pool()));
    require(session.network().outputDim() == 48 && c.lobeCount() == 8, "Ultra layout");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<GuideQuery> q(96);
    for (uint32_t i = 0; i < q.size(); ++i)
        q[i] = {{-1.5f + 3.f * i / 96, .3f + i * .01f, -.4f}, 0, {0, 1, 0}, 1};
    q[3].position = {nan, 1, 0};                                    // -> normalized 0.5
    q[4].position = {std::numeric_limits<float>::infinity(), 1, 0}; // -> 0.5
    auto qb = h.upload(q);
    auto lb = h.buffer(q.size() * c.lobeCount() * sizeof(VmfLobe));
    std::vector<TrainingSample> ts(64);
    Rng rng(5);
    for (uint32_t i = 0; i < ts.size(); ++i)
        ts[i] = {q[i + 8],
                 normalize({rng.uniform() - .5f, rng.uniform() - .5f, rng.uniform()}),
                 .3f,
                 {1, .8f, .5f},
                 0};
    ts[1].direction = {nan, 0, 1}; // contributes nothing (weight 0) instead of poisoning the step
    ts[2].incidentRadiance = {nan, 1, 1};
    ts[3].generatingPdf = 0;
    auto tb = h.upload(ts);
    for (uint32_t frame = 0; frame < 4; ++frame) {
        session.beginFrame(frame % info.maxFramesInFlight);
        h.submit([&](VkCommandBuffer cmd) {
            must(session.recordQueryGuide(cmd, qb.slice(), lb.slice(), uint32_t(q.size())));
            must(session.recordTrainStep(cmd, tb.slice(), uint32_t(ts.size())));
        });
    }
    require(take(session.readStepCount(h.queue(), h.pool())) == 4, "four frames, four steps");
    auto lobes = h.read<VmfLobe>(lb, q.size() * c.lobeCount());
    for (uint32_t i = 0; i < q.size(); ++i) {
        double sum = 0;
        for (uint32_t k = 0; k < c.lobeCount(); ++k) {
            const auto& l = lobes[i * c.lobeCount() + k];
            require(finite(l.direction) && std::isfinite(l.concentration) &&
                        std::isfinite(l.weight),
                    "finite Ultra lobes despite non-finite inputs");
            near(l.reserved[0], vmfNormalization(l.concentration),
                 2e-5 * std::max(1.0, vmfNormalization(l.concentration)),
                 "cached vMF normalization");
            sum += l.weight;
        }
        near(sum, 1, 1e-5, "Ultra mixture weights sum to one");
    }
    cynnl::CpuNetwork cpu = take(makeInitialNetwork(c));
    must(session.downloadToCpu(h.queue(), h.pool(), cpu));
    for (float w : cpu.mlpMasterParams())
        require(std::isfinite(w), "finite Ultra weights after non-finite samples");
    const auto b = session.inlineBindings();
    require(b.lobeCount == 8 && b.bounds.lower.x == c.bounds.lower.x &&
                b.bounds.upper.y == c.bounds.upper.y,
            "inline bindings carry lobe count and bounds");
    std::cout << "PASS Ultra / maxFramesInFlight=2 / non-finite inputs / invalid session\n";
}
void doorTest(Host& h) {
    constexpr uint32_t size = 24;
    NpgConfig c;
    c.preset = Preset::Lite;
    c.maxInferBatchSize = size * size;
    c.maxTrainBatchSize = size * size;
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), {c}));
    must(session.initialize(h.queue(), h.pool()));
    cynpg::vk::detail::DoorRunner runner(h.ctx(), size, size, c.maxTrainBatchSize, c.lobeCount());
    runner.inlineData = session.inlineBindings();
    runner.allBounces = true;
    scene::DoorScene door;
    h.submit([&](VkCommandBuffer cmd) {
        runner.recordPrepare(cmd, door);
        runner.recordRender(cmd, door, 512, 901, false);
    });
    auto reference = runner.download(h.queue(), h.pool());
    double energy = 0;
    for (auto p : reference.pixels) {
        require(finite(p), "finite GPU reference");
        energy += luminance(p);
    }
    require(energy > 0, "GPU indirect transport is nonzero");
    for (uint32_t frame = 1; frame <= 45; ++frame) {
        if (frame == 31)
            door.moveDoor();
        h.submit([&](VkCommandBuffer cmd) {
            runner.recordPrepare(cmd, door, frame + 89);
            must(session.recordQueryGuideIndirect(cmd, runner.queries.slice(), runner.lobes.slice(),
                                                  runner.count.slice(), size * size));
            runner.recordRender(cmd, door, 4, frame + 89, true);
            must(session.recordTrainStep(cmd, runner.samples.slice(), runner.count.slice(),
                                         c.maxTrainBatchSize));
        });
        auto image = runner.download(h.queue(), h.pool());
        for (auto p : image.pixels)
            require(finite(p), "finite online/dynamic door image");
    }
    // Independent repetitions test the first-frame estimator, including null
    // below-hemisphere guide events, on the actual indirect path tracer.
    double sb = 0, sg = 0, qb = 0, qg = 0;
    constexpr int repeats = 24;
    for (int r = 0; r < repeats; ++r) {
        h.submit([&](VkCommandBuffer cmd) {
            runner.recordPrepare(cmd, door);
            runner.recordRender(cmd, door, 16, 1300 + r, false);
        });
        auto b = runner.download(h.queue(), h.pool());
        h.submit([&](VkCommandBuffer cmd) {
            must(session.recordQueryGuide(cmd, runner.queries.slice(), runner.lobes.slice(),
                                          size * size));
            runner.recordRender(cmd, door, 16, 2300 + r, true);
        });
        auto g = runner.download(h.queue(), h.pool());
        double mb = 0, mg = 0;
        for (auto p : b.pixels)
            mb += luminance(p) / b.pixels.size();
        for (auto p : g.pixels)
            mg += luminance(p) / g.pixels.size();
        sb += mb;
        sg += mg;
        qb += mb * mb;
        qg += mg * mg;
    }
    double error = std::sqrt(std::max(0., (qb - sb * sb / repeats + qg - sg * sg / repeats) /
                                              (repeats * (repeats - 1))));
    require(std::abs(sb / repeats - sg / repeats) < 6 * error + 1e-6,
            "door BSDF/MIS means agree within six standard errors");
    std::cout << "PASS Vulkan indirect scene, 45 online frames, dynamic door and statistical "
                 "unbiasedness\n";
}
int sceneAcceptance(Host& h) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(h.ctx().physicalDevice(), &props);
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        std::cout << "SKIP large scene acceptance on software Vulkan; small scene remains tested\n";
        return 77;
    }
    constexpr uint32_t size = 256;
    NpgConfig c;
    c.maxInferBatchSize = size * size;
    c.maxTrainBatchSize = 32768;
    c.alpha = .75f;
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), {c}));
    must(session.initialize(h.queue(), h.pool()));
    cynpg::vk::detail::DoorRunner runner(h.ctx(), size, size, c.maxTrainBatchSize, c.lobeCount());
    scene::DoorScene door;
    auto reference = runner.reference(h.queue(), h.pool(), door, 1024, 9041);
    h.submit([&](VkCommandBuffer cmd) { runner.recordRender(cmd, door, 4, 71, false); });
    auto baseline = runner.download(h.queue(), h.pool());
    for (uint32_t frame = 1; frame <= 45; ++frame) {
        if (frame == 31) {
            door.moveDoor();
            reference = runner.reference(h.queue(), h.pool(), door, 1024, 8903);
            h.submit([&](VkCommandBuffer cmd) { runner.recordRender(cmd, door, 4, 71, false); });
            baseline = runner.download(h.queue(), h.pool());
        }
        h.submit([&](VkCommandBuffer cmd) {
            runner.recordPrepare(cmd, door, frame * 11 + 57);
            must(session.recordQueryGuide(cmd, runner.queries.slice(), runner.lobes.slice(),
                                          size * size));
            runner.recordRender(cmd, door, 4, frame * 11 + 57, true, c.alpha);
            for (int step = 0; step < 2; ++step)
                must(session.recordTrainStep(cmd, runner.samples.slice(), runner.count.slice(),
                                             c.maxTrainBatchSize));
        });
        auto image = runner.download(h.queue(), h.pool());
        for (auto pixel : image.pixels)
            require(finite(pixel), "finite large scene");
        if (frame == 1 || frame == 10 || frame == 30 || frame == 45) {
            const double gain =
                scene::relativeMse(baseline, reference) / scene::relativeMse(image, reference);
            std::cout << "scene frame=" << frame << " MSE_gain=" << gain
                      << " PSNR_gain_db=" << 10 * std::log10(gain) << '\n';
            if (frame == 30)
                require(gain > 3, "256x256 scene must reduce RelMSE >3x at frame 30");
            if (frame == 45)
                require(gain > 2, "dynamic scene must reconverge after 15 frames");
        }
    }
    return 0;
}
} // namespace
int main(int argc, char** argv) {
    std::unique_ptr<Host> host;
    try {
        host = std::make_unique<Host>();
    } catch (const std::exception& e) {
        std::cout << "SKIP Vulkan: " << e.what() << '\n';
        return std::getenv("CYNPG_REQUIRE_VULKAN") ? 1 : 77;
    }
    try {
        if (argc == 2 && std::string(argv[1]) == "--scene-acceptance")
            return sceneAcceptance(*host);
        mathTest(*host);
        sessionTest(*host, cynnl::ExecutionBackend::GpuFp16);
        if (host->ctx().capabilities().canUseCoopMat16x16x16)
            sessionTest(*host, cynnl::ExecutionBackend::GpuCoopMat);
        robustnessTest(*host);
        doorTest(*host);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL Vulkan: " << e.what() << '\n';
        return 1;
    }
}
