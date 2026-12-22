// SPDX-License-Identifier: MIT
#include "door_runner.hpp"
#include "host.hpp"
#include "pass.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cynnl/core/executor.hpp>
#include <cynnl/core/host_allocator.hpp>
#include <cynpg/core/scene.hpp>
#include <cynpg/vk/session.hpp>
#include <filesystem>
#include <fstream>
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
    auto pass = take(
        ComputePass::create(h.ctx(), testSpirv("cynpg_test_math_parity"), "MathParity", 3, 16));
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
// cynpg::vk::SpirvLibrary: CyNPG's table, the forwarding of every other name, and what a directory
// may contain. No device needed.
void spirvLibraryTest(Host&) {
    using cynpg::vk::SpirvLibrary;
    namespace fs = std::filesystem;
    const auto programs = cynpg::vk::spirvPrograms();
    require(programs.size() >= 3 && !cynpg::vk::findSpirvProgram("mlp_infer"), "CyNPG's table");
    std::vector<uint32_t> words{0x07230203u, 0x00010600u, 0, 1, 0};
    const auto cynnlName = cynnl::vk::spirvPrograms()[0].name;
    cynnl::vk::SpirvLibrary cynnlSpirv;
    must(cynnlSpirv.add(cynnlName, words));
    SpirvLibrary library(&cynnlSpirv);
    require(library.spirv(cynnlName).size() == words.size(), "other names go to the next source");
    require(!library.add(cynnlName, words) && !library.add("unknown", words),
            "only CyNPG's programs are added");
    must(library.add(programs[0].name, words));
    require(!library.addBytes(programs[1].name, std::as_bytes(std::span(words)).first(7)) &&
                bool(library.addBytes(programs[1].name, std::as_bytes(std::span(words)))) &&
                library.size() == 2,
            "programs from bytes");
    // A CyNPG program is never asked to the next source, even when this library lacks it.
    struct Recorder final : cynnl::vk::IShaderBinarySource {
        mutable std::string last;
        std::span<const uint32_t> spirv(std::string_view name) const override {
            last = name;
            return {};
        }
    } recorder;
    library.setNext(&recorder);
    require(library.spirv(programs[2].name).empty() && recorder.last.empty(),
            "a CyNPG program is not forwarded");
    require(library.spirv("other").empty() && recorder.last == "other", "forwarded name");
    SpirvLibrary moved(std::move(library));
    require(moved.size() == 2 && moved.next() == &recorder &&
                library.next() == nullptr && // NOLINT(bugprone-use-after-move): documented state
                library.size() == 0 && library.spirv(programs[0].name).empty(),
            "a moved-from library is empty");
    must(library.add(programs[0].name, words));
    require(library.size() == 1, "a moved-from library can be used again");
    moved.clear();
    require(moved.size() == 0, "clear");
    // Directories: a missing file is skipped or refused; one that is there but cannot be read is an
    // error in both cases (0.2 took it for a missing one and the host got the wrong diagnosis).
    const fs::path dir = fs::temp_directory_path() / "cynpg-spirv-library-test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto file = [&](size_t i) { return dir / (std::string(programs[i].name) + ".spv"); };
    std::ofstream(file(0), std::ios::binary)
        .write(reinterpret_cast<const char*>(words.data()), std::streamsize(words.size() * 4));
    const auto partial = library.loadDirectory(dir);
    const bool required = bool(library.loadDirectory(dir, true));
    fs::create_directory(file(1));
    const bool unreadable = bool(library.loadDirectory(dir));
    fs::remove_all(dir);
    require(bool(partial) && partial.value() == 1 && !required, "missing files");
    require(!unreadable, "a program that is there but cannot be read is an error");
    std::cout << "PASS SPIR-V library\n";
}
// Every inline variant this device can run, against `reference` (batched lobes of the same
// queries): bound buffers or device addresses (the session's InlineGuide), FP16 module (cynpg) or
// CoopVec module (cynpg_coopvec). tol: FP16 inline path; coopTol: CoopVec inline path.
void inlineVariants(Host& h, const cynpg::vk::VkNpgSession& session,
                    const std::vector<GuideQuery>& q, const std::vector<float>& features,
                    const std::vector<VmfLobe>& reference, double tol, double coopTol) {
    const auto b = session.inlineBindings();
    const uint32_t n = uint32_t(q.size()), lobes = b.lobeCount;
    auto fb = h.upload(features), qb = h.upload(q);
    auto out = h.buffer(uint64_t(n) * lobes * sizeof(VmfLobe));
    const VkDeviceAddress guide = session.inlineGuideAddress();
    struct IPC {
        uint32_t count, lobes;
        float kmax;
        uint32_t pad, guideLo, guideHi;
    };
    const IPC ipc{n, lobes, b.kappaMax, 0, uint32_t(guide), uint32_t(guide >> 32)};
    struct Variant {
        const char *program, *entry;
        bool coopvec, addresses;
    };
    const Variant variants[] = {
        {"cynpg_test_inline_buffers", "InlineBuffers", false, false},
        {"cynpg_test_inline_addresses", "InlineAddresses", false, true},
        {"cynpg_test_inline_buffers_coopvec", "InlineBuffers", true, false},
        {"cynpg_test_inline_addresses_coopvec", "InlineAddresses", true, true}};
    if (guide) {
        auto g = take(session.inlineGuide());
        require(g.lobeCount == lobes && g.kappaMax == b.kappaMax && g.network.mlpFp16 != 0 &&
                    ((g.desc.flags & cynnl::vk::kInlineFlagCoopVecReady) != 0) == b.coopVecReady,
                "InlineGuide matches InlineBindings");
    }
    // Mesa llvmpipe (lavapipe) faults in CyNNL's FP16 MLP when the layer table and the weights are
    // both read through device addresses; the same SPIR-V is exact on hardware, and each half alone
    // is exact on llvmpipe (docs/validation.md, CyNNL 0.4 revalidation).
    const bool llvmpipe = h.ctx().capabilities().deviceName.find("llvmpipe") != std::string::npos;
    for (const auto& v : variants) {
        if ((v.coopvec && !h.coopVecDevice()) || (v.addresses && (!guide || llvmpipe))) {
            std::cout << "  SKIP inline " << v.program
                      << (v.coopvec ? " (no VK_NV_cooperative_vector)"
                          : !guide  ? " (no device addresses)"
                                    : " (llvmpipe: device-address MLP reads fault)")
                      << '\n';
            continue;
        }
        auto pass =
            take(ComputePass::create(h.ctx(), testSpirv(v.program), v.entry, 12, sizeof(IPC)));
        h.submit([&](VkCommandBuffer cmd) {
            h.ctx().table().vkCmdFillBuffer(cmd, out.handle(), 0, out.size(), 0);
            h.ctx().barrierTransferToCompute(cmd);
            const std::array<cynnl::vk::BufferSlice, 12> slices{
                b.desc,       b.slices,      b.gridLevels, b.encodingHalf,
                b.layers,     b.weightsHalf, b.coopLayers, b.coopWeights,
                b.coopBiases, fb.slice(),    out.slice(),  qb.slice()};
            must(pass.record(cmd, slices, &ipc, (n + 63) / 64));
        });
        const auto got = h.read<VmfLobe>(out, size_t(n) * lobes);
        const bool coopPath = v.coopvec && b.coopVecReady;
        const double t = coopPath ? coopTol : tol;
        for (size_t i = 0; i < got.size(); ++i) {
            near(got[i].concentration, reference[i].concentration, t, v.program);
            near(got[i].weight, reference[i].weight, t, v.program);
            near(got[i].direction.x, reference[i].direction.x, t, v.program);
            near(got[i].reserved[0], vmfNormalization(got[i].concentration),
                 2e-5 * std::max(1.0, vmfNormalization(got[i].concentration)),
                 "inline cached vMF normalization");
        }
        std::cout << "  PASS inline " << v.program
                  << (v.coopvec ? (coopPath ? " (CoopVec path)" : " (FP16 fallback)") : "") << '\n';
    }
}
void sessionTest(Host& h, cynnl::ExecutionBackend train) {
    NpgConfig c;
    c.preset = Preset::Balanced;
    c.maxInferBatchSize = 128;
    c.maxTrainBatchSize = 64;
    cynpg::vk::VkNpgCreateInfo info{c, train, train};
    info.deviceAddressBuffers = h.addressDevice();
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), info));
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
    // Inline reads exactly the network's live EMA buffers (CyNNL 0.4 one-interface contract).
    const uint32_t inputDim = session.network().inputDim();
    std::vector<float> features(q.size() * inputDim);
    for (size_t i = 0; i < q.size(); ++i)
        must(encodeQuery(c, q[i], std::span<float>(features).subspan(i * inputDim, inputDim)));
    const double inferenceTol =
        session.network().activeInferBackend() == cynnl::ExecutionBackend::GpuFp16 ? 2e-4 : 2e-3;
    inlineVariants(h, session, q, features, direct, inferenceTol, 2e-2);
    auto cpu = take(makeInitialNetwork(c));
    std::vector<float> predictions(128 * c.outputDim());
    cpu.infer(features, predictions, 128, true);
    for (uint32_t i = 0; i < 128; ++i) {
        auto cm =
            decodeVmf(std::span<const float>(predictions).subspan(i * c.outputDim(), c.outputDim()),
                      c.lobeCount());
        for (uint32_t k = 0; k < c.lobeCount(); ++k)
            near(direct[i * c.lobeCount() + k].direction.x, cm.lobes[k].direction.x, 3e-3,
                 "CPU/GPU session direction");
    }
    std::vector<TrainingSample> ts(64);
    for (uint32_t i = 0; i < 64; ++i)
        ts[i] = {q[i], normalize({.3f, .6f, .2f}), .2f, {1, 1, 1}, 0};
    auto tb = h.upload(ts);
    const std::vector<float> before(cpu.mlpMasterParams().begin(), cpu.mlpMasterParams().end());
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
                                        1, // equal weights: each one is their mean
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
// The work of an indirect call follows the GPU count, not the capacity (0.2 ran its own passes over
// the whole capacity), and its results stay those of a direct call, workgroup folding included.
void indirectWorkTest(Host& h) {
    constexpr uint32_t capacity = 65536, trainCapacity = 16384, few = 17, some = 1000;
    NpgConfig c;
    c.preset = Preset::Lite;
    c.maxInferBatchSize = capacity;
    c.maxTrainBatchSize = trainCapacity;
    const auto create = [&] {
        auto s = take(cynpg::vk::VkNpgSession::create(
            h.ctx(), {c, cynnl::ExecutionBackend::GpuFp16, cynnl::ExecutionBackend::GpuFp16}));
        must(s.initialize(h.queue(), h.pool()));
        return s;
    };
    auto direct = create(), indirect = create();
    Rng rng(21);
    std::vector<GuideQuery> q(capacity);
    for (auto& x : q)
        x = {{4 * rng.uniform() - 2, 2 * rng.uniform(), 2 * rng.uniform() - 1}, 0, {0, 1, 0}, 1};
    std::vector<TrainingSample> ts(trainCapacity);
    for (uint32_t i = 0; i < trainCapacity; ++i)
        ts[i] = {q[i],
                 normalize({rng.uniform() - .5f, rng.uniform() - .5f, rng.uniform() - .5f}),
                 .1f + rng.uniform(),
                 {rng.uniform(), rng.uniform(), rng.uniform()},
                 0};
    auto qb = h.upload(q), tb = h.upload(ts), count = h.upload(std::vector<uint32_t>{few});
    const uint64_t lobeBytes = uint64_t(capacity) * c.lobeCount() * sizeof(VmfLobe);
    auto a = h.buffer(lobeBytes), b = h.buffer(lobeBytes);
    const auto queryDirect = [&](VkCommandBuffer cmd, uint32_t n) {
        must(direct.recordQueryGuide(cmd, qb.slice(), a.slice(), n));
    };
    const auto queryIndirect = [&](VkCommandBuffer cmd) {
        must(indirect.recordQueryGuideIndirect(cmd, qb.slice(), b.slice(), count.slice()));
    };
    const auto trainDirect = [&](VkCommandBuffer cmd, uint32_t n) {
        must(direct.recordTrainStep(cmd, tb.slice(), n));
    };
    const auto trainIndirect = [&](VkCommandBuffer cmd) {
        must(indirect.recordTrainStep(cmd, tb.slice(), count.slice()));
    };
    const auto queryWork = h.computeInvocations([&](auto cmd) { queryDirect(cmd, few); });
    if (queryWork) {
        const auto queryGpu = h.computeInvocations(queryIndirect);
        const auto trainWork = h.computeInvocations([&](auto cmd) { trainDirect(cmd, few); });
        const auto trainGpu = h.computeInvocations(trainIndirect);
        std::cout << "  shader invocations for " << few << " items, direct vs indirect: query "
                  << *queryWork << " vs " << *queryGpu << " (capacity " << capacity << "), train "
                  << *trainWork << " vs " << *trainGpu << " (capacity " << trainCapacity << ")\n";
        require(*queryGpu < *queryWork + capacity / 16,
                "indirect query: the passes follow the GPU count");
        require(*trainGpu < *trainWork + trainCapacity / 16,
                "indirect training: the passes follow the GPU count");
    } else
        std::cout << "  SKIP invocation count (no pipelineStatisticsQuery)\n";
    // Folded dispatches (a device limit of 3 groups in X): the same lobes and the same gradients.
    must(count.uploadHost(&some, sizeof(some)));
    direct = create();
    indirect = create();
    h.submit([&](VkCommandBuffer cmd) {
        h.ctx().table().vkCmdFillBuffer(cmd, b.handle(), 0, b.size(), 0);
        h.ctx().barrierTransferToCompute(cmd);
        queryDirect(cmd, some);
        trainDirect(cmd, some);
    });
    cynnl::vk::setMaxGroupCountXOverrideForTesting(3);
    h.submit([&](VkCommandBuffer cmd) {
        queryIndirect(cmd);
        trainIndirect(cmd);
    });
    cynnl::vk::setMaxGroupCountXOverrideForTesting(0);
    const size_t active = size_t(some) * c.lobeCount();
    const auto la = h.read<VmfLobe>(a, active), lb = h.read<VmfLobe>(b, active + c.lobeCount());
    require(std::memcmp(la.data(), lb.data(), active * sizeof(VmfLobe)) == 0,
            "indirect query: the direct lobes, folded dispatch included");
    require(lb[active].weight == 0, "indirect query: rows past the count are untouched");
    const uint64_t gradientBytes = uint64_t(some) * c.outputDim() * 4;
    auto ga = h.buffer(gradientBytes), gb = h.buffer(gradientBytes);
    h.submit([&](VkCommandBuffer cmd) {
        h.ctx().barrierComputeToTransfer(cmd);
        for (auto [session, dst] : {std::pair{&direct, &ga}, std::pair{&indirect, &gb}}) {
            const auto src = session->outputGradientsBuffer();
            const VkBufferCopy copy{src.offset, 0, gradientBytes};
            h.ctx().table().vkCmdCopyBuffer(cmd, src.buffer, dst->handle(), 1, &copy);
        }
    });
    require(h.read<float>(ga, some * c.outputDim()) == h.read<float>(gb, some * c.outputDim()),
            "indirect training: the direct gradients, folded dispatch included");
    std::cout << "PASS indirect work follows the GPU count, folded dispatches\n";
}
// The CoopVec inline path for real: a session whose batched inference runs on CoopVec sets
// CYNNL_INLINE_FLAG_COOPVEC_READY, so cynpg_coopvec evaluates with cooperative vectors (and the
// FP16 module keeps the FP16 path) on the same live network, before and after training.
void coopVecInlineTest(Host& h) {
    if (!h.ctx().capabilities().supportsCoopVec) {
        std::cout << "SKIP CoopVec inline path ("
                  << (h.ctx().capabilities().coopVecDisabledByHost ? "disabled by host"
                                                                   : "no cooperative vectors")
                  << ")\n";
        return;
    }
    NpgConfig c;
    c.preset = Preset::Balanced;
    c.maxInferBatchSize = 128;
    c.maxTrainBatchSize = 64;
    cynpg::vk::VkNpgCreateInfo info{c, cynnl::ExecutionBackend::GpuCoopVec,
                                    cynnl::ExecutionBackend::Auto};
    info.deviceAddressBuffers = h.addressDevice();
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), info));
    must(session.initialize(h.queue(), h.pool()));
    require(session.network().activeInferBackend() == cynnl::ExecutionBackend::GpuCoopVec &&
                session.inlineBindings().coopVecReady,
            "CoopVec batched inference marks the inline CoopVec buffers ready");
    std::vector<GuideQuery> q(128);
    for (uint32_t i = 0; i < q.size(); ++i)
        q[i] = {{-1.8f + 3.6f * i / 128, .2f + i * .012f, -.3f}, 0, normalize({.1f, 1, .2f}), 1};
    const uint32_t inputDim = session.network().inputDim();
    std::vector<float> features(q.size() * inputDim);
    for (size_t i = 0; i < q.size(); ++i)
        must(encodeQuery(c, q[i], std::span<float>(features).subspan(i * inputDim, inputDim)));
    auto qb = h.upload(q);
    auto lb = h.buffer(q.size() * c.lobeCount() * sizeof(VmfLobe));
    std::vector<TrainingSample> ts(64);
    for (uint32_t i = 0; i < ts.size(); ++i)
        ts[i] = {q[i], normalize({.2f, .7f, .1f}), .25f, {1, .9f, .8f}, 0};
    auto tb = h.upload(ts);
    for (int round = 0; round < 2; ++round) {
        h.submit([&](VkCommandBuffer cmd) {
            must(session.recordQueryGuide(cmd, qb.slice(), lb.slice(), uint32_t(q.size())));
        });
        const auto reference = h.read<VmfLobe>(lb, q.size() * c.lobeCount());
        inlineVariants(h, session, q, features, reference, 2e-2, 2e-3);
        h.submit([&](VkCommandBuffer cmd) {
            for (int step = 0; step < 3; ++step)
                must(session.recordTrainStep(cmd, tb.slice(), uint32_t(ts.size())));
        });
    }
    std::cout << "PASS CoopVec inline path, before and after training (train backend="
              << cynnl::executionBackendName(session.network().activeTrainBackend()) << ")\n";
}
// A host that only evaluates the guide in its shaders keeps no scratch for batched queries.
void inlineOnlyTest(Host& h) {
    NpgConfig c; // the default capacity: 1,048,576 queries
    cynpg::vk::VkNpgCreateInfo info{c};
    info.deviceAddressBuffers = h.addressDevice();
    const auto allocated = [&] { return h.ctx().deviceMemoryStats().allocatedBytes; };
    const uint64_t start = allocated();
    auto batched = take(cynpg::vk::VkNpgSession::create(h.ctx(), info));
    const uint64_t batchedBytes = allocated() - start;
    info.batchedQueries = false;
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), info));
    const uint64_t inlineBytes = allocated() - start - batchedBytes;
    const uint64_t scratch = uint64_t(c.maxInferBatchSize) *
                             (session.network().inputDim() + session.network().outputDim()) * 4;
    std::cout << "  device memory for " << c.maxInferBatchSize << " queries: " << batchedBytes
              << " bytes, inline only: " << inlineBytes << " bytes\n";
    require(inlineBytes + scratch <= batchedBytes, "inline only: no batched query scratch");
    must(batched.initialize(h.queue(), h.pool()));
    must(session.initialize(h.queue(), h.pool()));
    // Training and the inline network are those of the batched session.
    std::vector<TrainingSample> ts(64);
    for (uint32_t i = 0; i < ts.size(); ++i)
        ts[i] = {{{-1.5f + 3.f * i / 64, 1, .2f}, 0, {0, 1, 0}, 1},
                 normalize({.3f, .5f, -.2f}),
                 .2f,
                 {1, 1, 1},
                 0};
    auto tb = h.upload(ts), count = h.upload(std::vector<uint32_t>{40});
    auto qb = h.upload(std::vector<GuideQuery>(4)), lb = h.buffer(4 * 4 * sizeof(VmfLobe));
    h.submit([&](VkCommandBuffer cmd) {
        require(
            !session.recordQueryGuide(cmd, qb.slice(), lb.slice(), 4) &&
                !session.recordQueryGuideIndirect(cmd, qb.slice(), lb.slice(), count.slice(), 4),
            "inline only: batched queries are refused");
        for (auto* s : {&batched, &session}) {
            must(s->recordTrainStep(cmd, tb.slice(), 64));
            must(s->recordTrainStep(cmd, tb.slice(), count.slice(), 64));
        }
    });
    auto a = take(makeInitialNetwork(c)), b = take(makeInitialNetwork(c));
    must(batched.downloadToCpu(h.queue(), h.pool(), a));
    must(session.downloadToCpu(h.queue(), h.pool(), b));
    // The order of the GPU's gradient sums varies between runs: equal within rounding.
    for (size_t i = 0; i < a.mlpEmaParams().size(); ++i)
        near(b.mlpEmaParams()[i], a.mlpEmaParams()[i], 1e-5, "inline only: the same MLP");
    for (size_t i = 0; i < a.encEmaParams().size(); ++i)
        near(b.encEmaParams()[i], a.encEmaParams()[i], 1e-5, "inline only: the same encoding");
    require(take(session.readStepCount(h.queue(), h.pool())) == 2, "inline only: two steps");
    const auto bindings = session.inlineBindings();
    require(bindings.desc.valid() && bindings.weightsHalf.valid() &&
                (session.inlineGuideAddress() != 0) == info.deviceAddressBuffers,
            "inline only: inline access");
    std::cout << "PASS inline-only session: no batched query scratch, same training\n";
}
// Training does not depend on the unit of the radiance: the same samples 2^20 times brighter give
// bit-identical gradients. The running mean of the weights follows the CPU formula, ignores empty
// and frozen steps, and starts again with the network.
void exposureTest(Host& h) {
    constexpr uint32_t n = 700, second = 300;
    constexpr float exposure = 1048576;
    NpgConfig c;
    c.preset = Preset::Balanced;
    c.maxInferBatchSize = 1024;
    c.maxTrainBatchSize = 1024;
    c.trainingWeightDecay = .75f;
    const auto create = [&](const NpgConfig& config) {
        auto s = take(cynpg::vk::VkNpgSession::create(
            h.ctx(), {config, cynnl::ExecutionBackend::GpuFp16, cynnl::ExecutionBackend::GpuFp16}));
        must(s.initialize(h.queue(), h.pool()));
        return s;
    };
    const auto fetch = [&](const cynnl::vk::BufferSlice& src, size_t count) {
        auto staging = h.buffer(count * 4);
        h.submit([&](VkCommandBuffer cmd) {
            h.ctx().barrierComputeToTransfer(cmd);
            const VkBufferCopy copy{src.offset, 0, count * 4};
            h.ctx().table().vkCmdCopyBuffer(cmd, src.buffer, staging.handle(), 1, &copy);
        });
        return h.read<float>(staging, count);
    };
    // Mostly dim, one direction in twenty hundreds of times brighter; four invalid samples.
    Rng rng(909);
    std::vector<TrainingSample> dim(n);
    for (auto& t : dim) {
        const float l = rng.uniform() < .05f ? 300 + 100 * rng.uniform() : .5f * rng.uniform();
        t = {{{3 * rng.uniform() - 1.5f, 2 * rng.uniform(), rng.uniform() - .5f}, 0, {0, 1, 0}, 1},
             normalize({rng.uniform() - .5f, rng.uniform() - .5f, rng.uniform() - .5f}),
             .05f + rng.uniform(),
             {l, .5f * l, .25f * l},
             0};
    }
    dim[70].incidentRadiance.x = std::numeric_limits<float>::quiet_NaN();
    dim[71].generatingPdf = 0;
    dim[72].direction = {0, 0, 2};
    dim[73].incidentRadiance = {-5, 0, 0};
    auto bright = dim;
    for (auto& t : bright)
        t.incidentRadiance = t.incidentRadiance * exposure;
    const auto valid = [](const TrainingSample& t) {
        return std::abs(dot(t.direction, t.direction) - 1) <= 1e-3f;
    };
    const auto mean = [&](uint32_t count) {
        double sum = 0;
        for (uint32_t i = 0; i < count; ++i)
            sum +=
                valid(dim[i]) ? importanceWeight(dim[i].incidentRadiance, dim[i].generatingPdf) : 0;
        return sum / count;
    };
    auto a = create(c), b = create(c);
    auto da = h.upload(dim), db = h.upload(bright), count = h.upload(std::vector<uint32_t>{second});
    h.submit([&](VkCommandBuffer cmd) {
        must(a.recordTrainStep(cmd, da.slice(), n));
        must(b.recordTrainStep(cmd, db.slice(), n));
    });
    const uint32_t od = c.outputDim();
    const auto ga = fetch(a.outputGradientsBuffer(), size_t(n) * od);
    const auto gb = fetch(b.outputGradientsBuffer(), size_t(n) * od);
    require(ga == gb, "GPU gradients do not depend on the exposure");
    const auto ma = fetch(a.weightMeanBuffer(), 4), mb = fetch(b.weightMeanBuffer(), 4);
    near(ma[2], mean(n), 1e-5, "GPU running mean of the weights: first batch");
    require(mb[2] == exposure * ma[2] && mb[1] == ma[1], "the mean follows the exposure");
    // The gradients themselves, against the CPU with the same normalization and cap.
    const auto outputs = fetch(a.trainOutputsBuffer(), size_t(n) * od);
    uint32_t capped = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double w = valid(dim[i])
                             ? trainingWeight(dim[i].incidentRadiance, dim[i].generatingPdf,
                                              c.maxTrainingWeight, 1e-12f, mean(n))
                             : 0;
        capped += w == c.maxTrainingWeight ? 1u : 0u;
        std::vector<float> expected(od);
        if (w > 0)
            computeKlOutputGradient(std::span<const float>(outputs).subspan(size_t(i) * od, od),
                                    c.lobeCount(), dim[i].direction, w, expected, c.gradientClip);
        for (uint32_t j = 0; j < od; ++j)
            near(double(n) * ga[size_t(i) * od + j], expected[j], 1e-3,
                 "normalized KL output gradient");
    }
    require(capped < n / 50, "the cap keeps the contrast of the bright samples");
    // Exponential mean over an indirect step; nothing moves on an empty or a frozen one.
    const auto expected = [&] {
        const double d = c.trainingWeightDecay;
        return (d * mean(n) + mean(second)) / (d + 1);
    }();
    h.submit([&](VkCommandBuffer cmd) {
        must(a.recordTrainStep(cmd, da.slice(), count.slice(), 1024 - 512));
    });
    auto state = fetch(a.weightMeanBuffer(), 4);
    near(state[2], expected, 1e-5, "GPU running mean of the weights: second batch");
    near(state[3], mean(second), 1e-5, "GPU mean of the last batch");
    const uint32_t zero = 0;
    must(count.uploadHost(&zero, sizeof(zero)));
    h.submit([&](VkCommandBuffer cmd) {
        must(a.recordTrainStep(cmd, db.slice(), count.slice(), n));
        a.setWeightsFrozen(true);
        must(a.recordTrainStep(cmd, db.slice(), n));
        a.setWeightsFrozen(false);
    });
    require(fetch(a.weightMeanBuffer(), 4) == state, "empty and frozen steps keep the mean");
    auto staging = h.staging(a.uploadStagingBytes(), true);
    h.submit([&](VkCommandBuffer cmd) {
        must(a.recordReset(cmd, staging.range(), c.seed));
        must(a.recordTrainStep(cmd, da.slice(), n));
    });
    require(fetch(a.weightMeanBuffer(), 4) == ma &&
                fetch(a.outputGradientsBuffer(), size_t(n) * od) == ga,
            "reset: the mean starts again with the network");
    // Without normalization: the absolute weights of 0.2, which the exposure drives into the cap.
    auto absolute = c;
    absolute.normalizeTrainingWeight = false;
    auto old = create(absolute);
    require(!old.weightMeanBuffer().valid(), "no running mean without normalization");
    h.submit([&](VkCommandBuffer cmd) { must(old.recordTrainStep(cmd, da.slice(), n)); });
    const auto go = fetch(old.outputGradientsBuffer(), size_t(n) * od);
    for (uint32_t i = 0; i < 64; ++i) {
        std::vector<float> reference(od);
        computeKlOutputGradient(std::span<const float>(outputs).subspan(size_t(i) * od, od),
                                c.lobeCount(), dim[i].direction,
                                trainingWeight(dim[i].incidentRadiance, dim[i].generatingPdf),
                                reference, c.gradientClip);
        for (uint32_t j = 0; j < od; ++j)
            near(double(n) * go[size_t(i) * od + j], reference[j], 1e-3,
                 "absolute KL output gradient");
    }
    auto oldBright = create(absolute);
    h.submit([&](VkCommandBuffer cmd) { must(oldBright.recordTrainStep(cmd, db.slice(), n)); });
    require(fetch(oldBright.outputGradientsBuffer(), size_t(n) * od) != go,
            "absolute weights depend on the exposure");
    std::cout << "PASS training independent of the exposure (" << capped << " of " << n
              << " weights capped), running mean, reset\n";
}
// Record forms (nothing submitted by CyNPG), frozen weights and reset to a known state.
void recordFormsTest(Host& h) {
    NpgConfig c;
    c.preset = Preset::Balanced;
    c.maxInferBatchSize = 64;
    c.maxTrainBatchSize = 64;
    c.seed = 7;
    auto reference = take(cynpg::vk::VkNpgSession::create(h.ctx(), {c}));
    must(reference.initialize(h.queue(), h.pool()));
    auto session = take(cynpg::vk::VkNpgSession::create(h.ctx(), {c}));
    require(!session.recordQueryGuide(VK_NULL_HANDLE, {}, {}, 1), "uninitialized session refuses");
    auto up = h.staging(session.uploadStagingBytes(), true);
    auto down = h.staging(session.downloadStagingBytes(), false);
    auto state = h.staging(cynnl::vk::VkNetwork::kTrainStateBytes, false);
    // recordInitialize then a query in the same command buffer.
    std::vector<GuideQuery> q(64);
    for (uint32_t i = 0; i < q.size(); ++i)
        q[i] = {{-1.7f + 3.4f * i / 64, .6f, .1f}, 0, {0, 1, 0}, 1};
    auto qb = h.upload(q);
    const uint64_t lobeBytes = q.size() * c.lobeCount() * sizeof(VmfLobe);
    auto lb = h.buffer(lobeBytes), rb = h.buffer(lobeBytes);
    h.submit([&](VkCommandBuffer cmd) {
        must(session.recordInitialize(cmd, up.range()));
        must(session.recordQueryGuide(cmd, qb.slice(), lb.slice(), 64));
        must(reference.recordQueryGuide(cmd, qb.slice(), rb.slice(), 64));
    });
    const auto lobes = [&](const cynnl::vk::GpuBuffer& b) {
        return h.read<VmfLobe>(b, q.size() * c.lobeCount());
    };
    const auto same = [](const std::vector<VmfLobe>& a, const std::vector<VmfLobe>& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(VmfLobe)) == 0;
    };
    require(same(lobes(lb), lobes(rb)), "recordInitialize == initialize (bit-identical lobes)");
    const auto download = [&](cynpg::vk::VkNpgSession& s) {
        NpgConfig other = c;
        other.seed = 12345; // overwritten entirely by the download
        auto cpu = take(makeInitialNetwork(other));
        h.submit(
            [&](VkCommandBuffer cmd) { must(s.recordDownloadToCpu(cmd, down.buffer.slice())); });
        must(s.applyDownloadToCpu(down.buffer.mappedData(), s.downloadStagingBytes(), cpu));
        return cpu;
    };
    const auto equal = [](const cynnl::CpuNetwork& a, const cynnl::CpuNetwork& b) {
        return a.mlpMasterParams() == b.mlpMasterParams() && a.mlpEmaParams() == b.mlpEmaParams() &&
               a.encMasterParams() == b.encMasterParams();
    };
    const auto initial = take(makeInitialNetwork(c));
    require(equal(download(session), initial), "recordDownloadToCpu: the initial network");
    const auto trainState = [&] {
        h.submit([&](VkCommandBuffer cmd) {
            must(session.recordTrainStateReadback(cmd, state.buffer.slice()));
        });
        return take(cynpg::vk::VkNpgSession::decodeTrainState(
            state.buffer.mappedData(), cynnl::vk::VkNetwork::kTrainStateBytes));
    };
    std::vector<TrainingSample> ts(64);
    for (uint32_t i = 0; i < ts.size(); ++i)
        ts[i] = {q[i], normalize({.3f, .5f, -.2f}), .2f, {1, 1, 1}, 0};
    auto tb = h.upload(ts);
    auto count = h.upload(std::vector<uint32_t>{64});
    h.submit([&](VkCommandBuffer cmd) {
        for (int step = 0; step < 3; ++step)
            must(session.recordTrainStep(cmd, tb.slice(), 64));
    });
    require(trainState().mlpStep == 3 && take(session.readStepCount(h.queue(), h.pool())) == 3,
            "recordTrainStateReadback: three steps");
    // Frozen: training records nothing, inference is reproducible frame after frame.
    session.setWeightsFrozen(true);
    require(session.weightsFrozen(), "frozen");
    h.submit([&](VkCommandBuffer cmd) {
        must(session.recordQueryGuide(cmd, qb.slice(), lb.slice(), 64));
    });
    const auto frozenLobes = lobes(lb);
    const auto frozenNet = download(session);
    for (int frame = 0; frame < 3; ++frame) {
        h.submit([&](VkCommandBuffer cmd) {
            must(session.recordTrainStep(cmd, tb.slice(), 64));
            must(session.recordTrainStep(cmd, tb.slice(), count.slice(), 64));
            must(session.recordQueryGuide(cmd, qb.slice(), lb.slice(), 64));
        });
        require(same(lobes(lb), frozenLobes), "frozen: bit-identical lobes frame after frame");
    }
    h.submit([&](VkCommandBuffer cmd) {
        require(!session.recordTrainStep(cmd, {}, 64) &&
                    !session.recordTrainStep(cmd, tb.slice(), 65),
                "frozen: arguments still checked");
    });
    require(equal(download(session), frozenNet) && trainState().mlpStep == 3,
            "frozen: weights, EMA and step count unchanged");
    session.setWeightsFrozen(false);
    h.submit([&](VkCommandBuffer cmd) { must(session.recordTrainStep(cmd, tb.slice(), 64)); });
    require(trainState().mlpStep == 4, "unfrozen: training resumes");
    // Reset to a known state: the configuration's seed gives the initial network again (and the
    // reference session's lobes), another seed another network.
    h.submit([&](VkCommandBuffer cmd) {
        must(session.recordReset(cmd, up.range(), c.seed));
        must(session.recordQueryGuide(cmd, qb.slice(), lb.slice(), 64));
    });
    require(same(lobes(lb), lobes(rb)) && equal(download(session), initial) &&
                trainState().mlpStep == 0,
            "recordReset(seed): the initial state, bit-identical");
    h.submit([&](VkCommandBuffer cmd) { must(session.recordReset(cmd, up.range(), 99)); });
    NpgConfig c99 = c;
    c99.seed = 99;
    const auto net99 = download(session);
    require(equal(net99, take(makeInitialNetwork(c99))) && !equal(net99, initial),
            "recordReset(99): the seed-99 network");
    std::cout << "PASS record forms (initialize, download, train state), frozen weights, reset\n";
}
// Ultra (8 lobes, 48 outputs), explicit frames in flight (beginFrame), non-finite inputs and the
// invalid-session guards.
void robustnessTest(Host& h) {
    cynpg::vk::VkNpgSession none;
    require(!none.valid(), "default session is invalid");
    require(!none.recordQueryGuide(VK_NULL_HANDLE, {}, {}, 1) &&
                !none.recordTrainStep(VK_NULL_HANDLE, {}, 1) &&
                !none.readStepCount(h.queue(), h.pool()) &&
                !none.recordInitialize(VK_NULL_HANDLE, {}) && !none.inlineGuide() &&
                !none.recordDownloadToCpu(VK_NULL_HANDLE, {}),
            "invalid session refuses every call");
    none.setWeightsFrozen(true);
    require(!none.weightsFrozen() && none.inlineGuideAddress() == 0 &&
                none.uploadStagingBytes() == 0 && none.downloadStagingBytes() == 0,
            "invalid session record-form accessors are safe");
    require(none.config().lobeCount() == NpgConfig{}.lobeCount() &&
                none.inlineBindings().lobeCount == 0 && !none.inlineBindings().desc.valid() &&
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
    // The MIS weight of the light uses the alpha of the sampling: both clamp it to [0.25, 0.75].
    const auto guided = [&](float alpha) {
        h.submit([&](VkCommandBuffer cmd) {
            runner.recordPrepare(cmd, door);
            must(session.recordQueryGuide(cmd, runner.queries.slice(), runner.lobes.slice(),
                                          size * size));
            runner.recordRender(cmd, door, 16, 77, true, alpha);
        });
        return runner.download(h.queue(), h.pool());
    };
    const auto same = [](const scene::Image& a, const scene::Image& b) {
        return std::memcmp(a.pixels.data(), b.pixels.data(), a.pixels.size() * sizeof(Vec3)) == 0;
    };
    const auto low = guided(.25f), high = guided(.75f);
    require(!same(low, high), "alpha changes the guided image");
    const double bias = scene::relativeMse(guided(.9f), high);
    require(same(guided(.9f), high) && same(guided(.1f), low) &&
                same(guided(std::numeric_limits<float>::quiet_NaN()), guided(.5f)),
            ("an alpha out of range renders as the clamped one (relative MSE " +
             std::to_string(bias) + " at 0.9)")
                .c_str());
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
void coopMatSessionTest(Host& h) {
    if (h.ctx().capabilities().canUseCoopMat16x16x16)
        sessionTest(h, cynnl::ExecutionBackend::GpuCoopMat);
    else
        std::cout
            << "SKIP CoopMat session (no 16x16x16 cooperative matrices or disabled by host)\n";
}
// Every test, or only those named on the command line.
int run(Host& h, const std::vector<std::string>& names) {
    if (names.size() == 1 && names[0] == "--scene-acceptance")
        return sceneAcceptance(h);
    const std::pair<const char*, void (*)(Host&)> tests[] = {
        {"math", mathTest},
        {"spirv-library", spirvLibraryTest},
        {"session", [](Host& host) { sessionTest(host, cynnl::ExecutionBackend::GpuFp16); }},
        {"coopmat", coopMatSessionTest},
        {"coopvec", coopVecInlineTest},
        {"indirect", indirectWorkTest},
        {"inline-only", inlineOnlyTest},
        {"exposure", exposureTest},
        {"record-forms", recordFormsTest},
        {"robustness", robustnessTest},
        {"door", doorTest},
    };
    size_t ran = 0;
    for (const auto& [name, test] : tests)
        if (names.empty() || std::find(names.begin(), names.end(), name) != names.end()) {
            test(h);
            ++ran;
        }
    require(names.empty() || ran == names.size(), "unknown test name on the command line");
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
    int result = 1;
    try {
        result = run(*host, {argv + 1, argv + argc});
    } catch (const std::exception& e) {
        std::cerr << "FAIL Vulkan: " << e.what() << '\n';
        return 1;
    }
    // Nothing kept at shutdown: every Vulkan allocation made through the host's callbacks and every
    // host-allocator block are released once the sessions, the context and the thread pool are
    // gone.
    const auto [alive, total] = host->releaseContext();
    host.reset();
    cynnl::shutdownThreadPool();
    const auto memory = cynnl::hostMemoryStats();
    std::cout << "Vulkan allocation callbacks: " << total << " allocations, " << alive
              << " alive at shutdown; host allocator: " << memory.totalAllocations << " blocks, "
              << memory.allocationCount << " alive (" << memory.allocatedBytes << " bytes)\n";
    if (alive != 0 || memory.allocationCount != 0) {
        std::cerr << "FAIL memory kept at shutdown\n";
        return 1;
    }
    return result;
}
