// SPDX-License-Identifier: MIT
#include <chrono>
#include <cynpg/core/scene.hpp>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace cynpg;
namespace {
void require(bool ok, const std::string& msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
void near(double a, double b, double tol, const std::string& msg) {
    require(std::isfinite(a) && std::abs(a - b) <= tol,
            msg + ": " + std::to_string(a) + " vs " + std::to_string(b));
}
DirectionSample uniformSphere(Rng& rng) {
    float u = rng.uniform(), v = rng.uniform();
    return {sampleVmf({0, 0, 1}, 0, u, v), float(1 / (4 * pi)), false};
}
struct Moments {
    uint64_t n = 0;
    double sum = 0, sq = 0;
    void add(double x) {
        ++n;
        sum += x;
        sq += x * x;
    }
    double mean() const { return sum / n; }
    double variance() const { return (sq - sum * sum / n) / (n - 1); }
    double error() const { return std::sqrt(variance() / n); }
};
void pdfTests() {
    constexpr uint32_t n = 1'000'000;
    for (double k : {0., 1e-5, 1e-4, .001, .1, 5., 50., 500.}) {
        double sum = 0;
        for (uint32_t i = 0; i < n; ++i) {
            double z = -1 + (i + .5) * (2.0 / n);
            sum += vmfPdf({0, 0, 1}, k, {float(std::sqrt(std::max(0., 1 - z * z))), 0, float(z)});
        }
        near(sum * 4 * pi / n, 1, 1e-3, "vMF PDF integral k=" + std::to_string(k));
        Rng rng(98);
        Moments z;
        for (uint32_t i = 0; i < 100000; ++i) {
            const float u = rng.uniform(), v = rng.uniform();
            auto s = sampleVmf({0, 0, 1}, k, u, v);
            near(dot(s, s), 1, 3e-6, "unit sample");
            z.add(s.z);
        }
        const double expected = k < uniformThreshold ? 0 : 1 / std::tanh(k) - 1 / k;
        near(z.mean(), expected, 6 * z.error() + 2e-5, "sample moment/PDF agreement");
    }
    VmfMixture mix;
    mix.count = 4;
    mix.lobes[0] = {normalize({1, 2, 3}), 50, .15f, {}};
    mix.lobes[1] = {normalize({-1, -1, 1}), .1f, .35f, {}};
    mix.lobes[2] = {normalize({2, -1, -1}), 5, .2f, {}};
    mix.lobes[3] = {{0, 1, 0}, 0, .3f, {}};
    Rng rng(311);
    Moments ix, iy, iz;
    for (int i = 0; i < 200000; ++i) {
        auto a = cynpgSampleVmfMixture(mix, rng);
        ix.add(a.direction.x);
        iy.add(a.direction.y);
        iz.add(a.direction.z);
        near(a.pdf, cynpgEvalVmfMixturePdf(mix, a.direction), 1e-6, "mixture PDF at sample");
    }
    Vec3 expected{};
    for (uint32_t k = 0; k < 4; ++k) {
        auto l = mix.lobes[k];
        float m = l.concentration < uniformThreshold
                      ? 0
                      : float(1 / std::tanh(double(l.concentration)) - 1 / l.concentration);
        expected = expected + l.direction * (l.weight * m);
    }
    near(ix.mean(), expected.x, 6 * ix.error(), "mixture x moment");
    near(iy.mean(), expected.y, 6 * iy.error(), "mixture y moment");
    near(iz.mean(), expected.z, 6 * iz.error(), "mixture z moment");
}
void gradientTests() {
    for (uint32_t k : {4u, 8u})
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<float> raw(cynnl::alignUp16(5 * k), 0);
            Rng rng(110 + trial);
            for (uint32_t j = 0; j < k; ++j) {
                raw[5 * j] = (rng.uniform() - .5f) * 5;
                auto d = uniformSphere(rng).direction;
                raw[5 * j + 1] = d.x;
                raw[5 * j + 2] = d.y;
                raw[5 * j + 3] = d.z;
                raw[5 * j + 4] = trial == 1   ? -8.f
                                 : trial == 2 ? 80.f
                                 : trial == 3 ? 600.f
                                              : rng.uniform() * 5;
            }
            auto dir = normalize({.3f, -.5f, .8f});
            auto check = checkKlGradient(raw, k, dir, 1.3, 1e-3, 1e-4);
            require(check.passed, "KL finite differences index " +
                                      std::to_string(check.worstIndex) + " error " +
                                      std::to_string(check.maxRelativeError));
            std::vector<float> grad(raw.size());
            auto analytic = computeKlGradient(raw, k, dir, 1.3);
            near(computeKlOutputGradient(raw, k, dir, 1.3, grad, 10000), analytic.loss,
                 1e-9 * std::max(1.0, std::abs(analytic.loss)), "KL output gradient loss");
            for (uint32_t j = 0; j < 5 * k; ++j)
                near(grad[j], analytic.gradient[j],
                     2e-7 * std::max(1.0, std::abs(analytic.gradient[j])), "KL output gradient");
            for (size_t j = 5 * k; j < raw.size(); ++j)
                near(grad[j], 0, 0, "padding gradient");
        }
    std::vector<float> zeros(32);
    auto g = computeKlGradient(zeros, 4, {0, 1, 0}, 1);
    for (auto x : g.gradient)
        require(std::isfinite(x), "zero direction guard");
    auto shifted = zeros;
    for (uint32_t k = 0; k < 4; ++k)
        shifted[5 * k] = 1e30f;
    auto shiftGradient = computeKlGradient(shifted, 4, {0, 1, 0}, 1);
    near(shiftGradient.loss, g.loss, 1e-12, "KL invariant to huge common logit shift");
    for (uint32_t k = 0; k < 20; ++k)
        near(shiftGradient.gradient[k], g.gradient[k], 1e-12, "KL shift-invariant gradient");
    zeros[0] = 10000;
    zeros[5] = -10000;
    g = computeKlGradient(zeros, 4, {0, 1, 0}, 1);
    require(std::isfinite(g.loss), "stable extreme logsumexp");
}
void unbiasedTests() {
    Rng rng(111);
    VmfMixture mix;
    mix.lobes[0] = {{0, 0, 1}, 500, .25f, {}};
    mix.lobes[1] = {{0, 0, -1}, 50, .25f, {}};
    mix.lobes[2] = {{1, 0, 0}, 5, .25f, {}};
    mix.lobes[3] = {{-1, 0, 0}, .1f, .25f, {}};
    for (float alpha : {.25f, .5f, .75f}) {
        Moments bsdf, mis;
        for (int i = 0; i < 300000; ++i) {
            auto b = sampleCosineHemisphere({0, 0, 1}, rng);
            bsdf.add((1 + .5 * b.direction.x) * std::max(0.f, b.direction.z) / b.pdf);
            auto s = cynpgSampleGuidedMis(
                mix, [](Rng& r) { return sampleCosineHemisphere({0, 0, 1}, r); },
                [](Vec3 d) { return cosineHemispherePdf({0, 0, 1}, d); }, alpha, rng);
            require(s.pdf > 0 && std::isfinite(s.pdf), "MIS positive finite PDF");
            mis.add((1 + .5 * s.direction.x) * std::max(0.f, s.direction.z) / s.pdf);
        }
        near(bsdf.mean(), pi, 6 * bsdf.error(), "BSDF known integral");
        near(mis.mean(), pi, 6 * mis.error(), "defensive MIS known integral");
        near(mis.mean(), bsdf.mean(), 6 * std::hypot(bsdf.error(), mis.error()),
             "MIS/BSDF statistical agreement");
    }
    auto cold = decodeVmf(std::vector<float>(32, 0), 4);
    require(cynpgEvalVmfMixturePdf(cold, {0, 0, 1}) > 0 &&
                std::isfinite(cynpgEvalVmfMixturePdf(cold, {1, 0, 0})),
            "frame zero valid distribution");
    std::vector<float> invalid(32);
    invalid[1] = std::numeric_limits<float>::quiet_NaN();
    auto fallback = decodeVmf(invalid, 4);
    near(cynpgEvalVmfMixturePdf(fallback, {1, 0, 0}), 1 / (4 * pi), 1e-8,
         "non-finite inference fallback");
}
// CyNNL 0.3 split training (dL/dOutput * 1/N) must reproduce the 0.2 pseudo-target L2 update
// (targets = y - (D/2) g, CyNNL L2 gradient 2 (y - t) / (N D) = g / N).
void splitTrainingTests() {
    NpgConfig c;
    c.preset = Preset::Balanced;
    c.maxTrainBatchSize = 64;
    auto ext = makeInitialNetwork(c);
    require(bool(ext), "initial network");
    auto split = std::move(ext).value();
    require(split.config().loss == cynnl::LossType::External, "external loss");
    auto l2cfg = makeNetworkConfig(c);
    l2cfg.loss = cynnl::LossType::L2;
    auto l2 = cynnl::CpuNetwork::create(l2cfg);
    require(bool(l2), "L2 network");
    auto legacy = std::move(l2).value();
    legacy.mlpMasterParams() = split.mlpMasterParams();
    legacy.mlpEmaParams() = split.mlpEmaParams();
    legacy.encMasterParams() = split.encMasterParams();
    legacy.encEmaParams() = split.encEmaParams();
    legacy.syncDerivedWeights();
    const auto initial = split.mlpMasterParams();
    constexpr uint32_t n = 64;
    const uint32_t d = split.inputDim(), od = split.outputDim();
    Rng rng(77);
    std::vector<float> inputs(n * d), pred(n * od), grad(n * od), targets(n * od);
    for (auto& x : inputs)
        x = rng.uniform();
    split.infer(inputs, pred, n, false);
    for (uint32_t i = 0; i < n; ++i) {
        auto dir = normalize({rng.uniform() - .5f, rng.uniform() - .5f, rng.uniform() - .5f});
        auto p = std::span<const float>(pred).subspan(i * od, od);
        auto g = std::span<float>(grad).subspan(i * od, od);
        computeKlOutputGradient(p, c.lobeCount(), dir, .2 + rng.uniform(), g, c.gradientClip);
        for (uint32_t j = 0; j < od; ++j)
            targets[i * od + j] = p[j] - .5f * float(od) * g[j];
    }
    // One step: the equivalence holds for the predictions the targets were built from.
    require(bool(split.trainStepFromOutputGrad(inputs, grad, n, 0, 1.f / n)), "split step");
    require(bool(legacy.tryTrainStep(inputs, targets, n)), "legacy L2 step");
    const auto& a = split.mlpMasterParams();
    const auto& b = legacy.mlpMasterParams();
    double worst = 0;
    bool changed = false;
    for (size_t j = 0; j < a.size(); ++j) {
        worst = std::max(worst, std::abs(double(a[j]) - b[j]) / std::max(1.0, std::abs(double(b[j]))));
        changed = changed || a[j] != initial[j];
    }
    std::cout << "  split vs pseudo-target L2 max relative weight difference: " << worst << "\n";
    require(changed, "split training changes the weights");
    require(worst < 5e-5, "split training matches the 0.2 pseudo-target update");
}
void sessionTests() {
    NpgConfig c;
    c.preset = Preset::Lite;
    c.liteTriangleWave = true;
    c.initialKappa = 10;
    c.maxInferBatchSize = 1024;
    c.maxTrainBatchSize = 512;
    c.learningRate = .006f;
    auto result = CpuNpgSession::create(c);
    require(bool(result), "create CPU session");
    auto session = std::move(result).value();
    VmfMixture target;
    target.count = 2;
    target.lobes[0] = {normalize({.8f, .2f, 1}), 18, .55f, {}};
    target.lobes[1] = {normalize({-.6f, -.3f, 1}), 24, .45f, {}};
    GuideQuery q{{-.7f, 1, .1f}, 0, {0, 0, 1}, 1};
    std::array<GuideQuery, 1> queries{q};
    std::array<VmfMixture, 1> guide;
    Rng rng(1235);
    std::vector<TrainingSample> samples(512);
    require(bool(session.queryGuide(queries, guide)), "initial query");
    for (int step = 0; step < 240; ++step) {
        // Samples drawn by the target are still importance-correct: L_i=targetPdf,
        // generatingPdf=targetPdf, so the exact radiance-weighted objective is used.
        for (auto& t : samples) {
            auto s = cynpgSampleVmfMixture(target, rng);
            t = {q, s.direction, s.pdf, {s.pdf, s.pdf, s.pdf}, 0};
        }
        auto stats = session.trainStep(samples);
        require(bool(stats) && std::isfinite(stats.value().meanKl), "online train finite");
    }
    require(bool(session.queryGuide(queries, guide)), "trained query");
    Moments base, guided;
    for (int i = 0; i < 150000; ++i) {
        auto b = uniformSphere(rng);
        base.add(cynpgEvalVmfMixturePdf(target, b.direction) / b.pdf);
        auto g = cynpgSampleGuidedMis(
            guide[0], uniformSphere, [](Vec3) { return 1 / (4 * pi); }, .75f, rng);
        guided.add(cynpgEvalVmfMixturePdf(target, g.direction) / g.pdf);
    }
    near(base.mean(), 1, 6 * base.error(), "bimodal base integral");
    near(guided.mean(), 1, 6 * guided.error(), "trained guide integral");
    const double ratio = base.variance() / guided.variance();
    std::cout << "  trained bimodal variance reduction: " << ratio << "x\n";
    require(ratio > 3, "trained CyNNL guide must reduce variance >3x");
    auto bad = c;
    bad.bounds.upper.x = bad.bounds.lower.x;
    require(!CpuNpgSession::create(bad), "reject invalid AABB");
    bad = c;
    bad.alpha = 1;
    require(!CpuNpgSession::create(bad), "reject non-defensive alpha");
    require(bool(session.queryGuide({}, {})), "empty query");
    require(bool(session.trainStep({})), "empty train");
    samples[0].generatingPdf = 0;
    require(!session.trainStep(samples), "reject zero PDF training");
    for (auto preset : {Preset::Lite, Preset::Balanced, Preset::Ultra}) {
        bad = c;
        bad.preset = preset;
        auto cfg = makeNetworkConfig(bad);
        require(bool(cynnl::validateNetworkConfig(cfg)), "valid preset");
        require(cynnl::computeEncodingOutputDim(cfg.encoding) % 16 == 0, "aligned encoding");
    }
}
void sceneTests() {
    scene::DoorScene s;
    auto wall = scene::intersect(s, {-1, 1, .8f}, {1, 0, 0});
    near(wall.position.x, 0, 1e-6, "partition hit");
    auto door = scene::intersect(s, {-1, 1, 0}, {1, 0, 0});
    near(door.position.x, 2, 1e-6, "door visibility");
    auto darkLight = scene::intersect(s, {-1, 1.7f, 0}, {1, 0, 0});
    near(darkLight.position.x, 0, 1e-6, "hidden light");
    scene::RenderConfig cfg;
    cfg.width = 12;
    cfg.height = 12;
    cfg.spp = 8;
    auto r = scene::render(s, cfg);
    double energy = 0;
    for (auto p : r.image.pixels) {
        require(finite(p), "finite scene radiance");
        energy += luminance(p);
    }
    require(energy > 0, "door transports indirect light");
    near(scene::relativeMse(r.image, r.image), 0, 0, "image error identity");
    s.moveDoor();
    auto dyn = scene::render(s, cfg);
    for (auto p : dyn.image.pixels)
        require(finite(p), "finite dynamic scene");
    s.analyticLight = true;
    auto analytic = scene::render(s, cfg);
    double analyticEnergy = 0;
    for (auto p : analytic.image.pixels) {
        require(finite(p), "finite analytic source scene");
        analyticEnergy += luminance(p);
    }
    require(analyticEnergy > 0, "analytic source transports indirect light");
}
} // namespace
int main() {
    int failures = 0;
    for (auto test : std::array<std::pair<const char*, void (*)()>, 6>{
             {{"vMF normalization and sampling", pdfTests},
              {"KL finite differences and output gradient", gradientTests},
              {"CyNNL split training vs 0.2 pseudo-targets", splitTrainingTests},
              {"defensive MIS unbiasedness", unbiasedTests},
              {"CyNNL online training", sessionTests},
              {"indirect door scene", sceneTests}}}) {
        auto start = std::chrono::steady_clock::now();
        try {
            test.second();
            std::cout << "PASS " << test.first;
        } catch (const std::exception& e) {
            ++failures;
            std::cout << "FAIL " << test.first << ": " << e.what();
        }
        std::cout << " ("
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << " s)\n";
    }
    return failures ? 1 : 0;
}
