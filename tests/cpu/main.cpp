// SPDX-License-Identifier: MIT
#include <chrono>
#include <cstring>
#include <cynnl/core/thread_pool.hpp>
#include <cynpg/core/scene.hpp>
#include <filesystem>
#include <fstream>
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
template <class T> T take(cynnl::Result<T> r) {
    require(bool(r), r ? std::string() : r.status().message);
    return std::move(r).value();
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
    auto l2cfg = makeNetworkConfig(c).value();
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
        worst =
            std::max(worst, std::abs(double(a[j]) - b[j]) / std::max(1.0, std::abs(double(b[j]))));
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
        auto cfgResult = makeNetworkConfig(bad);
        require(bool(cfgResult), "preset network config");
        const auto& cfg = cfgResult.value();
        require(bool(cynnl::validateNetworkConfig(cfg)), "valid preset");
        require(cynnl::computeEncodingOutputDim(cfg.encoding) % 16 == 0, "aligned encoding");
    }
}
// What the guide learns must not depend on the unit of the radiance: the same scene in relative
// units, in physical ones (a sun or a lamp in cd/m2) or underexposed. The observations come from
// uniform directions, so the bright lobe is only visible in the weights: a guide whose weights all
// reach the cap learns a uniform distribution.
void exposureTests() {
    NpgConfig c;
    c.preset = Preset::Lite;
    c.liteTriangleWave = true;
    c.initialKappa = 10;
    c.maxInferBatchSize = 1024;
    c.maxTrainBatchSize = 512;
    c.learningRate = .006f;
    VmfMixture target;
    target.count = 1;
    target.lobes[0] = {normalize({.8f, .2f, 1}), 18, 1, {}};
    const GuideQuery q{{-.7f, 1, .1f}, 0, {0, 0, 1}, 1};
    const std::array<GuideQuery, 1> queries{q};
    const auto learn = [&](float exposure) {
        auto session = take(CpuNpgSession::create(c));
        Rng rng(4321);
        std::vector<TrainingSample> samples(512);
        for (int step = 0; step < 240; ++step) {
            for (auto& t : samples) {
                const auto s = uniformSphere(rng);
                const float l =
                    exposure * float(cynpgEvalVmfMixturePdf(target, s.direction) + .001);
                t = {q, s.direction, s.pdf, {l, l, l}, 0};
            }
            require(bool(session.trainStep(samples)), "exposure train step");
        }
        std::array<VmfMixture, 1> guide;
        require(bool(session.queryGuide(queries, guide)), "exposure query");
        return guide[0];
    };
    const auto reduction = [&](const VmfMixture& guide) {
        Rng rng(77);
        Moments base, guided;
        for (int i = 0; i < 100000; ++i) {
            const auto b = uniformSphere(rng);
            base.add(cynpgEvalVmfMixturePdf(target, b.direction) / b.pdf);
            const auto g = cynpgSampleGuidedMis(
                guide, uniformSphere, [](Vec3) { return 1 / (4 * pi); }, .75f, rng);
            guided.add(cynpgEvalVmfMixturePdf(target, g.direction) / g.pdf);
        }
        near(guided.mean(), 1, 6 * guided.error(), "exposure: guided integral");
        return base.variance() / guided.variance();
    };
    const auto reference = learn(1);
    for (float exposure : {std::ldexp(1.f, 20), std::ldexp(1.f, -20)}) {
        const auto guide = learn(exposure);
        const double ratio = reduction(guide);
        std::cout << "  radiance x " << exposure << ": variance reduction " << ratio << "x\n";
        require(ratio > 3, "the guide finds the bright lobe whatever the exposure");
        for (uint32_t k = 0; k < guide.count; ++k)
            require(std::memcmp(&guide.lobes[k], &reference.lobes[k], sizeof(VmfLobe)) == 0,
                    "the guide does not depend on the exposure");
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
// Status-based helpers, non-finite inputs, Ultra, cached normalization, guided MIS density reuse,
// thread-count independent rendering and PPM output.
void robustnessTests() {
    const float nan = std::numeric_limits<float>::quiet_NaN(),
                inf = std::numeric_limits<float>::infinity();
    NpgConfig bad;
    bad.alpha = 2;
    require(!makeNetworkConfig(bad), "makeNetworkConfig reports an invalid config");
    NpgConfig c;
    std::array<float, 6> in{};
    require(!encodeQuery(c, {{nan, 0, 0}, 0, {0, 1, 0}, 1}, in), "encodeQuery rejects NaN");
    require(!encodeQuery(c, {}, std::span<float>(in).first(3)), "encodeQuery rejects short span");
    require(bool(encodeQuery(c, {{2, 1, 0}, 0, {0, 3, 0}, 1}, in)), "encodeQuery valid query");
    near(in[0], 1, 0, "encodeQuery normalized position");
    near(in[4], 1, 1e-6, "encodeQuery unit normal");
    const Vec3 p = c.bounds.normalizePosition({nan, inf, 7});
    require(p.x == .5f && p.y == .5f && p.z == 1, "normalizePosition: non-finite -> 0.5, clamp");
    Aabb degenerate{{0, 0, 0}, {0, 1, 1}};
    require(degenerate.normalizePosition({0, 0, 0}).y == .5f, "invalid box -> 0.5");
    VmfMixture defaults;
    double sum = 0;
    for (const auto& l : defaults.lobes)
        sum += l.weight;
    near(sum, 1, 1e-7, "default mixture weights sum to one");
    // Cached normalization (reserved[0]) gives the same density as the on-the-fly formula.
    std::vector<float> raw(48);
    Rng rng(77);
    for (auto& x : raw)
        x = 4 * rng.uniform() - 2;
    raw[4] = 8;    // kappa ~ 8
    raw[9] = -20;  // uniform lobe
    raw[14] = 600; // clamped to kappaMax
    auto cached = decodeVmf(raw, 8);
    auto uncached = cached;
    for (uint32_t k = 0; k < 8; ++k) {
        near(cached.lobes[k].reserved[0], vmfNormalization(cached.lobes[k].concentration),
             1e-6 * std::max(1.0, vmfNormalization(cached.lobes[k].concentration)),
             "decodeVmf caches the normalization");
        uncached.lobes[k].reserved[0] = 0;
    }
    for (int i = 0; i < 64; ++i) {
        const Vec3 w = sampleVmf({0, 0, 1}, 0, rng.uniform(), rng.uniform());
        const double a = cynpgEvalVmfMixturePdf(cached, w), b = cynpgEvalVmfMixturePdf(uncached, w);
        near(a, b, 1e-6 * std::max(1.0, b), "cached vs computed mixture PDF");
    }
    // Guided MIS reuses the sampling technique's density: identical to evaluating both.
    for (int i = 0; i < 256; ++i) {
        auto s = cynpgSampleGuidedMis(
            cached, [](Rng& r) { return sampleCosineHemisphere({0, 0, 1}, r); },
            [](Vec3 d) { return cosineHemispherePdf({0, 0, 1}, d); }, .5f, rng);
        const double expected = .5 * cosineHemispherePdf({0, 0, 1}, s.direction) +
                                .5 * cynpgEvalVmfMixturePdf(cached, s.direction);
        near(s.pdf, expected, 1e-5 * std::max(1.0, expected), "guided MIS density");
    }
    // Ultra on the CPU: 8 lobes, 48 outputs; non-finite samples are rejected, not trained on.
    c.preset = Preset::Ultra;
    c.maxTrainBatchSize = 32;
    auto ultra = take(CpuNpgSession::create(c));
    require(ultra.network().outputDim() == 48, "Ultra output dimension");
    std::vector<TrainingSample> samples(32);
    for (auto& t : samples)
        t = {{{rng.uniform() - .5f, 1, 0}, 0, {0, 1, 0}, 1},
             normalize({rng.uniform() - .5f, 1, rng.uniform() - .5f}),
             .4f,
             {1, 1, 1},
             0};
    auto stats = ultra.trainStep(samples);
    require(bool(stats) && std::isfinite(stats.value().meanKl), "Ultra train step");
    samples[5].incidentRadiance = {nan, 0, 0};
    require(!ultra.trainStep(samples), "reject non-finite radiance");
    std::array<GuideQuery, 1> nq{GuideQuery{{0, nan, 0}, 0, {0, 1, 0}, 1}};
    std::array<VmfMixture, 1> nm;
    require(!ultra.queryGuide(nq, nm), "reject non-finite query");
    // Rendering is independent of the CyNNL thread count (per-pixel RNG streams).
    scene::DoorScene door;
    scene::RenderConfig rc;
    rc.width = 20;
    rc.height = 14;
    rc.spp = 3;
    cynnl::setThreadCount(1);
    auto serial = scene::render(door, rc);
    cynnl::setThreadCount(4);
    auto parallel = scene::render(door, rc);
    cynnl::setThreadCount(0);
    for (size_t i = 0; i < serial.image.pixels.size(); ++i)
        require(serial.image.pixels[i].x == parallel.image.pixels[i].x &&
                    serial.image.pixels[i].y == parallel.image.pixels[i].y &&
                    serial.image.pixels[i].z == parallel.image.pixels[i].z,
                "render independent of thread count");
    require(Rng::streamSeed(0, 1) != Rng::streamSeed(1, 1) &&
                Rng::streamSeed(1, 0) != Rng::streamSeed(0, 1),
            "decorrelated stream seeds");
    const auto ppm = std::filesystem::temp_directory_path() / "cynpg-test.ppm";
    scene::writePpm(ppm, serial.image);
    const auto header = "P6\n20 14\n255\n";
    require(std::filesystem::file_size(ppm) == std::strlen(header) + 20 * 14 * 3, "PPM size");
    std::filesystem::remove(ppm);
    scene::Image broken{4, 4, {}};
    bool threw = false;
    try {
        scene::writePpm(ppm, broken);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw && !std::filesystem::exists(ppm), "PPM rejects mismatched image size");
}
} // namespace
int main() {
    int failures = 0;
    for (auto test : std::array<std::pair<const char*, void (*)()>, 8>{
             {{"vMF normalization and sampling", pdfTests},
              {"KL finite differences and output gradient", gradientTests},
              {"CyNNL split training vs 0.2 pseudo-targets", splitTrainingTests},
              {"defensive MIS unbiasedness", unbiasedTests},
              {"CyNNL online training", sessionTests},
              {"exposure-independent training", exposureTests},
              {"indirect door scene", sceneTests},
              {"robustness, Ultra and parallel rendering", robustnessTests}}}) {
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
