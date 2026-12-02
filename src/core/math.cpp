// SPDX-License-Identifier: MIT
#include <cynpg/core/math.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cynpg {
namespace {
double softplus(double s) {
    return std::max(s, 0.0) + std::log1p(std::exp(-std::abs(s)));
}
double sigmoid(double s) {
    return s >= 0 ? 1 / (1 + std::exp(-s)) : std::exp(s) / (1 + std::exp(s));
}
double logAdd(double a, double b) {
    const double m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}
double dotD(Vec3 a, Vec3 b) {
    return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z;
}
struct Decoded {
    std::array<double, maxLobes> weights{}, norms{}, kappas{}, dk{};
    std::array<std::array<double, 3>, maxLobes> mu{};
};
Decoded decode(std::span<const float> raw, uint32_t count, double kappaMax) {
    if (count == 0 || count > maxLobes || raw.size() < 5 * count || !std::isfinite(kappaMax) ||
        kappaMax <= 0)
        throw std::invalid_argument("invalid vMF layout or kappaMax");
    Decoded d;
    double maxZ = -std::numeric_limits<double>::infinity(), sum = 0;
    for (uint32_t k = 0; k < count; ++k)
        maxZ = std::max(maxZ, double(raw[5 * k]));
    for (uint32_t k = 0; k < count; ++k) {
        d.weights[k] = std::exp(double(raw[5 * k]) - maxZ);
        sum += d.weights[k];
        const double x = raw[5 * k + 1], y = raw[5 * k + 2], z = raw[5 * k + 3];
        const double norm = std::sqrt(x * x + y * y + z * z);
        d.norms[k] = norm;
        d.mu[k] = norm >= directionEpsilon ? std::array<double, 3>{x / norm, y / norm, z / norm}
                                           : std::array<double, 3>{0, 0, 1};
        double s = raw[5 * k + 4], sp = softplus(s);
        const bool active = raw[5 * k + 4] >= uniformRawThreshold;
        d.kappas[k] = active ? std::min(std::max(sp, uniformThreshold), kappaMax) : 0;
        d.dk[k] = (active && sp < kappaMax) ? sigmoid(s) : 0;
    }
    for (uint32_t k = 0; k < count; ++k)
        d.weights[k] /= sum;
    return d;
}
double logPdf(double c, double k) {
    if (k < uniformThreshold)
        return -std::log(4 * pi);
    return std::log(k) - std::log(2 * pi) - std::log(-std::expm1(-2 * k)) + k * (c - 1);
}
} // namespace
Vec3 normalize(Vec3 v) {
    if (!finite(v))
        return {0, 0, 1};
    double n = std::sqrt(dotD(v, v));
    return n >= directionEpsilon ? v * float(1 / n) : Vec3{0, 0, 1};
}
bool Aabb::valid() const {
    return finite(lower) && finite(upper) && finite(upper - lower) && upper.x > lower.x &&
           upper.y > lower.y && upper.z > lower.z;
}
Vec3 Aabb::normalizePosition(Vec3 p) const {
    if (!valid() || !finite(p))
        throw std::invalid_argument("invalid AABB or position");
    return {std::clamp((p.x - lower.x) / (upper.x - lower.x), 0.f, 1.f),
            std::clamp((p.y - lower.y) / (upper.y - lower.y), 0.f, 1.f),
            std::clamp((p.z - lower.z) / (upper.z - lower.z), 0.f, 1.f)};
}
VmfMixture::VmfMixture() {
    for (auto& l : lobes)
        l.weight = 0.25f;
}
uint32_t Rng::nextU32() {
    state_ = state_ * 747796405u + 2891336453u;
    uint32_t word = ((state_ >> ((state_ >> 28u) + 4u)) ^ state_) * 277803737u;
    return (word >> 22u) ^ word;
}
float Rng::uniform() {
    return (float(nextU32() >> 9u) + 0.5f) * (1.f / 8388608.f);
}
double vmfLogPdf(Vec3 mu, double kappa, Vec3 omega) {
    return logPdf(std::clamp(dotD(mu, omega), -1.0, 1.0), kappa);
}
double vmfPdf(Vec3 mu, double kappa, Vec3 omega) {
    return std::exp(vmfLogPdf(mu, kappa, omega));
}
Vec3 toWorld(Vec3 axis, Vec3 local) {
    const Vec3 tangent =
        normalize(cross(std::abs(axis.z) < 0.999f ? Vec3{0, 0, 1} : Vec3{0, 1, 0}, axis));
    return tangent * local.x + cross(axis, tangent) * local.y + axis * local.z;
}
Vec3 sampleVmf(Vec3 mu, double kappa, float u, float v) {
    double w;
    const double ud = std::clamp(double(u), double(std::numeric_limits<float>::epsilon()) / 2,
                                 1.0 - double(std::numeric_limits<float>::epsilon()) / 2);
    if (kappa < uniformThreshold)
        w = 2 * ud - 1;
    else if (kappa < .1)
        w = 1 + std::log1p(std::expm1(-2 * kappa) * (1 - ud)) / kappa;
    else
        w = 1 + logAdd(std::log(ud), std::log1p(-ud) - 2 * kappa) / kappa;
    w = std::clamp(w, -1.0, 1.0);
    double r = std::sqrt(std::max(0.0, 1 - w * w)), phi = 2 * pi * v;
    return normalize(toWorld(mu, {float(r * std::cos(phi)), float(r * std::sin(phi)), float(w)}));
}
VmfMixture decodeVmf(std::span<const float> raw, uint32_t count, float kappaMax) {
    if (count == 0 || count > maxLobes || raw.size() < 5 * count)
        throw std::invalid_argument("invalid vMF raw layout");
    VmfMixture result;
    result.count = count;
    if (!std::all_of(raw.begin(), raw.begin() + 5 * count,
                     [](float x) { return std::isfinite(x); })) {
        for (uint32_t k = 0; k < count; ++k)
            result.lobes[k].weight = 1.f / count;
        return result;
    }
    const auto d = decode(raw, count, kappaMax);
    for (uint32_t k = 0; k < count; ++k)
        result.lobes[k] = {{float(d.mu[k][0]), float(d.mu[k][1]), float(d.mu[k][2])},
                           float(d.kappas[k]),
                           float(d.weights[k]),
                           {}};
    return result;
}
double cynpgEvalVmfMixturePdf(const VmfMixture& m, Vec3 omega) {
    double pdf = 0;
    for (uint32_t k = 0; k < m.count; ++k)
        pdf += m.lobes[k].weight * vmfPdf(m.lobes[k].direction, m.lobes[k].concentration, omega);
    return pdf;
}
DirectionSample cynpgSampleVmfMixture(const VmfMixture& m, Rng& rng) {
    const float u = rng.uniform();
    float c = 0;
    uint32_t k = m.count - 1;
    for (uint32_t i = 0; i < m.count; ++i) {
        c += m.lobes[i].weight;
        if (u < c) {
            k = i;
            break;
        }
    }
    // Explicit sequencing keeps CPU and Slang random streams identical.
    const float a = rng.uniform(), b = rng.uniform();
    Vec3 wi = sampleVmf(m.lobes[k].direction, m.lobes[k].concentration, a, b);
    return {wi, float(cynpgEvalVmfMixturePdf(m, wi)), true};
}
float defensiveAlpha(float alpha) {
    return std::isfinite(alpha) ? std::clamp(alpha, .25f, .75f) : .5f;
}
float cosineHemispherePdf(Vec3 n, Vec3 d) {
    return std::max(0.f, dot(n, d)) / float(pi);
}
DirectionSample sampleCosineHemisphere(Vec3 n, Rng& rng) {
    const float u = rng.uniform(), v = rng.uniform(), r = std::sqrt(u), phi = float(2 * pi) * v;
    Vec3 wi = normalize(toWorld(n, {r * std::cos(phi), r * std::sin(phi), std::sqrt(1 - u)}));
    return {wi, cosineHemispherePdf(n, wi), false};
}
KlResult computeKlGradient(std::span<const float> raw, uint32_t count, Vec3 omega, double weight,
                           double epsilon, double kappaMax) {
    if (!finite(omega) || !std::isfinite(weight) || weight < 0 || !std::isfinite(epsilon) ||
        epsilon <= 0)
        throw std::invalid_argument("invalid KL direction, weight or epsilon");
    for (float x : raw)
        if (!std::isfinite(x))
            throw std::invalid_argument("non-finite raw KL prediction");
    const auto d = decode(raw, count, kappaMax);
    KlResult out;
    std::array<double, maxLobes> lp{}, cs{};
    double m = -std::numeric_limits<double>::infinity();
    double zmax = raw[0];
    for (uint32_t k = 0; k < count; ++k)
        zmax = std::max(zmax, double(raw[5 * k]));
    for (uint32_t k = 0; k < count; ++k) {
        cs[k] = std::clamp(d.mu[k][0] * omega.x + d.mu[k][1] * omega.y + d.mu[k][2] * omega.z, -1.0,
                           1.0);
        lp[k] = (double(raw[5 * k]) - zmax) + logPdf(cs[k], d.kappas[k]);
        m = std::max(m, lp[k]);
    }
    double sum = 0, zsum = 0;
    for (uint32_t k = 0; k < count; ++k) {
        sum += std::exp(lp[k] - m);
    }
    for (uint32_t k = 0; k < count; ++k)
        zsum += std::exp(raw[5 * k] - zmax);
    const double logNumer = m + std::log(sum), logQ = logNumer - std::log(zsum),
                 logQE = logAdd(logQ, std::log(epsilon));
    out.loss = -weight * logQE;
    const double scale = weight * std::exp(logQ - logQE);
    for (uint32_t k = 0; k < count; ++k) {
        const double r = std::exp(lp[k] - logNumer), kap = d.kappas[k];
        out.gradient[5 * k] = scale * (d.weights[k] - r);
        if (kap >= uniformThreshold) {
            if (d.norms[k] >= directionEpsilon)
                for (uint32_t j = 0; j < 3; ++j) {
                    const double w = j == 0 ? omega.x : j == 1 ? omega.y : omega.z;
                    out.gradient[5 * k + 1 + j] =
                        -scale * r * kap * (w - cs[k] * d.mu[k][j]) / d.norms[k];
                }
            const double deriv =
                kap < .05 ? cs[k] - kap / 3 + kap * kap * kap / 45 - 2 * std::pow(kap, 5) / 945
                          : cs[k] - 1 + 1 / kap - (kap > 350 ? 0 : 2 / std::expm1(2 * kap));
            out.gradient[5 * k + 4] = -scale * r * deriv * d.dk[k];
        }
    }
    return out;
}
void computeKlPseudoTargets(std::span<const float> pred, uint32_t count, Vec3 dir, double weight,
                            std::span<float> target, float clip, float eps, float kmax) {
    if (target.size() != pred.size() || clip <= 0 || !std::isfinite(clip))
        throw std::invalid_argument("invalid pseudo-target span or clip");
    auto kl = computeKlGradient(pred, count, dir, weight, eps, kmax);
    for (size_t j = 0; j < pred.size(); ++j)
        target[j] = j < 5 * count
                        ? pred[j] - float(.5 * pred.size() *
                                          std::clamp(kl.gradient[j], -double(clip), double(clip)))
                        : pred[j];
}
double trainingWeight(Vec3 li, float pdf, float maxWeight, float eps) {
    if (!finite(li) || !std::isfinite(pdf) || pdf <= 0)
        return 0;
    return std::clamp(double(std::max(0.f, luminance(li))) / std::max(double(pdf), double(eps)),
                      0.0, double(maxWeight));
}
GradientCheck checkKlGradient(std::span<const float> raw, uint32_t count, Vec3 dir, double weight,
                              double step, double tolerance) {
    auto a = computeKlGradient(raw, count, dir, weight);
    std::vector<float> p(raw.begin(), raw.end());
    GradientCheck result;
    for (uint32_t i = 0; i < 5 * count; ++i) {
        p[i] = float(raw[i] + step);
        const double xp = p[i], plus = computeKlGradient(p, count, dir, weight).loss;
        p[i] = float(raw[i] - step);
        const double xm = p[i], minus = computeKlGradient(p, count, dir, weight).loss;
        p[i] = raw[i];
        const double fd = (plus - minus) / (xp - xm), err = std::abs(fd - a.gradient[i]),
                     rel = err / std::max({1.0, std::abs(fd), std::abs(a.gradient[i])});
        result.maxAbsoluteError = std::max(result.maxAbsoluteError, err);
        if (rel > result.maxRelativeError) {
            result.maxRelativeError = rel;
            result.worstIndex = i;
        }
        result.passed = result.passed && rel < tolerance;
    }
    return result;
}
} // namespace cynpg
