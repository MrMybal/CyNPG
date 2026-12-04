---
id: cpu
title: CPU integration
description: Create a CPU session, query a guide and sample its defensive mixture.
section: Manual
order: 3
parent: overview
revision: 1
---

## Create and query {#query}

Include `<cynpg/core/session.hpp>` and link `cynpg::core`. Check the Result/Status returned by creation, queries and training. Sessions reuse scratch and are not thread-safe.

```cpp
#include <cynpg/core/session.hpp>
#include <iostream>

int main() {
    cynpg::NpgConfig cfg;
    auto created = cynpg::CpuNpgSession::create(cfg);
    if (!created) return 1;
    auto session = std::move(created).value();
    cynpg::GuideQuery query{{0,1,0},0,{0,1,0},1};
    cynpg::VmfMixture guide;
    if (!session.queryGuide({&query,1},{&guide,1})) return 1;
    cynpg::Rng rng(123);
    auto sample = cynpg::cynpgSampleGuidedMis(
        guide,
        [&](cynpg::Rng& r) {
            return cynpg::sampleCosineHemisphere(query.normal,r);
        },
        [&](cynpg::Vec3 wi) {
            return cynpg::cosineHemispherePdf(query.normal,wi);
        }, cfg.alpha, rng);
    std::cout << sample.pdf << '\n';
}
```

The sample contains a unit direction, the combined generating PDF and a strategy flag. Trace the direction in the host renderer, evaluate its BSDF contribution, and divide by that returned PDF.

## Public session operations {#api}

| Operation | Inputs and result |
|---|---|
| `create(config)` | Validates configuration and creates the CyNNL network |
| `queryGuide(queries, output, useEma=true)` | Equal-size spans; writes one mixture per query |
| `trainStep(samples)` | Returns mean KL, mean training weight and sample count |
| `config()`, `network()` | Read-only configuration and CyNNL inspection |

The free helpers report errors the same way: `makeNetworkConfig(config)` returns a `Result<NetworkConfig>` and `encodeQuery(config, query, output)` a `Status`. The math helpers `decodeVmf`, `computeKlGradient` and `computeKlOutputGradient` throw `std::invalid_argument` only on documented precondition violations (see `math.hpp`); the sessions filter their inputs and never let them throw. `scene::render` uses CyNNL's thread pool and gives the same image for any thread count.

Empty batches are accepted. Invalid query values, non-unit training directions and nonpositive generating PDFs are rejected. The output span must exactly match query count and respect the configured capacity. See [training](doc:training#collect) for complete observation records.
