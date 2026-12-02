---
id: sampling
title: Sampling and PDFs
description: Use normalized spherical lobes and the complete generating density.
section: Manual
order: 6
parent: overview
revision: 1
---

## Spherical mixtures {#lobes}

Each lobe stores a unit mean direction, concentration and nonnegative mixture weight. The network emits interleaved `[z,vx,vy,vz,s]` values. Softmax normalizes weights; guarded normalization produces directions; softplus/clamping produces concentrations up to 500.

For a unit direction wi and kappa k:

```text
p(wi) = k / (2*pi*(1-exp(-2*k))) * exp(k*(dot(mu,wi)-1))
```

The uniform branch is exactly `1/(4*pi)`. Its decoded raw threshold is shared by CPU and Slang to keep cutoff behavior consistent. Zero raw directions use +Z. Non-finite inferred mixtures use a uniform fallback. Sampling uses a stable inverse CDF and an orthonormal basis; the mixture PDF sums all lobes.

## Defensive one-sample MIS {#mis}

```text
qMix(wi) = (1-alpha)*qBsdf(wi) + alpha*qGuide(wi)
```

Select the guide with probability alpha, otherwise the BSDF, then evaluate the complete qMix at the returned direction. Divide rendering throughput by qMix. Never divide by just the selected lobe or selected strategy PDF.

- Keep alpha in [0.25,0.75].
- Keep the BSDF's analytic sample/PDF pair consistent.
- Do not reject, flip or resample a below-surface guide direction; its BSDF contribution is zero.
- Do not floor the estimator PDF or clamp rendering throughput.
- Handle delta BSDF events using their discrete mass outside this continuous-density API.
- Freeze a batch's proposal while generating observations; train afterwards.

Under that contract, expectation is preserved for any valid guide, including an untrained one. Guiding changes variance, not the target integral.

## CPU math entry points {#api}

Include `<cynpg/core/math.hpp>`. Public functions include `decodeVmf`, `vmfPdf`, `sampleVmf`, `cynpgSampleVmfMixture`, `cynpgEvalVmfMixturePdf`, `cynpgSampleGuidedMis` and `computeKlGradient`. They expect unit directions and valid decoded mixtures. Session APIs validate their higher-level input records.
