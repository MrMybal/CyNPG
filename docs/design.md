# CyNPG design, before implementation

All new code is MIT, independently implemented from mathematical descriptions.
No reference implementation of NPM is used. CyNNL is consumed, never modified.

## Layout and API

```
include/cynpg/core/{math,session,scene}.hpp   cynpg::core
include/cynpg/vk/session.hpp                cynpg::vk
src/core/                                  numerical CPU reference
src/vk/                                    non-owning Vulkan recorder
shaders/public/cynpg*.slang                 import cynpg;
shaders/kernels/                            query / decode / KL / door passes
tests/{cpu,vulkan}/                         deterministic numerical tests
bench/                                     CPU and Vulkan scene + timestamps
.github/workflows/ci.yml                    headless CPU / software Vulkan
```

`CpuNpgSession::create(config)`, `queryGuide(queries, lobes)`,
`trainStep(samples)` delegate encoding, network, Adam and EMA to `CpuNetwork`.
`VkNpgSession::create(context, config)` records direct and GPU-count indirect
query/training into an external command buffer. No device, queue or submission
ownership. EMA BufferSlices are exposed for inline queries. Session scratch and
network weights require externally serialized use and explicit host fences
before destruction/reuse of descriptor pools. The host owns the context lifetime.

Queries are position + normal (32 bytes). Samples add direction, generating PDF
and incident RGB radiance (64 bytes). Lobes are float4(direction, concentration)
+ float4(weight, normalization, 0, 0), 32 bytes (`reserved[0]` caches C(kappa); 0 = compute it). Raw MLP layout is interleaved
`[z, vx, vy, vz, s]` per lobe, then zero padding to a multiple of 16.

## vMF and exact KL derivatives

For finite raw outputs, let pi=softmax(z), mu=v/|v|,
k=clamp(softplus(s),0,500). A zero direction falls back to +Z with zero derivative
inside the guard; k<1e-4 is the exact uniform distribution in both sample/PDF.
For decoded logits, that uniform guard compares raw s against the shared FP32
constant inverse-softplus(1e-4), then stores k=0 in the uniform branch. This
prevents CPU/GPU rounding of softplus from selecting opposite derivatives at
the cutoff; the boundary uses the non-uniform one-sided derivative. Above the
cutoff, a shared FP32 k floor removes sub-ULP roundoff across that boundary.

For k>=1e-4,
`log f = log(k)-log(2*pi)-log(-expm1(-2*k))+k*(dot(mu,w)-1)`.
Sampling uses the inverse CDF with a log-sum-exp evaluation of
`log(u+(1-u)*exp(-2*k))`. RNG values lie strictly inside (0,1).

Let q=sum(pi_k*f_k), r_k=exp(log(pi_k)+log(f_k)-log(q)),
a=q/(q+epsilon), and L=-weight*log(q+epsilon).

* dL/dz_k = weight*a*(pi_k-r_k)
* dL/dv_k = -weight*a*r_k*k*(w-dot(mu_k,w)*mu_k)/|v_k|
* dL/ds_k = -weight*a*r_k*(dot(mu_k,w)-1+1/k-2/expm1(2*k))
  * sigmoid(s_k), zero outside the concentration clamp/uniform branch.

Use the series `dot(mu,w)-k/3+k^3/45` near zero to avoid cancellation.
Use log-add-exp for q+epsilon, never a clamped PDF when computing responsibilities.
Componentwise gradient clipping applies only to training, not gradient checks.

**CyNNL 0.3 split training:** the network uses `LossType::External`. The CPU
session calls `CpuNetwork::trainStepFromOutputGrad(inputs, g, N, 0, 1/N)`; the
GPU session records `recordTrainForward(Indirect)` (outputs in training precision
from the master weights, FP32 `[N][D]` in `trainOutputsBuffer()`), the KL pass
writing `clip(g)/N`, then `recordTrainBackward(Indirect)` with `gradScale = 1`.
The network therefore receives the batch-mean KL gradient `g/N`, exactly what the
0.2 pseudo-targets `prediction-(D/2)*clipped_gradient` produced through the L2
convention `2*(prediction-target)/(N*D)` (checked by the CPU parity test).
A sample whose prediction or gradient is not finite contributes a zero gradient.

## Training weights and exposure

The weight of an observation is its importance weight `w_i = luminance(L_i) / pdf_i`. Its unit is the
radiance's, so a fixed cap on `w_i` learns nothing from a scene in physical units, where every weight
exceeds it. The loss therefore uses `min(w_i / m, maxTrainingWeight)`, where `m` is a running mean:

```
A <- d*A + (1-d)*mean_batch(w)     Z <- d*Z + (1-d)     m = A/Z     (A = Z = 0 at first)
```

`Z` removes the bias of the zero start: the first step already uses its own batch mean. Multiplying
the radiance by a constant multiplies `w_i` and `m` alike and leaves every gradient unchanged
(bit-identical for a power of two).

* `m` averages `w`, not the luminance: `w` is what the cap applies to, and its mean estimates the
  incident light whatever the proposal that drew the directions.
* The mean is arithmetic, over the uncapped weights and every row of the batch (an invalid one counts
  as 0). A log or capped mean would follow the dim majority and cap the rare bright samples the guide
  must learn from.
* `m = 0` (nothing lit yet) gives zero weights. An empty or frozen step leaves `A` and `Z` unchanged;
  an upload or a reset clears them, so the state still depends only on the configuration and the seed.

## Sampling contract

Choose the guide with probability alpha, otherwise the continuous BSDF proposal.
Always return `(1-alpha)*pdfBsdf + alpha*pdfGuide` evaluated at the sampled
direction. Clamp alpha to [0.25,0.75]. Never reject a below-surface guide sample,
renormalize it to a hemisphere, or floor the returned estimator PDF: the BSDF
contribution is simply zero there. Delta BSDF events must be handled separately
by the renderer, with their discrete mass, outside this continuous-density API.
Training weights may be clipped; rendering throughput must not be clipped.
The proposal is frozen for a batch/frame before it is trained from that batch.
This gives conditional unbiasedness, including frame zero and dynamic scenes.
An external radiance cache is acceptable training data; terminating rendered
paths at an approximate cache is the host's separate bias decision.

## Door scene

Analytic box: x=[-2,2], y=[0,2], z=[-1,1], partition at x=0 with a narrow
rectangular opening. A one-sided area light in the right room faces +X:
it cannot emit directly through the opening into the dark left room.
Lambertian walls scatter light back through the door. A pinhole camera in
the left room views surfaces receiving the light from the opening. After frame
30, the opening moves by 0.48 along Z. Left-room reflectance is a quarter of the
right-room wall reflectance, to keep indirect recirculation limited.
Ray/plane intersections, area-light NEE with balance MIS, and Russian roulette
form a small CPU/Slang path tracer. First-surface guides are queried in batches;
subsequent vertices use the analytical BSDF by default. An explicit `--all-bounces`
validation mode reads the same live EMA weights inline at subsequent vertices
and trains an independently selected vertex per path. An optional one-sided
cosine point source (`--analytic-light`) provides a deterministic-NEE control.
Training uses the measured incident
suffix radiance and the actual generating mixture PDF. Ground truth is an
independent high-SPP render, never a fitted guide or an image filter. GPU ground
truth accumulates independent 16-SPP submissions to avoid long monolithic
dispatches on integrated devices / Windows display drivers.

## Delivery order

1. CPU math, strict finite-difference checks, CpuNpgSession and CPU CI.
2. Vulkan passes, zero-copy Slang module, direct/indirect and CPU/GPU parity.
3. Door rendering, dynamic reconvergence, image metrics and timestamp benchmark.

Target variance and PSNR improvements are measured acceptance criteria, not
hard-coded claims. Report actual device, sample count and measured results.

## Mathematical references

* Dong, Wang, Li (SIGGRAPH 2023), [Neural Parametric Mixtures for Path Guiding](https://neuropara.github.io/).
* Jakob (2012), [Numerically stable sampling of the von Mises Fisher distribution on S2](https://www.mitsuba-renderer.org/~wenzel/files/vmf.pdf).
