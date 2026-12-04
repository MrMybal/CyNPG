---
id: shaders
title: Inline Slang
description: Bind the live EMA buffers and sample inside a shader.
section: Manual
order: 5
parent: vulkan
revision: 1
---

## Import and bind {#inline}

Pass CyNPG's `shaders/public` and CyNNL's public shader directory as `slangc -I` paths.

```hlsl
import cynpg;
import cynnl;
```

`VkNpgSession::inlineBindings(true)` returns the CyNNL 0.3 inline contract: a `CynnlInlineEvalDesc` buffer (dimensions, per-network strides, activation parameters) followed by five live BufferSlices in `InlinePath::Fp16` order: encoding slices, grid levels, FP16 encoding table, layer descriptors and FP16 MLP weights. Bind the descriptor as a `StructuredBuffer<CynnlInlineEvalDesc>` (or `ConstantBuffer`) and the others as the corresponding StructuredBuffer/ByteAddressBuffer resources. `lobeCount`, `kappaMax` and the scene `bounds` (`NpgConfig::bounds`) are returned too. No weight copy is required.

`cynpgEncodeInlineInput` builds the network input exactly like the batched path (`encodeQuery`): position normalized by the bounds and clamped (a non-finite component becomes 0.5), then the unit normal for six-input presets. Then call:

```hlsl
// Resource bindings and metadata are supplied by the host.
float inputVector[CYNNL_MAX_HIDDEN];
cynpgEncodeInlineInput(desc[0], boundsLower, boundsUpper, position, normal, inputVector);
CynpgMixture guide = cynpgQueryInlineFp16(
    desc[0], lobeCount, kappaMax, inputVector,
    slices, levels, encodingHalf, layers, weightsHalf);
CynpgCosineBsdf bsdf;
bsdf.normal = normal;
CynpgDirectionSample sample =
    cynpgSampleGuidedMis(guide, bsdf, alpha, rng);
```

This snippet is the shading operation; the host declares the resource bindings and initializes its input array and uint RNG state.

## Public sampling functions {#sampling}

Use `cynpgSampleVmfMixture` to sample a guide, `cynpgEvalVmfMixturePdf` to evaluate its full density, or `cynpgSampleGuidedMis<T : ICynpgBsdf>` for a continuous analytic BSDF. Implement `sample(inout uint rng)` and `pdf(float3 direction)` for a custom BSDF; `sample` must return `pdf(direction)` in its `pdf` field, because `cynpgSampleGuidedMis` reuses the density of the technique that drew the sample and evaluates only the other one.

Decoded lobes cache their vMF normalization in `reserved0` (`cynpgVmfNormalization`), so evaluating a mixture costs one `exp` per lobe. A lobe with `reserved0 = 0` is normalized on the fly: reset it after editing `concentration`. Seed per-pixel RNG streams with `cynpgStreamSeed(pixel, frameSeed)` (identical to `Rng::streamSeed` in C++) rather than a linear combination.

Keep the EMA buffers frozen while shaders use them. Training and destruction must wait for those reads. After a training step, record a COMPUTE_SHADER write -> your stage read barrier before the inline pass (the session ends with a compute-to-compute barrier).

## Backend selection {#backends}

Inline evaluation is the universal FP16 reference. Batched inference delegates backend selection to CyNNL and always enables fused encoding+MLP. Inspect the active backend.

Since CyNNL 0.3, CoopVec inference accepts up to 64 outputs, so CyNPG's 32/48 padded outputs can run on CoopVec when the device supports it. Inline evaluation at every bounce also has substantial register/stack cost. Use batched wavefront queries when that cost exceeds the frame budget.
