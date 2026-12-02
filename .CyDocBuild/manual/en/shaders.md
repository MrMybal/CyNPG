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

`VkNpgSession::inlineBuffers(true)` returns five live BufferSlices: encoding slices, grid levels, FP16 encoding table, layer descriptors and FP16 MLP weights. Bind them directly as the corresponding StructuredBuffer/ByteAddressBuffer resources. The returned metadata provides inputDim, encodedDim, sliceCount, numLayers and lobeCount. No weight copy is required.

Build an input float array of `CYNNL_MAX_HIDDEN` elements. Fill the normalized/clamped scene position at indices 0–2. For six-input presets, fill the unit normal at 3–5. Then call:

```hlsl
// Resource bindings and metadata are supplied by the host.
CynpgMixture guide = cynpgQueryInlineFp16(
    inputVector, sliceCount, encodedDim, numLayers, lobeCount, kappaMax,
    slices, levels, encodingHalf, layers, weightsHalf);
CynpgCosineBsdf bsdf;
bsdf.normal = normal;
CynpgDirectionSample sample =
    cynpgSampleGuidedMis(guide, bsdf, alpha, rng);
```

This snippet is the shading operation; the host declares the resource bindings and initializes its input array and uint RNG state.

## Public sampling functions {#sampling}

Use `cynpgSampleVmfMixture` to sample a guide, `cynpgEvalVmfMixturePdf` to evaluate its full density, or `cynpgSampleGuidedMis<T : ICynpgBsdf>` for a continuous analytic BSDF. Implement `sample(inout uint rng)` and `pdf(float3 direction)` for a custom BSDF.

Keep the EMA buffers frozen while shaders use them. Training and destruction must wait for those reads.

## Backend selection {#backends}

Inline evaluation is the universal FP16 reference. Batched inference delegates backend selection to CyNNL and always enables fused encoding+MLP. Inspect the active backend.

CyNNL v0.2 limits its public CoopVec implementation to 16 outputs. CyNPG needs 32/48 padded outputs; requested CoopVec therefore falls back to CoopMat or FP16. Inline evaluation at every bounce also has substantial register/stack cost. Use batched wavefront queries when that cost exceeds the frame budget.
