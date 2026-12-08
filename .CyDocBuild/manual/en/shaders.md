---
id: shaders
title: Inline Slang
description: Evaluate the guide inside a shader, through bound buffers or one device address.
section: Manual
order: 5
parent: vulkan
revision: 2
---

## Import and bind {#inline}

Pass CyNPG's `shaders/public` and CyNNL's public shader directory as `slangc -I` paths. The modules compile with Cyveyl's options (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`) and declare no global binding.

```hlsl
import cynnl;
#if defined(MY_COOPVEC_VARIANT)    // built with -capability spvCooperativeVectorNV
import cynpg_coopvec;              // same functions, cooperative vectors when ready
#else
import cynpg;
#endif
```

`cynpg` and `cynpg_coopvec` expose the same functions: a host shader built twice changes nothing else. `cynpg_coopvec` evaluates with cooperative vectors when the network's batched inference runs on CoopVec (`InlineBindings::coopVecReady`, `CYNNL_INLINE_FLAG_COOPVEC_READY`), and the FP16 path otherwise.

### Through bound buffers

`VkNpgSession::inlineBindings(true)` returns the live EMA network: the `CynnlInlineEvalDesc` buffer, the eight buffers of CyNNL's `CynnlInlineBuffers` (`buffers()`: encoding slices, grid levels, FP16 encoding table, layer descriptors, FP16 MLP weights, CoopVec layers, weights and biases), `lobeCount`, `kappaMax` and the scene `bounds`. Every slice is valid (a small placeholder replaces a buffer the network does not have), so bind all of them. No weight copy is required.

```hlsl
float inputVector[CYNNL_MAX_HIDDEN];
cynpgEncodeInlineInput(desc[0], boundsLower, boundsUpper, position, normal, inputVector);
CynnlInlineBuffers net;            // the host's bound resources
net.encodingSlices = slices; net.gridLevels = levels; net.encodingParamsFp16 = encodingHalf;
net.mlpLayers = layers; net.mlpFp16 = weightsHalf;
net.coopLayers = coopLayers; net.coopWeights = coopWeights; net.coopBiases = coopBiases;
CynpgMixture guide = cynpgQueryInline(desc[0], lobeCount, kappaMax, inputVector, net);
```

`cynpgEncodeInlineInput` builds the network input exactly like the batched path (`encodeQuery`): position normalized by the bounds and clamped (a non-finite component becomes 0.5), then the unit normal for six-input presets. `cynpgQueryInlineFp16` (the five FP16 buffers of `all()`) remains from 0.1.

### Through one device address

With `VkNpgCreateInfo::deviceAddressBuffers` (needs `bufferDeviceAddress` and `shaderInt64`), the session writes an `InlineGuide` per weight set (256 bytes: descriptor, bounds, lobe count, kappaMax and the network's device addresses) and `inlineGuideAddress()` gives its address: a shader that only receives one address (Cyveyl's `PathHookContext::hostData`) needs nothing else. `inlineGuide()` returns the same block for a host that stores it in its own buffer.

```hlsl
CynpgInlineGuide g = cynpgLoadInlineGuide(hostData);
CynpgMixture guide = cynpgGuideInline(g, position, normal);
CynpgCosineBsdf bsdf;
bsdf.normal = normal;
CynpgDirectionSample sample = cynpgSampleGuidedMis(guide, bsdf, alpha, rng);
```

Positions are in the frame and units of `NpgConfig::bounds` (the host's stable world frame), normals are unit world vectors.

## Public sampling functions {#sampling}

Use `cynpgSampleVmfMixture` to sample a guide, `cynpgEvalVmfMixturePdf` to evaluate its full density, or `cynpgSampleGuidedMis<T : ICynpgBsdf>` for a continuous analytic BSDF. Implement `sample(inout uint rng)` and `pdf(float3 direction)` for a custom BSDF; `sample` must return `pdf(direction)` in its `pdf` field, because `cynpgSampleGuidedMis` reuses the density of the technique that drew the sample and evaluates only the other one.

Decoded lobes cache their vMF normalization in `reserved0` (`cynpgVmfNormalization`), so evaluating a mixture costs one `exp` per lobe. A lobe with `reserved0 = 0` is normalized on the fly: reset it after editing `concentration`. Seed per-pixel RNG streams with `cynpgStreamSeed(pixel, frameSeed)` (identical to `Rng::streamSeed` in C++) rather than a linear combination.

Keep the EMA buffers frozen while shaders use them. Training and destruction must wait for those reads. After a training step, record a COMPUTE_SHADER write -> your stage read barrier before the inline pass (the session ends with a compute-to-compute barrier).

## Backend selection {#backends}

Inline evaluation runs the FP16 path (`cynpg`) or, in `cynpg_coopvec`, the CoopVec path when the network runs on CoopVec. Batched inference delegates backend selection to CyNNL and always enables fused encoding+MLP. Inspect the active backend.

CoopVec inference accepts up to 64 outputs, so CyNPG's 32/48 padded outputs can run on CoopVec when the device supports it. A shader importing `cynpg_coopvec` carries about 7 MB of SPIR-V (CyNNL's evaluator for every width): on a driver cache miss it takes minutes to compile, so keep a pipeline cache and create those pipelines while loading. Inline evaluation at every bounce also has substantial register/stack cost. Use batched wavefront queries when that cost exceeds the frame budget.
