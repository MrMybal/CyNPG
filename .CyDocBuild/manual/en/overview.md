---
id: overview
title: CyNPG overview
description: Choose a path-guiding integration for your renderer.
section: Manual
order: 0
revision: 1
---

## Start with your renderer {#start}

CyNPG 0.1.0 learns directional proposals for indirect path tracing. It consumes CyNNL 0.3 for neural encoding, MLP inference, split training, Adam and EMA. The library supplies sampling and command recording; your renderer supplies geometry, the BSDF and traced incident radiance.

- [Build the library](doc:quickstart#build) with a CPU-only or Vulkan configuration.
- [Choose a preset](doc:configuration#presets) and scene bounds.
- [Use the CPU session](doc:cpu#query) or [record Vulkan work](doc:vulkan#record).
- [Import the inline Slang module](doc:shaders#inline).
- [Preserve the estimator contract](doc:sampling#mis) and [train from ray observations](doc:training#collect).
- [Run the door benchmark](doc:benchmarks#run).

## Two integration paths {#paths}

The batched path prepares queries, runs CyNNL fused inference and decodes four or eight spherical lobes. It fits wavefront ray queues and supports a GPU count buffer. Inline Slang reads the same live EMA buffers through read-only BufferSlices.

The host owns its Vulkan device and frame submission. A CPU build requires neither Vulkan nor Slang. CyDoc 0.2.0 supplies this bilingual offline reader; its version is independent of CyNPG and CyNNL.

## Indirect lighting example {#image}

The comparison shows the receiving surfaces in a dark room connected to a lit room by a narrow opening. Both low-sample images use four samples per pixel. The reference uses 1024 samples per pixel. Display images are tonemapped; numerical error is evaluated in linear RGB.

```image
{"id":"door-comparison","src":"assets/screenshots/door-comparison-en.png","alt":"Reference, BSDF sampling and neural guiding in the indirect door scene","controls":"minimal"}
```

See [licensing](doc:licensing#license) before redistributing the library or reader.
