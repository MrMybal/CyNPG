---
id: configuration
title: Configure guiding
description: Select network shapes, batch capacities and estimator controls.
section: Manual
order: 2
parent: overview
revision: 1
---

## Presets {#presets}

| Preset | Encoding | Hidden MLP | Lobes | Raw / padded outputs |
|---|---|---|---|---|
| Lite | HashGrid 6×2, 2^13; optional TriangleWave | 2×32 | 4 | 20 / 32 |
| Balanced | HashGrid 8×2, 2^14 + SH2 | 2×64 | 4 | 20 / 32 |
| Ultra | HashGrid 10×2, 2^15 + SH2 | 3×64 | 8 | 40 / 48 |

CyNNL aligns CompositeEncoding output to 16. The final MLP activation is None. All presets use radiance guiding; roughness is reserved metadata and is not encoded. Lite's `liteTriangleWave=true` selects its analytic encoding alternative.

## Scene bounds and samples {#bounds}

Set `NpgConfig::bounds` to finite, nondegenerate world-space bounds. Queries contain a world position, a normal and roughness. Positions are normalized and clamped to [0,1]; Balanced/Ultra also normalize the normal and encode it with SH2. Keep the same bounds for training and inference.

## Capacities {#capacity}

`maxInferBatchSize` defaults to 1,048,576, `maxTrainBatchSize` to 16,384. Both must be positive and training capacity cannot exceed inference capacity. A GPU input allocation must cover the declared maximum, even for an indirect counter.

Each query occupies 32 bytes. Each training sample occupies 64 bytes. GPU output is a flat sample-major array of `count*lobeCount` 32-byte lobes. This output differs from the CPU `VmfMixture` structure. Check device storage/dispatch limits and available memory when choosing capacities.

## Learning controls {#controls}

Defaults: `alpha=.5`, `kappaMax=500`, `gradientClip=100`, `maxTrainingWeight=100`, `learningRate=.01`, `emaDecay=.9`, `initialKappa=16`, `seed=42`.

Alpha must stay in [0.25,0.75]. Training clamps change the learned proposal; they must never clamp the rendering throughput. Read the [sampling contract](doc:sampling#mis) before changing estimator logic.
