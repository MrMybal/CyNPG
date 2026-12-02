---
id: benchmarks
title: Door scene and benchmark
description: Run the indirect scene and interpret image and GPU timing outputs.
section: Manual
order: 8
parent: overview
revision: 1
---

## Run the scene {#run}

`cynpg-bench` traces two analytic rooms separated by a narrow opening. A one-sided light faces into the lit room, so illumination reaches the dark room through reflection. The camera faces receiving surfaces. After frame 30, the opening moves.

```sh
cynpg-bench --size 64 --gt-spp 1024 --frames 45 --dump-images output/cpu
cynpg-bench --vulkan --size 256 --gt-spp 1024 --frames 45 --alpha .75 --train-batch 32768 --train-steps 2 --dump-images output/gpu
```

The second command uses Balanced and a stronger training profile. Set `CYNPG_VK_DEVICE=NVIDIA` or `AMD` to select an adapter by name. Default frame inference/training uses first-surface batched guiding. `--all-bounces` adds live inline FP16 at subsequent vertices and has substantial per-ray cost. `--analytic-light` selects a deterministic-NEE point-light control.

## Image outputs {#images}

Exports include `gt.ppm`, `bsdf_4spp.ppm`, `guided_4spp_f30.ppm`, `guided_dynamic_f45.ppm` and `lobe_direction_viz.ppm`. Vulkan also writes a dynamic reference, per-frame metrics and an exact configuration file. Error is computed on linear RGB before display tone mapping.

```gallery
{"id":"door-images","controls":"minimal","items":[{"type":"image","src":"assets/screenshots/reference.png","alt":"Independent 1024-SPP reference"},{"type":"image","src":"assets/screenshots/bsdf.png","alt":"BSDF sampling at four samples per pixel"},{"type":"image","src":"assets/screenshots/guided.png","alt":"CyNPG at four samples per pixel after online training"}]}
```

## Timestamp workload {#timings}

```sh
cynpg-bench --vulkan --throughput --train-batch 16384 --train-steps 1 --dump-images output/timing
cynpg-bench --vulkan --throughput --sample-count 65536
```

The full workload covers Lite/Balanced/Ultra at 1080p and 1440p. It reports a median of seven GPU timestamp runs after a warmup. Requested and actual backends are separate columns; a CoopVec request currently resolves to CoopMat or FP16. Frame budget depends on device and allocation size; large integrated-GPU workloads can exceed real-time budgets.
