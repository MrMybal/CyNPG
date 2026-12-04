# CyNPG 0.1.0

Source distribution. No stable/alpha/beta designation has been established.

## Included

- C++20 CPU guiding with spherical vMF mixtures and defensive one-sample MIS.
- Weighted KL training through CyNNL 0.3 split training (external dL/dOutput), Adam and EMA.
- Non-owning Vulkan 1.3 direct/indirect recording and zero-copy inline FP16 Slang.
- Lite, Balanced and Ultra presets, separate inference/training capacities.
- Indirect two-room scene, moving opening, PPM exports and GPU timestamps.
- Installable CMake package: `find_package(CyNPG 0.1)` -> `cynpg::core`, `cynpg::vk`, public Slang modules.
- English/French offline manual generated with CyDoc 0.2.0.

## Dependencies and limits

The neural dependency is CyNNL 0.3; its version is independent of CyNPG 0.1.0.
CoopVec inference accepts up to 64 outputs since CyNNL 0.3, so CyNPG's 32/48 padded
outputs may run on CoopVec. Inspect the active backend.

Universal inline FP16 has a high per-ray register/stack cost. Large integrated-GPU
workloads may exceed real-time budgets. Current presets guide radiance; roughness
is reserved metadata. Zero-count or non-finite training steps are skipped on the GPU.

Windows x64 is the locally exercised platform. Linux CPU/Lavapipe jobs are supplied
in CI; ARM64 requires target validation. No binary release is included.

[Issue tracker](https://github.com/MrMybal/CyNPG/issues) ·
[Manual](Documentation/Documentation.html#/en/overview)
