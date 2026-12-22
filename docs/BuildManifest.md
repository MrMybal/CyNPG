# CyNPG build manifest

What an engine that compiles CyNPG's sources itself (Cyngine does: it does not read CyNPG's CMake)
needs to know. Kept up to date with every release; this one describes **CyNPG 0.2.0** on
**CyNNL 0.4.2**.

## Libraries and sources

| Library | Sources | Needs |
|---|---|---|
| `cynpg_core` | `src/core/math.cpp`, `src/core/session.cpp`, `src/core/scene.cpp` | `cynnl_core` (CyNNL 0.4.2 or later in 0.4) |
| `cynpg_vk` | `src/vk/session.cpp`, `src/vk/pass.cpp`, `src/vk/shader_source.cpp` | `cynpg_core`, `cynnl_vk`; private include directory `src/vk/` (`programs.inc`, `pass.hpp`) |

Include directory: `include/`. No file is generated for the engine: the only generated files are
the embedded SPIR-V headers, needed only with `CYNPG_EMBEDDED_SPIRV=1` (section 2).

`src/core/scene.cpp` is the analytic door scene of the tests and the benchmark (CPU reference,
PPM output). It ships in `cynpg_core` for the CPU tests; a runtime that never renders the door
scene may leave it out (nothing else references it).

Tests: `tests/cpu/main.cpp` (`cynpg-tests-cpu`, no GPU) and `tests/vulkan/main.cpp` +
`tests/vulkan/host.cpp` (`cynpg-tests-vulkan`, skips itself with exit code 77 without a Vulkan
device; also includes `src/vk/pass.hpp`). Benchmark: `bench/main.cpp`, plus `bench/vulkan.cpp` and
`tests/vulkan/host.cpp` with Vulkan (optional).

## 1. Files compiled with options of their own

None. No SIMD kernel, no C source, nothing excluded per platform.

## 2. Definitions

| Definition | Where | Value |
|---|---|---|
| `CYNPG_EMBEDDED_SPIRV` | `src/vk/shader_source.cpp` only | `0` (default when undefined): the host gives the SPIR-V (`cynpg::vk::SpirvLibrary`, `VkNpgCreateInfo::shaderSource` or `ExternalVkContext::shaderSource`). `1`: CyNPG's CMake embeds every program (generated `cynpg_embedded_spirv.hpp` and `<name>_spv.hpp`, not needed by the engine) |
| `NOMINMAX`, `_CRT_SECURE_NO_WARNINGS` | Windows: `NOMINMAX` public, the other private | always |
| `CYNPG_TEST_SPIRV_DIR`, `CYNPG_SPIRV_DIR`, `CYNNL_SPIRV_DIR` | tests and benchmark only | string literals: SPIR-V directories (default `""`; the environment variables of the same names override them) |
| `CYNPG_HAS_VULKAN` | benchmark only | `1` when built with Vulkan |
| `CYNGINE_BUILD_<TIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | set by the engine | CyNPG reads none of them; `assert` follows `NDEBUG`. No test relies on an assertion |

CyNPG has no trace macro: `CYINSIGHTLIB_ENABLED` changes nothing. No `#pragma warning`, no
third-party header of its own, no `__COUNTER__`.

## 3. Shader programs

Compiled at build time by `slangc` 2026.23.1; nothing is compiled at run time. The list lives in
`src/vk/programs.inc` (`cynpg::vk::spirvPrograms()` gives it at run time). Every program:

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <entry point>
       -profile <profile> [-capability <c>]... [-D<define>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/public -I <CyNNL>/shaders/public -o <name>.spv
```

| SPIR-V | Source (`shaders/kernels/`) | Entry point | Profile | Options |
|---|---|---|---|---|
| `cynpg_indirect_dispatch.spv` | `indirect_dispatch.slang` | `BuildGuideDispatch` | `spirv_1_6` | — |
| `cynpg_prepare_queries.spv` | `queries.slang` | `PrepareGuideQueries` | `spirv_1_6` | — |
| `cynpg_unpack_lobes.spv` | `queries.slang` | `UnpackVmfLobes` | `spirv_1_6` | — |
| `cynpg_weight_sums.spv` | `weights.slang` | `SumTrainingWeights` | `spirv_1_6` | — |
| `cynpg_weight_mean.spv` | `weights.slang` | `UpdateWeightMean` | `spirv_1_6` | — |
| `cynpg_kl_gradients.spv` | `kl.slang` | `ComputeKlOutputGradients` | `spirv_1_6` | — |

Every name starts with `cynpg_`, so CyNPG's and CyNNL's `.spv` files can share one directory. A host
loads them with `cynpg::vk::SpirvLibrary::loadDirectory(dir, /*requireAll=*/true)` (or `add` /
`addBytes` from memory). The library forwards every other name to an optional next source, so one
`IShaderBinarySource` serves both libraries:

```cpp
cynnl::vk::SpirvLibrary cynnlSpirv;              cynnlSpirv.loadDirectory(dir, true);
cynpg::vk::SpirvLibrary spirv(&cynnlSpirv);      spirv.loadDirectory(dir, true);
ext.shaderSource = &spirv;                       // ExternalVkContext, shared by CyNNL and CyNPG
```

A CyNPG program is looked up in `VkNpgCreateInfo::shaderSource`, then in the context's
`shaderSource`, then in the embedded SPIR-V; `VkNpgSession::create` fails when none has it. The
words are only read during `create` (the session keeps no pointer to the source).

### Test and benchmark programs

`tests/vulkan/programs.inc`, same columns plus raw `slangc` arguments, sources relative to the
repository root. Never embedded: the tests read them from `CYNPG_TEST_SPIRV_DIR`.

| SPIR-V | Source | Entry point | Options |
|---|---|---|---|
| `cynpg_test_math_parity.spv` | `tests/vulkan/math.slang` | `MathParity` | — |
| `cynpg_test_inline_buffers.spv` | `tests/vulkan/inline.slang` | `InlineBuffers` | `-fvk-use-scalar-layout` |
| `cynpg_test_inline_addresses.spv` | `tests/vulkan/inline.slang` | `InlineAddresses` | `-fvk-use-scalar-layout` |
| `cynpg_test_inline_buffers_coopvec.spv` | `tests/vulkan/inline.slang` | `InlineBuffers` | `-fvk-use-scalar-layout -capability spvCooperativeVectorNV -DCYNPG_TEST_COOPVEC` |
| `cynpg_test_inline_addresses_coopvec.spv` | `tests/vulkan/inline.slang` | `InlineAddresses` | `-fvk-use-scalar-layout -capability spvCooperativeVectorNV -DCYNPG_TEST_COOPVEC` |
| `cynpg_door_prepare.spv` | `shaders/kernels/door.slang` | `PrepareDoor` | — |
| `cynpg_door_render.spv` | `shaders/kernels/door.slang` | `RenderDoor` | — |

All with `-profile spirv_1_6`. The two `…_coopvec` programs weigh about 7 MB each (CyNNL's
`cynnl_inline_eval_coopvec` instantiates its CoopVec evaluator for every width); like CyNNL's own
CoopVec kernels, the NVIDIA driver takes minutes to compile them on a cache miss. Keep a pipeline
cache between runs (`CYNPG_PIPELINE_CACHE=<file>` for the test host).

### Public modules (imported by host shaders)

`shaders/public/`: `cynpg` (guide queries, inline evaluation, `CynpgInlineGuide`), `cynpg_coopvec`
(the CoopVec variant of the same functions), `cynpg_math` (vMF mixtures, sampling, MIS, KL),
`cynpg_door` (the door scene's path tracer, tests and benchmark). Add the folder and CyNNL's
`shaders/public` to the host's `-I`. They compile with Cyveyl's options (`-profile spirv_1_6
-fvk-use-scalar-layout -fvk-use-entrypoint-name`) and declare no global binding. `cynpg_coopvec`
needs `-capability spvCooperativeVectorNV`; a host shader built twice, importing `cynpg` or
`cynpg_coopvec`, needs no other change (`tests/vulkan/inline.slang` is built both ways).
Reading the guide through a device address (`cynpgLoadInlineGuide`) needs `bufferDeviceAddress`
and `shaderInt64`.

## 4. System libraries

None of its own (CyNNL's: `pthread` and `dl` on Linux, none on Windows).

## 5. Dependencies

| Library | Version | How it is checked |
|---|---|---|
| CyNNL | 0.4.2 (`de0abc1f9f9d9c3d41e84be1cdc6b5e2df7e6b24`) | `static_assert(CYNNL_VERSION >= 402 && CYNNL_VERSION < 500)` in `src/core/session.cpp`; in CMake, CyNNL's shared `cynnl_import(FOR CyNPG VERSION 0.4.2 …)` and `find_package(CyNNL 0.4.2)` |

No third-party code of its own. Configuring downloads nothing (`FETCHCONTENT_FULLY_DISCONNECTED=ON`
works; slangc comes from `CYNNL_SLANGC_PATH` or the engine's toolchains).

## 6. Unity (grouped) builds

Supported: `cynpg_core` and `cynpg_vk` build with `CMAKE_UNITY_BUILD=ON`. No source needs to stay
alone.

## Engine conditions (what the code follows)

- **Threads**: CyNPG creates none. The CPU door renderer (`scene.cpp`) runs on
  `cynnl::parallelFor`, i.e. on the host's executor when one is installed
  (`cynnl::setParallelExecutor`); the GPU path never uses threads.
- **Memory**: nothing is kept after the last CyNPG object is destroyed: no singleton, no static
  container. Long-lived CPU memory goes through `cynnl::setHostAllocator`: `CpuNpgSession`'s scratch
  (`cynnl::Vector`), `VkNpgSession`'s state (`cynnl::HostAllocated`), `SpirvLibrary`'s programs.
  Every Vulkan object is created by CyNNL with the context's `ExternalVkContext::allocationCallbacks`.
  The Vulkan suite checks both at exit (0 allocation alive through the callbacks, 0 host-allocator
  block alive after `cynnl::shutdownThreadPool()`).
- **One context**: CyNPG never creates a `VkInstance`, `VkDevice` or `VkContext`; it uses the
  host's shared `cynnl::vk::VkContext` (and its pipeline cache, allocation callbacks and shader
  source).
- **No submission, no wait** in the per-frame path: `recordInitialize`, `recordReset`,
  `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordTrainStateReadback` +
  `decodeTrainState`, with staging ranges the host owns. `initialize`, `readStepCount` and
  `downloadToCpu` remain, synchronous, for tools and tests.
- **Determinism**: `setWeightsFrozen(true)` (training records nothing, inference reproducible) and
  `recordReset(cmd, staging, seed)` (CyNPG's initial network for `seed`, bit-identical to a fresh
  session).
- **Conventions**: positions and bounds in the host's stable world frame and units, unit world
  directions, linear radiance (written at the top of `<cynpg/vk/session.hpp>`).

## Checking a build with the engine's toolchain

`python scripts/validate_cyngine.py` builds and tests the four tiers (Debug, Development, Test,
Shipping) with the engine's Clang 23.1.7, CMake, Ninja, slangc and toolchain file, and the engine's
options (`CYNPG_CYNGINE_TIER` sets `CYNPG_CYNGINE_STRICT`, which also builds CyNNL with
`CYNNL_CYNGINE_STRICT`: `/W4 /WX`, `/utf-8 /EHsc /Zi`, `-ffp-contract=off -fno-fast-math`, `/MD`,
`_ITERATOR_DEBUG_LEVEL=0`, position-independent code; `-Wall -Wextra -Wpedantic -Werror`,
`-fuse-ld=lld`, static libstdc++ on Linux). `--wsl` runs the same on Linux from Windows. Do not pass
`CMAKE_CXX_FLAGS`: the toolchain file gives the standard library and SDK paths.
