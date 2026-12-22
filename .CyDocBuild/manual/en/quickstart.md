---
id: quickstart
title: Build and embed
description: Build CPU or Vulkan targets and link them in your engine.
section: Manual
order: 1
parent: overview
revision: 4
---

## Get the dependencies {#dependencies}

Use a C++20 compiler and CMake 3.24 or newer. The supplied presets require CMake 3.25+ and Ninja. On Windows, use an x64 Visual Studio developer shell. CyNNL must remain a separate source directory:

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout de0abc1f9f9d9c3d41e84be1cdc6b5e2df7e6b24
git clone https://github.com/MrMybal/CyNPG.git
cd CyNPG
```

## Build {#build}

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

This produces `cynpg_core`, `cynpg-tests-cpu` and the CPU benchmark. No GPU runtime is required.

For Vulkan:

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
```

The device must support Vulkan 1.3 and the features required by the selected CyNNL backend. CyNNL locates or downloads its shader compiler. Set `CYNNL_SLANGC_PATH` to an installed `slangc` when needed. A first Vulkan configuration may need network access for pinned dependencies.

## Embed with CMake {#embedding}

```cmake
set(CYNNL_DIR "/path/to/CyNNL" CACHE PATH "")
set(CYNPG_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyNPG)
target_link_libraries(renderer PRIVATE cynpg::core)
```

Enable Vulkan and link `cynpg::vk` for command recording. Tests and benchmarks default off when CyNPG is a subproject. Several libraries based on CyNNL fit in one build: CyNPG checks and reuses a CyNNL (0.4.2 or later) that is already there, and never changes the application's `CYNNL_*` options.

An installed CyNPG is a CMake package: `cmake --install <build> --prefix <prefix>` installs CyNPG and, from `CYNNL_DIR`, CyNNL into the same prefix. A consumer then calls `find_package(CyNPG 0.2 CONFIG REQUIRED)`, which finds CyNNL 0.4.2 or later, links `cynpg::core` or `cynpg::vk`, and compiles shaders that `import cynpg;` with `cynnl_add_slang_shader(... INCLUDE_DIRS "${CYNPG_PUBLIC_SLANG_DIR}")`. The compiled programs are installed in `CYNPG_SPIRV_DIR` for a host built with `CYNPG_EMBED_SPIRV=OFF`. `tests/package` is a complete consumer. An engine that compiles the sources itself reads `docs/BuildManifest.md` and checks its conditions with `scripts/validate_cyngine.py`. The C++ runtime has no Node.js, Python, PyTorch or CUDA dependency.
