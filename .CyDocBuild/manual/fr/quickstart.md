---
id: quickstart
title: Compiler et intégrer
description: Compiler les cibles CPU ou Vulkan et les lier au moteur.
section: Manuel
order: 1
parent: overview
sourceRevision: 4
---

## Récupérer les dépendances {#dependencies}

Prévoyez un compilateur C++20 et CMake 3.24 ou plus récent. Les presets fournis demandent CMake 3.25+ et Ninja. Sous Windows, utilisez un terminal développeur Visual Studio x64. CyNNL reste dans un dossier de sources distinct :

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout de0abc1f9f9d9c3d41e84be1cdc6b5e2df7e6b24
git clone https://github.com/MrMybal/CyNPG.git
cd CyNPG
```

## Compiler {#build}

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Vous obtenez `cynpg_core`, `cynpg-tests-cpu` et le benchmark CPU. Aucun runtime GPU n’est requis.

Pour Vulkan :

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
```

Le périphérique doit prendre en charge Vulkan 1.3 et les fonctionnalités exigées par le backend CyNNL choisi. CyNNL trouve ou télécharge son compilateur de shaders. Définissez `CYNNL_SLANGC_PATH` pour utiliser un `slangc` installé. Une première configuration Vulkan peut nécessiter le réseau pour les dépendances fixées.

## Intégrer avec CMake {#embedding}

```cmake
set(CYNNL_DIR "/path/to/CyNNL" CACHE PATH "")
set(CYNPG_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyNPG)
target_link_libraries(renderer PRIVATE cynpg::core)
```

Activez Vulkan et liez `cynpg::vk` pour enregistrer les commandes. Tests et benchmarks sont désactivés par défaut quand CyNPG est un sous-projet. Plusieurs bibliothèques bâties sur CyNNL tiennent dans un même build : CyNPG vérifie et réutilise un CyNNL (0.4.2 ou plus récent) déjà présent, et ne modifie jamais les options `CYNNL_*` de l’application.

Un CyNPG installé est un paquet CMake : `cmake --install <build> --prefix <préfixe>` installe CyNPG et, depuis `CYNNL_DIR`, CyNNL dans le même préfixe. Un consommateur appelle alors `find_package(CyNPG 0.2 CONFIG REQUIRED)`, qui trouve CyNNL 0.4.2 ou plus récent, lie `cynpg::core` ou `cynpg::vk`, et compile les shaders qui font `import cynpg;` avec `cynnl_add_slang_shader(... INCLUDE_DIRS "${CYNPG_PUBLIC_SLANG_DIR}")`. Les programmes compilés sont installés dans `CYNPG_SPIRV_DIR` pour un hôte construit avec `CYNPG_EMBED_SPIRV=OFF`. `tests/package` est un consommateur complet. Un moteur qui compile lui-même les sources lit `docs/BuildManifest.md` et vérifie ses conditions avec `scripts/validate_cyngine.py`. Le runtime C++ ne dépend ni de Node.js, ni de Python, PyTorch ou CUDA.
