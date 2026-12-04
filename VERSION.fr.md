# CyNPG 0.1.0

Distribution des sources. Aucun statut stable, alpha ou bêta n’a été établi.

## Fonctionnalités incluses

- Guidage CPU C++20 avec mélanges vMF sphériques et MIS défensif à un échantillon.
- Entraînement KL pondéré par l’API en deux temps de CyNNL 0.3 (dL/dSortie externe), Adam et EMA.
- Enregistrement Vulkan 1.3 direct/indirect sans possession du périphérique et Slang FP16 inline zéro-copie.
- Presets Lite, Balanced et Ultra, capacités distinctes pour inférence et entraînement.
- Scène indirecte à deux pièces, ouverture mobile, exports PPM et timestamps GPU.
- Paquet CMake installable : `find_package(CyNPG 0.1)` -> `cynpg::core`, `cynpg::vk`, modules Slang publics.
- Manuel hors ligne anglais/français généré avec CyDoc 0.2.0.

## Dépendances et limites

La dépendance neuronale est CyNNL 0.3 ; sa version est indépendante de CyNPG 0.1.0.
Depuis CyNNL 0.3, l’inférence CoopVec accepte jusqu’à 64 sorties : les 32/48 sorties
de CyNPG peuvent utiliser CoopVec. Inspectez le backend actif.

Le FP16 inline universel consomme beaucoup de registres/pile par rayon. Les fortes
charges d’un GPU intégré peuvent dépasser le budget temps réel. Les presets actuels
guident la radiance ; la rugosité reste réservée. Un pas d’entraînement de compte nul
ou non fini est sauté sur GPU.

Windows x64 est la plateforme exercée localement. La CI fournit des jobs Linux
CPU/Lavapipe ; ARM64 demande une validation sur cible. Aucun binaire n’est distribué.

[Suivi des problèmes](https://github.com/MrMybal/CyNPG/issues) ·
[Manuel](Documentation/Documentation.html#/fr/overview)
