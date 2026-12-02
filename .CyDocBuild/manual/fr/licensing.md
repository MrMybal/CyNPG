---
id: licensing
title: Licences et redistribution
description: Conserver les notices de la bibliothèque et de ses dépendances documentaires.
section: Manuel
order: 9
parent: overview
sourceRevision: 1
---

## Licence de la bibliothèque {#license}

CyNPG utilise la licence MIT. CyNNL demeure une dépendance MIT externe et fournit l’implémentation neuronale. Conservez les mentions de copyright et d’autorisation applicables en redistribuant sources ou composants compilés.

| Composant | Conditions | Périmètre |
|---|---|---|
| CyNPG | MIT | Guidage C++/Slang et benchmark |
| CyNNL v0.2 | MIT | Encodages neuronaux, inférence, entraînement et EMA |
| volk | MIT | Chargeur Vulkan optionnel |
| Vulkan-Headers | MIT OU Apache-2.0 | En-têtes Vulkan optionnels ; choix MIT disponible |
| Slang | MIT et notices des composants | Compilateur de génération, non lié à CyNPG |
| CyDoc 0.2.0 | MIT | Génération documentaire et lecteur distribué |
| marked, Prism, esbuild | MIT | Compilation, coloration et assemblage de la documentation |

Les notices du lecteur sont distribuées sous `DocData/assets/licenses/`. Ce tableau est un index et ne remplace pas les textes complets. Le runtime de la bibliothèque C++ ne demande ni Node.js ni CyDoc.

## Références {#references}

L’implémentation mathématique indépendante suit [Neural Parametric Mixtures for Path Guiding](https://neuropara.github.io/) de Dong, Wang et Li, et l’[échantillonnage vMF stable](https://www.mitsuba-renderer.org/~wenzel/files/vmf.pdf) décrit par Jakob.

Le dépôt des sources est [MrMybal/CyNPG](https://github.com/MrMybal/CyNPG), la dépendance neuronale est [MrMybal/CyNNL](https://github.com/MrMybal/CyNNL) et l’outil documentaire est [MrMybal/CyDoc](https://github.com/MrMybal/CyDoc). Utilisez le suivi des problèmes du dépôt pour les dysfonctionnements ; une distribution des sources ne définit pas un statut stable, alpha ou bêta.
