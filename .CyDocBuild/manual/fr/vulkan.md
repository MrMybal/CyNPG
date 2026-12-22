---
id: vulkan
title: Enregistrement Vulkan
description: Enregistrer le guidage dans le périphérique et les commandes de l’hôte.
section: Manuel
order: 4
parent: overview
sourceRevision: 3
---

## L’hôte possède le périphérique {#ownership}

Incluez `<cynpg/vk/session.hpp>` et liez `cynpg::vk`. Injectez le `VkContext` CyNNL partagé de l’hôte, qui encapsule son périphérique Vulkan 1.3 : CyNPG ne crée ni `VkInstance`, ni `VkDevice`, ni contexte à lui, et ses objets Vulkan passent par les fonctions d’allocation et le cache de pipelines du contexte. `cynnl::vk::queryDeviceRequirements` liste les extensions et fonctionnalités à activer ; `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` forcent les chemins communs.

`VkNpgSession` ne crée ni ne détruit ce périphérique. Le contexte doit survivre à la session et à tous les accès inline. Sérialisez enregistrement et exécution d’une session, qui réutilise ses zones de travail.

Les positions et `NpgConfig::bounds` sont dans le repère monde stable et les unités de l’hôte (un hôte aux positions relatives à la caméra y rajoute la position de la caméra) ; normales et directions sont des vecteurs monde unitaires ; la radiance est linéaire.

## Démarrer et enregistrer {#record}

`create(ctx, info)` renvoie un Result. Enregistrez ensuite le réseau initial dans un command buffer : `recordInitialize(cmd, staging)` écrit le réseau initial de CyNPG (`NpgConfig::seed`) via une zone de transfert fournie par l’hôte (`StagingRange{buffer, mapped}`, visible de l’hôte, TRANSFER_SRC, au moins `uploadStagingBytes()` ; CyNPG l’écrit pendant l’enregistrement). `initialize(queue, commandPool)` en est la forme synchrone pour les outils et les tests. Vérifiez chaque Status.

La séquence d’enregistrement est :

1. Rendre visibles au calcul les écritures hôte/transfert.
2. Appeler `recordQueryGuide(cmd, queries, lobes, count)` ou `recordQueryGuideIndirect(cmd, queries, lobes, counter, maxCount)`.
3. Tracer les rayons avec les lobes renvoyés et la PDF complète du mélange.
4. Appeler `recordTrainStep(cmd, samples, count)` ou sa surcharge à compteur GPU.
5. Soumettre et attendre la fence côté hôte.
6. Seulement avec `VkNpgCreateInfo::maxFramesInFlight > 0` : appeler `beginFrame(slot)` une fois par frame, après la fin de la frame qui a utilisé ce slot en dernier.

Une tranche de compteur GPU contient un uint32 ; le compte est plafonné au maximum déclaré. Les offsets respectent l’alignement des storage buffers. Les allocations d’entrée/sortie couvrent le maximum. Un maxCount indirect nul sélectionne la capacité configurée. Un appel indirect lance ses passes par `vkCmdDispatchIndirect` : son coût suit le compteur, pas la capacité.

## Transferts, gel et remise à zéro {#transfers}

Rien, dans le chemin par image, ne soumet ni n’attend. Chaque transfert a une forme `record…` avec une zone de transfert fournie par l’hôte :

| Besoin | Forme `record…` |
|---|---|
| Réseau initial / réseau initial d’une graine | `recordInitialize(cmd, staging)`, `recordReset(cmd, staging, seed)` |
| Charger un réseau entraîné | `recordUploadFromCpu(cmd, cpuNetwork, staging)` |
| Relire le réseau | `recordDownloadToCpu(cmd, staging)` (TRANSFER_DST, `downloadStagingBytes()`), puis, une fois l’exécution terminée, `applyDownloadToCpu(octets, taille, cpuNetwork)` |
| Nombre de pas, perte | `recordTrainStateReadback(cmd, dst)` (`VkNetwork::kTrainStateBytes`), puis `decodeTrainState` |

`setWeightsFrozen(true)` fait vérifier ses arguments à `recordTrainStep`, qui n’enregistre alors rien : poids, EMA, moments d’Adam et état d’entraînement restent exactement tels quels, et l’inférence est identique au bit près d’une image à l’autre. `recordReset(cmd, staging, seed)` revient à l’état initial de `seed` (le même réseau qu’une session neuve créée avec cette graine), pour des images reproductibles. `readStepCount` et `downloadToCpu`, synchrones, restent pour les outils.

## Synchronisation et limites {#synchronization}

La session enregistre les dépendances de calcul avec `vkCmdPipelineBarrier2`. Transferts entre files, sémaphores, écritures hôte et consommateurs non-compute restent de la responsabilité de l’hôte. Chaque appel d’enregistrement renvoie un Status et n’enregistre rien si ses arguments sont invalides. Les descripteurs passent par VK_KHR_push_descriptor si le périphérique l’active ; sinon les arènes de descripteurs de CyNNL sont recyclées implicitement, ou par frame avec `maxFramesInFlight` et `beginFrame`. `VkNpgCreateInfo::pipelineCache` sert à tous les pipelines CyNPG et CyNNL.

Les programmes de calcul viennent du SPIR-V embarqué ou de l’hôte : `VkNpgCreateInfo::shaderSource`, puis `ExternalVkContext::shaderSource`, puis la copie embarquée (`<cynpg/vk/shader_source.hpp>`, `cynpg::vk::SpirvLibrary`, `CYNPG_EMBED_SPIRV=OFF`).

`valid()` vaut false pour une session construite par défaut ou déplacée ; tout appel y reste sûr (les appels d’enregistrement/lecture renvoient InvalidArgument, les accesseurs des valeurs vides). `network()` permet d’inspecter backend et capacités. `inlineBindings()` et `inlineGuide()` exposent le réseau aux shaders inline (voir la page inline).

L’entraînement utilise l’API en deux temps de CyNNL : passe avant en précision d’entraînement, gradient KL de sortie, rétropropagation avec Adam et EMA. Un pas sans échantillon ou à gradients non finis est sauté sur GPU : poids, moments d’Adam, EMA et compteur de pas ne changent pas, aucun garde-fou hôte n’est nécessaire pour les lots indirects. Un appel CyNPG direct de compte nul n’enregistre rien.
