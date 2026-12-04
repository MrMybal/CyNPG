---
id: vulkan
title: Enregistrement Vulkan
description: Enregistrer le guidage dans le périphérique et les commandes de l’hôte.
section: Manuel
order: 4
parent: overview
sourceRevision: 1
---

## L’hôte possède le périphérique {#ownership}

Incluez `<cynpg/vk/session.hpp>` et liez `cynpg::vk`. Injectez un `VkContext` CyNNL qui encapsule le périphérique Vulkan 1.3 de l’hôte. L’hôte active synchronization2, les fonctionnalités de shaders/stockage 16 bits requises et, selon le backend, les matrices coopératives et sous-groupes.

`VkNpgSession` ne crée ni ne détruit ce périphérique. Le contexte doit survivre à la session et à tous les accès inline. Sérialisez enregistrement et exécution d’une session, qui réutilise ses zones de travail.

## Initialiser et enregistrer {#record}

`create(ctx, info)` renvoie un Result. `initialize(queue, commandPool)` effectue un transfert synchrone explicite des poids avec les handles de l’hôte. Vérifiez chaque Status.

La séquence est la suivante :

1. Rendez les écritures hôte/transfert visibles au calcul.
2. Appelez `recordQueryGuide(cmd, queries, lobes, count)` ou `recordQueryGuideIndirect(cmd, queries, lobes, counter, maxCount)`.
3. Tracez les rayons avec les lobes renvoyés et leur PDF de mélange complète.
4. Appelez `recordTrainStep(cmd, samples, count)` ou sa surcharge à compteur GPU.
5. Soumettez et attendez la fence dans l’hôte.
6. Seulement avec `VkNpgCreateInfo::maxFramesInFlight > 0` : appelez `beginFrame(slot)` une fois par frame, après la fin de la frame qui utilisait ce slot.

Le compteur GPU contient un uint32 et est borné au maximum déclaré. Les offsets des slices respectent l’alignement de stockage. Les allocations couvrent le maximum d’échantillons. Un maxCount indirect nul sélectionne la capacité configurée.

## Synchronisation et limites {#synchronization}

La session enregistre les dépendances de calcul avec `vkCmdPipelineBarrier2`. Transferts de propriété entre files, sémaphores, écritures hôte et consommateurs hors calcul restent à la charge de l’hôte. Chaque appel d’enregistrement renvoie un Status et n’enregistre rien si ses arguments sont invalides. Les descripteurs utilisent VK_KHR_push_descriptor quand le périphérique l’active ; sinon les arènes de descripteurs CyNNL sont recyclées implicitement, ou par frame avec `maxFramesInFlight` et `beginFrame`. `VkNpgCreateInfo::pipelineCache` sert à toutes les pipelines CyNPG et CyNNL.

`valid()` vaut false pour une session construite par défaut ou déplacée ; tout appel y reste sûr (les enregistrements et lectures renvoient InvalidArgument, les accesseurs des valeurs vides). `network()` expose l’inspection en lecture seule du backend et des capacités. `inlineBindings()` expose le descripteur inline, les slices EMA courantes, le nombre de lobes, kappaMax et les bornes de scène. `readStepCount(queue,pool)` renvoie le nombre de pas d’optimiseur réellement appliqués. `downloadToCpu(queue,pool,cpuNetwork)` est un transfert synchrone explicite.

L’entraînement utilise l’API en deux temps de CyNNL : forward en précision d’entraînement, gradient KL en sortie, puis backward avec Adam et EMA. Un pas sans échantillon ou aux gradients non finis est sauté sur GPU : poids, moments Adam, EMA et compteur de pas ne changent pas, donc aucune garde hôte n’est nécessaire pour les lots indirects. Un appel CyNPG direct de compte nul n’enregistre aucun travail.
