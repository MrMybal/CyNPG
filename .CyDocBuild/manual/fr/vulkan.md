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
6. Appelez `resetRecordingResources()` après cette fence.

Le compteur GPU contient un uint32 et est borné au maximum déclaré. Les offsets des slices respectent l’alignement de stockage. Les allocations couvrent le maximum d’échantillons. Un maxCount indirect nul sélectionne la capacité configurée.

## Synchronisation et limites {#synchronization}

La session enregistre les dépendances de calcul avec `vkCmdPipelineBarrier2`. Transferts de propriété entre files, sémaphores, écritures hôte et consommateurs hors calcul restent à la charge de l’hôte. Limitez l’enregistrement à 64 opérations de requête/entraînement avant fence terminée et réinitialisation des ressources. Ne réinitialisez pas des descripteurs encore utilisés.

`network()` expose l’inspection en lecture seule du backend et des capacités. `inlineBuffers()` expose les slices EMA courantes. `downloadToCpu(queue,pool,cpuNetwork)` est un transfert synchrone explicite.

Un lot indirect vide fait tout de même avancer Adam/EMA CyNNL avec zéro nouveau gradient et décroissance du momentum. Évitez les lots connus vides dans l’hôte quand c’est possible. Un appel CyNPG direct de compte nul n’enregistre aucun travail.
