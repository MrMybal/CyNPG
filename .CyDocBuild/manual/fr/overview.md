---
id: overview
title: Présentation de CyNPG
description: Choisir une intégration de guidage pour votre moteur.
section: Manuel
order: 0
sourceRevision: 1
---

## Commencer avec votre moteur {#start}

CyNPG 0.1.0 apprend des propositions directionnelles pour le path tracing indirect. La bibliothèque consomme CyNNL 0.3 pour les encodages neuronaux, l’inférence MLP, l’entraînement en deux temps, Adam et EMA. Elle fournit l’échantillonnage et l’enregistrement des commandes ; votre moteur fournit la géométrie, le BSDF et la radiance incidente tracée.

- [Compiler la bibliothèque](doc:quickstart#build) en mode CPU seul ou Vulkan.
- [Choisir un preset](doc:configuration#presets) et les bornes de la scène.
- [Utiliser la session CPU](doc:cpu#query) ou [enregistrer le calcul Vulkan](doc:vulkan#record).
- [Importer le module Slang inline](doc:shaders#inline).
- [Respecter le contrat de l’estimateur](doc:sampling#mis) et [entraîner à partir des rayons](doc:training#collect).
- [Lancer le benchmark de la porte](doc:benchmarks#run).

## Deux modes d’intégration {#paths}

Le mode par lots prépare les requêtes, exécute l’inférence fusionnée CyNNL et décode quatre ou huit lobes sphériques. Il convient aux files de rayons wavefront et accepte un compteur GPU. Le mode Slang inline lit les mêmes tampons EMA courants par des BufferSlice en lecture seule.

L’hôte possède son périphérique Vulkan et soumet les frames. Une compilation CPU ne demande ni Vulkan ni Slang. CyDoc 0.2.0 fournit ce lecteur bilingue hors ligne ; sa version est indépendante de CyNPG et CyNNL.

## Exemple d’éclairage indirect {#image}

Le comparatif montre les surfaces réceptrices d’une pièce sombre reliée à une pièce éclairée par une ouverture étroite. Les deux images à faible nombre d’échantillons utilisent quatre échantillons par pixel. La référence en utilise 1024. L’affichage est tonemappé ; l’erreur numérique est évaluée en RGB linéaire.

```image
{"id":"door-comparison","src":"assets/screenshots/door-comparison-fr.png","alt":"Référence, échantillonnage BSDF et guidage neuronal dans la scène de porte indirecte","controls":"minimal"}
```

Consultez les [licences](doc:licensing#license) avant de redistribuer la bibliothèque ou le lecteur.
