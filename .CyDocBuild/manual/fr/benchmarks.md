---
id: benchmarks
title: Scène de porte et benchmark
description: Lancer la scène indirecte et interpréter les images et temps GPU.
section: Manuel
order: 8
parent: overview
sourceRevision: 1
---

## Lancer la scène {#run}

`cynpg-bench` trace deux pièces analytiques séparées par une ouverture étroite. Une source unilatérale éclaire l’intérieur de la pièce lumineuse ; la lumière parvient à la pièce sombre après réflexion. La caméra observe les surfaces réceptrices. L’ouverture se déplace après la frame 30.

```sh
cynpg-bench --size 64 --gt-spp 1024 --frames 45 --dump-images output/cpu
cynpg-bench --vulkan --size 256 --gt-spp 1024 --frames 45 --alpha .75 --train-batch 32768 --train-steps 2 --dump-images output/gpu
```

La seconde commande utilise Balanced et un entraînement renforcé. Définissez `CYNPG_VK_DEVICE=NVIDIA` ou `AMD` pour choisir le périphérique par son nom. Par défaut, le guidage de la première surface utilise des lots. `--all-bounces` ajoute le FP16 inline courant aux rebonds suivants, avec un coût important par rayon. `--analytic-light` sélectionne une source ponctuelle à NEE déterministe.

## Images produites {#images}

Les exports comprennent `gt.ppm`, `bsdf_4spp.ppm`, `guided_4spp_f30.ppm`, `guided_dynamic_f45.ppm` et `lobe_direction_viz.ppm`. Vulkan écrit aussi une référence dynamique, des métriques par frame et la configuration exacte. L’erreur est calculée en RGB linéaire avant le tonemapping d’affichage.

```gallery
{"id":"door-images","controls":"minimal","items":[{"type":"image","src":"assets/screenshots/reference.png","alt":"Référence indépendante à 1024 échantillons par pixel"},{"type":"image","src":"assets/screenshots/bsdf.png","alt":"Échantillonnage BSDF à quatre échantillons par pixel"},{"type":"image","src":"assets/screenshots/guided.png","alt":"CyNPG à quatre échantillons par pixel après entraînement online"}]}
```

## Charge chronométrée {#timings}

```sh
cynpg-bench --vulkan --throughput --train-batch 16384 --train-steps 1 --dump-images output/timing
cynpg-bench --vulkan --throughput --sample-count 65536
```

La charge complète couvre Lite/Balanced/Ultra en 1080p et 1440p. Elle donne la médiane de sept mesures de timestamps GPU après préchauffage. Les colonnes distinguent backend demandé et actif ; CoopVec se replie actuellement sur CoopMat ou FP16. Le budget de frame dépend du matériel et de la taille des allocations ; les fortes charges d’un GPU intégré peuvent dépasser le temps réel.
