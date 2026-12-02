---
id: configuration
title: Configurer le guidage
description: Choisir le réseau, les capacités et les paramètres de l’estimateur.
section: Manuel
order: 2
parent: overview
sourceRevision: 1
---

## Presets {#presets}

| Preset | Encodage | MLP caché | Lobes | Sorties brutes / paddées |
|---|---|---|---|---|
| Lite | HashGrid 6×2, 2^13 ; TriangleWave en option | 2×32 | 4 | 20 / 32 |
| Balanced | HashGrid 8×2, 2^14 + SH2 | 2×64 | 4 | 20 / 32 |
| Ultra | HashGrid 10×2, 2^15 + SH2 | 3×64 | 8 | 40 / 48 |

CyNNL aligne la sortie du CompositeEncoding sur 16. La dernière activation MLP est None. Tous les presets guident la radiance ; la rugosité reste une métadonnée réservée et n’est pas encodée. `liteTriangleWave=true` sélectionne l’encodage analytique alternatif de Lite.

## Bornes et échantillons {#bounds}

Définissez `NpgConfig::bounds` avec des bornes monde finies et non dégénérées. Les requêtes contiennent position monde, normale et rugosité. Les positions sont normalisées puis bornées dans [0,1] ; Balanced/Ultra normalisent aussi la normale avant SH2. Conservez les mêmes bornes pour l’entraînement et l’inférence.

## Capacités {#capacity}

`maxInferBatchSize` vaut 1 048 576 par défaut et `maxTrainBatchSize` vaut 16 384. Les deux doivent être positives et l’entraînement ne peut dépasser l’inférence. Une allocation d’entrée GPU doit couvrir le maximum déclaré, même avec compteur indirect.

Une requête occupe 32 octets et un échantillon d’entraînement 64. La sortie GPU est un tableau plat de `count*lobeCount` lobes de 32 octets, ordonné par échantillon. Elle diffère de la structure CPU `VmfMixture`. Vérifiez limites de stockage/dispatch et mémoire disponible en choisissant les capacités.

## Réglages d’apprentissage {#controls}

Valeurs par défaut : `alpha=.5`, `kappaMax=500`, `gradientClip=100`, `maxTrainingWeight=100`, `learningRate=.01`, `emaDecay=.9`, `initialKappa=16`, `seed=42`.

Alpha reste dans [0.25,0.75]. Les clamps d’entraînement modifient la proposition apprise ; ils ne doivent jamais borner le throughput de rendu. Lisez le [contrat d’échantillonnage](doc:sampling#mis) avant de changer l’estimateur.
