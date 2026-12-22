---
id: training
title: Entraînement online
description: Collecter les observations des rayons et mettre à jour avec Adam et EMA CyNNL.
section: Manuel
order: 7
parent: sampling
sourceRevision: 2
---

## Collecter les observations {#collect}

Conservez un `TrainingSample` pour une direction indirecte tracée :

| Champ | Signification |
|---|---|
| query | Position monde, normale unitaire et rugosité réservée |
| direction | Direction tracée unitaire |
| generatingPdf | PDF complète ayant réellement généré cette direction |
| incidentRadiance | Radiance incidente renvoyée en RGB linéaire |
| reserved | Zéro |

Ne remplacez pas la PDF d’un échantillon issu du mélange par celle du BSDF seul. Conservez la densité au moment de l’échantillonnage. À la fin des observations de la frame, passez le lot à `CpuNpgSession::trainStep` ou enregistrez la [passe d’entraînement Vulkan](doc:vulkan#record).

La radiance incidente peut provenir d’un cache tel que CyNRC. L’entraînement sur des données approximatives change la proposition. Terminer les chemins de rendu dans un cache approximatif constitue une décision de biais distincte pour l’estimateur de l’hôte.

## KL pondérée et gradient de sortie {#objective}

Le poids d’importance d’une observation est sa luminance divisée par sa PDF génératrice. Il est divisé par la moyenne glissante de ces poids, puis borné à `maxTrainingWeight` : multiplier la radiance par une constante ne change rien, donc des unités relatives, des unités physiques et n’importe quelle exposition entraînent le même guide. La moyenne part du premier lot, suit `trainingWeightDecay`, ignore les pas vides ou gelés, et repart de zéro après un chargement ou une remise à zéro. La perte est `-w*log(qGuide+epsilon)`. Responsabilités et gradients analytiques utilisent log-sum-exp stable. Normalisation des directions, transformations de concentration et gardes sont différentiées de façon cohérente.

Le réseau utilise `LossType::External` : CyNPG calcule lui-même dL/dSortie et le transmet à l’API d’entraînement en deux temps de CyNNL :

```text
dL/dSortie = clip(gradientKL) / N      (sorties paddées : 0)
```

Le gradient réseau obtenu est le gradient KL moyen du lot. La session CPU appelle `trainStepFromOutputGrad` avec `gradScale = 1/N` ; la session GPU enregistre `recordTrainForward`, la passe KL, puis `recordTrainBackward` avec `gradScale = 1`. Les deux utilisent les prédictions des poids maîtres en précision d’entraînement. Un échantillon dont la prédiction ou le gradient n’est pas fini ne contribue pas.

## Mettre à jour et inspecter {#update}

Adam et EMA appartiennent à CyNNL ; CyNPG ne réimplémente ni optimiseur ni réseau. `TrainStats` fournit KL moyenne avant mise à jour, poids moyen, nombre d’échantillons et `weightScale`, la moyenne glissante par laquelle les poids ont été divisés. Sur GPU, `VkNpgSession::weightMeanBuffer()` contient cette moyenne.

Séparez capacités d’entraînement et d’inférence. Bornez uniquement les poids/gradients d’apprentissage, jamais l’estimateur de rendu. L’EMA convient aux requêtes de rendu ; l’entraînement calcule son gradient à partir des prédictions maîtres.
