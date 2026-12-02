---
id: training
title: Entraînement online
description: Collecter les observations des rayons et mettre à jour avec Adam et EMA CyNNL.
section: Manuel
order: 7
parent: sampling
sourceRevision: 1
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

## KL pondérée et pseudo-cibles {#objective}

Le poids d’observation est une luminance divisée par sa PDF génératrice, puis bornée. La perte est `-w*log(qGuide+epsilon)`. Responsabilités et gradients analytiques utilisent log-sum-exp stable. Normalisation des directions, transformations de concentration et gardes sont différentiées de façon cohérente.

La dérivée L2 de CyNNL vaut `2*(prediction-target)/(N*D)`, D incluant les sorties paddées. CyNPG écrit donc :

```text
target = prediction - (D/2)*clippedKlGradient
```

Le gradient réseau obtenu est le gradient KL moyen du lot. Les cibles des sorties paddées valent leurs prédictions. Le CPU utilise les prédictions des poids maîtres FP32 ; le GPU réutilise les shaders forward d’entraînement CyNNL, y compris les arrondis d’activation CoopMat.

## Mettre à jour et inspecter {#update}

Adam et EMA appartiennent à CyNNL ; CyNPG ne réimplémente ni optimiseur ni réseau. `TrainStats` fournit KL moyenne avant mise à jour, poids moyen et pseudo-L2. La pseudo-L2 est une quantité d’adaptation, pas l’objectif directionnel lui-même.

Séparez capacités d’entraînement et d’inférence. Bornez uniquement les poids/gradients d’apprentissage, jamais l’estimateur de rendu. L’EMA convient aux requêtes de rendu ; l’entraînement construit ses cibles à partir des prédictions maîtres.
