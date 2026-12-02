---
id: sampling
title: Échantillonnage et PDF
description: Utiliser les lobes sphériques normalisés et la densité génératrice complète.
section: Manuel
order: 6
parent: overview
sourceRevision: 1
---

## Mélanges sphériques {#lobes}

Chaque lobe contient une direction moyenne unitaire, une concentration et un poids de mélange positif ou nul. Le réseau émet des valeurs entrelacées `[z,vx,vy,vz,s]`. Softmax normalise les poids ; une normalisation protégée produit les directions ; softplus et clamp donnent les concentrations jusqu’à 500.

Pour une direction unitaire wi et une concentration k :

```text
p(wi) = k / (2*pi*(1-exp(-2*k))) * exp(k*(dot(mu,wi)-1))
```

La branche uniforme vaut exactement `1/(4*pi)`. Son seuil brut décodé est partagé entre CPU et Slang afin d’aligner le comportement à la coupure. Une direction brute nulle utilise +Z. Un mélange inféré non fini utilise un repli uniforme. L’échantillonnage utilise une CDF inverse stable et une base orthonormée ; la PDF du mélange somme tous les lobes.

## MIS défensif à un échantillon {#mis}

```text
qMix(wi) = (1-alpha)*qBsdf(wi) + alpha*qGuide(wi)
```

Choisissez le guide avec probabilité alpha, sinon le BSDF, puis évaluez qMix complet dans la direction renvoyée. Divisez le throughput de rendu par qMix. Ne divisez jamais par la seule PDF du lobe ou de la stratégie sélectionnée.

- Gardez alpha dans [0.25,0.75].
- Utilisez une paire échantillonnage/PDF analytique BSDF cohérente.
- Ne rejetez, retournez ou rééchantillonnez pas une direction guidée sous la surface ; sa contribution BSDF est nulle.
- Ne bornez pas la PDF de l’estimateur ni le throughput de rendu.
- Traitez les événements BSDF delta avec leur masse discrète hors de cette API à densités continues.
- Figez la proposition d’un lot pendant la collecte, puis entraînez.

Avec ce contrat, l’espérance est conservée pour tout guide valide, même non entraîné. Le guidage modifie la variance et non l’intégrale cible.

## Fonctions mathématiques CPU {#api}

Incluez `<cynpg/core/math.hpp>`. Les fonctions publiques comprennent `decodeVmf`, `vmfPdf`, `sampleVmf`, `cynpgSampleVmfMixture`, `cynpgEvalVmfMixturePdf`, `cynpgSampleGuidedMis` et `computeKlGradient`. Elles attendent des directions unitaires et des mélanges décodés valides. Les sessions valident les enregistrements d’entrée de niveau supérieur.
