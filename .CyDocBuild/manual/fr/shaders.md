---
id: shaders
title: Slang inline
description: Lier les tampons EMA courants et échantillonner dans un shader.
section: Manuel
order: 5
parent: vulkan
sourceRevision: 1
---

## Importer et lier {#inline}

Passez `shaders/public` de CyNPG et le dossier public de shaders CyNNL à `slangc -I`.

```hlsl
import cynpg;
import cynnl;
```

`VkNpgSession::inlineBindings(true)` renvoie le contrat inline de CyNNL 0.3 : un buffer `CynnlInlineEvalDesc` (dimensions, pas par réseau, paramètres d’activation) suivi de cinq BufferSlice courantes dans l’ordre `InlinePath::Fp16` : descriptions d’encodage, niveaux de grille, table FP16, descriptions de couches et poids MLP FP16. Liez le descripteur en `StructuredBuffer<CynnlInlineEvalDesc>` (ou `ConstantBuffer`) et les autres aux StructuredBuffer/ByteAddressBuffer correspondants. `lobeCount`, `kappaMax` et les bornes de scène `bounds` (`NpgConfig::bounds`) sont aussi fournis. Aucune copie des poids n’est requise.

`cynpgEncodeInlineInput` construit l’entrée du réseau exactement comme le chemin batché (`encodeQuery`) : position normalisée par les bornes et bornée (une composante non finie devient 0,5), puis normale unitaire pour les presets à six entrées. Appelez ensuite :

```hlsl
// Les ressources et métadonnées sont fournies par l'hôte.
float inputVector[CYNNL_MAX_HIDDEN];
cynpgEncodeInlineInput(desc[0], boundsLower, boundsUpper, position, normal, inputVector);
CynpgMixture guide = cynpgQueryInlineFp16(
    desc[0], lobeCount, kappaMax, inputVector,
    slices, levels, encodingHalf, layers, weightsHalf);
CynpgCosineBsdf bsdf;
bsdf.normal = normal;
CynpgDirectionSample sample =
    cynpgSampleGuidedMis(guide, bsdf, alpha, rng);
```

Cet extrait représente l’opération de shading ; l’hôte déclare les liaisons de ressources et initialise le tableau d’entrée ainsi que l’état RNG uint.

## Fonctions publiques d’échantillonnage {#sampling}

Utilisez `cynpgSampleVmfMixture` pour échantillonner le guide, `cynpgEvalVmfMixturePdf` pour évaluer sa densité complète, ou `cynpgSampleGuidedMis<T : ICynpgBsdf>` pour un BSDF analytique continu. Un BSDF personnalisé implémente `sample(inout uint rng)` et `pdf(float3 direction)` ; `sample` doit renvoyer `pdf(direction)` dans son champ `pdf`, car `cynpgSampleGuidedMis` réutilise la densité de la technique qui a tiré l’échantillon et n’évalue que l’autre.

Les lobes décodés mettent en cache leur normalisation vMF dans `reserved0` (`cynpgVmfNormalization`) : évaluer un mélange coûte un `exp` par lobe. Un lobe avec `reserved0 = 0` est normalisé à la volée : remettez-le à 0 après avoir modifié `concentration`. Initialisez les flux RNG par pixel avec `cynpgStreamSeed(pixel, frameSeed)` (identique à `Rng::streamSeed` en C++) plutôt qu’avec une combinaison linéaire.

Gardez les tampons EMA figés pendant leur lecture par les shaders. Entraînement et destruction doivent attendre la fin de ces accès. Après un pas d’entraînement, posez une barrière écriture COMPUTE_SHADER → lecture de votre étage avant la passe inline (la session se termine par une barrière calcul → calcul).

## Choix du backend {#backends}

L’évaluation inline est la référence FP16 universelle. L’inférence par lots délègue le choix à CyNNL et active toujours la fusion encodage+MLP. Inspectez le backend réellement actif.

Depuis CyNNL 0.3, l’inférence CoopVec accepte jusqu’à 64 sorties : les 32/48 sorties de CyNPG peuvent utiliser CoopVec si le matériel le permet. L’évaluation inline à chaque rebond consomme aussi beaucoup de registres/pile. Préférez les requêtes wavefront par lots si ce coût dépasse votre budget de frame.
