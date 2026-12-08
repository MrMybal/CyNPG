---
id: shaders
title: Slang inline
description: Évaluer le guide dans un shader, par tampons liés ou par une seule adresse de périphérique.
section: Manuel
order: 5
parent: vulkan
sourceRevision: 2
---

## Importer et lier {#inline}

Passez `shaders/public` de CyNPG et le dossier public de shaders CyNNL à `slangc -I`. Les modules compilent avec les options de Cyveyl (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`) et ne déclarent aucune liaison globale.

```hlsl
import cynnl;
#if defined(MY_COOPVEC_VARIANT)    // compilé avec -capability spvCooperativeVectorNV
import cynpg_coopvec;              // mêmes fonctions, vecteurs coopératifs quand c'est prêt
#else
import cynpg;
#endif
```

`cynpg` et `cynpg_coopvec` exposent les mêmes fonctions : un shader de l’hôte compilé deux fois ne change rien d’autre. `cynpg_coopvec` évalue avec des vecteurs coopératifs quand l’inférence par lots du réseau tourne en CoopVec (`InlineBindings::coopVecReady`, `CYNNL_INLINE_FLAG_COOPVEC_READY`), et par le chemin FP16 sinon.

### Par tampons liés

`VkNpgSession::inlineBindings(true)` renvoie le réseau EMA courant : le buffer `CynnlInlineEvalDesc`, les huit tampons de `CynnlInlineBuffers` de CyNNL (`buffers()` : descriptions d’encodage, niveaux de grille, table FP16, descriptions de couches, poids MLP FP16, couches, poids et biais CoopVec), `lobeCount`, `kappaMax` et les bornes de scène `bounds`. Toutes les tranches sont valides (un petit tampon remplace celui que le réseau n’a pas) : liez-les toutes. Aucune copie des poids n’est requise.

```hlsl
float inputVector[CYNNL_MAX_HIDDEN];
cynpgEncodeInlineInput(desc[0], boundsLower, boundsUpper, position, normal, inputVector);
CynnlInlineBuffers net;            // les ressources liées par l'hôte
net.encodingSlices = slices; net.gridLevels = levels; net.encodingParamsFp16 = encodingHalf;
net.mlpLayers = layers; net.mlpFp16 = weightsHalf;
net.coopLayers = coopLayers; net.coopWeights = coopWeights; net.coopBiases = coopBiases;
CynpgMixture guide = cynpgQueryInline(desc[0], lobeCount, kappaMax, inputVector, net);
```

`cynpgEncodeInlineInput` construit l’entrée du réseau exactement comme le chemin batché (`encodeQuery`) : position normalisée par les bornes et bornée (une composante non finie devient 0,5), puis normale unitaire pour les presets à six entrées. `cynpgQueryInlineFp16` (les cinq tampons FP16 de `all()`) reste depuis 0.1.

### Par une seule adresse de périphérique

Avec `VkNpgCreateInfo::deviceAddressBuffers` (demande `bufferDeviceAddress` et `shaderInt64`), la session écrit un `InlineGuide` par jeu de poids (256 octets : descripteur, bornes, nombre de lobes, kappaMax et adresses du réseau) et `inlineGuideAddress()` en donne l’adresse : un shader qui ne reçoit qu’une adresse (le `PathHookContext::hostData` de Cyveyl) n’a besoin de rien d’autre. `inlineGuide()` renvoie le même bloc pour un hôte qui le range dans son propre tampon.

```hlsl
CynpgInlineGuide g = cynpgLoadInlineGuide(hostData);
CynpgMixture guide = cynpgGuideInline(g, position, normal);
CynpgCosineBsdf bsdf;
bsdf.normal = normal;
CynpgDirectionSample sample = cynpgSampleGuidedMis(guide, bsdf, alpha, rng);
```

Les positions sont dans le repère et les unités de `NpgConfig::bounds` (le repère monde stable de l’hôte), les normales sont des vecteurs monde unitaires.

## Fonctions publiques d’échantillonnage {#sampling}

Utilisez `cynpgSampleVmfMixture` pour échantillonner le guide, `cynpgEvalVmfMixturePdf` pour évaluer sa densité complète, ou `cynpgSampleGuidedMis<T : ICynpgBsdf>` pour un BSDF analytique continu. Un BSDF personnalisé implémente `sample(inout uint rng)` et `pdf(float3 direction)` ; `sample` doit renvoyer `pdf(direction)` dans son champ `pdf`, car `cynpgSampleGuidedMis` réutilise la densité de la technique qui a tiré l’échantillon et n’évalue que l’autre.

Les lobes décodés mettent en cache leur normalisation vMF dans `reserved0` (`cynpgVmfNormalization`) : évaluer un mélange coûte un `exp` par lobe. Un lobe avec `reserved0 = 0` est normalisé à la volée : remettez-le à 0 après avoir modifié `concentration`. Initialisez les flux RNG par pixel avec `cynpgStreamSeed(pixel, frameSeed)` (identique à `Rng::streamSeed` en C++) plutôt qu’avec une combinaison linéaire.

Gardez les tampons EMA figés pendant leur lecture par les shaders. Entraînement et destruction doivent attendre la fin de ces accès. Après un pas d’entraînement, posez une barrière écriture COMPUTE_SHADER → lecture de votre étage avant la passe inline (la session se termine par une barrière calcul → calcul).

## Choix du backend {#backends}

L’évaluation inline suit le chemin FP16 (`cynpg`) ou, dans `cynpg_coopvec`, le chemin CoopVec quand le réseau tourne en CoopVec. L’inférence par lots délègue le choix à CyNNL et active toujours la fusion encodage+MLP. Inspectez le backend réellement actif.

L’inférence CoopVec accepte jusqu’à 64 sorties : les 32/48 sorties de CyNPG peuvent utiliser CoopVec si le matériel le permet. Un shader qui importe `cynpg_coopvec` pèse environ 7 Mo de SPIR-V (l’évaluateur de CyNNL pour chaque largeur) : sans cache, le pilote met plusieurs minutes à le compiler ; gardez un cache de pipelines et créez ces pipelines pendant le chargement. L’évaluation inline à chaque rebond consomme aussi beaucoup de registres/pile. Préférez les requêtes wavefront par lots si ce coût dépasse votre budget de frame.
