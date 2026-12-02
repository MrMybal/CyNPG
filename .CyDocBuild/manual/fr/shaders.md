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

`VkNpgSession::inlineBuffers(true)` renvoie cinq BufferSlice courantes : descriptions d’encodage, niveaux de grille, table FP16, descriptions de couches et poids MLP FP16. Liez-les directement aux StructuredBuffer/ByteAddressBuffer correspondants. Les métadonnées donnent inputDim, encodedDim, sliceCount, numLayers et lobeCount. Aucune copie des poids n’est requise.

Préparez un tableau float de `CYNNL_MAX_HIDDEN` éléments. Placez la position normalisée/bornée aux indices 0–2. Pour les presets à six entrées, placez la normale unitaire aux indices 3–5. Appelez ensuite :

```hlsl
// Les ressources et métadonnées sont fournies par l'hôte.
CynpgMixture guide = cynpgQueryInlineFp16(
    inputVector, sliceCount, encodedDim, numLayers, lobeCount, kappaMax,
    slices, levels, encodingHalf, layers, weightsHalf);
CynpgCosineBsdf bsdf;
bsdf.normal = normal;
CynpgDirectionSample sample =
    cynpgSampleGuidedMis(guide, bsdf, alpha, rng);
```

Cet extrait représente l’opération de shading ; l’hôte déclare les liaisons de ressources et initialise le tableau d’entrée ainsi que l’état RNG uint.

## Fonctions publiques d’échantillonnage {#sampling}

Utilisez `cynpgSampleVmfMixture` pour échantillonner le guide, `cynpgEvalVmfMixturePdf` pour évaluer sa densité complète, ou `cynpgSampleGuidedMis<T : ICynpgBsdf>` pour un BSDF analytique continu. Un BSDF personnalisé implémente `sample(inout uint rng)` et `pdf(float3 direction)`.

Gardez les tampons EMA figés pendant leur lecture par les shaders. Entraînement et destruction doivent attendre la fin de ces accès.

## Choix du backend {#backends}

L’évaluation inline est la référence FP16 universelle. L’inférence par lots délègue le choix à CyNNL et active toujours la fusion encodage+MLP. Inspectez le backend réellement actif.

L’implémentation publique CoopVec de CyNNL v0.2 est limitée à 16 sorties. CyNPG en demande 32/48 après padding ; une demande CoopVec se replie donc sur CoopMat ou FP16. L’évaluation inline à chaque rebond consomme aussi beaucoup de registres/pile. Préférez les requêtes wavefront par lots si ce coût dépasse votre budget de frame.
