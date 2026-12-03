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

`VkNpgSession::inlineBindings(true)` renvoie le contrat inline de CyNNL 0.3 : un buffer `CynnlInlineEvalDesc` (dimensions, pas par réseau, paramètres d’activation) suivi de cinq BufferSlice courantes dans l’ordre `InlinePath::Fp16` : descriptions d’encodage, niveaux de grille, table FP16, descriptions de couches et poids MLP FP16. Liez le descripteur en `StructuredBuffer<CynnlInlineEvalDesc>` (ou `ConstantBuffer`) et les autres aux StructuredBuffer/ByteAddressBuffer correspondants. `lobeCount` et `kappaMax` sont aussi fournis. Aucune copie des poids n’est requise.

Préparez un tableau float de `CYNNL_MAX_HIDDEN` éléments. Placez la position normalisée/bornée aux indices 0–2. Pour les presets à six entrées, placez la normale unitaire aux indices 3–5. Appelez ensuite :

```hlsl
// Les ressources et métadonnées sont fournies par l'hôte.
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

Utilisez `cynpgSampleVmfMixture` pour échantillonner le guide, `cynpgEvalVmfMixturePdf` pour évaluer sa densité complète, ou `cynpgSampleGuidedMis<T : ICynpgBsdf>` pour un BSDF analytique continu. Un BSDF personnalisé implémente `sample(inout uint rng)` et `pdf(float3 direction)`.

Gardez les tampons EMA figés pendant leur lecture par les shaders. Entraînement et destruction doivent attendre la fin de ces accès. Après un pas d’entraînement, posez une barrière écriture COMPUTE_SHADER → lecture de votre étage avant la passe inline (la session se termine par une barrière calcul → calcul).

## Choix du backend {#backends}

L’évaluation inline est la référence FP16 universelle. L’inférence par lots délègue le choix à CyNNL et active toujours la fusion encodage+MLP. Inspectez le backend réellement actif.

Depuis CyNNL 0.3, l’inférence CoopVec accepte jusqu’à 64 sorties : les 32/48 sorties de CyNPG peuvent utiliser CoopVec si le matériel le permet. L’évaluation inline à chaque rebond consomme aussi beaucoup de registres/pile. Préférez les requêtes wavefront par lots si ce coût dépasse votre budget de frame.
