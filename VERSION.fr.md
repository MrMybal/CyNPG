# CyNPG 0.1.0

Distribution des sources. Aucun statut stable, alpha ou bêta n’a été établi.

## Fonctionnalités incluses

- Guidage CPU C++20 avec mélanges vMF sphériques et MIS défensif à un échantillon.
- Entraînement par pseudo-cibles KL pondérées avec Adam et EMA CyNNL.
- Enregistrement Vulkan 1.3 direct/indirect sans possession du périphérique et Slang FP16 inline zéro-copie.
- Presets Lite, Balanced et Ultra, capacités distinctes pour inférence et entraînement.
- Scène indirecte à deux pièces, ouverture mobile, exports PPM et timestamps GPU.
- Manuel hors ligne anglais/français généré avec CyDoc 0.2.0.

## Dépendances et limites

La dépendance neuronale est CyNNL v0.2 ; sa version est indépendante de CyNPG 0.1.0.
Le chemin CoopVec de CyNNL accepte au plus 16 sorties, contre 32/48 après padding
pour CyNPG. Les demandes se replient sur CoopMat ou FP16. Inspectez le backend actif.

Le FP16 inline universel consomme beaucoup de registres/pile par rayon. Les fortes
charges d’un GPU intégré peuvent dépasser le budget temps réel. Les presets actuels
guident la radiance ; la rugosité reste réservée. Un entraînement indirect de compte
nul fait avancer Adam/EMA CyNNL.

Windows x64 est la plateforme exercée localement. La CI fournit des jobs Linux
CPU/Lavapipe ; ARM64 demande une validation sur cible. Aucun binaire n’est distribué.

[Suivi des problèmes](https://github.com/MrMybal/CyNPG/issues) ·
[Manuel](Documentation/Documentation.html#/fr/overview)
