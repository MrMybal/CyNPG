---
id: cpu
title: Intégration CPU
description: Créer une session CPU, interroger le guide et échantillonner le mélange défensif.
section: Manuel
order: 3
parent: overview
sourceRevision: 1
---

## Créer et interroger {#query}

Incluez `<cynpg/core/session.hpp>` et liez `cynpg::core`. Vérifiez les Result/Status renvoyés par création, requêtes et entraînement. Les sessions réutilisent des zones de travail et ne sont pas thread-safe.

```cpp
#include <cynpg/core/session.hpp>
#include <iostream>

int main() {
    cynpg::NpgConfig cfg;
    auto created = cynpg::CpuNpgSession::create(cfg);
    if (!created) return 1;
    auto session = std::move(created).value();
    cynpg::GuideQuery query{{0,1,0},0,{0,1,0},1};
    cynpg::VmfMixture guide;
    if (!session.queryGuide({&query,1},{&guide,1})) return 1;
    cynpg::Rng rng(123);
    auto sample = cynpg::cynpgSampleGuidedMis(
        guide,
        [&](cynpg::Rng& r) {
            return cynpg::sampleCosineHemisphere(query.normal,r);
        },
        [&](cynpg::Vec3 wi) {
            return cynpg::cosineHemispherePdf(query.normal,wi);
        }, cfg.alpha, rng);
    std::cout << sample.pdf << '\n';
}
```

L’échantillon contient une direction unitaire, la PDF combinée qui l’a généré et un indicateur de stratégie. Tracez cette direction dans le moteur, évaluez la contribution BSDF et divisez par la PDF renvoyée.

## Opérations publiques de la session {#api}

| Opération | Entrées et résultat |
|---|---|
| `create(config)` | Valide la configuration et crée le réseau CyNNL |
| `queryGuide(queries, output, useEma=true)` | Spans de même taille ; écrit un mélange par requête |
| `trainStep(samples)` | Renvoie KL moyenne, poids moyen et nombre d’échantillons |
| `config()`, `network()` | Inspection en lecture seule de la configuration et de CyNNL |

Les fonctions libres signalent les erreurs de la même façon : `makeNetworkConfig(config)` renvoie un `Result<NetworkConfig>` et `encodeQuery(config, query, output)` un `Status`. Les fonctions mathématiques `decodeVmf`, `computeKlGradient` et `computeKlOutputGradient` ne lèvent `std::invalid_argument` qu’en cas de violation d’une précondition documentée (voir `math.hpp`) ; les sessions filtrent leurs entrées et ne les laissent jamais lever. `scene::render` utilise le pool de threads de CyNNL et produit la même image quel que soit le nombre de threads.

Les lots vides sont acceptés. Requêtes invalides, directions d’entraînement non unitaires et PDF génératrices non positives sont refusées. Le span de sortie doit correspondre exactement au nombre de requêtes et respecter la capacité. Consultez l’[entraînement](doc:training#collect) pour remplir les observations.
