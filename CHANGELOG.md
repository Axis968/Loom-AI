# Journal des versions

## 26 décembre 2026 : disponibilité et suivi documentaire

- La release Micro v0.1 contient désormais le code source et la documentation ; les poids FP32/INT4 et le tokenizer ont été transférés dans Loom Models, avec accès autorisé requis.
- La dernière console publique 9B reste Opti V4. Les essais suivants restent internes, sans modification de Studio ou des poids. [État du projet](docs/ETAT-DU-PROJET.md).
- Le dépôt reste public pour ses versions déjà publiées. Les nouveaux développements et poids restent privés ; les licences existantes ne sont pas modifiées.

## 26 décembre 2026 : console Nérial 9B Opti V4 (candidate)
- Deux lanceurs optionnels CPU et Vulkan, réutilisation de contexte hybride avec deux checkpoints, réinitialisation de session et 17 tests sans poids. Les deux lanceurs ont été testés sur Windows ; Studio d’origine inchangé.
- [Rapport et mesures du banc](docs/benchmarks/2026-12-26-nerial-9b-opti-v4.md) : 54 sorties sur six cas publics répétés, gains ciblés et compromis documentés. Aucune nouvelle quantification, aucun réentraînement et aucun poids redistribué.

## 24 décembre 2026 : bilan de recherche, sans nouvelle release
- [Essai RAW-r3 de prose](docs/benchmarks/2026-12-24-nerial-rawr3-prose.md) : 80 étapes exécutées, loss prose −4,3 %, 0/6 dialogue, candidat non promu. comm26 non modifié.
- [Suite natif, éco et QA étendue](docs/benchmarks/2026-12-24-nerial-eco-qa.md) : +94,0 % de débit sur une série, −37,2 % de RAM, contre-exemples de fidélité documentés ; aucun modèle public ni entraînement.

- [Tuiles16 et multi-conversations](docs/benchmarks/2026-12-24-nerial-tuiles16.md) : mesures CPU supplémentaires, même tokenizer, aucun nouvel entraînement.
- Ajout du [bilan compression et moteur natif](docs/benchmarks/2026-12-24-nerial-compression.md) ; seuil de corpus corrigé ; pas de promotion Q4, aucun nouvel entraînement ni poids distribués.
- Ajout des résultats Opti24 CPU, éco/veille et XPU séparés ; [mesures](docs/benchmarks/2026-12-24-nerial-opti24.md).
- Mise à jour du diagnostic dialogue et du seuil de corpus. Les poids, dialogues et tests réservés ne sont pas distribués.
- Navigation, feuille de route, rôles de contribution et instructions de reproduction revues. Correction des comparaisons Micro (entropie croisée vs perte auxiliaire).
- Tests publics du banc documentaire et de son contrat ajoutés à la CI.

## 23 décembre 2026 : mise à jour documentaire, pas une release

- Publication de résultats agrégés distincts : évaluation des trois candidats Nérial sur 40 cas et comparaison des moteurs CPU Linux V1/V2/Lite. Voir [le bilan chiffré](docs/ETAT-DU-PROJET.md).
- La seule release publique vérifiée à cette date est [Loom Micro v0.1.0](https://github.com/Loom-Inc/Loom-AI/releases/tag/v0.1.0). Aucun nouveau modèle ni exécutable Studio n’est distribué par cette mise à jour.

## Nérial Phase 1 — candidate nerial-phase1-v1

- Ajout des configurations Sanity, Validation et Base, des tests CPU et du manifeste de l'initialisation.
- Ajout du Loom Distributed Engine v0 pour exécuter des tâches locales et comparer les rapports hors ligne.
- Vérification du commit propre et des empreintes. Workflow CPU séparé pour Micro et Nérial.
- Le ZIP pilote hors Git reste un historique local. Les tests publics fonctionnent depuis les sources, sans ce ZIP. Le manifeste ne constitue pas une release ; le téléchargement de l’initialisation nécessiterait une publication séparée.
- Aucun préentraînement complet ni entraînement synchronisé entre GPU.

## LOOM Micro v0.1

Prototype MoE intégré via la PR #1. Voir les [résultats historiques](docs/BENCHMARKS.md).
