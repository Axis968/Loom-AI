# Journal des versions

## 23 décembre 2026 : mise à jour documentaire, pas une release

- Publication de résultats agrégés distincts : évaluation des trois candidats Nérial sur 40 cas et comparaison des moteurs CPU Linux V1/V2/Lite. Voir [le bilan chiffré](docs/ETAT-DU-PROJET.md).
- La seule release publique vérifiée à cette date est [Loom Micro v0.1.0](https://github.com/Axis968/Loom-AI/releases/tag/v0.1.0). Aucun nouveau modèle ni exécutable Studio n’est distribué par cette mise à jour.

## Nérial Phase 1 — candidate nerial-phase1-v1

- Ajout des configurations Sanity, Validation et Base, des tests CPU et du manifeste de l'initialisation.
- Ajout du Loom Distributed Engine v0 pour exécuter des tâches locales et comparer les rapports hors ligne.
- Vérification du commit propre et des empreintes. Workflow CPU séparé pour Micro et Nérial.
- Le ZIP pilote hors Git reste un historique local. Les tests publics fonctionnent depuis les sources, sans ce ZIP. Le manifeste ne constitue pas une release ; le téléchargement de l’initialisation nécessiterait une publication séparée.
- Aucun préentraînement complet ni entraînement synchronisé entre GPU.

## LOOM Micro v0.1

Prototype MoE intégré via la PR #1. Voir les [résultats historiques](docs/BENCHMARKS.md).
