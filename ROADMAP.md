# Feuille de route de Loom AI

**23 décembre 2026.** Les étapes ci-dessous ont un critère de passage plutôt qu’une date de livraison. [Résultats et protocoles](docs/ETAT-DU-PROJET.md).

| Chantier | Point de départ vérifié ou rapporté | Prochaine vérification |
| --- | --- | --- |
| **Nérial : conversation** | RAW r3, RAW r4 et Dialogue r3 : chacun 0/40 sur le même panel. Aucun remplaçant pour le modèle de test de Studio. | Séparer entraînement, développement et évaluation ; figer un nouveau candidat, puis mesurer les réponses et le rappel sur des situations non utilisées pour le choisir. |
| **Nérial : exécution locale** | Gain de mémoire mesuré en FP32 sur CPU Linux ; le paquet Lite n’a pas été exécuté sous Windows. | Sur un poste Windows, comparer le moteur précédent et Lite à poids et décodage identiques. Mesurer le pic de tout le processus et vérifier les décisions de génération. |
| **Loom Studio** | Le clone public compile l’interface 0.6 sans les poids. La distribution privée de test utilisait Dialogue B, pas le candidat de 29,8 M. | Ne changer de modèle qu’après vérification sur poste, progrès conversationnel démontré et examen des droits de distribution. |
| **Pilote PDF (Qwen)** | Banc et six exemples publics ; résultat privé rapporté 13/30, dont une fausse citation. | Améliorer la recherche et la vérification des pages. Une version figée doit passer le [seuil documentaire](docs/PILOTE-DOCUMENTAIRE.md) sur un jeu indépendant. |

## Outils disponibles pour les expériences

- **Nérial Phase 1** : trois configurations, tests de sauvegarde/reprise et comparaison hors ligne de tâches. La [CI CPU](.github/workflows/ci.yml) teste Nérial et Micro. Le [manifeste](nerial/checkpoints.json) décrit une initialisation Sanity au pas zéro, pas une release publiée.
- **Loom Micro** : la [release v0.1.0](https://github.com/Axis968/Loom-AI/releases/tag/v0.1.0) donne accès au prototype historique. Les [mesures GPU](docs/BENCHMARKS.md) comparent son MoE à des références denses ; explorer d’autres accélérateurs reste un travail distinct.
- **Avant un entraînement plus grand** : vérifier les droits et la provenance des données, séparer les documents de développement et de test, fixer le budget et comparer une référence dense avant d’adopter un mécanisme plus coûteux.

## Ambition initiale

Routage par tâche, gestion du budget mémoire sur davantage d’appareils et backends mobiles ou web sont des **pistes**, pas des fonctions garanties. La [vision d’origine](docs/VISION-INITIALE.md) explique le projet ; la [feuille de route historique](https://github.com/Axis968/Loom-AI/blob/b479373bfc0a7a88c4421464e323c515664494a0/ROADMAP.md) conserve les hypothèses initiales. Le code publié est sous [licence MIT](LICENSE).
