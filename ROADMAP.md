# Feuille de route de Loom AI

**26 décembre 2026.** Les étapes ci-dessous ont un critère de passage plutôt qu’une date de livraison. [Résultats et protocoles](docs/ETAT-DU-PROJET.md).

| Chantier | Point de départ vérifié ou rapporté | Prochaine vérification |
| --- | --- | --- |
| **Nérial : communication FR** | RAW r4 et Dialogue r3+ : 0/32 chacun sur le lot distinct ; le panel de 40 cas reste séparé. 63 cibles TRAIN distinctes (44 familles), 14 cibles DEV (12 familles), aucun échange DEV multi-tour qualifié. | Avant un nouvel essai : 50 cibles TRAIN distinctes, 20 réponses et 20 familles DEV indépendantes, ≥1 suivi DEV véritable ; part tourisme ≤ 40 %. Cible 26/32 sur ce panel, sans date de réussite promise. |
| **Nérial : exécution locale** | Opti24 CPU Linux FP32 : pic à 512 tokens 211,76 → 182,71 Mio ; 142/142 décisions identiques sur cas testés. XPU non retenu (latence plus élevée). Q4 accéléré dépasse +90 % de débit sur une charge mais modifie les sorties ; natif FP32 économise environ 8 % de RAM. Tuiles16 : −32 % RAM et +64,6 à +69,5 % débit de réponse sur contrôles Linux, avec parité limitée. Frontal natif : −37,2 % de RAM et +94 % sur une série distincte ; 2/648 sorties divergent sur QA élargie. [Détails](docs/benchmarks/2026-12-24-nerial-eco-qa.md). | Conserver Opti24 ; vérifier la qualité des variantes et reproduire CPU sur Windows, à charge identique ; mesurer RAM, temps CPU, VRAM séparément. |
| **Nérial local 9B** | V4 : deux suivis accélérés avec cache ; mêmes poids et même contexte. GPU variable, pas de nouveau profil validé. | Évaluer les performances de bout en bout, mémoire et qualité sur les mêmes tests, en interne. Objectifs −90 % mémoire / +90 % performance non démontrés. |
| **Loom Studio** | Le clone public compile l’interface 0.6 sans les poids. La distribution privée de test utilisait Dialogue B, pas le candidat de 29,8 M. | Ne changer de modèle qu’après vérification sur poste, progrès conversationnel démontré et examen des droits de distribution. |
| **Pilote PDF (Qwen)** | Banc et six exemples publics ; résultat privé rapporté 13/30, dont une fausse citation. | Améliorer la recherche et la vérification des pages. Une version figée doit passer le [seuil documentaire](docs/PILOTE-DOCUMENTAIRE.md) sur un jeu indépendant. |

## Outils disponibles pour les expériences

- **Nérial Phase 1** : trois configurations, tests de sauvegarde/reprise et comparaison hors ligne de tâches. La [CI CPU](.github/workflows/ci.yml) teste Nérial et Micro. Le [manifeste](nerial/checkpoints.json) décrit une initialisation Sanity au pas zéro, pas une release publiée.
- **Loom Micro** : la [release v0.1.0](https://github.com/Loom-Inc/Loom-AI/releases/tag/v0.1.0) donne accès au code historique ; les poids et le tokenizer nécessitent un accès autorisé à Loom Models. Les [mesures GPU](docs/BENCHMARKS.md) comparent son MoE à des références denses ; explorer d’autres accélérateurs reste un travail distinct.
- **Avant un entraînement plus grand** : vérifier les droits et la provenance des données, séparer les documents de développement et de test, fixer le budget et comparer une référence dense avant d’adopter un mécanisme plus coûteux.

## Chantiers envisagés après validation du socle

- **Veydr** : programmation et correction de code ; établir des tests fonctionnels indépendants.
- **Sileor** : logique et vérification.
- **Avelune** : rédaction et création.
- **Istrane** : compréhension visuelle.
- **Mérive** : efficacité sur petits appareils.

Noms et spécialisations sont des orientations de recherche, pas des modèles publiés. Pas de nouveau chantier de poids tant que les résultats et les données de la priorité Nérial ne justifient pas la suite.

## Ambition initiale

Routage par tâche, gestion du budget mémoire sur davantage d’appareils et backends mobiles ou web sont des **pistes**, pas des fonctions garanties. La [vision d’origine](docs/VISION-INITIALE.md) explique le projet ; la feuille de route historique archivée conserve les hypothèses initiales. Le code historique publié reste sous [licence MIT](LICENSE). Les nouveaux développements sont privés.
