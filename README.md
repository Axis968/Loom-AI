<p align="center"><img src="loom-studio/assets/icon.png" width="96" height="96" alt="Logo Loom"></p>

# Loom AI

**Intelligence, reimagined.** Un projet indépendant de recherche sur les modèles de langage et leur exécution locale. Notre ambition est de rendre l'IA plus accessible sur les ordinateurs personnels, avec des modèles propres et des outils mesurables.

[Débuter avec Micro](docs/LOOM-MICRO-V0.1.md) · [État du projet](docs/ETAT-DU-PROJET.md) · [Roadmap](ROADMAP.md) · [Contribuer](CONTRIBUTING.md)

## Projets

| Projet | Disponibilité | Démarrer |
| --- | --- | --- |
| **Loom Micro v0.1** | Prototype de complétion MoE, 73,44 M paramètres. Deux experts sur huit par token et par couche. Code historique public ; poids et tokenizer transférés dans Loom Models (accès privé). | [Guide](docs/LOOM-MICRO-V0.1.md) · [Release](https://github.com/Loom-Inc/Loom-AI/releases/tag/v0.1.0) |
| **Nérial local 1B et 9B** | Adaptation de LiquidAI et chat Qwen3.5-9B via llama.cpp. Sources Windows, poids à télécharger séparément. Console 9B Opti V4 facultative, non intégrée à Studio. | [Installation et utilisation](Nerial-1B/LISEZ-MOI.md) · [Console Opti V4](LISEZ-MOI-NERIAL-9B-OPTI.md) |
| **Nérial 29,8 M** | Modèle expérimental, poids et tokenizer privés. Code Phase 1 et résultats de recherche distincts. | [État](docs/ETAT-DU-PROJET.md) · [Tests Phase 1](nerial/docs/WINDOWS.md) |
| **Loom Studio 9B et Loom Train 3.0** | Interface locale, profils conversation et code, entraînement du sélecteur d’exemples. | [Démarrer sur Windows](Loom-Train-3/README.md) |
| **Loom Studio 0.6** | Sources de l'interface Rust/Iced ; pas d'EXE ni de modèle inclus. Le build public ne génère pas de réponses. | [Compiler](loom-studio/BUILD.md) |
| **Pilote PDF** | Corpus fictif de 12 PDF, six exemples et banc public. Le pilote Qwen, distinct de Nérial, n'est pas validé. | [Démo](demo-documents/README.md) · [Seuils](docs/PILOTE-DOCUMENTAIRE.md) |

## Console 9B Opti V4 · 26 décembre 2026

Candidat expérimental : deux checkpoints de contexte, mêmes poids GGUF Q4_K_M et même fenêtre de 16 384 jetons. Sur deux suivis, environ 94 % des jetons de préfixe sont réutilisés ; en CPU Eco, les latences du premier jeton sur ces suivis baissent d’environ 93 % par rapport au CPU sans cache. La confirmation Vulkan ne montre pas de gain global de débit. L'objectif de −90 % de consommation totale et +90 % de performance de bout en bout sans régression de qualité n'est pas démontré. [Rapport Windows et données publiques](docs/benchmarks/2026-12-26-nerial-9b-opti-v4.md).

### Suivi interne — 26 décembre 2026

V4 demeure la dernière console 9B publique, facultative et distincte de Studio. À poids et contexte inchangés, les essais internes Windows ont montré des débits GPU très variables sur les exécutions exploratoires (moins de 1 à environ 35 jetons/s). Des passages rapides existent aussi avec la référence : aucun nouveau profil GPU n'est validé. Un prototype privé a réussi 25 tests simulés et un test réel de démarrage avec sélection du CPU après un contrôle GPU insuffisant ; cela ne valide pas toute la qualité ni la stabilité à long terme. Les évaluations complémentaires de qualité sont en cours. Aucun objectif global de −90 % de mémoire ou de +90 % de performance de bout en bout n'est démontré ; l'énergie n'a pas été mesurée. Aucun nouvel entraînement des poids ni gain d'intelligence 9B n'est annoncé. Le modèle 29,8 M de Loom AI est un chantier distinct. Le code existant reste accessible sous ses licences actuelles ; les nouveaux développements et poids restent privés.

## Derniers résultats de recherche 29,8 M · 24 décembre 2026

**Nérial reste expérimental.** RAW r4 et Dialogue r3+ : chacun 0/32 sur le panel récent. Les résultats du panel historique de 40 cas restent séparés. Aucune compétence conversationnelle fiable n'est démontrée.

**Opti24, moteur CPU :** le pic mémoire à 512 tokens passe de **211,76 à 182,71 Mio** (−13,7 %), quatre tours de **397,84 à 295,99 ms** (−25,6 %) et le temps CPU de 758,84 à 644,57 ms, sur Linux, trois threads et poids FP32 inchangés. 142/142 choix gloutons concordants sur les cas contrôlés. Le candidat XPU Windows économise de la VRAM mais ralentit légèrement, il n'est pas retenu.

**Essais suivants :** Q4 accéléré atteint 455,63 tokens/s contre 175,35 en FP32, avec 111,69 Mio contre 184,67 Mio sur un contrôle CPU Linux à trois threads. Mais seulement 2/8 sorties diagnostiques concordent : Q4 n'est pas retenu comme défaut. Le moteur natif FP32 réduit le pic de mémoire d'environ 8 % et conserve les sorties vérifiées. Aucun nouvel entraînement n'a été exécuté, faute de données DEV qualifiées suffisantes.

**Tuiles16 :** les essais à trois threads confirment +64,6 à +69,5 % de débit de réponse et environ −32 % de RAM active, avec 6/6 sorties concordantes mais toujours 0/6 correctes. Un contrôle technique séparé atteint +88,3 % en décodage. Le frontal natif Tuiles16 atteint ensuite +94,0 % de débit et −37,2 % de pic RSS face à Opti24 sur six réponses (Linux AVX2 forcé, 4 paires), mais la QA élargie relève 2 divergences sur 648 générations corrélées. La référence FP32 est conservée.

[Rapport Opti24](docs/benchmarks/2026-12-24-nerial-opti24.md) · [Compression et natif](docs/benchmarks/2026-12-24-nerial-compression.md) · [Tuiles16 et multi-conversations](docs/benchmarks/2026-12-24-nerial-tuiles16.md) · [Natif, éco et QA étendue](docs/benchmarks/2026-12-24-nerial-eco-qa.md). Ces chiffres concernent l'exécution, pas l'intelligence. Un [essai privé de prose RAW r3](docs/benchmarks/2026-12-24-nerial-rawr3-prose.md) a exécuté 80 étapes : loss prose −4,3 %, dialogue toujours 0/6, candidat non promu. Aucun nouveau poids ni binaire public n'est annoncé.

## Démarrer sans poids privés

- [Loom Micro](docs/LOOM-MICRO-V0.1.md) : tester le code source ; la release ne contient plus les poids. Pour générer avec le checkpoint historique, un accès autorisé à Loom Models est nécessaire.
- [Nérial Phase 1](nerial/docs/WINDOWS.md) : exécuter les tests du code, sans télécharger de poids.
- [Loom Studio](loom-studio/BUILD.md) : depuis un clone, lancer `cd loom-studio`, puis `cargo run --locked` avec Rust/Cargo installés.

## Contribuer à Loom AI

Nous cherchons notamment des contributeurs en **data engineering** (dialogues français, provenance, séparation des jeux) et **développement full-stack** (Studio, intégration locale, UX). Commencez par une petite tâche vérifiable, sans accès aux poids privés.

[Guide de contribution](CONTRIBUTING.md) · [Documentation](docs/INDEX.md) · [Historique](CHANGELOG.md) · [Licence MIT du code](LICENSE)

Les données, dépendances tierces et poids restent soumis à leurs propres conditions.
