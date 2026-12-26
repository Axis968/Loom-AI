# Nérial 9B Opti V4 — mesures exploratoires du 26 décembre 2026

**Décision : candidats console optionnels, aucun changement de modèle par défaut.** Les poids GGUF, le contexte de 16 384 jetons, le lanceur historique et Studio restent inchangés. L'objectif de −90 % de consommation totale et +90 % de performance de bout en bout sans régression de qualité n'est pas démontré.

## Configuration et protocole

Mesures sur un PC Windows x64 équipé d'une Intel Arc A750, avec le moteur llama.cpp b13721. Le modèle utilisé par Loom est un modèle externe Qwen3.5-9B (Apache 2.0), GGUF Q4_K_M d'Unsloth, révision [3885219b6810b007914f3a7950a8d1b469d598a5](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5). [llama.cpp b13721](https://github.com/ggml-org/llama.cpp/releases/tag/b13721) est sous licence MIT (Copyright (c) 2023-2026 The ggml authors). Le code Loom d'intégration et les données de mesure nettoyées sont publics ; aucun fichier de poids ou binaire tiers n'est redistribué.

- GGUF : 5 680 522 464 octets, SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`.
- Exécutable Windows : SHA-256 `fd312169d2c8e477bfee1ee09a9ded4f925e2caee513e1d9bdbd0e94dcaca48e`.
- Un slot, six threads, 16 384 jetons de contexte, limite de génération 16, greedy/seed fixe. Six requêtes synthétiques avec historique figé et commun aux candidats.
- 9 exécutions, 54 sorties. 45 contrôles exacts réussis sur les cinq cas notés répétés neuf fois (pas 45 questions indépendantes). Les neuf générations libres tronquées à 16 jetons ne sont pas notées.
- Le temps d'inférence HTTP est la somme des six temps de réponse HTTP du moteur ; il n'inclut ni téléchargement, ni vérification du hash, ni chargement initial, ni mise en forme/tokenisation préalable du prompt, ni interface. Le débit agrégé est le nombre de jetons prédits dans les métriques du serveur (EOS inclus) divisé par la somme des temps de décodage. Le pic RSS est la mémoire résidente du processus ; mémoire privée et CPU-s sont celles relevées en fin de processus (CPU-s cumulé, démarrage inclus). Go décimaux. Pas de mesure de watts.
- Les effets de chauffe et les variations de charge entre exécutions empêchent d'attribuer toutes les différences à chaque réglage. La confirmation en ordre inverse (BA) est particulièrement importante.

## Mesures

| Configuration | Débit de décodage (jetons/s) | Temps des 6 requêtes (s) | Pic RSS (Go) | Mémoire privée en fin (Go) | Temps CPU (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vulkan référence, première exécution | 0,413 | 103,36 | 7,386 | 6,572 | 66,80 |
| Vulkan cache sans checkpoint | 0,788 | 54,44 | 6,511 | 6,574 | 22,89 |
| CPU sans cache | 5,194 | 137,36 | 6,046 | 1,313 | 814,39 |
| CPU device none + 2 checkpoints | 5,186 | 50,25 | 8,813 | 3,997 | 312,33 |
| CPU Eco (-ngl 0 + 2 checkpoints) | 4,511 | 63,64 | 6,150 | 1,387 | 387,22 |
| Vulkan microbatch 128 | 0,779 | 69,28 | 6,443 | 6,399 | 32,81 |
| Vulkan cache 2 checkpoints | 0,789 | 61,22 | 6,657 | 6,653 | 23,14 |
| Vulkan cache 2 checkpoints (confirmation B) | 0,784 | 61,50 | 6,657 | 6,652 | 21,56 |
| Vulkan référence (confirmation A) | 0,788 | 54,83 | 6,510 | 6,575 | 22,95 |

### CPU Eco : un compromis utile, pas un gain universel

- Correction : 509/543 jetons réutilisés ; premier jeton visible 37,59 s → 2,70 s (−92,8 %), contre CPU sans cache. Suivi : 539/573 jetons réutilisés ; 41,41 s → 2,84 s (−93,1 %).
- Lot complet contre CPU sans cache : 137,36 → 63,64 s (−53,7 %), temps CPU 814,39 → 387,22 s (−52,5 %). Mais débit de décodage 5,194 → 4,511 jetons/s (−13,1 %) et pic RSS 6,046 → 6,150 Go (+1,7 %).
- Contre Vulkan de référence dans la confirmation : 0,788 → 4,511 jetons/s en **décodage** (~5,7 fois) ; mémoire privée en fin −78,9 %, pic RSS −5,5 %. Le lot entier est **16,1 % plus lent**, en particulier à cause du premier prompt long. CPU Eco déplace une partie du travail GPU vers CPU ; ce n'est pas une baisse mesurée de consommation énergétique.
- Sur la demande libre de 16 jetons : 24,13 → 9,80 s (−59,4 %) de réponse HTTP ; le premier jeton visible est plus lent et les sorties libres diffèrent. Aucune conclusion qualitative générale.

### Vulkan : cache logique confirmé, gain global non démontré

Sans checkpoint, aucun jeton de préfixe n'est réutilisé. Avec deux checkpoints, 509/543 puis 539/573 jetons sont réutilisés. En confirmation BA : les six sorties et identifiants de jetons correspondent exactement, mais le lot entier passe de 54,83 à 61,50 s (+12,2 % de temps) ; le premier jeton sur les deux suivis passe de 3,812→3,515 et 3,984→3,516 s. Même six cas, non indépendant. Le microbatch réduit les tampons, sans preuve suffisante de gain global. NE PAS activer comme remplacement du modèle par défaut.

## Validation des lanceurs V4

Les 17 tests unitaires sans poids ont passé sur Windows. Sur le vrai lanceur CPU : AZUR → AMBRE → AMBRE → effacement explicite de conversation → Orange ; sur le vrai lanceur Vulkan : Vert → Bleu → effacement → Orange. Les deux quittent avec le code 0 et aucun fichier résiduel dans le répertoire temporaire de cache inspecté. L'application n'a demandé aucune sauvegarde de dialogue sur disque. Ces deux smoke tests valident le démarrage et le chemin de réinitialisation, pas la fiabilité conversationnelle ou la programmation.

Le benchmark mesure des configurations expérimentales du moteur ; ces chronos ne sont pas une mesure intégrale du lanceur V4. Les cas libres diffèrent entre CPU et GPU. Un panel indépendant plus large reste nécessaire avant toute promotion.

## Données et reproduction

- [Guide console Opti V4](../../LISEZ-MOI-NERIAL-9B-OPTI.md)
- [Scripts et protocole](../../Nerial-1B/benchmarks/README.md)
- [54 lignes de mesures expurgées](../../Nerial-1B/benchmarks/case-metrics.csv)
- [9 résumés d'exécutions](../../Nerial-1B/benchmarks/run-summary.csv)

Les CSV ne contiennent pas le texte de dialogue, les identifiants de jetons, les journaux bruts, les chemins locaux ou ports temporaires. Aucun poids, token d'accès ou jeu privé n'est inclus.
