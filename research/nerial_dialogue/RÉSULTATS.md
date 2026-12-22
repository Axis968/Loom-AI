# Résultats de référence : Nérial Dialogue B+

Résultats **historiques agrégés**, obtenus avant la publication de ce code. Les tests publics de ce dossier ne reproduisent pas ces chiffres sans les actifs locaux et les jeux d’évaluation autorisés.

| Évaluation | Dialogue B (0.6) | Dialogue B+ |
|---|---:|---:|
| Développement : 42 formulations françaises inédites, exactitude normalisée | 4/42 | 16/42 |
| Développement : 228 exercices courts et structurés de contexte, correspondance stricte | 0/228 | 144/228 |
| Test indépendant à l’aveugle : réponses jugées utiles | 5/24 | 8/24 |
| Contrôles historiques de l’évaluation indépendante | 5/5 | 5/5 |

Le gain aveugle se compose de deux cas de rappel du contexte et d’un cas de recopie exacte ; aucun cas auparavant réussi n’est perdu dans cette petite évaluation. Les deux suites de développement ont servi à sélectionner le candidat et comportent des familles de prompts proches. Ni leurs scores ni la taille du test aveugle ne soutiennent une affirmation de polyvalence.

- **Entraînement réel** : deux phases, 2 100 puis 850 mises à jour gradient depuis Dialogue B. Les 314 878 poids du candidat sont distincts de leur valeur à l’entrée de la seconde phase.
- **Référence technique** : programme réexécuté depuis des fichiers locaux sur le même environnement CPU, PyTorch 2.9.1+cpu. Les poids fp32 du candidat sélectionné ont été reproduits bit pour bit.
- **Génération native** : les identifiants de tokens et les textes Rust et PyTorch ont été comparés sur les 29 cas d’évaluation par modèle (24 nouveaux et 5 contrôles). Cela vérifie l’exécution, pas la qualité de toutes les réponses.
- **Limites** : définitions encore erronées, reformulations fragiles, faible maîtrise des corrections et de l’ordre des mots. Aucun résultat ne démontre la production fiable de code ou de sites. Le candidat n’a pas franchi le seuil de remplacement du modèle livré.

## Stockage des poids, pas mémoire à l’exécution

Une expérience Q8 distincte a réduit le binaire du candidat de **1 259 512** à **344 816 octets** (−72,6 %), avec 77 sorties sur 78 identiques sur les sondes de développement. La variante quantifiée n’est pas un export sans perte ; ces mesures ne sont pas celles du test aveugle. Le décodeur de cette expérience décompresse en fp32, donc la réduction concerne le fichier, pas la RAM des poids à l’exécution. Aucun poids de cette expérience n’est inclus ici.
