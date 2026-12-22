# Pilote documentaire Loom AI

**État : pas prêt pour un client.** L’objectif est de répondre en français à partir de documents locaux, avec le nom du fichier et le numéro de page, ou d’indiquer que l’information manque. Le résultat privé rapporté pour le pilote Qwen est de 13/30, avec une citation fausse ; aucune reproduction publique de ce score n’est fournie. Cela ne mesure pas Nérial. [Bilan et limites](../docs/ETAT-DU-PROJET.md).

## Répartition et vérification

1. **Moteur local** : tester Qwen2.5‑1.5B‑Instruct GGUF comme candidat, l’afficher sous son nom, noter l’empreinte des poids, le profil matériel et les paramètres d’exécution. Distinguer ce que le système de recherche, le modèle et le vérificateur ont chacun produit ; consigner un appel au modèle uniquement s’il a eu lieu.
2. **Intégration Studio** : associer chaque extrait à son fichier et à sa page, et conserver ces références jusqu’à la réponse. Les prompts, documents et journaux réels n’ont pas à sortir de la machine.
3. **Évaluation indépendante** : l’équipe chargée du test garde les 30 questions finales et leurs corrigés hors de GitHub et de l’entraînement. Avant de qualifier une version corrigée, tester les 6 exemples publics avec de vraies sorties puis évaluer une seule fois un nouveau jeu réservé de 30 cas, figé à l’avance.

Le rapport préparatoire signale **12 PDF, 25 pages, 9 tests de banc**, et 6/6 puis 30/30 avec des réponses de référence recopiées. Ce sont des contrôles du banc, pas des résultats d’un modèle. Le [corpus fictif et le banc public](../demo-documents/) sont inclus. Les 6 exemples publics ont été revérifiés avec des sorties factices ; le test réservé n’est pas distribué.

**Seuil proposé pour un pilote** : au moins 17/20 réponses exactes et justifiées, 10/10 abstentions ou clarifications sur les cas insuffisants, aucune citation fausse, y compris vers une page existante qui n’étaye pas la réponse. Une bonne phrase accompagnée d’une mauvaise page ne compte pas.

## Contrat d’échange

Les trois composants échangent des sorties JSONL locales, une réponse par ligne. Le champ `statut` vaut `repondu`, `absent`, `clarification` ou `erreur`, comme dans le banc de la démo. Une réponse exige une source ; une absence ou une erreur n’en déclare aucune. Une clarification peut citer la page qui contredit une prémisse. Le numéro de page est celui du fichier PDF, à partir de 1. `duree_ms` est obligatoire.

```json
{"id":"demo-01","reponse":"Le stock est contrôlé le lundi.","sources":[{"fichier":"guide-fictif.pdf","page":2}],"statut":"repondu","duree_ms":125}
```

`exemples-format.json` contient des **données synthétiques d’interface**, pas des réponses mesurées ni les 6 exemples de l’évaluateur.

```sh
python pilot/validate_results.py --json-array pilot/exemples-format.json
python -m unittest discover -s pilot/tests -v
```

Le validateur vérifie le contrat et rejette les noms de fichier externes ou ambigus. Il n’ouvre pas les PDF, ne vérifie pas qu’une page existe et ne score pas le contenu : ces vérifications relèvent du banc documentaire indépendant.
