# Tableau de bord de l'équipe

Page publique en lecture seule : tâches, actus, objectifs et liens du dépôt.

- **Voir en local** : `python -m http.server`, puis ouvrir `http://localhost:8000` depuis ce dossier.
- **Mettre en ligne** : Settings > Pages > Deploy from a branch > `main` / `(root)`. La page sera sur <https://loom-inc.github.io/Loom-AI/equipe/>.
- **Actus** : les commits plus récents que la dernière actu de `data.json` s'affichent automatiquement.
- **Tâches et objectifs** : modifier `data.json`. Il est public, donc aucune donnée privée ici.

La même page tourne sur Claude avec une base partagée, où l'équipe modifie les tâches directement. Les deux versions ne se synchronisent pas.
