# Nérial Dialogue B+ · recherche locale

Extension expérimentale du modèle **Dialogue B** (conversation française), distincte de **Nérial-Sanity 15M** (benchmark) et du moteur de l’application Loom Studio. Ce dossier contient du code et des résultats agrégés : **aucun poids, corpus historique ou nouveau, référence privée ou réponse du test aveugle**. Rien ne se télécharge au lancement.

Dialogue B est un Transformer causal de petite taille : 3 blocs, largeur 64, contexte de 128 tokens, 173 entrées fixes et 64 emplacements de recopie. Le candidat B+ agrandit le vocabulaire fixe à 1 342 entrées et conserve les 64 emplacements dynamiques. Il compte 314 878 paramètres, contre 164 077 pour Dialogue B. L’inférence utilise les poids et la conversation uniquement, sans API, moteur externe, dictionnaire de réponses ni sélection de gabarits.

[Le candidat Nérial 29,8 M et ses évaluations sont décrits séparément](../../docs/ETAT-DU-PROJET.md). Les mesures B/B+ de ce dossier ne sont pas celles du 29,8 M.

## Essayer les tests publics

Dans ce dossier, avec Python ≥ 3.10, PyTorch CPU et NumPy déjà installés :

```text
python -B -m unittest -v
```

Le test construit des poids temporaires, lance de vrais pas de gradient et vérifie le rechargement. Ce n’est ni le modèle entraîné historique ni une démonstration de qualité conversationnelle. Les versions utilisées pour les expériences sont PyTorch **2.9.1+cpu** et NumPy, sur CPU. Les résultats bit à bit ne sont pas garantis sur un autre système.

## Entraîner avec ses fichiers locaux

1. Repérer le fichier `weights.bin` et le manifeste `meta.json` de **sa propre copie Loom Studio 0.6**. Passer le dossier qui les contient ou le dossier `source` parent. Le code confirme leur intégrité et la référence exacte du modèle de départ ; il ne charge ni pickle ni fichier `.pt`.
2. Créer un jeu d’entraînement JSONL et un jeu de développement distinct avec des données que l’on a le droit d’utiliser. Chaque ligne est un dialogue alternant utilisateur/assistant, suivi de la réponse à apprendre. Deux schémas sont acceptés :

```json
{"id":"demo-1","task":"copie","history":["Retourne seulement le mot loutre."],"answer":"loutre"}
{"id":"demo-2","task":"dialogue","messages":[{"role":"user","content":"Merci de ton aide."},{"role":"assistant","content":"Avec plaisir !"}]}
```

`history` finit sur un message utilisateur. `answer` est le message assistant suivant. Les lignes dont la réponse ne peut pas être encodée avec le lexique et la recopie, ou qui dépassent 128 tokens, sont comptées puis écartées. Le code bloque les doublons normalisés entre entraînement et développement ; écarter aussi les paraphrases proches et les sujets communs si le test mesure le transfert vers de nouveaux sujets.

```text
python -B train.py --base ./actifs-locaux/model --new ./actifs-locaux/train.jsonl --dev ./actifs-locaux/dev.jsonl --out ./runs/essai-1 --steps 600 --extend-vocab 100 --copy-safe
python -B evaluate_dev.py --base ./actifs-locaux/model --candidate ./runs/essai-1/final --dev ./actifs-locaux/dev.jsonl
```

`train.py` accepte en plus `--replay` pour des exemples de révision, `--specialize` pour un lot ciblé, `--save-every` et `--resume`. Reprendre un checkpoint redémarre l’optimiseur ; une reprise ne répète pas à l’identique la trajectoire de l’optimiseur précédent. L’apprentissage minimise la perte sur la réponse assistant uniquement. `--copy-safe` réduit le risque d’intégrer au vocabulaire fixe les noms qui doivent rester des cibles de recopie. Le fichier produit n’est pas interchangeable avec le moteur de production 0.6 à taille de lexique fixe.

### Rejouer la recette historique

```text
python -B reproduce.py --base ./actifs-locaux/model --train ./actifs-locaux/train-a.jsonl ./actifs-locaux/train-b.jsonl --replay ./actifs-locaux/replay.jsonl --scope ./actifs-locaux/scope.jsonl --specialize ./actifs-locaux/contexte.jsonl --dev ./actifs-locaux/dev.jsonl --output ./runs/reproduction
```

Cette commande reproduit les paramètres de l’expérience, pas les résultats si l’on remplace les données par ses propres exemples. Pour rejouer l’expérience à l’identique, il faut la copie historique autorisée des corpus et conserver l’ordre des fichiers d’entraînement. Les corpus ne se trouvent pas dans ce dépôt. Le candidat historique correspond à `union/step-850`, issu de `robust/step-2100`, et non au dernier checkpoint de chaque phase.

## Méthode d’évaluation

- Séparer l’entraînement, le développement et le test aveugle avant de choisir un candidat. Garder les prompts, références et annotations du test aveugle hors des scripts et des données d’entraînement.
- Choisir le candidat sur le développement, puis figer ses fichiers et leurs empreintes SHA‑256. Ne pas modifier le candidat en réaction aux résultats aveugles.
- Comparer les modèles à conditions identiques (même historique, décodage glouton, même limite de génération). Signaler sorties vides, fin de séquence et réponses tronquées.
- L’exactitude normalisée des scripts publics mesure une correspondance textuelle. Elle ne remplace ni une notation sur le sens des réponses ni un test fonctionnel de code. Rapporter séparément les contrôles historiques, les nouveaux cas et les échecs.
- Ne pas promouvoir sur la seule baisse de perte : la NLL d’apprentissage n’est ni un taux de réussite ni une garantie de généralisation. La NLL comparative considère seulement les références représentables pour les deux modèles.

Voir [RÉSULTATS.md](RÉSULTATS.md) pour les résultats mesurés et leurs limites.
