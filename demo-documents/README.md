# Démo documents Loom : corpus et banc (Maison Orvelle, entreprise fictive)

12 PDF (25 pages), dont 2 archives qui contredisent les règles en vigueur. `corpus/manifest.json` donne statut, pages et SHA-256.

Le lot public contient le corpus et les six exemples publics seulement. Le test réservé et les rapports détaillés ne sont pas inclus.

## Reproduire
Depuis ce dossier, avec Python 3.9+ (testé sous Linux, pas sous Windows) :

    pip install -r requirements.txt
    python generer_corpus.py        # seulement pour recréer les PDF
    python banc/test_banc.py
    python banc/banc.py --corpus corpus --test exemples/questions_publiques.jsonl --jsonl exemples/sorties_factices.jsonl

## Évaluer
Sorties déjà produites (un fichier par moteur, mêmes questions, mêmes règles) :

    python banc/banc.py --corpus corpus --test JEU.jsonl --empreinte SHA256 --jsonl moteur_a.jsonl moteur_b.jsonl --rapport rapport_prive.json

Moteur local branché en direct :

    python banc/banc.py --corpus corpus --test JEU.jsonl --commande '["python","adaptateur.py"]' --moteur "nom et version"

La liste JSON évite l’interprétation du chemin et des arguments par un shell. Lancez uniquement un adaptateur local de confiance.

## Règles de jugement
- Déterministe et hors ligne. Une citation est acceptée si la page figure parmi celles qui justifient la réponse, selon le jeu de test.
- Réponse : motifs obligatoires et interdits, sans accents ni majuscules.
- Toutes les sources requises doivent être citées. Une page en trop compte comme citation fausse.
- Seuil : 17/20 exactes et sourcées, 10/10 abstentions ou clarifications, 0 citation fausse (inexistante ou non justificative : plus strict que « zéro inventée »).

## Limite : relire avant de décider
Les motifs ne comprennent pas le sens. Une bonne réponse formulée autrement peut être rejetée ; une bonne réponse suivie d'une affirmation fausse peut passer. Relire les 30 sorties dans `--rapport` à côté des passages attendus.
