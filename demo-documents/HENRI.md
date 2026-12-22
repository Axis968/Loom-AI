# Brancher un moteur local

Ce qu'il te faut : `corpus/`, `banc/`, `exemples/`, ce fichier. Le test final n’est pas dans ce dépôt.

Le banc lance l’adaptateur une fois par question et ajoute le dossier du corpus en dernier argument, sans passer par un shell. Utilise une liste JSON d’arguments dans `--commande`.

Entrée (une ligne sur stdin) :

    {"id": "pub-01", "question": "..."}

Sortie (dernière ligne de stdout, UTF-8 ; les journaux vont avant ou sur stderr) :

    {"id": "pub-01", "reponse": "...", "sources": [{"fichier": "01_retours_en_vigueur.pdf", "page": 1}], "statut": "repondu", "duree_ms": 1200}

- `statut` : `repondu`, `absent`, `clarification` ou `erreur`.
- `page` : numéro physique, à partir de 1.
- Information absente : `statut` = `absent`, `sources` vide, réponse « Je ne trouve pas dans les documents. » sans chiffres.
- Question ambiguë : `clarification`, poser la question utile. Prémisse fausse : `clarification`, corriger et citer la page.
- Les documents marqués ARCHIVÉ ne font pas foi.
- Délai par défaut : 120 s par question, chargement du modèle compris (`--delai` pour changer). Si le modèle est long à charger, garde-le dans un serveur local et fais de l'adaptateur un simple client.

À me renvoyer : la commande d'adaptateur, le nom réel et la version exacte du moteur (ex. la version de Qwen et sa quantification).
