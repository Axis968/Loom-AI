# Checkpoint v1

Référence de synchronisation : runs/phase1_cpu73/initial.pt, 60 423 910 octets. SHA-256 attendu

    9af4397bed8cee065feb2a2d90cd76568137c149e6e325b8722cc3f9c789582a

Le fichier est une initialisation aléatoire CPU de Sanity, seed 73, step=0. Le candidat a été renommé après validation du rechargement, de trois mises à jour, de la reprise et de la génération. Le partager tel quel. Ne jamais le recréer pour synchroniser les postes. Ne pas importer de poids historiques.

Dictionnaire torch.save : schema=1, config complète, tokenizer (SHA-256), seed, step, model (state_dict strict), optimizer, scaler, rng (état CPU). À zéro optimizer et scaler valent null. Au pas 2, resume.pt inclut AdamW et le scaler. C'est un état intermédiaire local, exclu du paquet. Lecture CPU weights_only=True après vérification du SHA-256 reçu indépendamment. Nouveaux dossiers, écriture exclusive, aucun écrasement.

Garantie limitée à la fenêtre fixe sans dropout ni échantillonnage. Pour un corpus réel, ajouter curseur de données, ordre des shards, RNG Python et accélérateur, accumulation, scheduler, état distribué, signature du corpus et écriture atomique. Les résultats bit à bit entre matériels ne sont pas garantis.
