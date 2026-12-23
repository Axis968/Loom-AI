# Loom Distributed Engine v0

Le Lead fixe le SHA du commit de release. Chacun travaille sur la même révision propre pour les essais comparables. La commande run lance localement Sanity et enregistre le commit, les empreintes des entrées, la configuration, les versions et les mesures. Le lanceur refuse les arbres modifiés. Les rapports du ZIP pilote ont un contrat différent et doivent être conservés à part.

Après [installation](WINDOWS.md), choisir une seule ligne correspondant au poste.

~~~powershell
$ckpt = Read-Host 'Chemin complet de votre initial.pt Sanity autorisé'
& $py -m nerial.tools.checkpoint --verify $ckpt
& $py -m nerial.distributed.engine run lead --device cpu --checkpoint $ckpt
& $py -m nerial.distributed.engine run lead --device xpu --checkpoint $ckpt
& $py -m nerial.distributed.engine run django --device cuda --checkpoint $ckpt
& $py -m nerial.distributed.engine run simao --device cuda --checkpoint $ckpt
~~~

Commencer par float32 puis utiliser --precision bfloat16 ou --precision float16 pour des essais séparés. Un dossier neuf par tâche dans runs. Chaque essai répète trois fois la même fenêtre. Le débit ne mesure pas un entraînement soutenu. Préserver les erreurs, sans remplacer un appareil indisponible par un autre sous son nom.

Envoyer au Lead uniquement job.json, benchmark.json, train.jsonl et evaluation.json d'une tâche réussie, après revue des données privées. Les échecs restent séparés. Pour chaque lot, un dossier par rôle, appareil et précision. Exemple avec des dossiers locaux renommés :

~~~powershell
& $py -m nerial.distributed.engine collect runs/lead runs/django runs/simao
~~~

Le collecteur refuse les versions, empreintes et budgets divergents. Il indique les rôles manquants en FP32. Les rapports sont déclaratifs, sans attestation de matériel. Les poids, secrets et données restent sur les machines. Aucun serveur, synchronisation des gradients ni fusion de poids.

## Développement après les mesures

Quand les branches sont publiées, exécuter git fetch origin puis git switch train/nerial pour le poste entraînement ou git switch data/nerial pour le poste données. Vérifier git status et git branch -vv. Si une branche existe localement, contrôler sa divergence avant toute mise à jour. Pour intégrer, proposer une PR vers develop. Conserver les essais sur le SHA commun, distinct des branches en cours de modification.
