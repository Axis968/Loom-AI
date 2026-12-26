# Loom Studio 9B et Loom Train 3.0

## Démarrer sur Windows x64

1. Prépare Python 3.12, le GGUF de Qwen3.5-9B et llama.cpp avec le [guide Nérial](../Nerial-1B/LISEZ-MOI.md#installation-windows-x64). Vérifie que le serveur se trouve dans `Nerial-1B/.llama/llama-server.exe`. Les lanceurs utilisent `%USERPROFILE%\loom-xpu-env\Scripts\python.exe` ou l’interpréteur indiqué par `NERIAL_PYTHON`.
2. Ouvre [Lancer-Loom-Studio-9B.cmd](../Lancer-Loom-Studio-9B.cmd). Garde la console ouverte pendant la discussion. L’interface portable de Studio 0.5 s’ouvre dans le navigateur sur une adresse locale. Le premier message déclenche la vérification et le chargement du modèle.
3. Choisis **loom-local/nerial-9b-code** pour programmer ou **loom-local/nerial-9b** pour discuter. Les deux utilisent une fenêtre de 16 384 jetons. Les demandes courtes de code seul peuvent déclencher une seconde lecture avant l’affichage. Vérifie le code avant de l’exécuter.

Le navigateur conserve les discussions dans son stockage local par adresse. Le lanceur choisit un port libre à chaque démarrage. Exporte les conversations à garder avant de fermer la session. Le moteur libère les poids après cinq minutes d’inactivité.

Si tu utilises déjà le binaire Studio 0.5, passe `--desktop "chemin\vers\Loom Studio.exe"` au lanceur et choisis le modèle dans les paramètres. Les sources Rust de [Studio 0.6](../loom-studio/README.md) ont leur propre moteur.

La [console Nérial 9B Opti V4](../LISEZ-MOI-NERIAL-9B-OPTI.md) est une option séparée ; elle ne remplace ni l’interface de Studio ni Loom Train.

## Entraîner le sélecteur d’exemples

Ouvre [Lancer-Loom-Train-3.cmd](../Lancer-Loom-Train-3.cmd). L’interface utilise Tkinter. Chaque fiche associe plusieurs formulations à un exemple de référence. Le corpus initial contient 20 fiches et 80 formulations.

1. Sélectionne une fiche ou clique sur **Nouvelle fiche**.
2. Renseigne le sujet, au moins deux formulations différentes et un exemple de code vérifié.
3. Clique sur **Entraîner et activer**. Essaie une formulation inédite avec **Tester la sélection**.

Loom Train ajuste un classifieur logistique local qui propose au maximum une fiche par demande. Nérial reçoit cet exemple comme contexte. Les poids GGUF restent fixes. La salle de l’ancien modèle 29M est accessible séparément si Loom Train 2.1 est déjà installé.

Le fichier [exemples.json](exemples.json) contient les fiches modifiables suivies par Git. Garde les données privées hors des commits. Le profil calculé `profil.json` est ignoré par Git. Sans profil enregistré, le sélecteur utilise le corpus fourni.

## Vérification

Depuis la racine du dépôt, lance `Lancer-Loom-Train-3.cmd --train` pour reconstruire le profil. Avec les poids installés, exécute `python Loom-Train-3/essai_studio.py` pour vérifier la détection des deux profils et afficher les réponses à une question de suivi et à quatre exercices de programmation. Cet essai laisse l’exécution des programmes générés à la personne qui les examine.
