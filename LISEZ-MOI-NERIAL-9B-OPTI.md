# Nérial 9B — console Opti V4 (expérimentale)

Deux lanceurs Windows facultatifs, installés côte à côte avec le lanceur historique. Ils ne remplacent ni les fichiers d'origine ni l'interface Loom Studio.

## Démarrer

1. Prépare Python 3.12, llama.cpp b13721 Windows x64 et le GGUF conformément au [guide Nérial](Nerial-1B/LISEZ-MOI.md#installation-windows-x64).
2. Depuis la racine du dépôt, double-clique sur :
   - [Lancer-Nerial-9B-Opti-CPU.cmd](Lancer-Nerial-9B-Opti-CPU.cmd) : profil CPU Eco expérimental. Accélère certains suivis longs/répétés grâce au cache sur la machine testée ; le débit de décodage n’est pas amélioré et le premier prompt long peut être plus lent.
   - [Lancer-Nerial-9B-Opti.cmd](Lancer-Nerial-9B-Opti.cmd) : sélection automatique du périphérique (Vulkan si retenu par llama.cpp). Aucun gain de débit global n'a été démontré pour ce profil.
3. Pour revenir au comportement historique, lance [Lancer-Nerial-9B.cmd](Lancer-Nerial-9B.cmd). `/neuf` efface la discussion ; `/quitter` termine le moteur.

Python est indiqué par `NERIAL_PYTHON` ou, par défaut, `%USERPROFILE%\loom-xpu-env\Scripts\python.exe`. Il faut déjà disposer des fichiers `Nerial-1B/.llama/llama-server.exe` et `Nerial-1B/poids/Qwen3.5-9B-Q4_K_M.gguf`. Les lanceurs partagent ces fichiers, ne les dupliquent pas et ne téléchargent pas de poids.

## Ce qui change

- Même contexte de 16 384 jetons, même poids Q4_K_M et même configuration de génération historique.
- Deux checkpoints maximum de l'état hybride par slot. Le cache ne peut être repris que pour une continuation de la même conversation identifiée explicitement, si le préfixe correspond exactement.
- Le serveur écoute en boucle locale authentifiée avec une clé aléatoire. Le wrapper demande uniquement l'effacement du slot et ne demande jamais de sauvegarder/restaurer son cache sur disque. Le paramètre `--slot-save-path` est requis par llama.cpp b13721 même pour l'action `erase` : un répertoire temporaire isolé est créé par processus et supprimé après sa fermeture. L'échec d'un effacement bloque la nouvelle génération.
- `/neuf` renouvelle l'identifiant de session et réinitialise l'état logique du slot ; ce n'est pas un effacement cryptographique des pages RAM de l'OS.
- L'expérience ne change ni les modules originaux ni les poids. Aucun réentraînement et aucune quantification nouvelle.

## Provenance et limites

Le modèle est **Qwen3.5-9B**, modèle tiers [Apache 2.0](Nerial-1B/LICENSE-Qwen), GGUF Q4_K_M [d'Unsloth, révision figée](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5). [llama.cpp b13721](https://github.com/ggml-org/llama.cpp/releases/tag/b13721) est sous [licence MIT](Nerial-1B/LICENSE-llama.cpp), © 2023–2026 The ggml authors. Cette livraison contient seulement les scripts, les tests et la documentation Loom, pas le binaire ni les poids tiers.

Les [mesures Windows et limites](docs/benchmarks/2026-12-26-nerial-9b-opti-v4.md) portent sur un banc synthétique, pas sur un ensemble indépendant de tâches de dialogue ou de code. Aucun gain général ni absence de régression de qualité n'est démontré. Ne pas traiter les résultats comme une garantie sur un autre ordinateur.

## Tests sans les poids

```powershell
cd Nerial-1B
python -B -m unittest -v test_opt9b_sibling.py
```

[Protocole llama.cpp b13721](https://github.com/ggml-org/llama.cpp/blob/b13721/tools/server/README.md#post-slotsid_slotactionerase-erase-the-prompt-cache-of-the-specified-slot).
