# Nérial · Dialogue français hors ligne

## Installation Windows x64

Depuis ce dossier, avec Python 3.12 et PowerShell, prépare le moteur 9B (environ 6 Go de téléchargement). Consulte les licences des modèles avant utilisation.

~~~powershell
py -3.12 -m venv "$HOME/loom-xpu-env"
New-Item -ItemType Directory -Force poids
curl.exe -fL --retry 3 https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf -o poids/Qwen3.5-9B-Q4_K_M.gguf
curl.exe -fL https://github.com/ggml-org/llama.cpp/releases/download/b13721/llama-b13721-bin-win-vulkan-x64.zip -o llama.zip
if ((Get-FileHash llama.zip).Hash -ne "3f70ff3e095674ff18579206c09eaf1a19f662b59fdea535fca6d7a589bdc2f5") { throw "Archive incorrecte" }
Expand-Archive llama.zip .llama
~~~

Pour le 1B, installe PyTorch, safetensors et tokenizers dans un environnement Python 3.12 dédié. Copie model.safetensors et tokenizer.json de la révision LiquidAI indiquée plus bas dans poids/. Lance preparer.py depuis ce dossier. Vérifie le fichier produit puis reporte son empreinte dans la constante SHA de nerial_chat.py si elle diffère. La voix facultative requiert les deux fichiers fr_FR-siwis-medium.onnx et fr_FR-siwis-medium.onnx.json dans poids/ et Piper installé comme indiqué plus bas.

Pour discuter, double-clique sur **[Lancer-Nerial-9B.cmd](../Lancer-Nerial-9B.cmd)** dans Loom AI. Il utilise Qwen3.5-9B avec une fenêtre de 16 384 jetons. Pour utiliser la version légère à 1 000 471 296 paramètres et 4 096 jetons, ouvre **[Lancer-Nerial-1B.cmd](../Lancer-Nerial-1B.cmd)** ou **Lancer-Nerial.cmd**. Ferme l’ancien chat avant de changer de modèle. Les deux utilisent la même interface et la même voix. Le premier démarrage peut prendre une minute sur la carte Intel. Pour fermer le chat, tape `/quitter` ou Ctrl+C.

| Commande | Effet |
| --- | --- |
| `/neuf` | Efface la conversation en mémoire. |
| `/voix` | Active ou coupe la lecture en français avec Piper. Le micro reste inutilisé. |
| `/lire` | Lit la dernière réponse. |
| `/reflechir Comment isoler une fenêtre du froid ?` | En 9B, active la réflexion du modèle pour cette question. En 1B, rédige une réponse puis la relit. |
| `/calcul (15 + 3) × 4` | Calcule une expression arithmétique avec des fractions exactes. |
| `/aide` | Liste les commandes. |

Écris normalement pour discuter. Les réponses marquées **[outil local]** proviennent du code de calcul, de la relecture du prénom dans la conversation ou de la copie d’une citation, par exemple `Dis "Olivier"`. Le code reconnaît certaines formulations simples de durées, de lots de même taille et de comparaisons. Une demande ambiguë ou inhabituelle peut être mal interprétée. Les outils reconnus passent avant la génération, y compris avec `/reflechir`.

Les questions restent en mémoire pendant la session. Le chat ne sauvegarde aucun échange sur disque. Le budget par défaut est de 384 jetons de réponse. En mode réflexion 9B, le budget total augmente de 1 536 jetons. Si la réflexion ne fournit aucune réponse finale, Nérial réessaie en mode direct. En cas de contexte plein, raccourcis le message ou utilise `/neuf`. Le modèle peut inventer des informations, confondre les personnes et faire des erreurs de logique ou de français. Il ne consulte aucun compte, site ou document personnel et n’exécute pas de commandes.

Pour décoder les abréviations courantes, écris `Décode ce SMS : rdv à 18h stp` ou envoie `Décode-le` juste après ton message. Le petit lexique de [l’outil local](outils.py) propose des sens possibles. Le contexte peut en changer le sens et certaines abréviations sont inconnues. Le modèle prend le relais quand aucune entrée ne correspond.

## Moteur 9B

Cette option utilise les poids existants de [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) en [version Q4_K_M d’Unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5), sans réentraînement. Le modèle pèse 5,68 Go. Voir la [licence Apache 2.0](LICENSE-Qwen). Le code de [moteur_9b.py](moteur_9b.py) vérifie son empreinte avant chaque démarrage.

Le dossier `.llama` contient [llama.cpp b13721 pour Windows x64 Vulkan](https://github.com/ggml-org/llama.cpp/releases/tag/b13721) et [sa licence](LICENSE-llama.cpp). L’archive vérifiée a pour SHA-256 `3f70ff3e095674ff18579206c09eaf1a19f662b59fdea535fca6d7a589bdc2f5`. Le moteur écoute uniquement sur 127.0.0.1, sur un port temporaire, avec une clé aléatoire par session. Il se ferme avec le chat. Le mode automatique utilise Vulkan sur ce PC. L’option `--device cpu` permet un démarrage sans accélération graphique.

Le 9B a mieux réussi certains essais de dialogue et de calcul, mais ses réponses varient selon le contexte. Rien dans ces essais ne démontre une équivalence avec GPT-4o.

## Console 9B Opti V4

Les [lanceurs expérimentaux Opti V4](../LISEZ-MOI-NERIAL-9B-OPTI.md) sont indépendants du lanceur historique. Ils réutilisent les mêmes poids et le même moteur de base. Deux modes optionnels sont disponibles : automatique/Vulkan et CPU. Les résultats sont propres au [banc Windows](../docs/benchmarks/2026-12-26-nerial-9b-opti-v4.md) ; aucun gain général ni absence de régression de qualité n’est démontré. Loom Studio conserve son lanceur et son interface actuels.

## Construction du modèle 1B

La version r3 de 29 794 176 paramètres est conservée séparément dans le dossier Nérial-29M. La version 1B reprend son code de décodeur PyTorch sous licence MIT, adapté aux blocs hybrides. Ses poids initiaux proviennent de [LiquidAI LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/tree/b9d816ab510f9a28dca37cb182e9da8b0226e13c), indépendamment des poids r3. Voir [la licence LFM](LICENSE-LFM), [la fiche d’origine](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) et [la licence Loom AI](LICENSE-Loom-AI.txt).

- Départ à 1 170 340 608 paramètres. Le code importe les tenseurs Safetensors, regroupe les projections et partage la matrice d’entrée avec la sortie.
- Dix blocs convolutifs et six blocs d’attention groupée. Largeur 2 048, 32 têtes de requête et 8 têtes de clés et valeurs. Vocabulaire de 65 536 jetons.
- Sur [80 dialogues français](dialogues.json), le calibrage mesure les activations et les normes de projection. Il conserve 6 464 neurones sur 8 192 dans chaque couche SwiGLU. Le fichier final contient **1 000 471 296 paramètres uniques**.
- Adaptation locale LoRA de rang 8 sur les projections de sortie et descendantes des huit derniers blocs. Deux passages sur le corpus, 806 912 paramètres ajustés puis fusionnés, 1 677 jetons de réponse supervisés par passage. La [perte d’entraînement](apprentissage.txt) passe de 1,8148 à 1,2844. Cette mesure ne donne pas un taux de réussite sur des questions inédites.
- Le chat vérifie le SHA-256 du modèle final et du tokeniseur. Le réseau final est autonome. Le fichier source `poids/model.safetensors` sert uniquement à renouveler l’entraînement ou à comparer les sorties.
- La [voix française SIWIS](https://huggingface.co/rhasspy/piper-voices/tree/6992629d6fdfcf57cbf19cae34e747a532a390f6/fr/fr_FR/siwis/medium) est synthétisée localement dans un environnement séparé. Voir la [fiche de la voix](https://huggingface.co/rhasspy/piper-voices/tree/main/fr/fr_FR/siwis/medium).

## Vérification et développement

Depuis ce dossier, dans PowerShell avec le Python 3.12.16 et PyTorch 2.16.0+xpu déjà installés sur ce PC, les commandes suivantes contrôlent le chat.

```powershell
$py = "$HOME\loom-xpu-env\Scripts\python.exe"
& $py -B -X utf8 test_nerial.py --modele
& $py -B -X utf8 test_lanceur.py
& $py -B -X utf8 test_conversation.py
& $py -B -X utf8 evaluer.py 1b
& $py -B -X utf8 nerial_chat.py --device cpu --question "Bonjour"
```

[Les 48 essais initiaux](evaluation-1b.json) sont les sorties du réseau 1B seul avant la correction des salutations répétées, avec une limite de 96 jetons, sans les outils du chat et sans seconde passe. Les 40 questions de développement de [NerialLab](../NerialLab/nerial/french_eval.py) sont complétées par huit essais. Les formulations du corpus d’apprentissage et des tests sont parfois proches. Ce contrôle n’est pas une évaluation indépendante et ne permet pas de comparaison chiffrée avec le score historique de r3. Le script test_conversation.py vérifie maintenant les deux lanceurs sur des échanges de plusieurs tours.

Dans les dix essais de mémoire à deux tours, le dernier message généré contient le terme attendu, avec des erreurs de personne ou de grammaire dans certaines réponses. Cinq des dix consignes strictes ont une réponse identique à la cible. Des erreurs persistent sur le tonnerre, les ombres et le calcul en langage naturel. Les outils locaux corrigent certains cas dans le chat. La relecture automatique ne garantit pas la justesse.

Pour recréer les dépendances supplémentaires sur un Python 3.12 équipé de PyTorch, utiliser les commandes ci-dessous dans une copie de travail. Cette opération requiert Internet. Pour utiliser un autre Python dans le lanceur, définir la variable NERIAL_PYTHON sur son chemin complet.

```powershell
uv pip install --python $py --target .deps --no-deps safetensors==0.7.0 tokenizers==0.22.2 packaging==25.0
uv venv --python 3.12 .voix
uv pip install --python .voix/Scripts/python.exe piper-tts==1.9.2
```

Pour reconstruire les poids, exécuter `& $py -B -X utf8 preparer.py` dans une **copie** du dossier. Cette commande remplace le modèle dérivé et son empreinte dans cette copie. L’empreinte dépend du calcul matériel. Vérifier les résultats et le fichier obtenu avant de mettre à jour la constante SHA dans le lanceur de la copie.
