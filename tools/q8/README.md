# Stockage quantifié LQ8W v1

Cet outil de recherche compresse des poids connus au format FP32 plat. Il fonctionne hors ligne avec la bibliothèque standard de Python 3.10+ ou, pour le décodeur, Rust (édition 2021). Il n’ouvre pas de fichiers PyTorch, n’injecte pas de poids dans Loom Studio et ne distribue aucun checkpoint. Le générateur de fixture produit uniquement des tenseurs artificiels.

## Essayer

Exécuter depuis ce dossier. Chaque dossier de destination doit être nouveau.

```text
python -B make_fixture.py demo-fp32
python -B codec.py pack demo-fp32 demo-q8
python -B codec.py unpack demo-q8 demo-fp32-restaure
python -B test_codec.py
```

Entrée FP32 : `meta.json` et `weights.bin`. La commande `pack` produit `meta.json` et `weights.q8`. La commande `unpack` reconstitue un nouveau paquet FP32 et vérifie les empreintes des octets lus puis reconstruits. Ne faire confiance à ces empreintes que si le manifeste a une provenance fiable.

Pour compiler le décodeur Rust autonome sous Windows :

```powershell
rustc --edition 2021 -O decode.rs -o nerial-q8-unpack.exe
.\nerial-q8-unpack.exe .\demo-q8\weights.q8 .\weights-decoded.bin
python -B test_codec.py
```

Sur Linux ou macOS, omettre l’extension `.exe` et lancer `./nerial-q8-unpack`. Les tests utilisent le binaire placé dans le dossier du script, ou le chemin donné par la variable `LQ8W_TEST_RUST`. Sans binaire, seul le test Rust est ignoré. Le décodeur autonome lit la structure du fichier et refuse d’écraser la sortie ; il ne valide pas les empreintes du manifeste.

## Format binaire

Tous les champs numériques sont little-endian. Les offsets et tailles de tenseur décrits dans le manifeste se comptent en éléments FP32, pas en octets.

| Champ | Disposition |
| --- | --- |
| En-tête | 8 octets d’identification `LQ8W\0\x01\r\n`, puis nombre de paramètres u32, puis nombre de tenseurs u32 |
| En-tête de tenseur | codec u8, trois octets réservés (zéro), nombre de lignes u32, nombre de colonnes u32 |
| Codec 0 | Valeurs FP32 brutes, dans l’ordre des lignes |
| Codec 1 | Pour chaque ligne : facteur d’échelle FP32, suivi d’un entier signé 8 bits par colonne |

Une ligne parcourt le dernier axe du tenseur. Les dimensions précédentes sont aplaties. Le facteur est le maximum des valeurs absolues divisé par 127, arrondi en FP32. Les valeurs sont arrondies à l’entier le plus proche (égalité vers le pair), bornées à `[-127, 127]`. Une ligne d’échelle zéro contient uniquement des zéros. Les tenseurs à une seule dimension restent FP32 ; `--keep-f32 NOM` permet d’en conserver d’autres.

Limites : 2 000 000 paramètres, 512 tenseurs. Le manifeste minimal contient `schema: 1`, `params`, `weights_sha256` et `tensors`. Chaque descripteur indique `name`, `shape`, `offset` contigu et `count`. Le paquet Q8 ajoute un champ `compression` avec les empreintes de l’entrée FP32, du fichier Q8 et du FP32 reconstitué.

## Mesures observées

- Candidat conversationnel expérimental, 314 878 paramètres : **1 259 512 → 344 816 octets** de poids (−72,62 %, 3,65×). Même moteur, même génération gloutonne : 77 sorties sur 78 inchangées sur des cas de développement et de compatibilité. Score exact inchangé sur les jeux étiquetés : 7/21 et 16/42. La sortie qui a changé ne correspondait à la référence dans aucun des deux formats.
- Prototype séparé de rappel contextuel, 164 464 paramètres : **657 856 → 181 576 octets** de poids (−72,40 %, 3,62×). Dans le contrôle PyTorch, 243 sorties sur 243 inchangées, dont 228 cas de développement étiquetés (132 réponses exactes dans les deux formats) et 15 cas de compatibilité.

Ces mesures d’atelier concernent les **mêmes poids avant et après compression**, sur un nombre limité d’invites ; elles ne certifient pas un score général ni l’égalité de toutes les sorties. Elles excluent le manifeste, le code et tout ZIP externe. L’inférence travaille sur les poids reconstruits en FP32 : **le gain porte sur le stockage**. Aucune économie de RAM ni accélération de calcul n’est revendiquée.
