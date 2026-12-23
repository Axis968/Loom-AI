# Corpus historique de LOOM Micro v0.1

Ces quatre éditions françaises concernent LOOM Micro, pas Nérial. Conserver pour chaque fichier l'identifiant d'édition, la date de récupération, le SHA-256 et les conditions applicables ; un téléchargement ultérieur ne garantit pas une reproduction à l'octet près.

Le corpus du prototype est constitué de textes français du domaine public
téléchargés depuis Project Gutenberg :

| ID | Auteur | Œuvre | Fichier |
|----|--------|-------|---------|
| 5097 | Jules Verne | Vingt mille lieues sous les mers | `verne_20000_lieues.txt` |
| 13951 | Alexandre Dumas et Auguste Maquet | Les trois mousquetaires | `trois_mousquetaires.txt` |
| 17489 | Victor Hugo | Les Misérables, Tome I : Fantine | `les_miserables_t1.txt` |
| 14155 | Gustave Flaubert | Madame Bovary | `madame_bovary.txt` |

Les fichiers bruts ne sont pas versionnés (`data/raw/` et `data/processed/` sont
dans `.gitignore`). Pour les reconstituer :

```powershell
python scripts/download_gutenberg.py --out-dir data/raw
python scripts/prepare_data.py --raw data/raw/verne_20000_lieues.txt data/raw/trois_mousquetaires.txt data/raw/les_miserables_t1.txt data/raw/madame_bovary.txt --out-dir data/processed --vocab-size 4096
```

Le BPE (cible : 4 096 entrées) est appris sur les fichiers bruts. Le programme retire ensuite les marqueurs Gutenberg reconnus pour encoder le corpus dans `tokens.bin` (uint16) ; il écrit aussi `tokenizer.json` et `data_meta.json`.
