# Données d'entraînement

Le corpus du prototype est constitué de textes français du domaine public
téléchargés depuis Project Gutenberg :

| ID | Auteur | Œuvre | Fichier |
|----|--------|-------|---------|
| 5097 | Jules Verne | Vingt mille lieues sous les mers | `verne_20000_lieues.txt` |
| 13951 | Alexandre Dumas | Les trois mousquetaires | `trois_mousquetaires.txt` |
| 17489 | Victor Hugo | Les Misérables, Tome I : Fantine | `les_miserables_t1.txt` |
| 14155 | Gustave Flaubert | Madame Bovary | `madame_bovary.txt` |

Les fichiers bruts ne sont pas versionnés (`data/raw/` et `data/processed/` sont
dans `.gitignore`). Pour les reconstituer :

```powershell
python scripts/download_gutenberg.py --out-dir data/raw
python scripts/prepare_data.py --raw data/raw/*.txt --out-dir data/processed --vocab-size 4096
```

`prepare_data.py` retire les en-têtes/pieds de page Gutenberg, entraîne un
tokenizer BPE byte-level de 4096 tokens et écrit `tokens.bin` (uint16) ainsi que
`tokenizer.json` et `data_meta.json`.
