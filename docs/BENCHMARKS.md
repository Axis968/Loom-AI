# Benchmarks LOOM Micro v0.1 — protocole et résultats mesurés

Pour Nérial 29,8 M, voir [le bilan Opti24](benchmarks/2026-12-24-nerial-opti24.md). Les mesures ci-dessous concernent exclusivement Loom Micro v0.1.

Tous les chiffres de ce document proviennent d'exécutions réelles sur la machine
décrite ci-dessous, avec les JSON bruts conservés dans `benchmarks/results/`.
Aucune valeur n'est estimée ni extrapolée. Quand une mesure est décevante pour
le MoE, elle est reportée telle quelle et analysée.

## 1. Environnement de mesure

| Élément | Valeur |
|---|---|
| Date (UTC) | 2026-12-20 / 2026-12-21 |
| Système | Windows 11 (10.0.26300), 16 Go RAM |
| CPU | AMD64 Family 25 Model 33 (8 threads logiques) |
| GPU | NVIDIA GeForce RTX 5060, 8 518 369 280 octets (7,93 Gio), sm_120 (12.0) |
| Python | 3.12.10 (venv `.venv`) |
| PyTorch | 2.9.1+cu128 (CUDA 12.8) |
| Autres | numpy, safetensors 0.8.0, tokenizers 0.23.3, pyyaml, psutil, tqdm, pytest |
| Code | arbre de travail au commit `0158acd` + ce document ; `git_commit` vaut `null` dans les JSON car `bench.py` n'a été corrigé pour trouver Git qu'après les mesures |

## 2. Suite de tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Résultat : **37 tests passés** (34 tests CPU + 3 tests CUDA : parité
forward/backward/génération CPU-CUDA, autocast bf16, parité streaming CUDA +
budget VRAM). Les tests couvrent : causalité de l'attention, MoE (routeur,
gates normalisées, gradients, activation sélective), `ExpertStore` (un fichier
safetensors par expert), cache LRU (évictions avec capacité 1, parité logits),
gestion budget mémoire, quantification int8/int4 (aller-retour, padding de
groupe), tokenizer/données, entraînement + génération depuis ses propres poids,
et reprise de checkpoint (poids et perte identiques à un entraînement
ininterrompu, sur CPU).

## 3. Corpus et tokenizer

- 4 textes français du domaine public (Project Gutenberg) :
  `verne_20000_lieues.txt` (Gutenberg 5097), `trois_mousquetaires.txt` (Gutenberg 13951),
  `les_miserables_t1.txt` (Gutenberg 17489), `madame_bovary.txt` (Gutenberg 14155).
- Tokenizer BPE byte-level entraîné sur ces 4 fichiers : `vocab_size=4096`,
  tokens spéciaux `pad=0, bos=1, eos=2, unk=3`.
- Encodage : **1 114 706 tokens** (`data/processed/tokens.bin`, 2,1 Mo).
- Split : 95 % train / 5 % validation (défaut `TrainConfig.val_fraction=0.05`).

## 4. Entraînement comparatif : MoE vs denses appariés

Même protocole pour les 3 presets (`configs/micro_moe.yaml`,
`configs/micro_dense_iso_active.yaml`, `configs/micro_dense_iso_total.yaml`) :

- 2 000 pas, batch 8, `seq_len=256`, soit **4 096 000 positions de tokens** vues (avec répétitions).
- AdamW (`lr=6e-4`, warmup 50 pas, cosinus jusqu'à 10 % du lr, wd 0,1,
  β=(0,9 ; 0,95), clip 1,0), autocast bf16 CUDA, seed 1337.
- Validation toutes les 200 pas sur 8 batchs × 8 × 256 = **16 384 tokens**
  (découpage déterministe, `eval_batches=8`).
- Commande : `scripts/train.py --config configs/<preset>.yaml --data data/processed/tokens.bin --tokenizer data/processed/tokenizer.json --out-dir runs/<preset>`.

| Preset | Params totaux | Params actifs | `val_ce_loss` final | `val_ppl` | `val_loss` (avec aux) | Perte train finale | Débit (dernier pas) | Pic VRAM entraînement (bench) |
|---|---|---|---|---|---|---|---|---|
| `micro_moe` | 73 441 792 | 26 255 872 (35,8 %) | 3,5263 | 34,00 | 3,5368 | 2,9014 | 9 363 tok/s | 1 457,5 Mio |
| `micro_dense_iso_active` | 26 223 104 | 26 223 104 (100 %) | **3,5204** | **33,80** | 3,5204 | 2,9697 | 43 221 tok/s | 661,9 Mio |
| `micro_dense_iso_total` | 73 409 024 | 73 409 024 (100 %) | 3,5290 | 34,09 | 3,5290 | 2,8409 | 21 227 tok/s | 1 528,6 Mio |

Courbes de validation (`val_loss`, incluant la perte auxiliaire pour le MoE) :

| Pas | `micro_moe` | `micro_dense_iso_active` | `micro_dense_iso_total` |
|---|---|---|---|
| 200 | 4,9292 | 4,8307 | 4,6460 |
| 400 | 4,4583 | 4,4130 | 4,2107 |
| 600 | 4,1345 | 4,0964 | 3,9821 |
| 800 | 3,9415 | 3,9500 | 3,8675 |
| 1000 | 3,7850 | 3,8056 | 3,7337 |
| 1200 | 3,7018 | 3,7220 | 3,6684 |
| 1400 | 3,6293 | 3,6354 | 3,6082 |
| 1600 | 3,5778 | 3,5806 | 3,5627 |
| 1800 | 3,5494 | 3,5412 | 3,5438 |
| 2000 | 3,5368 | 3,5204 | 3,5290 |

**Lecture honnête** : sur cette exécution de 2 000 pas (corpus de 1,1 M tokens), le dense iso-actif a la meilleure entropie croisée (3,5204), suivi du MoE (3,5263), puis du dense iso-total (3,5290). Les écarts sont faibles ; la perte auxiliaire de routage n'entre pas dans cette comparaison et une seule graine ne permet pas de généraliser. Le routage reste uniforme (section 6). Les trois modèles produisent du français localement cohérent, mais le contenu dérive.

Échantillons finaux (`sample.txt`, générés avec les seuls poids du modèle,
`max_new_tokens=80`, `temperature=0.8`, `top_k=40`, `top_p=0.9`, prompt
« Le petit chat ») :

- `micro_moe` :
  > Le petit chat, que le capitaine Nemo n'avait pas fait un mot. C'était un de ses compagnons. Sans doute, Conseil avait été enragé, sur lui. Le commandant Farragut s'enfonçait dans une embarcation profonde. Mais je ne pouvais plus en plus. Le capitaine Nemo me dit : « Je vous écoute
- `micro_dense_iso_active` :
  > Le petit chat, que le capitaine Nemo Nemo ne m'avait pas vue sur la plate-forme. Je me trouvai un instant à peine. Le Canadien me conduisit. Je n'arrivai pas. « J'ai eu le temps, me dit-il, et vous le voyez, si je ne vous sais pas. » Le Canadien ne
- `micro_dense_iso_total` :
  > Le petit chat, qui a fait une porte, est ce qui a des gants, et c'est bien le premier. — Mais comment cela? demanda le jeune homme en rougissant. — Vous merez donné, monsieur, dit d'Artagnan, il me semble que je suis bien. — Mais ce n'est pas vous, vous n'y croyez

(Ces sorties sont des échantillons stochastiques à température 0,8, pas des
preuves de qualité langagière ; elles prouvent que la génération fonctionne
depuis les poids entraînés, sans Ollama ni API.)

Logs complets : `benchmarks/results/training_<preset>/log.jsonl`,
`summary.json`, `sample.txt`.

## 5. Débit et mémoire : `scripts/bench.py`

### 5.1 CUDA (RTX 5060, autocast bf16)

`benchmarks/results/bench_cuda.json` — `--device auto --amp --batch-size 4
--seq-len 256 --warmup 3 --iters 6 --train-iters 3` (batch × seq = 1 024 tokens/pas).

| Preset | Inférence moy. | Débit inférence | Pic VRAM inférence | Pas d'entraînement | Débit entraînement | Pic VRAM entraînement |
|---|---|---|---|---|---|---|
| `micro_moe` | 52,7 ms | 19 417 tok/s | 443,4 Mio | 180,0 ms | 5 690 tok/s | 1 457,5 Mio |
| `micro_dense_iso_active` | **10,7 ms** | **95 525 tok/s** | **191,3 Mio** | **37,9 ms** | **27 005 tok/s** | **661,9 Mio** |
| `micro_dense_iso_total` | 10,6 ms | 96 473 tok/s | 474,3 Mio | 49,4 ms | 20 712 tok/s | 1 528,6 Mio |

Décomposition des paramètres (issue du même JSON) :

| Preset | Embeddings (liés) | Attention | Norms | Routeurs | FFN dense | Experts |
|---|---|---|---|---|---|---|
| `micro_moe` | 2 097 152 | 8 392 704 | 4 608 | 32 768 | 0 | 62 914 560 |
| `micro_dense_iso_active` | 2 097 152 | 8 392 704 | 4 608 | 0 | 15 728 640 | 0 |
| `micro_dense_iso_total` | 2 097 152 | 8 392 704 | 4 608 | 0 | 62 914 560 | 0 |

**Lecture honnête** : malgré 35,8 % de paramètres actifs, `micro_moe` est
**4,9× plus lent en inférence** et **4,7× plus lent par pas d'entraînement**
que le dense iso-actif, et ~3,6× plus lent qu'un dense de même taille totale.
Raisons dans l'implémentation actuelle : les experts sont des MLP denses
exécutés sur tous les tokens de leur groupe (chaque token déclenche `top_k=2`
experts → 2× le FFN actif d'un dense iso-actif, avec `expert_d_ff=640` contre
`d_ff=1280` pour le dense iso-actif, donc plus de calcul actif), routage +
tri + `index_add_` + boucle Python par expert, et pas de noyaux creux
(grouped GEMM / Triton) ni de fusion. Le seul avantage mémoire mesuré ici est
la VRAM d'inférence du modèle résident (443 Mio contre 474 Mio pour le dense
iso-total) et surtout la taille du stockage compressé (section 7), pas la
vitesse. C'est un résultat de référence pour la v0.1, pas une victoire.

### 5.2 CPU (inférence seule)

`benchmarks/results/bench_cpu.json` — `--device cpu --batch-size 1 --seq-len 128
--warmup 1 --iters 3 --train-iters 0` (128 tokens).

| Preset | Inférence moy. | Débit inférence |
|---|---|---|
| `micro_moe` | 45,1 ms | 2 837 tok/s |
| `micro_dense_iso_active` | 25,9 ms | 4 944 tok/s |
| `micro_dense_iso_total` | 66,7 ms | 1 918 tok/s |

Sur CPU aussi le MoE résident est ~1,7× plus lent que le dense iso-actif,
mais ~1,5× plus rapide que le dense de même taille totale. L'entraînement CPU
n'a pas été benchmarké (seulement testé en unitaire sur tiny config).

## 6. Routage appris (checkpoint final `micro_moe`, pas 2000)

`benchmarks/results/routing_stats.json` —
`scripts/router_stats.py --checkpoint runs/micro_moe/checkpoints/latest.pt
--data data/processed/tokens.bin --batches 4 --batch-size 4 --seq-len 256`
(4 096 tokens, 8 192 affectations d'experts par couche).

| Couche MoE | Experts actifs | Entropie d'usage (fraction du max) | max/min | Affectations des 8 experts |
|---|---|---|---|---|
| 0 | 8/8 | 0,978 | 2,63 | 1518, 859, 1034, 578, 998, 1399, 655, 1151 |
| 1 | 8/8 | 0,988 | 2,30 | 1264, 1072, 1102, 826, 1063, 992, 1305, 568 |
| 2 | 8/8 | 0,991 | 1,89 | 1310, 1001, 905, 1152, 1099, 822, 1210, 693 |
| 3 | 8/8 | 0,996 | 1,46 | 903, 886, 1285, 882, 1028, 1189, 940, 1079 |
| 4 | 8/8 | 0,993 | 1,62 | 1016, 1211, 1277, 1001, 1159, 788, 807, 933 |
| 5 | 8/8 | 0,996 | 1,55 | 761, 1002, 1177, 1122, 1171, 906, 944, 1109 |
| 6 | 8/8 | 0,988 | 1,98 | 878, 1267, 1356, 901, 686, 1220, 799, 1085 |
| 7 | 8/8 | 0,981 | 2,11 | 1497, 954, 709, 1422, 1210, 811, 781, 808 |

Perte auxiliaire ≈ 0,0104–0,0119 tout au long de l'entraînement. Les 8 experts
sont utilisés dans chaque couche, avec une entropie d'usage moyenne de 98,9 %
du maximum : équilibre sain (pas d'effondrement), mais **pas de spécialisation
nette démontrée** à ce stade (écarts max/min de 1,5 à 2,6 seulement). Cela
explique en partie l'absence de gain du MoE en qualité.

## 7. Quantification progressive (`scripts/bench_quant.py`)

Balayage sur le checkpoint `micro_moe` final. Validation : 16 batchs × 2 × 128
= **4 096 tokens** ; `group_size=64` pour int8/int4 (poids seuls, symétrique,
stockage des échelles en fp16) ; cache d'experts capacité 64 (tous résidents) ;
`--device auto --batches 16`.

| Étape | Type de stockage | Taille store | Octets experts | Δ vs fp32 | `val_ce_loss` | `val_ppl` | Δ CE vs fp32 | Temps d'éval |
|---|---|---|---|---|---|---|---|---|
| fp32 | float32 | 280,2 Mo | 240,0 Mio | 1,00× | 3,62522 | 37,533 | — | 3,14 s |
| fp16 | float16 | 140,1 Mo | 120,0 Mio | 2,00× | 3,62529 | 37,536 | +0,00007 | 1,20 s |
| int8 | int8 + échelles fp16 | 83,9 Mo | 63,8 Mio | 3,34× | 3,62570 | 37,551 | +0,00048 | 1,27 s |
| int4 | paquets int4 + échelles fp16 | **53,9 Mo** | 33,8 Mio | **5,20×** | 3,62754 | 37,620 | +0,00232 | 2,67 s |

- La perte en qualité reste faible : +0,0023 nat en int4 par rapport au fp32
  (perplexité 37,62 contre 37,53) sur ces 4 096 tokens de validation.
- Le gain de taille est réel : **5,2×** moins d'octets pour le store complet
  en int4 (53,9 Mo contre 280,2 Mo).
- La vitesse n'est **pas** au rendez-vous pour int4 (2,67 s contre 1,20 s en
  fp16) : la quantification est *poids seulement*, les tenseurs sont
  dépaquetés/déquantifiés en float avant les matmuls ; int8 reste proche de
  fp16. Des noyaux INT8/INT4 fondus seraient nécessaires pour un gain de vitesse.
- Le JSON brut : `benchmarks/results/quant_sweep.json`.

## 8. Stockage indépendant des experts, cache LRU et streaming

### 8.1 Export fp32 (référence)

`scripts/export_store.py --checkpoint runs/micro_moe/checkpoints/latest.pt
--out-dir runs/micro_moe_export --tokenizer data/processed/tokenizer.json
--quant-bits none --device auto` → `benchmarks/results/store_export_fp32.json`.

| Mesure | Valeur |
|---|---|
| Fichiers experts | 64 (`experts/layer_XX_expert_YY.safetensors`), + `shared.safetensors` + `manifest.json` |
| Taille du store | 293 798 619 octets (280,2 Mo), 3 932 160 octets par expert |
| Temps d'export | 0,18 s |
| Temps de chargement du modèle streaming | 1,04 s |
| Parité logits vs modèle résident (2 batchs × 64 tokens) | écart max absolu **9,54e-6**, moyen 6,63e-7 |
| Parité perte | écart max **9,54e-7** |
| Cache auto (`budget_fraction=0.5`) | capacité 64 experts, `max_bytes` 3 686 268 928 (3,69 Go), 251 658 240 octets résidents |
| Statistiques cache | 64 chargements, 64 défauts, 0 éviction, 2 010 succès |
| Génération greedy depuis le modèle streaming (32 tokens) | 1,364 s → **23,5 tok/s**, `matches_resident_greedy: true` (texte identique au modèle résident) |

Sur cette RTX 5060 8 Go, le cache automatique (moitié de la VRAM libre)
contient les 64 experts : aucune éviction n'est observée dans ce run. Le
comportement d'éviction LRU (capacité 1, rechargements, parité) est vérifié
par `tests/test_streaming.py::test_streaming_with_cache_of_size_one_still_matches`
et `test_lru_eviction_order`.

### 8.2 Export int4

`scripts/export_store.py ... --out-dir runs/micro_moe_export_int4 --store-dtype
float16 --quant-bits 4 --verify-batches 1 --max-new-tokens 16` →
`benchmarks/results/store_export_int4.json`.

| Mesure | Valeur |
|---|---|
| Taille du store | 56 510 651 octets (53,9 Mo), 553 824 octets par expert |
| Temps d'export / chargement | 0,23 s / 1,00 s |
| Écart logits vs résident fp32 (1 batch, 64 tokens) | max 0,839, moyen 0,0716 |
| Écart perte | max 0,020 |
| Génération greedy (16 tokens) | 0,67 s → 23,9 tok/s ; texte différent du greedy fp32 (attendu : quantification avec pertes) |

### 8.3 Notes d'interprétation

- `ExpertStore` omet `lm_head.weight` quand les embeddings sont liés (poids
  partagé présent dans `shared.safetensors`).
- Le cache stocke les experts déquantifiés en float32 (3 932 160 octets par
  expert) même quand le store est int4 ; la taille du store agit sur le disque
  et les transferts, pas sur l'empreinte VRAM du cache dans cette version.
- La génération n'a pas de KV cache : le préfixe est recalculé à chaque token,
  d'où les ~23 tok/s en streaming (le débit décroît avec la longueur générée).

## 9. Référence matérielle Qwen3 8B via Ollama (hors LOOM)

Qwen3 8B n'est **pas** utilisé par LOOM à l'inférence : c'est uniquement un
repère de performance du matériel, via Ollama local (`qwen3:8b`, 5,2 Go),
prompt « Explique en une phrase ce qu'est un transformeur. », 64 tokens max.

| Fichier | Condition | Mur | Tokens éval | Débit éval |
|---|---|---|---|---|
| `qwen3_8b_reference_coldstart.json` | 1er appel (chargement à froid, mode réflexion par défaut), run 0 | 107,06 s | 64 | 2,08 tok/s |
| idem | run 1 (chaud, réponse vide car tokens consommés par la réflexion) | 0,88 s | 64 | 75,1 tok/s |
| `qwen3_8b_reference.json` | à chaud, `think=false`, run 0 | 2,78 s | 42 | 67,1 tok/s |
| idem | runs 1 et 2 | 0,58–0,59 s | 42 | 74,2–75,5 tok/s |

Réponse obtenue (42 tokens) : « Un transformateur est un appareil
électromagnétique qui permet de modifier le niveau de tension d'un courant
alternatif en utilisant l'induction électromagnétique entre deux bobines. »
(le modèle a compris « transformateur » au sens électrique — la référence sert
à mesurer le débit matériel, pas la qualité). Commande :
`scripts/reference_ollama_bench.py --out benchmarks/results/qwen3_8b_reference.json`
(le script force `think=false`). Le fichier `qwen3_8b_reference_coldstart.json`
provient d'un premier passage du même protocole avant forçage de `think=false`
(mode réflexion par défaut d'Ollama).

## 10. Limites des mesures

- Une seule machine, mesures non répétées avec intervalles de confiance ;
  les temps d'inférence sont des moyennes sur 3–6 itérations après 1–3
  échauffements, sur des tenseurs aléatoires (pas de cache chaud OS maîtrisé).
- L'évaluation de qualité (validation) porte sur 16 384 tokens (entraînement)
  ou 4 096 tokens (quantification) : les écarts inférieurs à ~0,005 nat ne
  sont pas significatifs.
- `git_commit` est `null` dans `bench_cuda.json` / `bench_cpu.json` : les
  mesures ont précédé le premier commit ; l'arbre correspond au commit
  `0158acd` complété par `scripts/router_stats.py`, `benchmarks/` et `docs/`.
- Les benchmarks GPU incluent une partie d'orchestration Python (routage,
  boucle sur les experts) qui pénalise le MoE ; ils décrivent le runtime v0.1
  tel qu'implémenté, pas une borne théorique du MoE.
