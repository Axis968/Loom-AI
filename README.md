# Loom AI

Loom AI explore l’inférence locale et l’efficacité des modèles. Ce dépôt distingue **l’application**, **la recherche sur les modèles** et **le pilote documentaire**.

**22 décembre 2026 · Nérial 29,8 M** : sur le test indépendant où un fait change entre deux questions, aucune des 64 réponses du candidat `r3` n’a été acceptée. Il reste expérimental et ne remplace pas le modèle de Loom Studio. [Lire les résultats et les limites](docs/ETAT-DU-PROJET.md#candidat-nérial).

| Composant | État au 21 décembre 2026 | Entrée |
| --- | --- | --- |
| Loom Studio 0.6 | Interface 0.4.1 préservée ; inférence Rust de Dialogue B vérifiée sous Windows dans la distribution de test. | [Source et compilation](loom-studio/) |
| Nérial Dialogue B / B+ | Prototypes de conversation. Le candidat obtient 8/24 réponses utiles, contre 5/24 pour la version utilisée dans Studio ; il n’a pas remplacé cette dernière. | [Recherche et protocole](research/nerial_dialogue/) |
| Nérial Phase 1 | Mesures d’architecture et de reproductibilité, distinctes de Dialogue B. Sanity est une initialisation, pas un assistant entraîné. | [Démarrage ci-dessous](#démarrer-avec-nérial) |
| Loom Micro v0.1 | Prototype PyTorch MoE/streaming déjà documenté et publié. | [Historique Micro](#loom-micro-v01) |
| Pilote documentaire | Contrat public et démarche de vérification. Pas encore de résultat qualité sur le jeu documentaire avec un vrai moteur. | [Démo et banc](demo-documents/) · [Critères](pilot/) |

Le dépôt public contient les sources autorisées et des preuves agrégées. Les poids privés de Dialogue B, les exécutables de test, les données privées et les 30 questions réservées ne sont pas inclus. La distribution privée de test de Studio n’est pas une release GitHub de ses poids.

[Bilan vérifié et limites](docs/ETAT-DU-PROJET.md) · [Feuille de route](ROADMAP.md) · [Protocole documentaire](docs/PILOTE-DOCUMENTAIRE.md) · [Outils de compression Q8](tools/q8/)

## Démarrer avec Nérial

1. Suivre [l’installation Windows](nerial/docs/WINDOWS.md) depuis un clone propre.
2. Exécuter `python -m unittest discover -s nerial/tests -v`. Aucun poids à télécharger pour les tests.
3. Vérifier [le manifeste](nerial/checkpoints.json) et récupérer l’initialisation de la release une fois publiée.
4. Lancer une tâche avec le [Loom Distributed Engine](nerial/docs/TEAM-PROTOCOL.md). Les machines exécutent des essais indépendants et échangent les rapports hors ligne.

| Modèle | Paramètres uniques | Validation locale initiale |
|---|---:|---|
| Sanity | 15 099 264 | Trois pas CPU, sauvegarde et reprise |
| Validation | 126 060 288 | Comptage sur meta |
| Base | 504 052 480 | Comptage sur meta |

L’initialisation Sanity ne possède aucune compétence linguistique démontrée. Les mesures historiques GPU de Micro ci-dessous ne valident pas Nérial. [Architecture](nerial/docs/ARCHITECTURE.md) · [Données](nerial/docs/DATASET-SPEC.md) · [Mesures](nerial/docs/BENCHMARK-SPEC.md) · [Contribuer](CONTRIBUTING.md)

## LOOM Micro v0.1

LOOM AI est une architecture neuronale modulaire et adaptative pensée pour
l'efficacité matérielle et la portabilité : un Transformer décodeur à
**Mixture-of-Experts (MoE)** dont les experts sont stockés indépendamment sur
disque et chargés à la demande selon un budget RAM/VRAM.

**LOOM Micro v0.1** est le premier prototype : architecture neuronale + moteur
d'entraînement + inférence locale, sans interface graphique et sans dépendance à
Ollama ou à une API externe au moment de l'entraînement ou de l'inférence.
Qwen3 8B (Ollama) n'est conservé que comme **référence de benchmark matériel**.

## Projet collaboratif

Ce dépôt est le dépôt collectif [Axis968/Loom-AI](https://github.com/Axis968/Loom-AI).
On y trouve la [vision initiale](docs/VISION-INITIALE.md),
[ROADMAP.md](ROADMAP.md) (feuille de route) et [CONTRIBUTING.md](CONTRIBUTING.md)
(guide de contribution). Le prototype **LOOM Micro v0.1** décrit ci-dessous y a
été intégré le 2026-12-21 avec ses tests, benchmarks et résultats mesurés.

## Chiffres clés

| Preset | Type | Paramètres totaux | Paramètres actifs / token | Ratio actif/total |
|---|---|---|---|---|
| `micro_moe` | MoE top-2 sur 8 experts, 8 couches | 73 441 792 (73,44 M) | 26 255 872 (26,26 M) | 35,8 % |
| `micro_dense_iso_active` | Dense apparié au coût actif | 26 223 104 (26,22 M) | 26 223 104 | 100 % |
| `micro_dense_iso_total` | Dense apparié aux paramètres totaux | 73 409 024 (73,41 M) | 73 409 024 | 100 % |

Hyper-paramètres LOOM Micro v0.1 (`micro_moe`) : `d_model=512`, 8 couches,
8 têtes d'attention (MHA, `head_dim=64`), RoPE, RMSNorm pré-norm, SwiGLU,
8 experts routés par couche (`expert_d_ff=640`), routeur linéaire top-2,
longueur de contexte maximale 512, embeddings liés (poids partagé avec la tête
de sortie), tokenizer BPE byte-level de 4096 tokens.

## État vérifié (v0.1)

| Fonctionnalité | État | Vérification |
|---|---|---|
| Transformer PyTorch (RMSNorm, RoPE, attention causale, SwiGLU) | Opérationnel | `tests/test_model.py` (dont test de causalité) |
| MoE top-k + routeur entraînable + perte auxiliaire | Opérationnel | `tests/test_model.py` (gradients routeur, gates, stats) |
| Activation sélective des experts | Opérationnel | `tests/test_model.py` (comptage des tokens traités par expert = N×top_k) |
| Stockage indépendant par expert (safetensors) | Opérationnel | `tests/test_streaming.py` (1 fichier par expert, manifest) |
| Chargement/déchargement dynamique SSD + cache LRU | Opérationnel | `tests/test_streaming.py` (cache taille 1, évictions, parité logits) |
| Gestion automatique budget RAM/VRAM | Opérationnel | `tests/test_memory.py`, `loom/memory.py` |
| Exécution CPU et CUDA | Opérationnel | tests exécutés sur CPU et CUDA (voir docs/BENCHMARKS.md) |
| Tokenizer + pipeline d'entraînement | Opérationnel | `tests/test_tokenizer_data.py`, `tests/test_training.py` |
| Sauvegarde / reprise de checkpoints | Opérationnel | `tests/test_training.py` (reprise == entraînement ininterrompu) |
| Quantification progressive (fp32 → fp16 → int8 → int4) | Opérationnel (poids seuls) | `tests/test_quantization.py`, `tests/test_streaming.py`, `scripts/bench_quant.py` |
| Benchmarks reproductibles | Opérationnel | `scripts/bench.py`, `scripts/bench_quant.py`, `docs/BENCHMARKS.md` |
| Comparaison dense vs adaptative | Opérationnel | presets `micro_dense_iso_*` + benchmarks |
| Génération à partir de ses propres poids entraînés | Opérationnel | `tests/test_training.py`, script d'entraînement (échantillon final) |
| Backends Vulkan / Metal / ARM64 / WebGPU / WASM | **Déclarés, non implémentés** | `tests/test_backends.py` vérifie qu'ils lèvent `BackendNotImplemented` |
| KV cache pour la génération | Non implémenté | la génération recalcule le préfixe à chaque token |

Toute case « Opérationnel » correspond à du code exécuté et testé localement
(Windows 11, Python 3.12, RTX 5060 8 Go, PyTorch 2.9.1+cu128). Les résultats
mesurés sont dans [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Installation

```powershell
# Python 3.12 + venv
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip

# PyTorch CUDA (Windows, RTX 50 / sm_120)
.venv\Scripts\python.exe -m pip install "torch==2.9.1+cu128" --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sur une machine sans GPU NVIDIA : installer d'abord `torch` CPU depuis
`https://download.pytorch.org/whl/cpu`, puis `pip install -r requirements.txt`.

## Démarrage rapide

```powershell
# 1. Tests unitaires
.venv\Scripts\python.exe -m pytest -q

# 2. Corpus (Project Gutenberg, domaine public) + tokenizer
.venv\Scripts\python.exe scripts\download_gutenberg.py --out-dir data/raw
.venv\Scripts\python.exe scripts\prepare_data.py --raw data/raw/verne_20000_lieues.txt data/raw/trois_mousquetaires.txt data/raw/les_miserables_t1.txt data/raw/madame_bovary.txt --out-dir data/processed --vocab-size 4096

# 3. Entraînement (checkpoint + reprise + échantillon généré)
.venv\Scripts\python.exe scripts\train.py --config configs\micro_moe.yaml --data data/processed/tokens.bin --tokenizer data/processed/tokenizer.json --out-dir runs\micro_moe

# 4. Export en ExpertStore + validation streaming + génération
.venv\Scripts\python.exe scripts\export_store.py --checkpoint runs\micro_moe\checkpoints\latest.pt --out-dir runs\micro_moe_export --tokenizer data/processed/tokenizer.json --quant-bits none --device auto

# 5. Benchmarks dense vs adaptatif
.venv\Scripts\python.exe scripts\bench.py --device auto --amp --batch-size 4 --seq-len 256 --warmup 3 --iters 6 --train-iters 3 --out benchmarks\results\bench_cuda.json

# 6. Balayage de quantification progressive
.venv\Scripts\python.exe scripts\bench_quant.py --checkpoint runs\micro_moe\checkpoints\latest.pt --data data/processed/tokens.bin --out benchmarks\results\quant_sweep.json --batches 16

# 8. Statistiques de routage des experts
.venv\Scripts\python.exe scripts\router_stats.py --checkpoint runs\micro_moe\checkpoints\latest.pt --data data\processed\tokens.bin --out benchmarks\results\routing_stats.json

# 9. Référence matérielle Qwen3 8B via Ollama (benchmark uniquement)
.venv\Scripts\python.exe scripts\reference_ollama_bench.py --out benchmarks\results\qwen3_8b_reference.json
```

Pour reprendre un entraînement : ajouter `--resume runs\micro_moe\checkpoints\latest.pt`
(avec le même `--config` et de préférence `--steps` supérieur).

Le workflow CPU est défini dans [CI](.github/workflows/ci.yml). La copie historique dans ci/ reste disponible pour référence.

## Résultats mesurés (RTX 5060 8 Go, 2 000 pas)

Détails, protocole et limites dans [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

- **Qualité** (`val_ppl`, 16 384 tokens) : MoE 34,00 ; dense iso-actif 33,80 ;
  dense iso-total 34,09. Le MoE fait jeu égal à ce budget mais ne dépasse pas
  les denses appariés ; le routage reste équilibré et peu spécialisé
  (8/8 experts actifs par couche, entropie d'usage 98,9 % du max).
- **Débit GPU** (inférence, batch 4 × 256) : MoE 19 417 tok/s contre 95 525
  pour le dense iso-actif et 96 473 pour le dense iso-total ; en entraînement
  5 690 tok/s contre 27 005 et 20 712. Le MoE est plus lent à ce stade
  (orchestration Python des experts, pas de noyaux creux).
- **Quantification** (`val_ce_loss`) : fp32 3,62522 → fp16 3,62529 → int8
  3,62570 → int4 3,62754 ; store 280,2 Mo → 53,9 Mo (×5,2). Quantification
  poids seulement : pas de gain de vitesse en int4.
- **Streaming** : 64 fichiers experts, parité logits avec le modèle résident
  9,5e-6 en fp32, génération greedy identique ; 23,5 tok/s sans KV cache.
- **Repère matériel** : Qwen3 8B via Ollama (`think=false`, à chaud)
  74–75 tok/s en évaluation, 42 tokens générés en ~0,6 s ; référence seulement,
  LOOM n'appelle jamais Ollama à l'inférence.

## Tester sans réentraîner (release `v0.1.0`)

Les poids finaux entraînés sont publiés en assets de la release GitHub
[`v0.1.0`](https://github.com/Axis968/Loom-AI/releases/tag/v0.1.0) :

| Asset | Taille | Usage |
|---|---|---|
| `loom-micro-v0.1-int4-store.zip` | 50,8 Mo | Store d'experts int4 (`store/` + `tokenizer.json`) → inférence streaming via cache LRU |
| `loom-micro-v0.1-fp32.pt` | 293,9 Mo | Poids fp32 seuls (sans état d'optimiseur), résultats identiques au modèle entraîné |
| `tokenizer.json` | 259 Ko | Tokenizer BPE seul |

```powershell
# Après avoir cloné le dépôt et installé les dépendances (section Installation)
# Option A — store int4 (petit téléchargement, streaming depuis le disque)
Expand-Archive loom-micro-v0.1-int4-store.zip -DestinationPath loom_v01_int4
.venv\Scripts\python.exe scripts\generate.py --store loom_v01_int4\store --tokenizer loom_v01_int4\tokenizer.json --prompt "Le petit chat" --max-new-tokens 64

# Option B — poids fp32 (modèle résident)
.venv\Scripts\python.exe scripts\generate.py --checkpoint loom-micro-v0.1-fp32.pt --tokenizer tokenizer.json --prompt "Le petit chat" --max-new-tokens 64
```

Options utiles : `--temperature 0` (greedy), `--top-k`, `--top-p`, `--seed`,
`--device cpu|cuda|auto`, `--cache-entries N` (forcer la taille du cache pour
observer le streaming), `--report rapport.json`. Le store int4 étant quantifié
avec pertes, son texte greedy diffère du modèle fp32 d'origine (écart max de
logits mesuré 0,84) ; les poids fp32 le reproduisent exactement. Vérifié après
extraction du zip et rechargement des assets : génération française produite
sur CUDA (12–24 tokens, ~8 tok/s en streaming avec cache 64).

## Arborescence

```
loom/
  config.py          LoomConfig + validations
  presets.py         micro_moe / dense iso-active / dense iso-total
  backends.py        abstraction Backend (CPU, CUDA, cibles déclarées)
  model/
    layers.py        RMSNorm, RoPE, attention causale SDPA, SwiGLU
    moe.py           TopKRouter, dispatch sélectif, MoE résident, StreamingMoE
    model.py         LoomForCausalLM, comptage de paramètres, chargement streaming
  streaming.py       ExpertStore (shared + 1 safetensors/expert + manifest)
  memory.py          snapshot RAM/VRAM, sélection device, ExpertCache LRU
  quantization.py    quantification symétrique par groupe int8/int4 + déquant
  tokenizer.py       BPE byte-level (tokenizers), tokens spéciaux 0..3
  training/
    data.py          nettoyage Gutenberg, tokens uint16, batches déterministes
    trainer.py       boucle d'entraînement, AdamW, warmup+cosinus, éval, checkpoints
  checkpoint.py      sauvegarde atomique / chargement
  generate.py        échantillonnage autoregressif (temperature/top-k/top-p)
scripts/             préparation données, train, génération, export streaming, benchmarks
configs/             YAML micro_moe et baselines denses
tests/               tests unitaires (pytest)
docs/                architecture, décisions, portabilité, benchmarks
```

## Limites connues de la v0.1

- Pas de KV cache : la génération est correcte mais coûteuse en calcul.
- L'entraînement utilise les experts **résidents** (tous en mémoire) ; le
  streaming SSD + cache LRU concerne l'inférence. Un entraînement avec experts
  hors mémoire (checkpointing des activations d'experts) est un travail futur.
- La quantification est **poids seulement** : les poids sont déquantifiés en
  float32 avant les matmuls, sans noyaux INT8/INT4 optimisés. Elle réduit
  surtout les octets sur disque et le transfert.
- Les backends Vulkan, Metal, ARM64, WebGPU et WASM sont des cibles déclarées
  (interfaces + plan), pas du code fonctionnel.
- Le préchargement des experts est synchrone (pas de prefetch asynchrone).
- Le modèle est un prototype de recherche entraîné sur un petit corpus ; les
  benchmarks mesurent l'architecture et le runtime, pas une qualité de langage
  de niveau production.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — architecture neuronale, streaming, entraînement, quantification.
- [docs/DECISIONS.md](docs/DECISIONS.md) — journal des décisions techniques (ADR).
- [docs/PORTABILITY.md](docs/PORTABILITY.md) — plan d'extension Vulkan, Metal, ARM64, WebGPU, WASM.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — protocole et résultats mesurés.
- [data/README.md](data/README.md) — corpus et préparation des données.

## Licence

Code publié sous licence **MIT** — voir [LICENSE](LICENSE).
Copyright (c) 2026 djekodjeko96-arch.
