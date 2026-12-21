# Architecture LOOM Micro v0.1

Ce document décrit l'architecture neuronale et le moteur d'exécution réellement
implémentés dans `loom/`. Les choix et leurs alternatives sont consignés dans
[DECISIONS.md](DECISIONS.md). Les cibles de portabilité sont dans
[PORTABILITY.md](PORTABILITY.md).

## 1. Principes directeurs

1. **Efficacité matérielle** : seuls `top_k` experts par token sont exécutés et
   chargés. La métrique de référence est le nombre de paramètres **actifs par
   token**, pas la taille brute du modèle.
2. **Portabilité** : l'état du modèle est un ensemble de tenseurs standards
   (safetensors) décrit par un manifeste JSON ; le calcul passe par une couche
   `Backend` et PyTorch en v0.1.
3. **Modularité** : routeur, experts, stockage, cache et quantification sont des
   composants indépendants et testables séparément.
4. **Honnêteté expérimentale** : chaque fonctionnalité documentée comme
   opérationnelle est couverte par un test exécuté ; les cibles non
   implémentées échouent explicitement (`BackendNotImplemented`).

## 2. Vue d'ensemble et dimensions

LOOM Micro v0.1 (`loom.presets.loom_micro_moe`) est un Transformer décodeur
causal de 8 couches dont chaque couche remplace le FFN dense par une couche
Mixture-of-Experts à 8 experts et routage top-2.

| Paramètre | Valeur |
|---|---|
| `vocab_size` | 4096 (BPE byte-level) |
| `d_model` | 512 |
| `n_layers` | 8 |
| `n_heads` / `n_kv_heads` | 8 / 8 (`head_dim=64`, MHA ; GQA supporté par le code) |
| `max_seq_len` | 512 |
| `d_ff` (couche dense) | 1024 |
| `use_moe`, `moe_every` | `true`, 1 (MoE sur toutes les couches) |
| `n_experts`, `top_k` | 8, 2 |
| `expert_d_ff` | 640 |
| `tie_embeddings` | `true` |
| `aux_loss_coef` | 0,01 |
| `dropout` | 0,0 |
| `rope_theta` | 10 000 |
| `norm_eps` | 1e-5 |

### Comptage des paramètres

Pour `micro_moe` (embeddings liés comptés une fois) :

| Composant | Formule | Paramètres |
|---|---|---|
| Embedding / LM head (lié) | 4096 × 512 | 2 097 152 |
| Attention (par couche) | 4 × 512 × 512 | 1 048 576 |
| Normes (2 par couche + finale) | 512 × (2×8 + 1) | 8 704 |
| Routeurs (8 couches) | 8 × (512 × 8) | 32 768 |
| Experts (8 couches × 8 experts × SwiGLU) | 8 × 8 × 3 × 512 × 640 | 62 914 560 |
| **Total** | | **73 441 792** |

Paramètres actifs par token (`estimate_active_parameters`) :

| Composant actif | Paramètres |
|---|---|
| Embedding / LM head lié | 2 097 152 |
| Attention + normes + routeurs (8 couches) | 8 × (1 048 576 + 1 024 + 4 096) = 8 429 568 |
| 2 experts actifs par couche (8 couches) | 8 × 2 × 983 040 = 15 728 640 |
| Norme finale | 512 |
| **Total actif** | **26 255 872** |

Le ratio actif/total est de **35,8 %** ; le modèle dense `micro_dense_iso_active`
(`d_ff=1280`, 26 223 104 paramètres) sert de référence à coût actif égal et
`micro_dense_iso_total` (`d_ff=5120`, 73 409 024 paramètres) de référence à
nombre total de paramètres égal.

## 3. Bloc Transformer

Chaque `LoomBlock` est un bloc pré-norm classique :

```
x = x + Dropout(Attention(RMSNorm(x)))
h = RMSNorm(x)
si couche MoE : y, aux = MoE(h)   sinon : y = SwiGLU(h)
x = x + Dropout(y)
```

### RMSNorm

`RMSNorm(x) = x / sqrt(mean(x²) + eps) * weight`, calculé en float32 puis
reconverti dans le dtype d'entrée.

### Rotary Position Embeddings (RoPE)

`loom/model/layers.py` précalcule `cos`/`sin` pour `max_seq_len` positions et
`head_dim`. Les fréquences sont `1 / theta^(2i/head_dim)` ; l'application utilise
la disposition « split-half » (`rotate_half`). Le cache est un buffer
non-persistant, déplacé automatiquement avec le module.

### Attention causale

`CausalSelfAttention` projette Q, K, V (sans biais), applique RoPE, répète K/V
si `n_kv_heads < n_heads` (GQA), puis appelle
`torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)`. Le test
`test_causal_mask_blocks_future_information` vérifie qu'une modification du
token à la position `j` ne change pas les logits aux positions `< j`.

**Pas de KV cache en v0.1** : la génération rappelle le modèle sur tout le
préfixe tronqué à `max_seq_len`. C'est un choix de simplicité pour le premier
prototype (voir ADR-015) ; c'est le premier levier d'optimisation prévu.

### SwiGLU

`down_proj(silu(gate_proj(x)) * up_proj(x))`, trois matrices sans biais
(`gate_proj`, `up_proj`, `down_proj`).

## 4. Mixture-of-Experts

### Routeur (`TopKRouter`)

- Matrice `weight` de forme `[n_experts, d_model]`, entraînable par SGD.
- Les logits sont calculés en float32 : `logits = x @ W.T`.
- `probs = softmax(logits)`, sélection des `top_k` plus grandes probabilités.
- Les portes sont normalisées : `gates = topk_probs / sum(topk_probs)`.
- **Perte auxiliaire d'équilibrage** (style Switch) :
  `aux = n_experts * Σ_i f_i * P_i`, où `f_i` est la fraction des affectations
  routées vers l'expert `i` (détachée, `count/(N*top_k)`) et `P_i` la
  probabilité moyenne du routeur pour l'expert `i`. Elle est retournée non
  pondérée par la couche, moyennée sur les couches MoE puis multipliée par
  `aux_loss_coef` dans `LoomForCausalLM`.
- Le routeur enregistre après chaque passe `last_stats` : nombre de slots par
  expert, nombre de tokens, nombre de sélections, nombre d'experts actifs.

### Activation sélective des experts

`dispatch_experts` (poids résidents) et `dispatch_experts_streaming` (poids
chargés à la demande) ne calculent un expert que pour les tokens qui le
sélectionnent :

```
out = zeros_like(x)
pour chaque expert e :
    (token_idx, slot_idx) = positions où topk_idx == e
    si aucune position : continuer          # expert non exécuté
    y = Expert_e(x[token_idx])               # seulement les tokens routés
    out[token_idx] += y * gates[token_idx, slot_idx]
```

Coût par token : attention + routeur + `top_k` experts, jamais les
`n_experts` experts. Le test `test_selective_expert_activation` accroche les
hooks des experts et vérifie que la somme des tokens traités par couche vaut
exactement `N × top_k` et qu'aucun expert ne traite tous les tokens.

Limites : pas de routage à capacité fixe (pas de perte de tokens) ; le
regroupement des tokens par expert est fait par masques booléens, sans noyau
`gather/scatter` groupé optimisé.

## 5. Stockage des experts et streaming SSD

### Format `ExpertStore` (`loom/streaming.py`)

```
<store>/
  manifest.json
  shared.safetensors
  experts/layer_00_expert_00.safetensors
  experts/layer_00_expert_01.safetensors
  ...
```

- `shared.safetensors` : embeddings, attention, normes, routeurs (tout sauf les
  poids des experts). En cas d'embeddings liés, `lm_head.weight` n'est pas
  dupliqué dans le fichier.
- Un fichier safetensors **par expert** (`gate_proj.weight`, `up_proj.weight`,
  `down_proj.weight`), ce qui permet de charger, évincer ou remplacer un expert
  individuellement.
- `manifest.json` : format (`loom-expert-store-v1`), config complète du modèle,
  dtype, `quant_bits` (0, 8 ou 4), `group_size`, fichier partagé, et pour chaque
  couche MoE la liste des fichiers et le nombre de paramètres par expert.

Safetensors est choisi pour la sécurité (pas de pickle), la lecture directe et
la portabilité (Python, Rust, C++, JavaScript).

### Cache LRU et chargement dynamique (`ExpertCache`)

1. Le routeur (résident) détermine les experts nécessaires pour les tokens du
   lot.
2. Pour chaque expert sélectionné, `cache.get(layer_idx, expert_id)` :
   - renvoie les tenseurs s'ils sont dans le cache (et met à jour la récence) ;
   - sinon, évince le(s) expert(s) le(s) moins récemment utilisé(s) si la
     capacité est atteinte, lit le fichier safetensors, déquantifie si
     nécessaire, déplace les tenseurs sur le device cible et les insère.
3. `StreamingMoE` exécute le SwiGLU fonctionnel sur les tokens routés avec les
   tenseurs chargés.

Le test `test_streaming_matches_resident_logits` vérifie que les logits et la
perte du modèle streaming sont égaux (à 1e-5 près en fp32) à ceux du modèle
résident. `test_streaming_with_cache_of_size_one_still_matches` force une
capacité de 1 (évictions à chaque token) et conserve la parité numérique.
`test_lru_eviction_order` vérifie l'ordre d'éviction.

### Gestion automatique du budget mémoire (`loom/memory.py`)

- `query_memory()` interroge `psutil.virtual_memory()` (RAM) et
  `torch.cuda.mem_get_info()` (VRAM libre) quand CUDA est disponible.
- `select_device("auto")` choisit CUDA s'il est disponible avec au moins
  512 Mio libres, sinon CPU. Les noms explicites passent par `backends.py`.
- Pour un cache d'experts :
  - `expert_bytes = max(numel_expert) × taille_element(dtype)` (taille une fois
    déquantifié en mémoire) ;
  - si `max_bytes` n'est pas fourni :
    `max_bytes = budget_fraction × mémoire libre` (VRAM si device CUDA, RAM
    sinon), avec `budget_fraction=0,5` par défaut ;
  - `capacité = max(1, floor(max_bytes / expert_bytes))`, plafonnée au nombre
    total d'experts du store (et éventuellement à `max_entries`).
- Le minimum de 1 garantit qu'un budget minuscule dégrade vers du streaming
  depuis le disque au lieu de bloquer. Les statistiques (`hits`, `misses`,
  `loads`, `evictions`, `resident_bytes`) sont exposées par `cache.stats()`.

Limites : cache synchrone (pas de prefetch asynchrone), un seul device pour le
cache, le budget par défaut est calculé à la création du cache (pas de
ré-évaluation dynamique en cours de génération).

## 6. Quantification progressive

`loom/quantization.py` implémente une quantification affine symétrique par
groupe le long de la dimension d'entrée (`group_size=64` par défaut) :

```
scale[o, g] = max(|W[o, g]|) / qmax      (plancher 1e-12)
q[o, g]     = clamp(round(W[o, g] / scale[o, g]), -qmax, qmax)
W_hat       = q * scale
```

- **8 bits** : `qmax = 127`, `qweight` stocké en `int8`, `scales` en `float32`.
- **4 bits** : `qmax = 7`, deux valeurs décalées (`q + 8`) empaquetées par octet
  (`low | high << 4`), `qweight` en `uint8`.
- `shape` (int64) conserve les dimensions d'origine ; le padding de groupe est
  tronqué à la déquantification.
- La quantification s'applique aux matrices 2D des experts
  (`quantize_expert_state_dict`) ; les tenseurs partagés restent dans le dtype
  du store (`float32`, `float16` ou `bfloat16`).

Le balayage progressif (`scripts/bench_quant.py`) évalue quatre étages :
`fp32` → `fp16` → `int8` → `int4`, en exportant le checkpoint vers un nouveau
store puis en mesurant la perte d'entropie croisée de validation via le runtime
streaming, ainsi que les octets sur disque. Dans ce pipeline, `fp16` est un
étage de stockage (les poids sont déquantifiés/rechargés en float32 pour le
calcul), tandis que `int8` et `int4` introduisent une erreur d'arrondi
supplémentaire.

**Limites** : quantification des poids uniquement ; pas de noyaux matmul INT8/INT4
spécialisés ; les activations restent en float32 dans le runtime streaming.
Les éventuelles erreurs de quantification sont bornées par `scale/2` par groupe
(vérifié dans `tests/test_quantization.py`).

## 7. Tokenizer et données

- `LoomTokenizer` : BPE byte-level entraîné avec la bibliothèque `tokenizers`
  (alphabet initial = les 256 octets, pré-tokenizer/decoder ByteLevel).
  Tokens spéciaux : `<|pad|>`=0, `<|bos|>`=1, `<|eos|>`=2, `<|unk|>`=3.
  Sauvegarde/chargement dans un unique `tokenizer.json`.
- `prepare_token_ids` retire les marqueurs Gutenberg, encode chaque document et
  ajoute `<|eos|>` ; écrit un flux `uint16` (`tokens.bin`).
- `TokenDataset` : `np.memmap` du flux, découpage train/validation en fin de
  flux (`val_fraction`, `min_val_tokens`), échantillonnage déterministe :
  `generator = make_generator(step, seed)` → positions de départ tirées par
  `torch.randint`. Reprendre un entraînement au pas `s` régénère exactement les
  mêmes lots à partir de `s`.

## 8. Pipeline d'entraînement

- `TrainConfig` : pas totaux `total_steps`, arrêt anticipé optionnel `max_steps`
  (l'horizon du planning de LR reste `total_steps`), batch, `seq_len`, accumulation de gradient, lr,
  warmup, décroissance cosinus (`min_lr_ratio`), weight decay, beta1/beta2,
  gradient clipping, intervalles de log/éval/sauvegarde, seed, device, AMP.
- Optimiseur `AdamW` avec deux groupes : weight decay sur les paramètres de
  dimension ≥ 2, aucun decay sur les vecteurs (normes).
- AMP : `torch.autocast("cuda", dtype=bfloat16)` si `amp=True` et device CUDA ;
  sinon float32. Pas de `GradScaler` (bf16 n'en a pas besoin).
- Perte : entropie croisée des logits (calculée en float32) + perte auxiliaire
  MoE.
- Évaluation : lots de validation fixes (graines dédiées), `val_loss`,
  `val_ce_loss`, `val_ppl`.
- Logs : `log.jsonl` (un enregistrement JSON par ligne), `summary.json`,
  `run_config.json`.
- Checkpoints : `save_checkpoint` écrit `model_state`, `optimizer_state`, `step`,
  `model_config`, `train_config` dans un fichier temporaire puis `os.replace`
  (atomique). Fichiers : `latest.pt`, `final.pt`, et `step_XXXXXX.pt` si
  `keep_step_checkpoints=true`.
- Reprise : `resume` recharge poids + état AdamW + pas courant et poursuit la
  boucle ; le test `test_checkpoint_resume_matches_uninterrupted_training`
  interrompt un run planifié sur 8 pas après 4 pas (`max_steps=4`), le reprend
  depuis `latest.pt` et vérifie que poids finaux et perte finale sont identiques
  (aux tolérances flottantes près) à un entraînement ininterrompu sur CPU.
  `max_steps` permet l'arrêt anticipé sans modifier l'horizon du planning LR.

## 9. Génération

`generate` est une boucle autoregressive sans gradient : à chaque pas, le
modèle prédit les logits du dernier token, applique température, top-k, top-p
(et pénalité de répétition optionnelle), tire le token suivant avec un
`torch.Generator` CPU graine fixée pour la reproductibilité, s'arrête sur EOS
ou après `max_new_tokens`. `generate_text` préfixe par `<|bos|>` et décode avec
le tokenizer. La génération fonctionne indifféremment sur le modèle résident
ou streaming, sans Ollama ni API externe.

## 10. Extensibilité vers d'autres backends

`loom/backends.py` définit `BackendInfo` + le protocole `Backend`
(`is_available`, `device`) et un registre. `cpu` et `cuda` sont implémentés ;
`vulkan`, `metal`, `arm64`, `webgpu`, `wasm` sont déclarés avec
`implemented=False` et lèvent `BackendNotImplemented` avec le plan associé.
Le format de stockage (safetensors + manifest JSON) et les codecs de
quantification (`quantize_weight`/`dequantize_weight`) sont indépendants de
PyTorch et destinés à être réutilisés par ces backends. Voir
[PORTABILITY.md](PORTABILITY.md).

## 11. Limites et travaux futurs

- KV cache et éventuellement attention fenêtrée / GQA optimisée.
- Entraînement avec experts hors mémoire (offload CPU/SSD, checkpointing des
  activations routées) pour dépasser la VRAM.
- Prefetch asynchrone des experts et chevauchement I/O–calcul.
- Noyaux de quantification INT8/INT4 et noyaux MoE groupés.
- Entraînement comparatif dense vs MoE à budget de tokens égal pour valider
  expérimentalement le gain de qualité par paramètre actif (les benchmarks
  actuels mesurent les paramètres, la latence et la mémoire ; voir
  docs/BENCHMARKS.md pour l'état exact des mesures).
- Backends natifs Vulkan/Metal/ARM64/WebGPU/WASM.
