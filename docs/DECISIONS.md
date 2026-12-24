# Journal des décisions techniques (ADR)

ADR-001 à ADR-019 documentent LOOM Micro v0.1. Les décisions ultérieures nomment explicitement le modèle concerné. Statuts : **Adoptée** (implémentée et
testée), **Prévue** (planifiée, non implémentée).

---

## ADR-001 — Transformer décodeur pré-norm moderne (RMSNorm, RoPE, SwiGLU)

- **Contexte** : il faut une véritable architecture Transformer, stable à
  l'entraînement, sans composants propriétaires.
- **Décision** : bloc pré-norm `x + Attn(RMSNorm(x))`, `x + FFN(RMSNorm(x))`,
  RMSNorm, RoPE, attention causale via `scaled_dot_product_attention`
  (`is_causal=True`), FFN SwiGLU sans biais, GQA supporté (`n_kv_heads`
  configurable, MHA par défaut).
- **Conséquences** : pas de biais (moins de paramètres, plus simple à
  quantifier) ; `SDPA` choisit le noyau optimisé selon le device ; les tests
  couvrent forme, causalité et gradients.
- **Statut** : Adoptée.

## ADR-002 — Dimensionnement de LOOM Micro v0.1 (`micro_moe`)

- **Contexte** : cible 50–150 M de paramètres, priorité à la qualité par
  paramètre actif, et exécution possible sur GPU 8 Go / CPU.
- **Décision** : `vocab_size=4096`, `d_model=512`, `n_layers=8`, `n_heads=8`,
  `expert_d_ff=640`, 8 experts, `top_k=2`, embeddings liés. Résultat :
  **73 441 792 paramètres totaux**, **26 255 872 actifs par token** (35,8 %),
  soit ~294 Mo en fp32 pour les poids.
- **Conséquences** : tient largement dans 8 Go de VRAM pour l'inférence et
  l'entraînement petit lot (AdamW fp32 ≈ 3× la taille des poids, activations
  modérées) ; deux baselines denses sont définies pour comparer.
- **Statut** : Adoptée (comptage vérifié par test).

## ADR-003 — MoE sur toutes les couches, `moe_every` configurable

- **Contexte** : les couches MoE augmentent la capacité sans augmenter le coût
  actif, mais multiplient les petits tenseurs et les accès disque.
- **Décision** : `moe_every=1` pour `micro_moe` (8 couches MoE). Le champ
  `moe_every` permet des architectures alternées (ex. `moe_every=2` dans les
  tests) ou entièrement denses (`use_moe=False`).
- **Conséquences** : 64 fichiers d'experts indépendants ; le benchmark peut
  comparer dense et adaptatif avec le même code de modèle.
- **Statut** : Adoptée.

## ADR-004 — Routeur linéaire top-2 en float32 + perte auxiliaire Switch

- **Contexte** : il faut un routeur entraînable, stable en mixed precision, avec
  un mécanisme explicite d'équilibrage de charge.
- **Décision** : routeur linéaire sans biais `d_model → n_experts`, logits et
  softmax en float32, sélection top-k, portes normalisées, perte auxiliaire
  `n_experts * Σ f_i P_i` (f détachée, P avec gradient), coefficient 0,01.
- **Conséquences** : gradients garantis vers le routeur (test dédié) ; le
  coefficient et les statistiques par couche sont observables pour les
  benchmarks ; pas de routage à capacité fixe (aucun token perdu, mais pas de
  garantie d'équilibre parfait).
- **Statut** : Adoptée.

## ADR-005 — Dispatch sélectif par token (calcul uniquement des experts choisis)

- **Contexte** : l'intérêt du MoE est de ne pas exécuter les experts inactifs.
- **Décision** : pour chaque expert `e`, masque `topk_idx == e`, extraction des
  seuls tokens concernés, calcul SwiGLU sur ce sous-ensemble, accumulation
  pondérée par les portes. Aucun calcul pour un expert sans token.
- **Conséquences** : coût actif réel proportionnel à `top_k` ; boucle Python sur
  les experts (légère latence d'orchestration, surtout côté GPU) ; test mesurant
  exactement `N × top_k` tokens-experts traités par couche.
- **Statut** : Adoptée.

## ADR-006 — Entraînement avec experts résidents, inférence avec experts streamés

- **Contexte** : le streaming SSD est simple en inférence, mais un entraînement
  avec poids d'experts hors mémoire et gradients nécessite un checkpointing
  complexe (chargement/déchargement par micro-lot, recalcul).
- **Décision** : `MoE` résident (tous les experts dans le module) pour
  l'entraînement et l'export ; `StreamingMoE` + `ExpertCache` + `ExpertStore`
  pour l'inférence. `load_streaming_model` reconstruit le modèle depuis le
  store et branche le cache ; le modèle résident exporte les mêmes poids.
- **Conséquences** : entraînement de 73 M sur 8 Go VRAM (poids + AdamW +
  activations) ; la parité résident/streaming est vérifiée numériquement ;
  l'entraînement hors mémoire reste un objectif futur.
- **Statut** : Adoptée.

## ADR-007 — Un fichier safetensors par expert + poids partagés + manifeste JSON

- **Contexte** : exigence de stockage indépendant des poids de chaque expert,
  avec chargement/déchargement dynamique.
- **Décision** : `shared.safetensors` pour tout ce qui n'est pas expert
  (embedding, attention, normes, routeurs) ; un
  `experts/layer_XX_expert_YY.safetensors` par expert ; `manifest.json`
  (`loom-expert-store-v1`) décrivant config, dtype, quantification, fichiers et
  tailles. `lm_head.weight` est omis du fichier quand les embeddings sont liés
  (safetensors interdit les stockages partagés) et ré-aliasé au chargement.
- **Conséquences** : granularité de chargement maximale, format sûr et portable
  (pas de pickle), inspection facile ; beaucoup de petits fichiers pour les
  très grands modèles (agrégation/paquet possible plus tard).
- **Statut** : Adoptée.

## ADR-008 — Cache LRU avec budget automatique RAM/VRAM

- **Contexte** : le nombre d'experts chargés simultanément doit s'adapter à la
  mémoire disponible de l'appareil.
- **Décision** : `ExpertCache` LRU (`OrderedDict`), capacité calculée par
  `floor(budget / expert_bytes)` avec `budget = budget_fraction × mémoire libre`
  par défaut (VRAM si CUDA, RAM sinon, `budget_fraction=0.5`), plafonnée au
  nombre total d'experts, minimum 1. Surcharges explicites `max_bytes` et
  `max_entries` pour les tests et les benchmarks.
- **Conséquences** : comportement déterministe et testable ; un budget trop
  petit provoque des évictions à chaque pas mais reste fonctionnel ; pas de
  ré-évaluation du budget en cours d'exécution ni de prefetch asynchrone.
- **Statut** : Adoptée.

## ADR-009 — Quantification progressive par groupes : fp32 → fp16 → int8 → int4

- **Contexte** : réduire les octets stockés/transférés pour les experts, avec
  une dégradation contrôlable et mesurable.
- **Décision** : quantification affine symétrique par groupes de 64 le long de
  la dimension d'entrée ; int8 (`int8`, `qmax=127`) et int4 (deux nibbles
  décalés +8 empaquetés par `uint8`, `qmax=7`), échelles `float32`, métadonnées
  `shape` ; déquantification avant le matmul. Le store accepte un `dtype`
  (`float32`/`float16`/`bfloat16`) et `quant_bits` (8/4/None). Le balayage
  `bench_quant.py` évalue les quatre étages sur la perte de validation.
- **Conséquences** : jusqu'à ~4× (int8) et ~7× (int4) de réduction des octets
  experts sur disque ; coût de déquantification à chaque chargement ; dans le
  runtime streaming v0.1, le calcul reste en float32 (poids seulement, pas de
  noyaux INT).
- **Statut** : Adoptée.

## ADR-010 — Tokenizer BPE byte-level via `tokenizers`, tokens spéciaux 0–3

- **Contexte** : il faut un tokenizer entraînable, rapide, compact et
  reproductible, sans dépendre d'un tokenizer tiers préexistant.
- **Décision** : entraînement BPE byte-level avec la bibliothèque Rust
  `tokenizers` (alphabet initial de 256 octets, pré-tokenizer/decoder
  ByteLevel), vocabulaire 4096, tokens spéciaux `<|pad|>`=0, `<|bos|>`=1,
  `<|eos|>`=2, `<|unk|>`=3. Enveloppe `LoomTokenizer` avec `train/load/save/
  encode/decode`.
- **Conséquences** : entraînement rapide sur plusieurs Mo de texte, round-trip
  exact des accents/emoji (testé), aucune dépendance réseau à l'inférence ;
  le tokenizer n'est pas la contribution de recherche, d'où le choix d'une
  implémentation éprouvée plutôt qu'un BPE maison.
- **Statut** : Adoptée.

## ADR-011 — Embeddings liés et initialisation résiduelle réduite

- **Contexte** : limiter les paramètres inactifs (tête de sortie) et stabiliser
  un Transformer profond de 8 couches.
- **Décision** : `tie_embeddings=true` (poids partagé embedding / `lm_head`) ;
  initialisation normale `0.02`, puis `o_proj.weight` et `down_proj.weight`
  (attention et experts/FFN) initialisés avec `0.02 / sqrt(2 * n_layers)`.
- **Conséquences** : ~2,1 M de paramètres économisés ; le comptage actif compte
  la table liée une fois ; `tie_embeddings=false` reste supporté.
- **Statut** : Adoptée.

## ADR-012 — Données en flux `uint16` memmap et lots déterministes par (seed, step)

- **Contexte** : exigence de benchmarks reproductibles et de reprise exacte de
  l'entraînement.
- **Décision** : `prepare_data.py` écrit un flux `uint16` (`tokens.bin`) ;
  `TokenDataset` le mappe en mémoire et coupe train/validation en fin de flux ;
  chaque pas tire ses positions de départ via
  `torch.Generator.manual_seed(seed * 1_000_003 + data_step)`. L'évaluation
  utilise des graines dédiées (`900_000_000 + i`).
- **Conséquences** : la reprise ne dépend d'aucun état de RNG global pour les
  données ; la même graine donne les mêmes lots sur CPU/CUDA ; le format est
  limité à `vocab_size < 65536`.
- **Statut** : Adoptée.

## ADR-013 — Checkpoints atomiques et explicites (`loom-ckpt-v1`)

- **Contexte** : pouvoir reprendre poids + optimiseur + configuration sans
  corruption en cas d'arrêt.
- **Décision** : `torch.save` dans un fichier `.tmp` puis `os.replace` ; contenu
  `{format, step, model_state, optimizer_state, extra{model_config,
  train_config}}` ; rechargement via `torch.load(..., weights_only=False)` car
  le checkpoint contient des métadonnées et l'état AdamW. Sauvegardes
  `latest.pt`, `final.pt`, `step_XXXXXX.pt` (optionnel via
  `keep_step_checkpoints`).
- **Conséquences** : reprise exacte testée sur CPU ; les checkpoints sont des
  fichiers Python/pickle de confiance (ne pas charger de checkpoint externe non
  fiable) ; le format de déploiement portable reste l'`ExpertStore` safetensors.
- **Statut** : Adoptée.

## ADR-014 — Backends Vulkan/Metal/ARM64/WebGPU/WASM déclarés mais non implémentés

- **Contexte** : l'architecture doit être extensible vers ces cibles sans
  prétendre qu'elles fonctionnent déjà.
- **Décision** : registre `loom/backends.py` avec `BackendInfo.implemented` ;
  `cpu` et `cuda` opérationnels ; les cinq autres cibles sont des objets
  `_PlannedBackend` (`implemented=False`) dont `device()` lève
  `BackendNotImplemented` en décrivant le plan. Un test vérifie ce comportement.
- **Conséquences** : le contrat d'interface est stable et testé, la roadmap est
  explicite (`docs/PORTABILITY.md`), aucune fausse fonctionnalité.
- **Statut** : Adoptée (portabilité future : Prévue).

## ADR-015 — Pas de KV cache en v0.1

- **Contexte** : prioriser l'architecture neuronale et le moteur d'entraînement
  plutôt que l'optimisation de l'interface de génération.
- **Décision** : génération par réévaluation complète du préfixe (tronqué à
  `max_seq_len`). Aucun cache K/V.
- **Conséquences** : code simple et correct, testé ; la génération est plus
  lente qu'avec un KV cache, en particulier en mode streaming où les experts
  sont rechargés à chaque token ; le KV cache est le premier chantier
  d'optimisation d'inférence.
- **Statut** : Adoptée.

## ADR-016 — Benchmarks reproductibles et référence Qwen3 8B uniquement étalonnée

- **Contexte** : comparer dense vs adaptatif et situer LOOM par rapport à un
  modèle local de référence sans confondre référence et dépendance.
- **Décision** : `scripts/bench.py` mesure paramètres totaux/actifs, latence
  d'inférence, latence d'un pas d'entraînement (forward+backward+AdamW) et
  mémoire de crête sur les trois presets, avec seed, formes et environnement
  sauvegardés en JSON. `scripts/bench_quant.py` mesure les étages de
  quantification. `scripts/reference_ollama_bench.py` interroge Ollama
  (`qwen3:8b`) uniquement pour mesurer son débit sur la même machine. Aucun
  chemin du code `loom/` n'importe Ollama ou un client réseau.
- **Conséquences** : les résultats sont datés, associés à un commit et à un
  matériel ; Qwen3 8B (8,2 Mds de paramètres) n'est pas comparable en qualité à
  un prototype de 73 M entraîné sur ~1 M de tokens — seule l'efficacité
  matérielle est mise en regard.
- **Statut** : Adoptée.

## ADR-017 — Corpus français du domaine public (Project Gutenberg)

- **Contexte** : le modèle doit réellement générer du texte à partir de ses
  propres poids, avec des textes français libres de droits.
- **Décision** : quatre œuvres du domaine public (Verne, Dumas, Hugo,
  Flaubert) téléchargées par `scripts/download_gutenberg.py`, nettoyées des
  en-têtes/pieds Gutenberg, tokenizées en BPE 4096. Les fichiers bruts et
  transformés sont ignorés par Git et reproductibles par script.
- **Conséquences** : corpus d'environ 3,85 Mo de texte brut (~1 M de tokens)
  suffisant pour un prototype et des benchmarks reproductibles ; qualité
  linguistique volontairement limitée à ce budget d'entraînement.
- **Statut** : Adoptée.

## ADR-018 — Pas d'interface graphique en v0.1 ; tests CPU et CUDA

- **Contexte** : consigne explicite de commencer par l'architecture neuronale
  et le moteur d'entraînement.
- **Décision** : aucun frontend graphique ; CLI et scripts uniquement. La suite
  `pytest` s'exécute sur CPU (et détecte CUDA pour les tests de backend) ; les
  benchmarks et l'entraînement principal sont exécutés sur CUDA quand
  disponible.
- **Conséquences** : périmètre maîtrisé et vérifiable ; l'interface viendra
  après validation du cœur.
- **Statut** : Adoptée.

## ADR-019 — Arrêt anticipé `max_steps` distinct de l'horizon `total_steps`

- **Contexte** : pour tester la reprise exacte d'un entraînement interrompu, il
  faut arrêter un run à mi-parcours tout en conservant le même planning de
  learning rate qu'un run ininterrompu de même horizon. Utiliser un
  `total_steps` plus petit change le cosinus et produit des poids différents —
  ce qui avait fait échouer le premier test de reprise.
- **Décision** : `TrainConfig.max_steps` (optionnel) borne la boucle
  d'entraînement ; `total_steps` reste l'horizon du planning warmup+cosinus.
  CLI : `scripts/train.py --max-steps`. Le test de reprise compare un run
  planifié sur 8 pas interrompu à 4 pas puis repris depuis `latest.pt`, et un
  run ininterrompu de 8 pas.
- **Conséquences** : reprise exacte (poids et perte) sur CPU ; sémantique
  explicite entre horizon et point d'arrêt.
- **Statut** : Adoptée.

## ADR-020 — Nérial 29,8 M : séparer vitesse d'inférence et qualité du dialogue (24 décembre 2026)

- **Décision** : conserver les poids de référence ; Opti24 CPU a des gains mesurés et une parité des choix sur le panel testé. Ne pas promouvoir le candidat XPU plus lent. La reprise d'un essai dialogue dépend du seuil de diversité et du contrôle multi-tour décrits dans la [feuille de route](../ROADMAP.md).
- **Conséquences** : pas de promotion dans Studio sur la seule baisse de mémoire. Les cas et réponses de test restent privés ; seuls les résultats agrégés sont publiés.
- **Statut** : Adoptée pour le protocole de recherche. [Rapport](benchmarks/2026-12-24-nerial-opti24.md).


## ADR-021 — Nérial 29,8 M : la compression ne vaut pas validation (24 décembre 2026)

- **Décision** : conserver Opti24 comme profil de référence ; Q4 accéléré est plus rapide mais modifie des générations, donc ne pas l'adopter comme défaut. Le moteur natif FP32 reste un candidat d'efficacité à vérifier sur les plateformes cibles.
- **Statut** : recherche, non publié comme modèle ou application. [Mesures](benchmarks/2026-12-24-nerial-compression.md).
