# Portabilité — plan d'extension des backends

## État réel en v0.1

| Cible | État | Test / preuve |
|---|---|---|
| CPU (x86-64, PyTorch) | **Implémenté et testé** | suite pytest, benchmarks CPU |
| CUDA (NVIDIA RTX 5060, sm_120, PyTorch) | **Implémenté et testé** | tests CUDA + benchmarks CUDA |
| Vulkan | Déclaré, non implémenté | `BackendNotImplemented` |
| Metal | Déclaré, non implémenté | `BackendNotImplemented` |
| ARM64 | Déclaré, non implémenté | `BackendNotImplemented` |
| WebGPU | Déclaré, non implémenté | `BackendNotImplemented` |
| WASM | Déclaré, non implémenté | `BackendNotImplemented` |

`loom/backends.py` expose `list_backends()`, `get_backend(name)` et
`resolve_device(name)`. `BackendInfo.implemented` vaut `False` pour les cinq
cibles futures ; toute tentative d'utilisation lève `BackendNotImplemented`
avec le plan associé. Aucune de ces cibles n'est présentée comme opérationnelle.

## Ce qui est déjà portable

1. **Format de poids** : `ExpertStore` n'utilise que des safetensors + un
   manifeste JSON + des chaînes de caractères. Tous les langages disposent de
   lecteurs safetensors.
2. **Codecs de quantification** (`loom/quantization.py`) : formules symétriques
   par groupe, opérations élémentaires (abs, max, division, arrondi, clamp,
   empaquetage de nibbles) faciles à réimplémenter en shader ou en C/Rust.
3. **Découpage des responsabilités** : routeur (petit, résident) / experts
   (fichiers indépendants chargés à la demande) / cache LRU / budget mémoire.
   La politique de cache ne dépend pas de PyTorch.
4. **Contrat `Backend`** : `is_available()`, `device()` et, à terme, des
   primitives de calcul (matmul, softmax, RoPE, SwiGLU, SDPA) et de transfert
   mémoire. Le modèle ne doit pas connaître le backend concret.

## Plan par cible

### Vulkan (Linux/Windows, GPU NVIDIA/AMD/Intel)

- **Runtime** : C++ ou Rust (par ex. via `ash`/`vulkano` ou Kompute) avec
  shaders GLSL/SPIR-V : RMSNorm, RoPE, SDPA (tuiles en mémoire partagée),
  SwiGLU, matmul quantifié.
- **Streaming** : `mmap` des fichiers safetensors d'experts, `vkCmdCopyBuffer`
  vers des buffers de stockage par experts, cache LRU avec budget
  `VkPhysicalDeviceMemoryBudgetPropertiesEXT`.
- **Étapes** : (1) forward dense fp16 ; (2) tokenizer et embeddings ; (3) MoE
  avec experts résidents ; (4) chargement dynamique par fichiers ; (5)
  quantification int8/int4.
- **Défis** : gestion fine de la mémoire, synchronisation des files, absence de
  noyaux BLAS tout faits.

### Metal (macOS, Apple Silicon)

- **Runtime** : Metal Performance Shaders / MPSGraph ou portage MLX.
- **Streaming** : mémoire unifiée ; cache LRU en RAM avec `mmap` des fichiers
  safetensors ; budget via `os_proc_available_memory()` ou API Metal.
- **Étapes** : réutiliser la structure Python pour valider numériquement, puis
  portage Swift/C++ des noyaux critiques.
- **Défis** : mémoire unifiée (RAM = VRAM), donc le budget devient un unique
  réservoir ; disponibilité des types réduits selon les puces.

### ARM64 (serveurs, mobiles, Raspberry Pi, Apple via Metal)

- **Runtime** : noyaux C/C++ ou Rust avec intrinsèques NEON, ou backend PyTorch
  ARM64 (CPU) dans un premier temps.
- **Optimisations** : matmul quantifié `i8mm`/`dotprod`, alignement mémoire,
  streaming depuis stockage flash/eMMC/UFS.
- **Étapes** : (1) compiler la référence CPU et vérifier la parité des logits
  avec les tests existants ; (2) remplacer les noyaux chauds par des noyaux
  vectorisés ; (3) mesurer latence et bande passante de chargement des experts.
- **Défis** : bande passante mémoire et I/O limitées ; le streaming d'experts
  est justement adapté aux appareils à mémoire contrainte.

### WebGPU (navigateurs, Electron, Tauri)

- **Runtime** : WGSL ; files de commandes pour matmul tuilé, softmax, RoPE,
  SwiGLU ; `GPUBuffer` pour les poids.
- **Streaming** : découper les experts en fichiers safetensors servis via HTTP
  `Range` ou stockés dans IndexedDB/Cache Storage ; ne charger que les experts
  routés ; cache LRU plafonné par `maxBufferSize` et la mémoire du navigateur.
- **Étapes** : (1) exporteur Python vers un format plat adapté au GPU web
  (métadonnées + offsets) ; (2) forward dense ; (3) top-k routing dans un
  compute shader ; (4) chargement asynchrone des experts sélectionnés.
- **Défis** : pas de pointeurs, limites de tailles de buffers, coût de
  transfert CPU↔GPU, hétérogénéité des navigateurs.

### WASM (navigateur + WASI)

- **Runtime** : WASM SIMD128 (C/C++ ou Rust compilé avec `wasm32-unknown-unknown`
  ou `wasm32-wasi`) ; threads optionnels.
- **Streaming** : WASI pour les fichiers locaux d'experts ; dans le navigateur,
  `fetch` avec en-têtes `Range`.
- **Étapes** : (1) noyaux référence en C/Rust compilés en WASM validés contre
  les tests dorés de `loom` ; (2) quantification int8/int4 pour réduire la
  bande passante ; (3) pipeline MoE avec cache LRU en mémoire linéaire.
- **Défis** : performances des matmuls face à un backend natif, mémoire WASM
  limitée (souvent 32 bits), chargement initial.

## Stratégie de validation pour chaque backend

1. **Tests de parité numérique** : mêmes entrées, mêmes poids safetensors que la
   référence PyTorch ; tolérances explicites (ex. `< 1e-4` en fp32).
2. **Tests du store** : lecture du même `ExpertStore`, vérification des tailles
   et de l'ordre LRU.
3. **Benchmarks reproductibles** : mêmes formes, seeds et métriques que
   `scripts/bench.py` (latence, tokens/s, mémoire de crête, octets lus sur
   disque).
4. **Critère de passage** : un backend n'est marqué `implemented=True` dans
   `loom/backends.py` qu'après ces tests exécutés et consignés dans
   `docs/BENCHMARKS.md`.
