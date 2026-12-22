# Loom AI — Development roadmap

## Jalon actuel : pilote documentaire local

- [x] Studio 0.6 : exécutable de test Windows, vrai Nérial Dialogue B local et interface 0.4.1.
- [x] Poursuite expérimentale et compression mesurées ; le candidat général n’a pas franchi le seuil de remplacement.
- [x] Contrat des résultats et format de démo synthétique, sans accès au test indépendant.
- [ ] Intégrer et mesurer un moteur de comparaison local ; faire fonctionner les six exemples publics.
- [ ] Vérifier les citations et les cas sans réponse sur le test indépendant.
- [ ] N’envisager un pilote qu’après validation des seuils du [protocole documentaire](pilot/).

## Nérial

- [x] CPU Sanity, tests de reprise, trois configurations et manifeste SHA-256.
- [x] Coordination hors ligne des tâches et contrôle des rapports.
- [x] Intégrer Phase 1 et vérifier la CI CPU sur la branche principale.
- [ ] Publier séparément l’initialisation vérifiée si elle est approuvée.
- [ ] Comparer les trois postes sur le même commit, documenter VRAM et erreurs CUDA/XPU.
- [ ] Valider provenance, déduplication, séparation train/dev, tokenizer et budgets.
- [ ] Mesurer Validation sur un essai borné avant toute décision concernant Base.
- [ ] Évaluer les coûts de communication avant un entraînement multi-machine. Mesurer le bénéfice du MoE face au dense.

## Historique Micro et feuille de route initiale

> **Statut au 2026-12-21** : le prototype LOOM Micro v0.1 (MoE Transformer
> PyTorch, stockage d'experts indépendant, quantification, entraînement et
> génération locaux, benchmarks mesurés) a été intégré au dépôt — voir
> [README.md](README.md) et [docs/BENCHMARKS.md](docs/BENCHMARKS.md). La
> feuille de route ci-dessous reste le cadre de départ ; toutes les cases ne
> sont pas cochées pour autant.

This roadmap describes **proposed work**, not completed features.

## Phase 0 — Foundation
- [x] Create project repository
- [x] Write initial README, roadmap and contribution guidelines
- [ ] Agree on language, runtime, initial operating system and license
- [ ] Add basic CI when executable code is introduced

**Exit criterion:** collaborators agree on project layout and technical decisions.

## Phase 1 — Hardware discovery (first contributor task)
- [ ] Detect CPU model, logical cores, OS and available RAM
- [ ] Detect GPU and VRAM if available through a supported API
- [ ] Return a stable structured response (e.g. JSON)
- [ ] Handle missing permissions and unsupported sensors
- [ ] Document exact test machine and results
- [ ] Add automated tests where practical

**Exit criterion:** hardware reporting works on a reference computer, and missing values are explicitly marked unknown.

## Phase 2 — Minimal inference
- [ ] Compare existing inference backends (e.g. llama.cpp)
- [ ] Run one small model locally
- [ ] Expose a minimal request/response interface
- [ ] Record model identity, quantization and memory use

**Exit criterion:** a reproducible local inference demo with measured results.

## Phase 3 — Adaptive routing
- [ ] Define a small set of task categories
- [ ] Implement simple auditable routing rules first
- [ ] Provide fallback when preferred model does not fit memory
- [ ] Compare routing quality against a single-model baseline

## Phase 4 — Resource management
- [ ] Load/unload separate models on demand
- [ ] Apply configurable RAM/VRAM ceilings
- [ ] Implement cancellation and error recovery
- [ ] Investigate caching with a measurable baseline

## Phase 5 — Quality and efficiency
- [ ] Record tokens/sec, first-token latency, peak RAM/VRAM
- [ ] Evaluate representative tasks against baseline answers
- [ ] Measure energy only with appropriate measurement tools
- [ ] Report methodology and hardware with every benchmark

## Phase 6 — Productization
- [ ] Define stable API
- [ ] Build optional UI
- [ ] Package tested desktop releases
- [ ] Expand platform support only after verification

## Research backlog (not promises)
MoE, sparse activation, speculative decoding, early-exit inference, distillation, ARM/mobile backends and WebGPU. Each needs feasibility analysis and measured evaluation before adoption.

## Collaboration rule
Favor **small, reviewed PRs**. Keep scope narrow enough for contributors with limited Claude / OpenCode token budgets.
