# LoomBench v0.1 — Nérial 15M / Intel Arc A750

Date : 2026-12-21. Rôle : BASE.
Commit local de référence déclaré : `e86a860c7155853e5e984d5fd933fcdc8bea09ea`.

## Protocole

Nérial Sanity, 15 099 264 paramètres, PyTorch 2.16.0+xpu, Intel Arc A750, FP32, batch 1. Inférence seule, synchronisation XPU, 5 préchauffages par phase. Prefill de 128 tokens (20 mesures), décodage KV de 8 étapes après un prompt de 64 tokens (5 mesures, hors prefill). Le premier decode intervient après le prefill : il ne mesure pas un démarrage à froid du pilote. Le test long de 100 décodages a été interrompu et exclu.

## Résultats transmis par l'opérateur

| Indicateur | Prefill | Decode KV (8 étapes) |
|---|---:|---:|
| Premier passage (ms) | 6908.3635 | 21131.2925 |
| Premier passage (tok/s) | 18.5283 | 0.3786 |
| Préchauffage total (s) | 0.334981 | 4.1587374 |
| Moyenne chaude (ms) | 63.995095 | 878.80328 |
| Médiane (ms) | 63.7869 | 907.5516 |
| P95 (ms) | 68.9569 | 934.5407 |
| Minimum (ms) | 60.9825 | 767.3929 |
| Maximum (ms) | 70.3573 | 934.5407 |
| Débit chaud (tok/s) | 2000.153293 | 9.103289 |

Latence moyenne par token généré : 109.85041 ms.
Pic alloué PyTorch : 65 019 392 octets ; pic réservé : 85 983 232 octets. Ces compteurs ne représentent pas toute la VRAM consommée.

## Intégrité et limites

L'opérateur rapporte un code retour 0, LOOMBENCH: PASS, CHECKPOINT INTEGRITY: PASS, aucun entraînement et checkpoint inchangé.

SHA-256 officiel précédemment déclaré : `9af4397bed8cee065feb2a2d90cd76568137c149e6e325b8722cc3f9c789582a`.

Empreinte avant et après dans le JSON transmis : `9af4397bed8cee065feb2a2d90cd76568137c149e6e325b87722cc3f9c789582a`.

Cette dernière contient 65 caractères et ne constitue pas un SHA-256 valide. Une erreur de transcription est possible mais non confirmée. L'intégrité n'a pas été vérifiée indépendamment pour ce rapport. Les mesures proviennent du PC de l'opérateur, non d'une reproduction sur GitHub.

Le prefill chaud est environ 108 fois plus rapide que le premier passage. Le decode chaud est environ 24 fois plus rapide que le premier decode. Le P95 decode est le maximum observé sur cinq mesures ; échantillon limité. Les débits prefill et génération ne sont pas interchangeables. Aucune conclusion sur la qualité conversationnelle ni sur la cause exacte du surcoût initial.

## Suite proposée

- Corriger ou confirmer l'empreinte dans le rapport source.
- Investiguer la parité numérique des gradients CPU/XPU.
- Valider Nérial 126M et préparer Nérial Chat Alpha 0.1, tokenizer FR/EN et corpus.
- Comparer ultérieurement CPU/XPU/CUDA selon un protocole identique.

Aucun nouveau test ni entraînement lancé pour cette publication. Aucun poids ni code du modèle modifié.
