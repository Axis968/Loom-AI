# Nérial 29,8 M · préentraînement de prose historique (essai séparé)

24 décembre 2026, fin de soirée. Le pilote de dialogue comm26 reste HOLD : 63 réponses TRAIN, 14 réponses DEV/12 familles, sans exemple DEV multitour qualifié, et le parent RAW r4 exact n'a pas été retrouvé. L'expérience ci-dessous utilise **un autre parent historique authentifié RAW r3**, dans une branche de recherche privée distincte, sans substitution de poids ou modification du protocole comm26.

## Protocole et résultats réellement mesurés

- Nérial 29 794 176 paramètres, FP32 CPU Linux, 3 threads, PyTorch 2.16.0+cpu, NumPy 2.3.5, Python 3.12.16.
- Prose humaine historique : trois œuvres d'auteurs distincts (9 044 tokens natifs TRAIN), deux œuvres d'auteurs différents réservées à la validation (3 358 tokens disponibles), éditions d'origine dans le domaine public, provenance et empreintes vérifiées. Attribution de transcription conservée dans le registre privé. Split fixé avant mesures. Pas de cibles générées, pas de dialogue ou DEV préexistant utilisé en apprentissage, aucune question du panel fermé lue. Contrôle de non-chevauchement exact par séquences de huit mots entre les nouveaux splits et contre les sources TRAIN/DEV existantes ; ne démontre pas l'absence de recouvrement avec toute la préhistoire du parent.
- 80 étapes AdamW (seed 241226, batch 2, bloc 128, LR 3e-5), 20 480 positions traitées, 35,75 s incluant mesures et sauvegarde ; pic RSS processus 1 046 Mio.

| Mesure | Avant | Après |
| --- | ---: | ---: |
| NLL prose de validation (1 024 positions) | 3,87016 | 3,70303 |
| Top-1 prose de validation | 362/1 024 | 365/1 024 |
| Loss premier et dernier minibatches train (contenus différents) | 3,66009 | 3,25534 |
| NLL sur 2 285 cibles de source DEV dialogue, diagnostic séparé après apprentissage | 4,16065 | 4,14521 |
| Cibles dialogue top-1 (teacher-forced) | 843/2 285 | 801/2 285 |
| Six consignes de diagnostic ouvertes (cap24), génération libre | 0/6 | 0/6 |

Le NLL de prose de validation baisse de 4,32 % sur la validation de ce pilote, sans amélioration conversationnelle. La précision top-1 de dialogue recule de 42 cibles. Le nouveau fichier de poids privé a été rechargé avec contrôle exact de tous les tenseurs ; parent, tokenizer et architecture conservés intacts. **Aucune promotion, aucun poids/binaire/donnée privée publiée.** Le moteur natif Tuiles16 précédemment livré reste distinct ; une amélioration d'inférence n'est pas un gain d'intelligence.

## Jalon suivant

Les nouveaux audits de dialogue n'ont ajouté aucune famille admissible. Préparer au moins huit nouvelles familles DEV humaines indépendantes (avec au moins un vrai échange multitour), provenance et droits établis. Des outils locaux de collecte et de précontrôle ont été vérifiés en privé ; aucun formulaire ne produit une admission automatique. Maintenir le parent RAW r4 et le protocole comm26 gelés. Ne pas annoncer de progression sur le panel blindé 26/32, qui n'a pas été exécuté ici.
