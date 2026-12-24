# Nérial 29,8 M : essais de compression et moteur natif

**24 décembre 2026, bilan de recherche.** La référence reste Opti24 (r3, FP32) ; ces essais ne constituent ni un entraînement ni une nouvelle release. Le même tokenizer, les mêmes plafonds et le même modèle de départ (29 794 176 paramètres) sont utilisés. Les projections quantifiées sont des approximations des poids, pas un modèle plus intelligent.

## Compression accélérée : débit et mémoire

CPU Linux x86-64, trois threads, ONNX Runtime 1.23.2. Six paires A/B alternées, douze processus distincts, cache du système chaud. Décodage glouton à chaud sur une charge de 24 décisions ; aussi une trajectoire fixée de 32 décisions (mêmes entrées pour les deux moteurs) et pic RSS du processus entier. Les variantes utilisent une quantification des projections avec précompactage et noyaux entiers. Aucune mesure GPU ni d'énergie.

| Mesure (médiane) | Opti24 FP32 | Q4 accéléré | Variation |
| --- | ---: | ---: | ---: |
| Mémoire active, pic du processus | 184,67 Mio | 111,69 Mio | −39,5 % |
| Décodage libre chaud | 175,35 tokens/s | 455,63 tokens/s | +159,8 % |
| Décodage, trajectoire fixée | 172,26 tokens/s | 446,15 tokens/s | +159,0 % |
| Temps CPU par décision fixée | 12,53 ms | 3,44 ms | −72,6 % |

Les six paires favorisent Q4 sur chacune de ces mesures. Le gain de débit dépasse l'objectif de +90 % sur cette charge ; la réduction de mémoire active de 90 % n'est pas atteinte. D'autres variantes sans accélération réduisent la mémoire davantage, mais ralentissent fortement le décodage. Ces chiffres ne se comparent pas directement à d'anciennes campagnes effectuées sur d'autres charges.

**Verdict qualité : non retenu comme défaut.** Sur huit contrôles diagnostiques supplémentaires, FP32 et Q4 rapide obtiennent chacun 0/8 réponses exactes ; seulement 2/8 productions complètes sont identiques. Sur les 14 réponses DEV (2 285 cibles assistant et EOS), les premiers choix conditionnés par les mêmes entrées concordent à 2 148/2 285 (94,0 %). La perte moyenne reste proche (4,607957 → 4,607988), mais cela ne démontre pas une qualité conversationnelle préservée. La génération libre peut amplifier une décision différente. Ces huit contrôles et les données DEV ne sont pas le panel privé de 32 cas. Les poids FP32 de référence sont conservés.

### Compromis INT8 sélectif

Sur quatre autres paires de processus, une variante ne quantifiant que huit projections FFN centrales réduit le pic de 184,65 à 157,42 Mio (−14,7 %) et le débit libre chaud passe de 235,68 à 243,00 tokens/s (+3,1 %). Avec précompactage sélectif, 167,13 Mio (−9,5 %) et 263,45 tokens/s (+11,8 %), contre la même référence de cette série. Les deux variantes concordent sur 8/8 productions diagnostiques, toujours 0/8 correctes. La parité n'est pas garantie sur toutes les entrées : conserver le moteur de référence.

## Moteur natif FP32 : même calcul sans liaison Python/NumPy lourde

Quatre paires A/B alternées sur CPU Linux, trois threads, huit nouveaux processus, trois répétitions des charges. Pic RAM : 186,29 → 171,63 Mio (−7,9 %, 4/4 paires). Chargement du moteur : 370,36 → 140,73 ms (−62,0 %, 4/4 paires ; une autre série de six paires mesure 199,27 → 130,42 ms). Quatre tours : 370,93 → 348,92 ms (−5,9 %, seulement 2/4 paires en faveur du natif), débit de décodage 165,33 → 177,46 tokens/s (+7,3 %, 3/4). Le gain de débit est variable, le gain de mémoire et de chargement est plus cohérent. Les 142 choix contrôlés et 290 816 logits concordent bit à bit dans le contrôle séparé ; les huit diagnostics donnent les mêmes sorties, sans répondre correctement. Le contrôle final en lecture seule (quatre paires supplémentaires) mesure 185,33 → 171,44 Mio (−7,5 %), 188,93 → 112,57 ms de chargement, mais 81,48 → 85,90 ms sur la charge courte. Les 290 816 logits concordent également bit à bit. C'est un candidat de recherche, non une nouvelle distribution Windows.

## Données et qualité : seuil inchangé

Dix archives publiques de [Wikipédia:Oracle 2013](https://fr.wikipedia.org/wiki/Wikip%C3%A9dia:Oracle/semaine_13_2013) ont été dépouillées : 186 sujets, sept alternances initiales A–B–A–B, six avec liens de parenté explicites ; aucun nouvel échange admissible après les contrôles de provenance, contenu et longueur. Les semaines sont les unités de séparation, pas les messages. La revue d'autres pistes humaines (dont entretiens et débats) ne fournit pas non plus de nouvelle famille qualifiée. Ces nombres ne sont pas cumulés avec ceux d'un ancien journal partiel.

Le corpus qualifié restauré contient 63 réponses TRAIN distinctes (44 familles), 14 réponses DEV (12 familles) et zéro échange DEV multi-tour qualifié. Seuil gelé : 50 cibles TRAIN distinctes, 20 réponses DEV et 20 familles DEV, au moins un vrai échange DEV multi-tour ; part tourisme ≤ 40 %. Le pilote reste en attente : aucune mise à jour des poids dans cette campagne. Dernier score sur le panel distinct de 32 cas : 0/32. Le modèle reste expérimental.

## Limites et disponibilité

Ni performance CPU Windows, ni GPU, ni VRAM, ni watts mesurés dans cette campagne. Aucun nouveau modèle, binaire, tokenizer, corpus de dialogue ou poids ne sont distribués par ce rapport. Les mesures sont internes et la parité est bornée aux cas effectivement vérifiés. [Référence Opti24](2026-12-24-nerial-opti24.md) · [État du projet](../ETAT-DU-PROJET.md).


Une [campagne ultérieure le même jour](2026-12-24-nerial-tuiles16.md) étudie un noyau FP16/FP32 plus conservateur et le partage de session ; les résultats ci-dessus restent les mesures originales.
