# Nérial 29,8 M · Éco, préremplissage et QA de fidélité

**24 décembre 2026, campagne de 20 h 06–20 h 30 (Paris).** Mesures CPU Linux EPYC ; pas une mesure du Ryzen ou de l'Arc A750 de l'équipe. Poids d'origine intacts, aucun nouvel entraînement. Opti24 FP32 reste la référence ; les variantes sont privées et optionnelles.

## Nombre de threads Tuiles16

Quatre répétitions dans des processus neufs pour chaque configuration, ordre alterné (32 processus au total, 4 CPU autorisés, 6 mini-diagnostics, 360 tokens émis par processus). Les 192 sorties mesurées concordent entre configurations, mais 0/6 diagnostics sont corrects dans chacune.

| Noyau / passage | Débit de réponse (tokens/s) | Temps CPU (s) | Pic RSS (Mio) | Préfill 512 (ms, série séparée) |
| --- | ---: | ---: | ---: | ---: |
| AVX2 forcé, 3T → 2T | 313,24 → 316,15 | 2,233 → 1,783 (−20,2 %) | 116,83 → 116,47 | 225,91 → 297,87 (+31,9 %) |
| AVX-512, 3T → 1T | 391,37 → 372,24 (−4,9 %) | 1,751 → 0,966 (−44,8 %) | 116,34 → 116,84 | 122,26 → 209,51 (+71,4 %) |

Profil éco facultatif : le temps CPU baisse, mais les longs contextes sont plus lents. La RAM ne baisse pas matériellement dans cette comparaison de threads. La série 512 utilise des entrées fixées, 4 processus × 4 répétitions par profil. Les secondes CPU ne sont pas des watts.

## Préremplissage AVX2 en blocs de cache

Sur 2 séries indépendantes de 6 paires, un noyau de recherche L1/B64 réduit le préremplissage 512 de 258,06 → 217,86 ms puis 253,76 → 191,62 ms (12/12 paires plus rapides, par rapport à Tuiles16 AVX2). L'application conservatrice aux lots de 96 lignes ou plus donne 273,31 → 211,60 ms (−22,6 %, 6/6), débit de réponses courtes 295,65 → 299,38 tokens/s, RSS128,79 →129,23 Mio. AVX-512 régresse avec ce blocage et reste inchangé.

Comparaison séparée sur 4 paires de processus avec Opti24 FP32 : 168,88 → 303,50 tokens/s (+79,7 %), 186,32 → 128,91 Mio (−30,8 %), temps CPU3,365 →1,874 s (−44,3 %). Mais le préremplissage 512 demeure plus lent que la référence FP32 : 174,31 →215,88 ms. Six réponses identiques, 0/6 correctes des deux côtés. Ne pas mélanger ces séries ni conclure à un gain de RAM par rapport à Tuiles16 AVX2.

## Limites de fidélité désormais observées

Un dépistage de 46 728 positions sur 216 suites synthétiques de termes français a retrouvé deux inversions du prochain token top-1, confirmées sur les graphes livrés. En génération libre (648 consignes diagnostiques corrélées, plafond 24), 646/648 textes, tokens et arrêts identiques entre Opti24 FP32 et Tuiles16 ; les deux divergences ont été reproduites en AVX2 et AVX-512, à un et trois threads. Elles ne sont pas des exemples d'un jeu de validation indépendant et ne mesurent pas la qualité conversationnelle. Les valeurs de faible marge top-2 sont une piste de détection, non une garantie de parité.

## Diagnostic indépendant du lien question/réponse

12 familles DEV humaines existantes, 144 appariements question/réponse, évaluation conditionnée du début des réponses (8 tokens). La vraie question arrive première pour 1/12 réponses (niveau attendu par hasard dans cette tâche), et gagne 51/132 comparaisons contre les distracteurs (38,6 %). Sur la réponse entière, 1/12 et 56/132. Un score lexical fixe sur les textes entiers associe 9/12 réponses à leur question ; le protocole montre une difficulté réelle à exploiter le contexte, sans prétendre être un score de conversation. Sur les 12 questions, 11/12 sorties libres de la référence incluent du vocabulaire touristique de la liste de diagnostic gelée ; 8 EOS et 4 plafonds. Le score DEV antérieur de 762/2 285 cibles prédites a été reproduit. Aucun résultat de poids nouvellement entraînés.

Le corpus reste à 63 TRAIN, 14 DEV dans 12 familles, sans multi-tour DEV qualifié. Il manque 6 cibles et 8 familles (au moins 8 nouvelles réponses sont donc nécessaires si chacune ajoute une famille), dont un vrai multi-tour. Les poids RAW r4 exacts restent à récupérer ; aucun substitut n'est créé. Les tests privés restent hors du dépôt.

## Compatibilité

Le pilote Windows est contrôlé statiquement : architecture PE AMD64, export du noyau, vérification des empreintes et des capacités AVX2/FMA/F16C. Les essais Linux ne prouvent pas que le lancement fonctionne sur un véritable Windows ; aucun test sur le Ryzen, l'Arc, aucun watt mesuré.

## Tuiles16 natif (adaptateur C)

L'adaptateur natif utilise la même bibliothèque ONNX Runtime via son API C, sans importer NumPy ou le module ONNX Runtime Python dans le processus candidat. Le blob est mappé une seule fois en lecture seule. Sur 14 réponses DEV, 4 679 680/4 679 680 logits sont bit-identiques entre Tuiles16 Python et natif, 762/2 285 cibles et NLL 4,60797049 inchangés. Cette identité concerne Tuiles16 lui-même, pas la référence FP32.

| Comparaison, Linux AVX2 forcé, 3T | Débit sur six réponses (tokens/s) | Pic RSS tout essai (Mio) | Chargement (ms) |
| --- | ---: | ---: | ---: |
| Tuiles16 Python → Tuiles16 natif | 335,20 → 342,38 | 128,51 → 116,25 | 131,08 → 81,36 |
| Opti24 FP32 → Tuiles16 natif | 168,52 → 326,91 (+94,0 %) | 185,57 → 116,49 (−37,2 %) | 165,47 → 83,12 |

4 paires AB/BA fraîches pour chaque série, affinité 6–8. Les pics couvrent la chauffe, six réponses, un dialogue, une entrée de 473 tokens, et la validation du cache. Sur la deuxième série, 4/4 paires plus rapides, temps CPU 2 482 →1 303 ms (−49,0 % médiane des ratios appariés) ; entrée 473 tokens + réponse 368,09 →372,38 ms (gain non démontré). Les six réponses (262 décisions avec EOS) concordent, mais ne sont pas notées sémantiquement. Le test dépasse +90 % de débit sur cette charge, pas −90 % de RAM. Le test plus large ci-dessus contredit une parité universelle avec FP32. Pas de remplacement automatique du profil de référence.

## Relecture conditionnelle du FP32

Sur les 15 491 décisions non corrigées du panel artificiel de 648 consignes, 10 décisions dans 10 prompts ont une marge top-2 Tuiles16 <0,001 (0,0646 % des décisions), et le seuil signale les deux divergences connues. Une démonstration isolée relance l'intégralité de la réponse en FP32 dans un autre processus et retrouve exactement la référence pour ces deux témoins. Le troisième cas de contrôle reste en Tuiles16. Cette approche n'assure pas que les divergences inconnues seront signalées ; elle n'est pas le profil par défaut ni une amélioration de compréhension.

## Veille Linux (cache de conversation conservé, essai distinct)

Sur quatre paires à un thread, une mise en veille optionnelle rend non résidentes certaines pages poids mappées : RSS du processus 99,24 →41,26 Mio au repos (−58,4 %), PSS65,97 →37,01 Mio (−43,9 %). Mémoire privée sale inchangée. À la reprise, le RSS remonte à environ99,80 Mio ; premier token 33,68 →37,85 ms sur un cache fichiers déjà chaud. 8/8 contrôles concordent, cache 94 tokens réutilisé. Ce n'est pas une baisse de mémoire active ou une mesure de RAM système, et le disque froid n'est pas testé.

Un contrôle indépendant distinct sur 21 813 positions de stress (appariements inter-familles volontairement croisés) observe 6 inversions, dont une à marge 0,001004219 : le seuil 0,001 en détecte seulement 5/6 (25 signaux) ; 0,002 en détecte 6/6 ici (46 signaux). Ce contre-exemple interdit de présenter la garde comme une garantie. Sur les 14 vrais contextes DEV : 0/2 285 divergence ; sur 12 générations libres DEV (627 tokens) et 63 historiques TRAIN ouverts (4 330 tokens), les sorties concordent, sans évaluation de progrès linguistique. Le test fresh-process du prototype initial de 8 consignes incluant deux témoins connus donne 8/8 concordances dans chacune de 4 paires, 2 recalculs par paire ; durée totale 2,888 →2,844 s (+1,6 % de débit à sorties identiques), CPU 4,164 →3,804 s. Gain marginal et distribution artificielle : ne pas promouvoir. Une révision ultérieure vérifie aussi la finitude des logits FP32 et emploie du JSON ASCII sur les tuyaux de sous-processus ; tests fonctionnels doublés avec locale CP1252 simulée, aucune nouvelle mesure de vitesse.

## Combinaison native + L1Long

Quatre paires supplémentaires sur le même moteur natif, avec et sans le noyau AVX2 conservateur, sur six réponses et un contexte long de 473 tokens. 335 décisions avec logits bit-identiques pour les deux variantes. 379,86 →381,61 tokens/s (+0,46 %, 2/4 paires plus rapides), pic RSS 115,95 →116,01 Mio (quasiment stable), long contexte + réponse 293,85 →277,40 ms (−5,6 % médianes de groupe, 2/4 paires plus rapides). Gain trop incertain pour remplacer le moteur natif de base ; ne pas additionner les bénéfices de campagnes séparées.

La QA indépendante note également que le premier token après chargement est plus rapide sur une série AVX2 distincte (174,76 →137,88 ms, 6/6 paires), alors que celui d'une demande chaude ralentit légèrement (18,65 →20,14 ms). L'optimisation ne rend donc pas tous les aspects de l'interface plus rapides.

**Décision de cette campagne :** Opti24 FP32 demeure la référence. Tuiles16 natif est la meilleure option de débit sur les suites appariées mesurées, sans garantie de fidélité universelle. Les contrôles Windows sont statiques uniquement. Aucun nouvel entraînement, aucune amélioration de dialogue prouvée.

## Threads du frontal natif, essai supplémentaire

AVX2 forcé, 16 processus neufs (4 tours, ordre alterné), même série de six réponses et stress 473 tokens. 335 décisions de contrôle avec logits identiques à chaque nombre de threads. Sur cette série distincte, 3T →2T : 401,56 →416,75 tok/s (3/4 paires, +3,8 %), CPU1 149,42 →993,18 ms (−13,6 %), RAM116,90 →116,46 Mio ; contexte long + réponse 295,08 →333,19 ms (+12,9 %). À 1T, 371,80 tok/s et CPU699,49 ms, long439,40 ms. Option éco, pas une accélération intégrale.

## Données

Nouveaux audits de sources primaires sans admission : entretiens historiques Rodin/Gsell, conditions de source et de locuteurs, réunion SUMM-RE (au plus 7 dyades théoriques dans le DEV, pas un nombre observé), accès Stack Exchange incompatible avec une majorité d'âge vérifiable par le seul accès. Une autre piste, DUEL (LREC 2016, transcriptions annoncées PDDL), comprend dix binômes français mais l'âge majeur de chaque participant n'est pas établi ; aucune admission. Les critères de séparation par famille et d'attribution restent inchangés. Aucun texte de test, aucune transcription privée, aucun poids ou binaire publié.
