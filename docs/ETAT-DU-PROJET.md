# Loom AI : état du projet

**Mise à jour : 26 décembre 2026 (heure de Paris).** Les tests de conversation, les mesures du moteur et les essais documentaires répondent à trois questions différentes. Les chiffres ci-dessous ne forment pas un score global.

## Nérial local 9B : état de l’exécution

Le 9B local utilise un modèle de base tiers Qwen3.5-9B et llama.cpp, distinct du modèle de recherche Nérial 29,8 M et de l’adaptation 1B. [Rapport public Opti V4](benchmarks/2026-12-26-nerial-9b-opti-v4.md).

### Suivi interne — 26 décembre 2026

V4 demeure la dernière console 9B publique, facultative et distincte de Studio. À poids et contexte inchangés, les essais internes Windows ont montré des débits GPU très variables sur les exécutions exploratoires (moins de 1 à environ 35 jetons/s). Des passages rapides existent aussi avec la référence : aucun nouveau profil GPU n'est validé. Un prototype privé a réussi 25 tests simulés et un test réel de démarrage avec sélection du CPU après un contrôle GPU insuffisant ; cela ne valide pas toute la qualité ni la stabilité à long terme. Les évaluations complémentaires de qualité sont en cours. Aucun objectif global de −90 % de mémoire ou de +90 % de performance de bout en bout n'est démontré ; l'énergie n'a pas été mesurée. Aucun nouvel entraînement des poids ni gain d'intelligence 9B n'est annoncé. Le modèle 29,8 M de Loom AI est un chantier distinct. Le code existant reste accessible sous ses licences actuelles ; les nouveaux développements et poids restent privés.

## Candidat Nérial

**22 décembre 2026.** Nérial compte désormais **29 794 176 paramètres** dans sa version expérimentale, contre 15 785 856 pour la référence BPE précédente. Il s’agit d’un modèle distinct de Dialogue B, le prototype intégré à Loom Studio. Il ne le remplace pas.

### Conversation : un même panel, trois candidats

Le 22 décembre, l’équipe a évalué trois checkpoints figés sur **les mêmes 40 situations**. Une seule génération gloutonne par cas, en FP32 sur CPU, avec un plafond de 96 tokens ; pour les cas de mémoire, le second tour incluait la véritable première réponse du modèle.

| Candidat (29 794 176 paramètres) | Français pertinent | Consigne simple | Mémoire sur deux tours | Logique | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAW r3 | 0/10 | 0/10 | 0/10 | 0/10 | **0/40** |
| RAW r4 | 0/10 | 0/10 | 0/10 | 0/10 | **0/40** |
| Dialogue r3 (après ajustement supervisé) | 0/10 | 0/10 | 0/10 | 0/10 | **0/40** |

Pour chaque candidat, 30 cas admettaient une vérification automatique. Des évaluateurs IA, et non des lecteurs humains, ont aussi examiné les réponses de RAW r3 et Dialogue r3 ; pour RAW r4, la relecture à l’aveugle a porté sur les 10 cas de français. Ces résultats internes ne démontrent pas de conversation fiable. Les questions, corrigés, sorties et poids ne sont pas publiés. Ce panel de 40 cas est **distinct** du contrôle de 32 réponses (16 paires) ci-dessous.

### Dernier contrôle indépendant (23 décembre)

RAW r4 et Dialogue r3+ : chacun **0/32** sur un autre panel de 32 réponses à produire (16 paires), distinct du panel historique. Le corpus de dialogue qualifié réunit actuellement 63 réponses d'entraînement dans 44 familles et 14 réponses de développement dans 12 familles, sans dialogue DEV multi-tour qualifié. Le seuil de préparation gelé est de 50 réponses TRAIN distinctes, 20 réponses DEV et 20 familles DEV indépendantes, avec au moins un vrai échange multi-tour DEV et une part tourisme ≤ 40 %. Le 24 décembre une revue de dix archives Oracle (186 sujets) et d'autres sources n'a admis aucune nouvelle famille ; il manque au minimum six réponses DEV, huit familles DEV et un vrai multi-tour DEV. Le seuil reste non atteint. La cible de 26/32 est un objectif sur ce panel, non un score de maturité global. Aucun changement de poids à cette étape.

### Contrôles antérieurs

| Contrôle | Résultat observé | Ce qu’on peut en conclure |
| --- | --- | --- |
| Transfert depuis la référence BPE | Même token classé premier à 775 positions sur 775 ; les nouveaux canaux reçoivent un gradient. | Le transfert conserve les premiers choix sur cet échantillon. Ce n’est pas un test de compréhension. |
| Mémoire d’un chiffre | 17 réponses correctes sur 64 après 278 mises à jour, contre 32/64 pour une règle simple. | Sur ce diagnostic, le modèle reste moins fiable que la règle. |
| Dialogue contrastif indépendant | Pour chacune des deux versions (initialisation transférée et `r3`) : 0/32 paires réussies et 0/64 réponses acceptées. | Changer un fait du contexte n’a pas donné les réponses attendues. |
| Dialogue après ajustement supervisé | 0/8 en rappel et 0/15 réponses contrôlées exactement correctes ; des sorties reprennent des éléments hors sujet. | L’essai n’établit pas de progrès en conversation libre. |

**Prédiction du texte.** Sur les ensembles de validation de `r3`, la mesure est de **1,94380 bit par octet** sur 29 textes DILA et de **2,56477 bits par octet** sur 28 extraits historiques. Plus le chiffre est bas, mieux le modèle prédit le texte du lot. Ce n’est pas un pourcentage de bonnes réponses en conversation. L’essai suivant, `r4`, a effectué 224 mises à jour avant interruption ; sa validation de prédiction du texte est incomplète. Le score de conversation RAW r4 ci-dessus provient d’un autre essai.

**Diffusion.** Le seuil visé de 80 % de réussite en évaluation indépendante n’est pas atteint. Les poids expérimentaux existent mais restent privés. Les droits de redistribution des poids et du tokenizer de ce candidat ne sont pas établis ; la licence MIT du code ne leur confère pas cette licence. Ce bilan n’est ni une version téléchargeable du modèle ni une mise à jour de Studio.

## Inférence CPU : trois moteurs, mêmes poids

Le 23 décembre (heure de Paris), l’équipe a mesuré la mémoire et le débit du candidat **Dialogue r3** sur un CPU Linux cloud limité à trois threads. V1, V2 et Lite exécutent les mêmes poids FP32, sans réentraînement ni quantification. Il s’agit du processus entier, pas de la taille des seuls poids ni de celle d’une application Studio.

| Mesure | V1 | V2 | Lite |
| --- | ---: | ---: | ---: |
| Pic mémoire médian du processus, génération courte de 16 tokens | 438,95 Mio | 389,44 Mio | **169,21 Mio** |
| Pic mémoire médian du processus, contexte de 512 tokens | 438,95 Mio | 446,12 Mio | **211,24 Mio** |
| Débit médian de décodage à chaud | — | 100,76 tokens/s | **185,17 tokens/s** |
| Durée médiane de bout en bout, génération courte | — | 159,18 ms | **90,35 ms** |

**Protocole.** Six ordres de passage, chacun avec les trois moteurs, soit 18 processus neufs (six par moteur). Après l’échauffement, cinq exécutions par processus. En génération courte, Lite utilise environ **56,6 % de mémoire de moins que V2** et **61,5 % de moins que V1** ; le décodage à chaud est environ **1,84 fois** celui de V2. Sur le stress à 512 tokens, le plus haut pic Lite observé est de **214,254 Mio** : ce n’est pas une limite garantie. Un tiret indique une valeur non présentée ici.

**Parité, contrôlée séparément.** Sur neuf préfixes de 6 à 512 tokens, les 121 décisions gloutonnes contrôlées et les motifs d’arrêt concordent. Les logits ne sont pas identiques bit à bit : écart absolu maximal observé de 1,097 × 10⁻⁵. Cette comparaison ne garantit pas la même sortie sur toute entrée et ne change pas le score conversationnel.

**Plateforme et accès.** Une génération avec le moteur natif antérieur a été vérifiée sur un CPU Windows. **Le paquet Lite n’a pas été exécuté sous Windows.** Les mesures Linux ne valent pas pour un autre système ou pour Studio. Aucun poids du candidat, paquet Lite ni jeu de vérification réservé n’accompagne ce bilan.

### 24 décembre : Opti24

À poids FP32 identiques, Opti24 réduit le pic de processus à contexte 512 de 211,76 à 182,71 Mio et la durée de quatre tours de 397,84 à 295,99 ms face à Lite r3+, sur CPU Linux à trois threads. Les 142/142 choix gloutons concordants mesurent la fidélité au moteur de référence, pas la qualité du dialogue. Sur Intel Arc A750, un autre candidat XPU réduit la VRAM mais perd en débit ; il n'est pas retenu. [Protocole, mesures et limites](benchmarks/2026-12-24-nerial-opti24.md).

### 24 décembre : moteur natif et compression expérimentale

Q4 accéléré, comparé à Opti24 à trois threads sur six paires de processus : 184,67 → 111,69 Mio et 175,35 → 455,63 tokens/s. Seulement 2/8 productions diagnostiques concordent et 0/8 sont correctes pour les deux moteurs ; pas de promotion. Un moteur natif FP32 conserve les sorties vérifiées et réduit le pic de processus de 186,29 à 171,63 Mio (quatre paires). Aucun progrès conversationnel démontré, aucun poids changé. [Rapport des essais](benchmarks/2026-12-24-nerial-compression.md).

### 24 décembre : Tuiles16 et partage de session

Sur six réponses indépendantes, 197,91 → 325,67 tok/s et 174,06 → 117,39 Mio (AVX-512 Linux, 3T) ; AVX2 forcé dans une série distincte : 235,86 → 399,82 tok/s et 174,04 → 118,00 Mio. Les six réponses restent identiques, 0/6 correctes. Accord de 2 285/2 285 choix sur DEV sous contexte humain imposé. Un moteur multi-conversations FP32 partage les poids et réduit la PSS de 159,02 à 152,23 Mio pour quatre discussions, sans gain de mémoire mono-chat significatif. Un audit supplémentaire de 519 sujets Oracle et cinq autres sources n'apporte aucun dialogue admissible ; entraînement en attente. [Mesures et limites](benchmarks/2026-12-24-nerial-tuiles16.md).

## Bilan historique des autres composants (21 décembre 2026)

**Loom Studio 0.6 est un prototype de bureau vérifié. Nérial reste un modèle de recherche. Le pilote documentaire n’est pas encore validé.**

## Ce que chaque composant démontre

| Composant | Statut | Ce que cela ne démontre pas |
|---|---|---|
| Loom Micro v0.1 | Prototype PyTorch de routage d’experts et de gestion de leur chargement. Code et mesures : [benchmarks Micro](BENCHMARKS.md). | Un avantage général du MoE sur le dense, ou des backends GPU et mobiles interchangeables. |
| Nérial Sanity / Phase 1 | Banc de reproductibilité d’un décodeur dense : entraînement court, sauvegarde et reprise. Voir [architecture](../nerial/docs/ARCHITECTURE.md) et [protocole](../nerial/docs/BENCHMARK-SPEC.md). | Une compétence conversationnelle de l’initialisation, ni un entraînement distribué entre les postes. |
| Loom Studio 0.6.0 | Application Windows x64, interface visuelle 0.4.1 conservée ; Nérial Dialogue B intégré à l’exécutable et exécuté en Rust sur CPU. Génération réelle vérifiée sur Windows. | Un assistant généraliste, la prise en charge d’autres modèles, ni un moteur prêt pour un usage professionnel. |
| Nérial B+ | Poursuite expérimentale de l’entraînement de Dialogue B, évaluée séparément. 8/24 réponses utiles sur le test fermé, contre 5/24 pour Dialogue B. | Une mise à jour du modèle de Studio, ou une capacité démontrée sur des sujets variés. |
| Nérial Memory Lab | Prototype distinct de rappel d’une information fournie dans le contexte : 132/228 références exactes sur un jeu de développement ciblé. | Une mémoire persistante, un résultat sur un test indépendant, ou la compréhension de documents. |
| Pilote documentaire | Périmètre, critères et banc public. Lors du rapport initial, seuls les contrôles du banc avaient été effectués ; voir le [protocole mis à jour](PILOTE-DOCUMENTAIRE.md). | Un score de Nérial ou un pilote client validé. |

Les prototypes Loom Micro, Nérial Sanity et Dialogue B sont **distincts**. Le modèle conversationnel vérifié dans Studio a 164 077 paramètres et n’utilise pas le fichier d’initialisation de Sanity.

## Loom Studio 0.6.0

- L’exécutable Windows a été testé seul dans un dossier vide, avec un profil neuf. La génération n’a nécessité ni Python, ni Ollama, ni API, ni téléchargement de modèle. L’envoi depuis l’interface et la sauvegarde locale de l’échange ont été vérifiés.
- La présentation de la 0.4.1 est conservée. Certains libellés historiques des paramètres mentionnent encore Ollama : ils ne décrivent pas le moteur actif de la 0.6.
- Les conversations et brouillons des versions natives précédentes sont lus sans modifier l’ancien fichier. La 0.6 écrit dans son propre fichier de sauvegarde. Cet import ne couvre pas l’historique d’une version HTML conservé dans le navigateur.
- La vérification inclut 14 tests unitaires Rust et 14 contrôles de l’exécutable sur Linux, puis un essai du binaire Windows sur Windows. Ce dernier confirme le fonctionnement de bout en bout sur un cas simple, pas la qualité du modèle sur des tâches variées.
- La version native est un prototype CPU. Aucune disponibilité publique du binaire ou des poids n’est annoncée ici.

## Nérial B+ : comparaison sur test fermé

Une seule variante a été choisie sur les données de développement avant d’ouvrir l’évaluation indépendante. Elle dispose de 314 878 paramètres. Décodeur glouton, plafond de 24 tokens, mêmes règles pour les deux versions. Les cinq contrôles historiques sont exclus du total sur les nouveaux cas.

| Compétence | Dialogue B | Candidat B+ |
|---|---:|---:|
| Paraphrases de notions déjà apprises | 3/4 | 3/4 |
| Nouveaux problèmes avec données dans la question | 0/4 | 0/4 |
| Rappel sur un historique de dialogue fixé | 0/4 | 2/4 |
| Transformations de texte à format précis | 0/4 | 1/4 |
| Informations insuffisantes ou prémisse fausse | 0/4 | 0/4 |
| Échanges simples | 2/4 | 2/4 |
| **Réponses utiles sur les cas nouveaux** | **5/24** | **8/24** |
| Réponses incorrectes, hors sujet ou incomplètes | 19/24 | 16/24 |
| Sorties vides ou limite de génération atteinte | 0/24 | 0/24 |
| Contrôles historiques réussis | 5/5 | 5/5 |

Deux notations concordent pour les 48 réponses (dont une avec les modèles anonymisés et un ordre variable). Le candidat gagne trois cas et n’en perd aucun. Les implémentations Rust et PyTorch ont produit exactement les mêmes textes et identifiants de tokens sur les 29 cas évalués par modèle. Il n’y a aucun recouvrement exact normalisé des 24 nouvelles questions avec les contextes et tours utilisateurs audités dans l’entraînement, le replay et le développement ; cela ne prouve pas l’absence de ressemblances sémantiques.

Le seuil annoncé avant le test était de 14/24 réponses utiles, six gains nets, au moins 2/4 en rappel et 2/4 face aux informations insuffisantes, et la conservation des cinq contrôles. **Le candidat ne franchit pas le seuil : Dialogue B reste le modèle par défaut.** Un faible nombre de nouveaux cas, ou une baisse de la perte d’entraînement, ne suffisent pas à établir une qualité générale.

## Compression expérimentale (poids seuls)

| Prototype, à modèle identique | Poids FP32 non compressés | Charge utile Q8 | Comparaison |
|---|---:|---:|---|
| Nérial B+ (314 878 paramètres) | 1 259 512 octets | 344 816 octets (−72,62 %) | 77/78 sorties identiques sur cas de développement et de compatibilité. Scores exacts inchangés : 7/21 et 16/42 sur deux ensembles de développement distincts. |
| Memory Lab (164 464 paramètres) | 657 856 octets | 181 576 octets (−72,40 %) | 243/243 textes et identifiants de tokens identiques en PyTorch : 228 cas ciblés de développement et 15 cas de compatibilité. Le score ciblé reste 132/228. |

La compression Q8 par ligne garde certains tenseurs en FP32 et redéploie les poids en FP32 à l’inférence. Ces chiffres portent sur les **octets des poids**, pas sur la taille totale de l’application, la RAM ou la vitesse d’inférence. Les décodeurs Python et Rust concordent sur les octets reconstruits. Il n’y a pas d’évaluation fermée du candidat compressé : ces résultats ne justifient pas de l’intégrer dans Studio.

## Usage documentaire : état et prochaines étapes

Sur le [lot public](../demo-documents/README.md), **12 PDF fictifs, 25 pages et 6 exemples publics** permettent de tester le banc. Le [rapport préparatoire](../demo-documents/RAPPORT.md) a utilisé des réponses factices, pas un modèle.

Un essai distinct du **pilote Qwen** a été rapporté par l’équipe : **13/30**, avec 14 réponses sourcées, une citation fausse et 15 abstentions signalées. Ce sont des totaux communiqués, sans journaux privés ni reproduction publique ; on ne connaît pas la ventilation complète des réponses correctes et des abstentions justifiées. **Le pilote ne passe pas le seuil** : une seule fausse citation suffit à le bloquer. Ce n’est pas un score de Nérial.

**Prochaine vérification :** figer une version corrigée, refaire les six exemples publics puis utiliser un nouveau jeu réservé. Il faut au moins 17/20 réponses exactes avec une page justificative, 10/10 abstentions ou clarifications correctes et zéro fausse citation. [Protocole du pilote](PILOTE-DOCUMENTAIRE.md).


### 24 décembre : suite de la soirée, natif, éco et fidélité élargie
Tuiles16 natif : 168,52 → 326,91 tokens/s (+94,0 %) et 185,57 →116,49 Mio (−37,2 %), sur six réponses non notées, 4 paires Linux 3T AVX2 forcé. La QA élargie détecte 2/648 divergences de génération par rapport au FP32 (variantes corrélées), et deux sur 46 728 positions techniques. Le benchmark DEV de sensibilité question/réponse indique que la vraie question arrive première pour seulement 1/12 réponses. Les profils éco et veille sont optionnels et limités. Aucun nouveau poids, aucune amélioration conversationnelle démontrée ; seuil de corpus inchangé. [Bilan et limites](benchmarks/2026-12-24-nerial-eco-qa.md).

### 24 décembre : essai RAW-r3 de prose, distinct du dialogue
80 étapes réellement exécutées sur un parent historique authentifié (29,8 M), 20 480 positions. Loss prose de validation 3,87016 → 3,70303 ; 0/6 en génération de diagnostic, source DEV 843 → 801 choix corrects sur 2 285 positions. Candidat privé non promu. RAW r4 reste absent, comm26 HOLD et moteur natif inchangé. [Rapport](benchmarks/2026-12-24-nerial-rawr3-prose.md).
