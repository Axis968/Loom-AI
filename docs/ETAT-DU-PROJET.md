# Loom AI — État du projet


## Candidat Nérial

**22 décembre 2026.** Nérial compte désormais **29 794 176 paramètres** dans sa version expérimentale, contre 15 785 856 pour la référence BPE précédente. Il s’agit d’un modèle distinct de Dialogue B, le prototype intégré à Loom Studio. Il ne le remplace pas.

| Contrôle | Résultat observé | Ce qu’on peut en conclure |
| --- | --- | --- |
| Transfert depuis la référence BPE | Même token classé premier à 775 positions sur 775 ; les nouveaux canaux reçoivent un gradient. | Le transfert conserve les premiers choix sur cet échantillon. Ce n’est pas un test de compréhension. |
| Mémoire d’un chiffre | 17 réponses correctes sur 64 après 278 mises à jour, contre 32/64 pour une règle simple. | Sur ce diagnostic, le modèle reste moins fiable que la règle. |
| Dialogue contrastif indépendant | Pour chacune des deux versions (initialisation transférée et `r3`) : 0/32 paires réussies et 0/64 réponses acceptées. | Changer un fait du contexte n’a pas donné les réponses attendues. |
| Dialogue après ajustement supervisé | 0/8 en rappel et 0/15 réponses contrôlées exactement correctes ; des sorties reprennent des éléments hors sujet. | L’essai n’établit pas de progrès en conversation libre. |

**Prédiction du texte.** Sur les ensembles de validation de `r3`, la mesure est de **1,94380 bit par octet** sur 29 textes DILA et de **2,56477 bits par octet** sur 28 extraits historiques. Plus le chiffre est bas, mieux le modèle prédit le texte du lot. Ce n’est pas un pourcentage de bonnes réponses en conversation. L’essai suivant, `r4`, a effectué 224 mises à jour avant interruption ; sa validation est incomplète et aucun nouveau score n’est confirmé.

**Diffusion.** Le seuil visé de 80 % de réussite en évaluation indépendante n’est pas atteint. Les poids expérimentaux existent mais restent privés. Les droits de redistribution des poids et du tokenizer de ce candidat ne sont pas établis ; la licence MIT du code ne leur confère pas cette licence. Ce bilan n’est ni une version téléchargeable du modèle ni une mise à jour de Studio.

## Bilan des autres composants au 21 décembre 2026

**Loom Studio 0.6 est un prototype de bureau vérifié. Nérial reste un modèle de recherche. Le pilote documentaire n’est pas encore validé.**

## Ce que chaque composant démontre

| Composant | Statut | Ce que cela ne démontre pas |
|---|---|---|
| Loom Micro v0.1 | Prototype PyTorch de routage d’experts et de gestion de leur chargement. Code et mesures : [benchmarks Micro](BENCHMARKS.md). | Un avantage général du MoE sur le dense, ou des backends GPU et mobiles interchangeables. |
| Nérial Sanity / Phase 1 | Banc de reproductibilité d’un décodeur dense : entraînement court, sauvegarde et reprise. Voir [architecture](../nerial/docs/ARCHITECTURE.md) et [protocole](../nerial/docs/BENCHMARK-SPEC.md). | Une compétence conversationnelle de l’initialisation, ni un entraînement distribué entre les postes. |
| Loom Studio 0.6.0 | Application Windows x64, interface visuelle 0.4.1 conservée ; Nérial Dialogue B intégré à l’exécutable et exécuté en Rust sur CPU. Génération réelle vérifiée sur Windows. | Un assistant généraliste, la prise en charge d’autres modèles, ni un moteur prêt pour un usage professionnel. |
| Nérial B+ | Poursuite expérimentale de l’entraînement de Dialogue B, évaluée séparément. 8/24 réponses utiles sur le test fermé, contre 5/24 pour Dialogue B. | Une mise à jour du modèle de Studio, ou une capacité démontrée sur des sujets variés. |
| Nérial Memory Lab | Prototype distinct de rappel d’une information fournie dans le contexte : 132/228 références exactes sur un jeu de développement ciblé. | Une mémoire persistante, un résultat sur un test indépendant, ou la compréhension de documents. |
| Pilote documentaire | Périmètre et critères d’acceptation écrits. Préparation annoncée, pas de résultat d’inférence. | Une intégration Qwen, un système de réponses avec citations ou un pilote client fonctionnel. |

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

Le premier usage visé est simple : **poser une question sur un dossier de PDF autorisés, obtenir une réponse vérifiable avec le document et la page, et être averti si l’information manque**. Nérial reste sur sa piste de recherche. L’évaluation d’un autre moteur local, comme Qwen, est une piste pour ce produit et non une intégration déjà livrée.

Le [lot public](../demo-documents/) contient **12 PDF fictifs, 25 pages et 6 exemples publics**. Le banc et les références publiques ont été revérifiés sur des sorties factices, sans exécuter de modèle. Le test réservé n’est pas distribué. Les chiffres du banc documentaire ne mesurent donc pas la qualité de Nérial ni celle de Qwen. Les critères de passage sont détaillés dans le [protocole du pilote](PILOTE-DOCUMENTAIRE.md).
