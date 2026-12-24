# Nérial 29,8 M · Tuiles16 et partage multi-conversations

**Suite du 24 décembre 2026.** Deux optimisations d'inférence, aucun nouvel entraînement. Opti24 FP32 demeure la référence. Les nouveaux profils sont expérimentaux et privés, distincts des précédents [essais Q4/INT8](2026-12-24-nerial-compression.md).

## Tuiles16 : poids FP16, calcul et cache FP32

41 matrices de projection sont rangées en tuiles de 32 colonnes et arrondies en FP16 ; chargement et conversion SIMD à la volée, accumulations FP32, cache KV FP32 et même tokenizer. Le blob de poids passe de 122 290 176 à 62 752 256 octets (−48,7 %). Ce chiffre concerne le fichier, pas la mémoire totale du processus.

### Comparaisons indépendantes de réponses complètes

CPU Linux x86-64 AMD EPYC, ONNX Runtime 1.23.2, trois threads. Quatre paires A/B alternées de processus neufs **par série** ; six demandes, 360 tokens effectivement produits dans chaque version (quatre EOS, deux à 96). Le débit compte l'entrée et la génération après préchauffage, et le RSS est le pic du processus entier.

| Série indépendante | Débit de réponse FP32 → Tuiles16 | Pic RAM FP32 → Tuiles16 | Temps CPU |
| --- | ---: | ---: | ---: |
| AVX-512 | 197,91 → 325,67 tok/s (+64,6 %) | 174,06 → 117,39 Mio (−32,6 %) | −46,4 % |
| Noyau AVX2/F16C forcé | 235,86 → 399,82 tok/s (+69,5 %) | 174,04 → 118,00 Mio (−32,2 %) | −46,6 % |

Dans chaque série, quatre paires sur quatre sont plus rapides. Il n'est pas valide de comparer directement les deux valeurs absolues entre séries, ni d'extrapoler au Ryzen d'un autre ordinateur. Le préremplissage à 512 tokens, dans un autre test à un thread, est plus rapide dans seulement deux paires sur quatre. Dans un contrôle supplémentaire à trois threads (quatre paires, entrées fixées), le décodage de 16 décisions passe de 65,94 à 37,51 ms et le pic RSS de 183,95 à 128,30 Mio, mais le préremplissage de 512 tokens ralentit de 118,27 à 129,59 ms (+9,6 %, trois paires sur quatre plus lentes).

### Fidélité limitée au contrôle

24/24 générations concordantes et 573/573 choix conditionnés concordants sur le contrôle technique des deux noyaux ; six sorties complètes concordantes dans chaque série indépendante. Six consignes de diagnostic ont pourtant donné **0/6 réponses exactes dans les deux profils**. Sur les 14 réponses humaines DEV et leurs 2 285 cibles assistant + EOS, le choix du prochain token correspond à la référence pour 2 285/2 285 positions (762 cibles humaines correctement prédites dans les deux cas). NLL FP32 4,60795748 → Tuiles16 4,60797049 : arrondis mesurables, pas d'identité bit à bit garantie. Il ne s'agit pas du panel de conversation de 32 cas.

### Essai technique supplémentaire et décision

Sur un autre contrôle non-entraînant de 12 prompts répétés (quatre processus neufs par version, trois threads, deux répétitions mesurées), Opti24 → Tuiles16 donne un débit médian de décodage de 245,37 → 461,97 tok/s (+88,3 %), pic RSS de 168,97 → 113,41 Mio (−32,9 %). Les 96 trajectoires contrôlées concordent. Un décodage spéculatif utilisant les répétitions de l'entrée et de la sortie courante, combiné à Tuiles16, est moins rapide que Tuiles16 seul sur cette charge (442,39 tok/s). Il n'est pas retenu ; au profil FP32, une autre comparaison à un thread a également montré une régression. Le stockage INT8 par tuiles réduit davantage les octets, mais une sortie diverge (23/24) ; pas de promotion.

**Verdict :** le profil Tuiles16 mérite des essais privés supplémentaires. Pas de garantie de fidélité universelle, ni de remplacement automatique du FP32. Un paquet expérimental Windows a été construit, mais ni Windows, ni Intel Arc, ni watts ne sont mesurés. L'objectif de −90 % de mémoire active n'est pas atteint.

## Multi-conversations FP32 : partager une session, isoler les historiques

Quatre discussions distinctes intercalées sur le même CPU Linux : session immuable partagée, cache KV séparé par discussion. Six paires alternées ; 96 choix et 196 608 logits FP32 identiques bit à bit au témoin.

- Mémoire physique proportionnelle (PSS), quatre conversations actives : 159,02 → 152,23 Mio (−4,3 %). Un seul chat : PSS inchangée. Le RSS peut compter plusieurs fois les mêmes pages de poids mappées ; ne pas annoncer −68 % de RAM réelle.
- Création d'une discussion supplémentaire : 90,26 → 0,031 ms ; nombre de threads pour quatre discussions : 9 → 3. La première création prend légèrement plus de temps. La vitesse totale des huit tours varie selon les paires.
- Séparation, réinitialisation et fermeture vérifiées ; aucun historique persistant. Il ne s'agit pas d'un gain général mono-utilisateur ou d'une mise en production.

## Dialogue : pas de nouveau poids

Audit séparé de douze semaines d'[Oracle 2010](https://fr.wikipedia.org/wiki/Wikip%C3%A9dia:Oracle) : 519 sujets, 405 chaînes question/réponse parentées, dix séquences à quatre tours ; aucun ajout qualifié après les contrôles de contenu, longueur, familles et auteurs. Cinq autres pistes n'ont fourni aucun exemple admissible. Ces chiffres ne se cumulent pas avec les audits d'autres années. La validation reste à 14 réponses DEV, 12 familles et 0 multi-tour ; seuil 20 réponses, 20 familles et 1 suivi authentique. Aucun essai d'entraînement lancé ; le dernier score de communication scellé (0/32) n'est pas un score de ces benchmarks. Les éléments permettant la reprise exacte doivent être récupérés et vérifiés avant le pilote.

[État de Nérial](../ETAT-DU-PROJET.md) · [Feuille de route](../../ROADMAP.md). Aucune nouvelle release, aucun poids ni corpus privé dans le dépôt.


**Complément de QA du même jour :** la parité est désormais explicitement contredite par deux divergences sur 648 générations diagnostiques corrélées et deux inversions top-1 sur 46 728 positions techniques. Une étude indépendante inter-familles révèle six autres inversions. Voir le [rapport natif, éco et QA](2026-12-24-nerial-eco-qa.md). Opti24 FP32 demeure la référence, aucun remplacement automatique.
