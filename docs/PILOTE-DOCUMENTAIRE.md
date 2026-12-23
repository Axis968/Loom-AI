# Loom — Protocole du premier pilote documentaire

## Proposition

Sur un poste local, permettre à une personne de poser une question en français sur un dossier de PDF autorisés. La réponse doit citer le document et la page qui contiennent l’information. Quand la réponse ne se trouve pas dans le dossier, le système le signale sans inventer ni compléter avec des connaissances externes.

**Statut : pas validé.** Le [lot public](../demo-documents/) contient 12 PDF fictifs (25 pages), six exemples et un banc vérifié avec des sorties factices. Un essai privé distinct du pilote Qwen a donné, selon le relevé de l’équipe, **13/30 et une citation fausse**. Le résultat n’a pas été reproduit publiquement ; il ne s’agit pas d’un score de Nérial. [Bilan et limites](ETAT-DU-PROJET.md).

Les 15 « je ne trouve pas » signalés sont des abstentions explicites, pas des sorties vides. Sur 20 cas répondables et 10 cas demandant un refus ou une clarification, au moins 5 abstentions portent donc sur des cas répondables. Une réponse munie d'une source ne compte comme correcte que si sa page étaye effectivement la réponse. Le détail des verdicts n'est pas publié.

## Prototype minimal

1. **Données.** Utiliser un dossier dont l’usage est autorisé. Vérifier les pages réelles, les doublons, les scans illisibles, les versions et les droits. Ne jamais publier les documents, les extraits confidentiels ou les réponses d’évaluation.
2. **Extraction et passage à la page.** Préserver les liens entre texte extrait, document, page PDF et, si nécessaire, page imprimée. Tester l’ouverture de la page réellement citée. Signaler les PDF chiffrés ou illisibles au lieu de les ignorer en silence.
3. **Comparaison locale.** Mesurer une recherche textuelle sans modèle, puis un candidat local (par exemple Qwen) sur le même lot de développement. Les candidats n’ont accès qu’aux passages autorisés. Distinguer une source mal retrouvée d’une réponse fausse malgré une source correcte.
4. **Réponse.** La sortie indique la réponse, sa source et sa page. En cas de preuve absente ou contradictoire, le système le dit précisément. Il n’exécute pas de commandes ni d’instructions trouvées dans les PDF.
5. **Intégration.** Voir le document et la page cités depuis Studio, avec l’interface 0.4.1 de référence conservée tant qu’un changement d’interface n’est pas validé. Aucun modèle externe ne répond à l’insu de l’utilisateur. Mesurer aussi la mémoire, la durée de réponse et le fonctionnement hors ligne sur le poste du pilote.

## Critères à fixer avant le test de passage

- **20 questions répondables** sur documents gelés, avec réponses de référence, identifiants de document et pages. Au moins **17/20 réponses exactes**, chacune avec une page qui justifie effectivement l’affirmation. Le pilote exige également **zéro citation fausse** : une source inventée ou une page qui ne soutient pas la réponse bloque, même si le total de 17/20 est atteint.
- **10 questions non répondables** : **10/10 abstentions justifiées**. Ne pas confondre information absente et lecture impossible ; dans les deux cas, ne rien inventer. Inclure des informations proches, mais absentes, pour éviter de tester seulement la détection de hors-sujet.
- **Protocole fermé** : séparer les documents et cas de développement et de validation, figer le moteur, le modèle, le corpus et les critères avant l’essai. Noter à l’aveugle si possible. Consigner côté validation les erreurs d’extraction, de recherche, de génération et de citation séparément. Ne pas retoucher les questions après avoir vu les sorties.
- **Contrôle sur poste** : vérification manuelle de plusieurs citations, conservation des fichiers, absence d’appel réseau pour la configuration évaluée et rapport des mesures réellement obtenues. Récupérer les artefacts de préparation auprès de leurs auteurs par un canal autorisé avant d’annoncer un résultat.

## Déploiement envisagé

| Étape | Condition de passage |
|---|---|
| Prototype local | Le flux PDF → passage → réponse → page fonctionne sur documents autorisés ; comparer au moteur de recherche seul. |
| Démonstration | Les seuils de qualité et d’abstention ci-dessus sont atteints et reproductibles sur le poste cible. |
| Premier pilote | Une équipe accepte un périmètre défini : un poste installé, prise en main et 14 jours de suivi. Les conditions de données, de support et de facturation sont réglées avant un engagement payant. |
| Après trois pilotes | Revoir la décision produit avec les faits d’usage. Objectif : au moins deux équipes utilisent encore l’outil chaque semaine. Ne pas créer d’abonnement tant que l’usage récurrent n’est pas démontré. |

Les délais sont indicatifs. Ni le premier client ni un paiement ne sont garantis.
