# Données v1

UTF-8 JSONL, un document par ligne. Champs texte obligatoires non vides : id unique, source, license, split, text. Exemple dans data/smoke.jsonl. Pour une expérience réelle, conserver un manifeste de provenance, licence vérifiée, versions, tailles et SHA-256 des fichiers. Dédupliquer par document et groupe de provenance avant répartition train/dev. Le lecteur de formation refuse tout split autre que train. Aucun jeu final requis.

Le pilote concatène BOS, octets UTF-8 et EOS puis utilise les 129 premiers symboles pour 128 prédictions décalées, trois fois. Une seule fenêtre, sans padding. Les documents suivants ne sont pas échantillonnés. Aucun score de généralisation ne peut en découler. Le fichier data.py historique reste en place, le nouveau dossier data contient uniquement des données.

Le protocole tokenizer.Codec expose encode, decode, vocab, bos et eos. ByteCodec réserve 256/257/258/259 pour BOS/SEP/EOS/PAD. Son fichier tokenizer/byte.json a pour SHA-256 bc5d797f8a8d16d946eb4d74350b1dc5168603c554def49169c2fa287013edb6. Pour tester un autre codec, passer l'instance à training.window, régler vocab, versionner l'artefact, recalculer les paramètres et créer un nouveau modèle initial. Le lanceur commun fixe volontairement ByteCodec.

## Expériences de dialogue ultérieures (distinctes de Phase 1)

Pour comparer des candidats, répartir les conversations par famille avant entraînement, dédupliquer les reformulations, conserver rôle, source et licence, et garder le test aveugle fermé. Écarter les données dont les droits ou le contexte restent incertains. Le [bilan de recherche](../../docs/ETAT-DU-PROJET.md) décrit les seuils et mesures agrégés ; il ne fournit pas de corpus privé ni de tokenizer récent.
