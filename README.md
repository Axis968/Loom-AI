<img src="loom-studio/assets/icon.png" width="56" height="56" alt="Icône de Loom Studio">

# Loom AI

Loom AI développe des modèles de langage et des outils pour les faire tourner sur un ordinateur personnel. Ce dépôt permet d’essayer **Loom Micro**, de compiler **Loom Studio** et de consulter les résultats de la recherche sur **Nérial**. Ces trois projets ne désignent pas le même modèle.

## Que puis-je essayer ?

| Projet | Disponible ici | Pour commencer |
| --- | --- | --- |
| **Loom Micro v0.1** | Un petit modèle qui complète du texte. Il n’active qu’une partie de ses experts à chaque token. Code, mesures et poids de cette version sont publics. | [Guide Micro](docs/LOOM-MICRO-V0.1.md) · [Release v0.1.0](https://github.com/Axis968/Loom-AI/releases/tag/v0.1.0) |
| **Loom Studio 0.6** | L’interface de bureau en Rust. Un clone public démarre **sans poids et sans moteur de conversation**. | [Compiler et lancer l’interface](loom-studio/BUILD.md) |
| **Nérial** | Les tests publics de Phase 1 et les expériences historiques Dialogue B/B+. Le candidat récent de 29,8 M de paramètres n’est ni téléchargeable ni intégré à la version publique de Studio. | [Tests Phase 1](nerial/docs/WINDOWS.md) · [Résultats B/B+](research/nerial_dialogue/RÉSULTATS.md) |
| **Pilote PDF** | Douze PDF fictifs, six questions publiques et un banc pour vérifier les réponses et leurs citations. Le pilote Qwen est distinct de Nérial et n’est pas validé. | [Essayer le banc](demo-documents/README.md) · [Critères de passage](docs/PILOTE-DOCUMENTAIRE.md) |

## Où en est Nérial ?

**Conversation : 0/40.** Les trois candidats de 29 794 176 paramètres (RAW r3, RAW r4 et Dialogue r3) ont échoué sur les mêmes 40 situations de français, de suivi de consigne, de mémoire et de logique. Aucun ne peut être présenté comme un assistant fiable.

**Inférence : moins de mémoire, pas de nouveau modèle.** Sur CPU Linux, le pic mémoire médian du processus pour une génération courte est passé de **389,44 à 169,21 Mio** entre les moteurs V2 et Lite, à poids FP32 inchangés. Lite n’a pas été vérifié sous Windows. [Lire le protocole, les mesures et leurs limites](docs/ETAT-DU-PROJET.md).

## Démarrer avec Nérial

Le [guide Windows](nerial/docs/WINDOWS.md) permet d’installer les dépendances CPU et de lancer les tests de Phase 1 **sans télécharger de poids**. Ces tests vérifient le code, pas la qualité du français. Pour ouvrir l’interface de Studio, depuis un clone et avec Rust/Cargo installés :

```sh
cd loom-studio
cargo run --locked
```

## Loom Micro v0.1

Pour générer un premier texte avec les poids publics, suivre le [guide Micro](docs/LOOM-MICRO-V0.1.md). Les [benchmarks Micro](docs/BENCHMARKS.md) comparent cette architecture à deux modèles denses sur le même matériel ; leurs résultats ne s’appliquent pas à Nérial.

[État du projet](docs/ETAT-DU-PROJET.md) · [Feuille de route](ROADMAP.md) · [Contribuer](CONTRIBUTING.md) · [Licence MIT du code](LICENSE)

La licence du code n’accorde pas de droits supplémentaires sur les données, les dépendances tierces ou les poids privés.
