# Loom Studio 0.6.0 — code source

Loom Studio est l'interface de bureau Rust/Iced de Loom AI. Les vues, les ressources graphiques et la sphère animée proviennent sans modification de la version de bureau 0.6.0, qui reprenait l'interface de la 0.4.1.

**Ce dépôt contient le code, pas les poids ni le programme Windows.** Le build public permet d'ouvrir l'interface et de travailler sur celle-ci, mais n'invente aucune réponse : l'inférence Nérial est indisponible tant qu'un propriétaire autorisé n'a pas construit le mode local avec ses poids. Il ne télécharge aucun modèle et n'utilise ni Ollama, ni API, ni compte.

Le moteur Rust optionnel ne prend en charge que **Nérial Dialogue B (164 077 paramètres, CPU FP32)**. Nérial 29,8 M et son runtime privé Opti24 sont distincts : ni intégrés à Studio ni fournis au téléchargement ici. Leurs mesures ne décrivent pas les performances de Studio.

## Essayer l'interface

Depuis la racine du dépôt :

```bash
cd loom-studio
cargo test --locked
cargo run --locked
```

Le build sans poids utilise par défaut un profil local séparé de l'application distribuée. L'adresse Ollama affichée dans l'écran historique des paramètres est un libellé conservé pour ne pas modifier la vue ; elle n'est pas utilisée. Lorsqu'il n'y a pas de moteur, l'envoi conserve le brouillon.

[Guide de compilation](BUILD.md) · [Dossier des poids locaux ignoré](model/README.md) · [Attributions tierces](THIRD-PARTY.txt)
