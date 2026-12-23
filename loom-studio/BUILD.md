# Compiler Loom Studio 0.6.0

Exécutez les commandes depuis le dossier contenant Cargo.toml, src et assets. Utilisez Rust et Cargo récents. Le premier téléchargement des dépendances de compilation peut nécessiter Internet ; l'application ne télécharge aucun modèle. Sous Linux, lancer l'interface demande une session graphique et les bibliothèques Wayland ou X11 de votre distribution.

## Clone public, sans données privées

```bash
cargo check --locked
cargo test --locked
cargo build --locked
cargo run --locked
```

Sur Linux ou macOS, le binaire de développement se trouve dans target/debug/loom-studio ; sur Windows, dans target/debug/loom-studio.exe. Les tests de migration, de brouillons et des interactions n'ont pas besoin de poids. L'application utilise par défaut un dossier LoomStudioSourcePreview, distinct du dossier LoomStudio de l'application livrée. Aucun moteur de substitution n'est utilisé quand Nérial est absent.

Pour vérifier le point d'entrée sans fenêtre, utilisez si vous avez Python 3 :

```bash
python tests/check_source_only.py target/debug/loom-studio
```

Sur Windows, ajoutez l'extension .exe. Le test vérifie l'échec volontaire de --self-test et l'absence de rapport écrit ou de modification d'un profil isolé.

## Construction avec Nérial, uniquement pour un propriétaire autorisé

Le dépôt ne fournit ni lien de téléchargement ni accès aux poids. Si vous possédez déjà l'archive privée autorisée **Loom Studio 0.6.0 Windows x64**, placez une copie de deux fichiers extraits dans ce dossier :

| Dans l'archive autorisée | Dans le clone local |
| --- | --- |
| Loom-Studio-0.6.0/source/model/meta.json | model/meta.json |
| Loom-Studio-0.6.0/source/model/weights.bin | model/weights.bin |

Ne remplacez pas ces fichiers avec initial.pt, un checkpoint d'une autre architecture ou une conversion au hasard. Le moteur de cette version cible **Nérial Dialogue B**, ni Nérial 15 M, ni Nérial 29,8 M. Les fichiers .pt, ONNX ou GGUF ne sont pas importables dans cette version. Les poids, leur manifeste et les traces privées restent ignorés par Git ; ne les validez pas avec git add -f.

```bash
cargo test --locked --features embedded-model
cargo run --locked --features embedded-model
```

Ce build embarque les poids **au moment de la compilation**. Il n'a pas besoin de les lire depuis un dossier au lancement. Pour un test sans toucher à votre profil habituel, configurez LOOM_STUDIO_PROFILE_DIR avec le chemin absolu d'un répertoire de test. L'option locale embarquée utilise le profil LoomStudio par défaut, comme le programme original. Le test d'acceptation isolé se lance après compilation : python tests/check_cli.py target/debug/loom-studio (ajouter .exe sous Windows).

Pour les tests de parité complète PyTorch historiques, copiez en plus la fixture locale de source/tests/golden-dialogue-b.json (depuis l'archive privée) vers model/golden-dialogue-b.json, puis lancez :

```bash
cargo test --locked --features native-parity-fixtures
```

Ces deux modes de test optionnels échouent à la compilation si les données locales requises manquent. Ne lancez pas --all-features depuis un clone source seul. Ils ne sont pas requis pour les tests publics.

## Binaire Windows x64

Depuis un Windows x64 équipé de la chaîne Rust MSVC et des outils C++ correspondants :

```powershell
cargo build --locked --release
```

Pour votre construction locale autorisée avec Nérial, ajoutez --features embedded-model. Le résultat est target\release\loom-studio.exe. Depuis Linux, une construction croisée peut aussi utiliser la cible x86_64-pc-windows-gnu et MinGW-w64 :

```bash
rustup target add x86_64-pc-windows-gnu
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc-posix
cargo rustc --locked --target x86_64-pc-windows-gnu --release --bin loom-studio -- -C link-arg=-mwindows
```

Pour une version Windows avec inférence embarquée, ajoutez --features embedded-model avant le séparateur --. Ce guide n'installe aucun pilote, ne lance aucune publication et ne localise pas les poids à votre place.

Pour inclure aussi l'icône et les métadonnées Windows de la version de bureau dans le binaire GNU, utilisez depuis Linux : bash native/windows/build-gnu.sh source-only (ou embedded-model pour la construction propriétaire). L'icône d'application est déjà utilisée par la fenêtre Iced ; le script ajoute les ressources de l'exécutable Windows. La construction croisée ne remplace pas un lancement d'essai sur Windows.
