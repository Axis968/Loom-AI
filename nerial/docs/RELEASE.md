# Nérial Phase 1 · nerial-phase1-v1

Procédure de préparation de l'initialisation aléatoire **Sanity**, pas une annonce de release ni les poids Nérial 29,8 M. Pour tester le code sans poids : [Windows](WINDOWS.md).

Version candidate. Code de Sanity, protocole d'essais hors ligne et trois configurations. Les seules validations matérielles initiales sont sur CPU. Aucune promesse de qualité conversationnelle. Les poids sont aléatoires au pas zéro, sans corpus d'apprentissage incorporé.

## Publication par le mainteneur

1. Vérifier la PR, les jobs CPU, les permissions workflow et l'absence de tag ou release de même nom. Choisir le SHA complet fusionné sur main. Ne déplacer aucun tag.
2. Contrôler initial.pt avec python -m nerial.tools.checkpoint --verify chemin/initial.pt puis comparer la taille et le SHA-256 au manifeste. Le HEAD historique et son état modifié décrivent la provenance du pilote, pas le commit de publication.
3. Après autorisation, créer une préversion en brouillon ciblant ce SHA. Joindre uniquement initial.pt et SHA256SUMS. Vérifier à nouveau l'asset téléchargé avant diffusion. Communiquer le SHA du commit et celui de l'asset à l'équipe.
4. Si l'asset change, créer un nouveau tag et un nouveau manifeste. Ne jamais remplacer une initialisation déjà diffusée.

Les [Releases GitHub](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) séparent l'asset de 60 423 910 octets de l'historique Git. Git LFS n'est pas nécessaire pour cette initialisation unique. Réexaminer quotas et coûts avant tout stockage récurrent. Aucun corpus, log brut, poids de reprise ou archive du laboratoire n'est distribué.
