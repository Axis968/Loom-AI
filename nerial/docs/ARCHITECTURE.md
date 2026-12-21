# Nérial dense v1

Les JSON configs/*.json sont chargés par Config.load. d est la largeur, l le nombre de blocs, h les têtes Q, k les têtes KV, f la largeur interne. Les projections sont sans biais. Chaque bloc applique RMSNorm puis attention et résidu, RMSNorm puis SwiGLU et résidu. Norme finale, projection liée à l'embedding (tie). RoPE en FP32 sur les demi-vecteurs, base theta=10000. Pas de dropout.

| Profil | d | l | h/k | f | Paramètres uniques |
|---|---:|---:|---:|---:|---:|
| Sanity |384|10|6/2|960|15 099 264|
| Validation |768|20|12/4|2048|126 060 288|
| Base |1280|29|20/5|3456|504 052 480|

Avec V=260, total = Vd + l(2d² + 2d²k/h + 3df + 2d) + d. Ajouter Vd si poids déliés. Comptage vérifié sur périphérique meta pour les trois. Recalcul obligatoire après changement de vocabulaire. Contexte entier 128 à 8192, défaut 128. La borne 8192 est une limite de configuration, sans mesure de qualité ni de mémoire.

LM(ids) accepte des entiers [B,T], renvoie [B,T,V]. En eval, cache=True retourne aussi les paires K,V [B,k,T,d/h] de chaque couche. Décalage RoPE et masque absolu à la reprise. Cache concaténé dynamiquement, sans fenêtre glissante. inference.generate effectue un nombre fixe de pas gloutons. attention=sdpa laisse PyTorch choisir le noyau après expansion des groupes, native demande enable_gqa au backend, math constitue la référence explicite quadratique. Aucun noyau accéléré garanti. checkpoint=true recalcule les blocs pendant le backward. AMP via training.update, scaler pour FP16. Le protocole commun conserve les JSON inchangés.

## Étape MoE éventuelle

Comparer d'abord sur Sanity le dense et le remplacement d'un FFN sur deux par quatre experts top-1, puis top-2. Router par token, regrouper les indices avant calcul, mesurer charge par expert, effondrement, coût de transfert et latence p95. Comparer à données, tokenizer, nombre de tokens et budget de calcul actif contrôlés, publier paramètres totaux et actifs, qualité de développement et mémoire sur trois graines. Mesurer séparément les défauts de cache à froid et à chaud. N'adopter le routage que si le gain reproductible de qualité à coût égal ou de coût à qualité égale compense la complexité. Aucun MoE activé ici.
