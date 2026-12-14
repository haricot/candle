# Une branche autonome pour JEPA

Je garderais `candle-jepa` comme crate indépendante jusqu'à validation d'au moins deux usages différents. Pioupiou apporte un test réel de prédiction dans un espace latent. Un second essai I-JEPA fera apparaître ce qui se partage effectivement avec la vision.

## Projets examinés

| Variante | Projet à étudier | Premier test proposé |
|---|---|---|
| I-JEPA | [Meta, entraînement](https://github.com/facebookresearch/ijepa) et [jepctl, encodeur Candle](https://github.com/younss/jepctl/blob/main/src/engine/ijepa.rs) | Comparer les vecteurs par bloc sur une image fixe. Ensuite retirer les blocs masqués avant l'attention et comparer les prédictions aux positions cibles. |
| LeJEPA | [galilai-group/lejepa](https://github.com/galilai-group/lejepa), [article](https://arxiv.org/abs/2511.08544) et [SIGReg en Rust dans hanzo-nn](https://docs.rs/hanzo-nn/latest/hanzo_nn/sigreg/index.html) | Comparer la perte SIGReg et ses gradients avec les mêmes directions de projection et la même quadrature. Vérifier qu'un lot constant est pénalisé. |
| Discrete-JEPA | [Baek et coll., section 4](https://arxiv.org/html/2506.14373v2) | Tester le dictionnaire de prototypes partagé, les indices des plus proches voisins et la mise à jour par moyenne mobile. Conserver les blocs continus et vérifier séparément les pertes sémantique vers bloc, bloc vers sémantique et bloc vers bloc. |
| Causal-JEPA | [galilai-group/cjepa](https://github.com/galilai-group/cjepa), [publication ICML 2026](https://proceedings.mlr.press/v306/nam26c.html) et [jepa-rs sous Burn](https://github.com/AbdelStark/jepa-rs) | Masquer un objet entier dans une séquence de vecteurs synthétiques. Modifier uniquement ses valeurs cachées et vérifier que l'entrée du prédicteur reste identique. |

Je n'ai pas identifié de dépôt officiel de Discrete-JEPA rattaché à l'article. [jepctl](https://github.com/younss/jepctl/blob/main/src/engine/vit.rs) est particulièrement utile pour les poids ViT et les sorties locales. Il faut vérifier séparément le prédicteur masqué et l'entraînement. [Le-WM-NV](https://github.com/rozgo/le-wm-nv) illustre la prédiction conditionnée par des actions avec Candle. Le [moteur MIT de Ricuicui](https://docs.rs/pioupiou-moteur-jepa/latest/moteur_jepa/) cible les encodeurs textuels et possède son propre format. Pour vérifier le paquet 1.8 complet, la référence retenue est [le moteur fourni avec les poids](https://github.com/ricuicui/pioupiou-jepa/tree/v1.8.0).

## Frontière proposée

1. **Garder les adaptateurs indépendants.** Le texte, les blocs d'image et les objets définissent chacun leurs entrées et leurs positions. La représentation cible doit rester configurable. LeJEPA évite le modèle enseignant mis à jour par moyenne mobile.
2. **Tester les opérations partagées.** Commencer par la sélection de positions visibles et cibles, le calcul d'une perte sur les seules cibles, les tests de gradients et les comparaisons numériques. Vérifier les cas sans cible, les indices dupliqués et la fuite d'information avant tout entraînement.
3. **Séparer Discrete-JEPA et Causal-JEPA.** Comparer quatre conditions sur les mêmes séquences synthétiques, avec et sans quantification, avec et sans masquage d'objets. Mesurer la précision, l'utilisation du dictionnaire et l'effet des distracteurs. Le transfert à des grilles ARC peut ensuite être évalué indépendamment.
4. **Décider de DKR sur mesures.** Pour Pioupiou, préencoder les candidats inchangés, regrouper les demandes et mesurer le coût des allocations. Pour la vision, mesurer le coût du masquage et des projections. Comparer CPU et CUDA sur la machine cible, transferts compris. Une opération commune qui domine le temps total et conserve la parité numérique constitue une bonne candidate pour le catalogue. Le routage et les formats de fichiers restent dans l'adaptateur.

Ces quatre variantes constituent une feuille de route. La seule architecture exécutée ici est Pioupiou JEPA 1.8.
