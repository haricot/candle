# Quatre variantes JEPA avec Candle

Le point d’entrée exécutable est [examples/variants.rs](examples/variants.rs). Depuis la racine du dépôt, `./candle-jepa/run.sh --variants` vérifie les gradients et lance quatre entraînements courts sur CPU. Les modèles sont initialisés localement et vivent en mémoire pendant cet exercice. Les [résultats](RESULTATS.md) distinguent ces essais de l’inférence avec les poids publics de Meta et de Pioupiou.

## Entrées communes

Les trois modèles visuels prennent des lots d’images carrées normalisées `[lot, canaux, hauteur, largeur]`. La taille de l’image doit être divisible par celle d’un bloc. Le transformeur utilise une largeur divisible par son nombre de têtes, et les positions spatiales exigent une largeur multiple de quatre. Le code de [masquage](src/mask.rs) numérote les blocs ligne par ligne à partir de zéro.

- `PatchMask::rectangles` reçoit des rectangles `(haut, gauche, hauteur, largeur)` exprimés en blocs. Le complément sert de contexte.
- `PatchMask::new` permet des indices différents pour chaque image, avec le même nombre de blocs visibles et le même nombre de cibles d’une image à l’autre. On peut omettre des blocs des deux ensembles. Les chevauchements, répétitions et ensembles vides sont refusés.

## I-JEPA

[Implémentation](src/ijepa.rs) · [Meta I-JEPA](https://github.com/facebookresearch/ijepa) · [jepctl avec Candle](https://github.com/younss/jepctl/blob/main/src/engine/ijepa.rs) · [Poids ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k)

`VisionEncoder::visible` projette chaque bloc indépendamment puis retire les blocs cachés avant la première attention. `RegionPredictor` combine le contexte projeté avec des requêtes aux positions cibles. `IJepa::predict` renvoie un vecteur par cible. `IJepa::forward` calcule également les représentations normalisées de l’enseignant sur l’image complète et la perte Smooth L1.

Entraîner `params.all_vars()`, puis appeler `update_target(decay)` pour actualiser l’enseignant par moyenne mobile exponentielle (EMA). Après remplacement des paramètres initiaux, `update_target(0.)` synchronise les deux encodeurs. L’enseignant est exclu de l’optimiseur.

Le chargeur `VisionEncoder::from_hf` lit les tenseurs de l’encodeur au format Transformers IJepaModel, avec ses positions. Le [programme d’extraction](examples/ijepa.rs) redimensionne en RVB 224 × 224 par interpolation bilinéaire et normalise chaque canal dans [−1, 1]. Les 256 blocs de 14 × 14 produisent chacun 1 280 valeurs. La commande `--ijepa` n’importe aucun prédicteur d’entraînement.

## LeJEPA

[Implémentation](src/lejepa.rs) · [Version minimale des auteurs](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/MINIMAL.md) · [Publication](https://arxiv.org/abs/2511.08544)

`LeJepa::forward` partage l’encodeur et le projecteur entre les vues, sans enseignant EMA. Les gradients traversent toutes les vues. La perte combine l’écart quadratique des vues à leur moyenne et SIGReg avec les coefficients `1 − λ` et `λ`.

`SigReg::loss` accepte aussi des représentations externes `[vues, échantillons, dimensions]` et des directions `[dimensions, projections]`. La statistique compare la fonction caractéristique empirique projetée à celle de la loi normale centrée réduite. La quadrature par défaut utilise 17 points sur [0, 3] et la symétrie de l’intégrande. `forward` renouvelle les directions gaussiennes. Seul l’exercice reproductible fixe les directions entre les étapes.

## Discrete-JEPA

[Implémentation](src/discrete.rs) · [Baek et coll., section 4, équations 8 à 11](https://arxiv.org/html/2506.14373v2)

L’encodeur ajoute des jetons sémantiques appris avant les blocs visuels. Les deux encodeurs partagent un dictionnaire de prototypes. Les jetons sémantiques sont quantifiés par plus proche voisin avec transmission directe du gradient à l’entrée. Les blocs visuels gardent leurs représentations continues.

`DiscreteJepa::forward` renvoie les indices des prototypes et quatre termes. `total([a,b,c,d])` pondère dans l’ordre les prédictions des blocs à partir des jetons quantifiés, des jetons sémantiques continus de l’enseignant à partir des blocs visibles, des blocs cachés à partir des visibles, puis la pénalité d’engagement.

Exécuter `update(&step, teacher_decay, code_decay)` après chaque étape d’optimisation. Les moyennes mobiles du dictionnaire utilisent les affectations des deux encodeurs. Les prototypes inutilisés conservent leur valeur. `tokenize` donne les indices sur image complète sans modifier le modèle.

## Causal-JEPA

[Implémentation](src/causal.rs) · [Prédicteur de galilai-group/cjepa](https://github.com/galilai-group/cjepa/blob/412337d0210bf98cee2ca90c3586ab2ea7ca519e/src/cjepa_predictor.py) · [Publication ICML](https://proceedings.mlr.press/v306/nam26c.html)

L’historique est un tenseur `[lot, temps, objets, dimensions]` de vecteurs déjà extraits et alignés. L’indice d’un objet doit être stable dans le temps. La détection et le suivi depuis des images restent à fournir en amont.

`predict` conserve l’état initial de chaque objet. Pour les objets désignés, une requête calculée à partir de cet état remplace le reste de l’historique. Le masque est partagé par le lot. Des requêtes représentent également les instants futurs de tous les objets. Le transformeur applique une attention complète à ces entrées, sans accès aux vraies valeurs futures.

`loss` additionne l’erreur quadratique sur l’historique masqué après l’instant initial et l’erreur sur tout le futur. `forecast` utilise l’historique complet et renvoie seulement les instants futurs.

## Périmètre

Ces implémentations permettent d’étudier et d’entraîner les différents mécanismes dans Candle. L’exercice miniature ne reproduit ni les jeux de données ni les campagnes d’entraînement des publications. Le chargement de poids préentraînés est disponible pour l’encodeur I-JEPA et l’adaptateur textuel [Pioupiou](src/pioupiou.rs). La reprise complète de l’optimiseur, de l’enseignant et du dictionnaire après interruption n’est pas implémentée. Aucune modification du catalogue DKR n’est nécessaire.
