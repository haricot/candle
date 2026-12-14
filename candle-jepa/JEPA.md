# Variantes JEPA et modèle de monde LeWM avec Candle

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

## SADL

[Implémentation Candle](src/sadl.rs) · [Code PyTorch de référence](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/model/collapse_study/regularizers.py#L768-L790) · [Article](https://arxiv.org/abs/2611.21596) · [Licence MIT des auteurs](SADL-LICENSE)

La fonctionnalité Cargo `sadl` ajoute la pénalité *Supply And Demand Loss* à LeJEPA. La méthode `LeJepa::representations` calcule, en un passage par vue, H avant le projecteur et Z après le projecteur. Les deux tenseurs suivent l’ordre `[vues, échantillons, dimensions]`. Le nombre de dimensions peut différer. Les observations des différentes vues sont regroupées pour les covariances.

```rust
use candle_jepa::{lejepa::{LeJepa, SigReg}, sadl::Sadl};
use candle_core::{Result, Tensor};

fn objectif(model: &LeJepa, views: &[Tensor]) -> Result<Tensor> {
    let step = model.forward_sadl(views, SigReg::default(), 0.1, Sadl::default())?;
    Ok(step.total)
}
```

Le calcul suit le mode `reference_excitation_free_energy` de `CanonicalCapacityMatching`. La perte totale vaut `(1 − λ) × invariance + λ × SIGReg(Z) + poids × pénalité`. Le poids par défaut vaut 0,01.

1. La demande combine la diminution relative de SIGReg par rapport à une sortie nulle, `q_reg = clamp(1 − D(Z)/D(0), 0, 1)`, et l’excitation de Z, `q_exc`. Le même tirage de directions sert aux deux évaluations de SIGReg.
2. La capacité est le minimum de l’excitation de H (`k_exc`) et de la transmission entre H et Z (`k_tr`, issue des corrélations canoniques régularisées). L’excitation mesure la dispersion centrée par rapport à l’énergie non centrée. Le rapport signal sur bruit vaut 9 et la régularisation relative des covariances vaut 0,001.
3. Comme dans le code des auteurs, la demande vaut `sqrt(q_reg) × sqrt(q_exc)`. Le terme ε = 10⁻⁶ intervient dans les logarithmes après cette combinaison. La pénalité vaut `max(0, log(demande + ε) − log(capacité + ε))²`. Quand Z est nul, la demande et la pénalité sont nulles.

Le gradient de cette pénalité passe par H uniquement. L’invariance et SIGReg continuent d’entraîner le projecteur et l’encodeur. Les entrées CPU peuvent être F32 ou F64. Les covariances et les log-déterminants par factorisation de Cholesky sont calculés en F64. La rétropropagation du log-déterminant est limitée au premier ordre.

Pour contrôler les directions, utiliser `Sadl::loss` comme dans [l’exemple MNIST](examples/sadl.rs). Pour un autre régularisateur de sortie, `sadl::supply` accepte H, Z et les deux scalaires non pondérés D(Z) et D(0). Le résultat expose la pénalité, la demande et les deux composantes de la capacité. `sadl::effective_rank` calcule l’exponentielle de l’entropie des valeurs propres normalisées de la covariance centrée. Par convention, le rang vaut zéro si toutes les observations sont identiques.

## LeWM

[Module Rust](src/lewm.rs) · [Prédicteur de référence](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/model/shared_model.py) · [Entraînement](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/engine.py) · [LeWorldModel](https://github.com/lucas-maes/le-wm) · Licences MIT [LeWM](LEWM-LICENSE) et [SADL](SADL-LICENSE)

Le module `lewm` est disponible avec la fonctionnalité Cargo `sadl`. La fonctionnalité `pusht` ajoute le lecteur Parquet pour [l’exemple vidéo](examples/lewm.rs). L’API accepte des tenseurs CPU F32, avec le lot en première dimension.

| Méthode | Entrées | Sortie |
|---|---|---|
| `encode` | Images `[B, T, C, H, W]` | Jeton CLS de l’encodeur puis projection Z, de formes `[B, T, Dh]` et `[B, T, D]` |
| `predict` | États Z et actions de même longueur T | T prédictions à un pas à partir des historiques fournis |
| `rollout` | K états observés et `K − 1 + F` actions | F états prédits en boucle ouverte, sans réintroduire d’observation future |
| `loss` | T images, `T − 1` actions, objectif, directions SIGReg | Perte totale, erreur de prédiction, SIGReg et diagnostic SADL facultatif |

Une action `[B, 1, A]` au temps t décrit le passage de t à t+1. Elle peut regrouper plusieurs commandes consécutives du simulateur. Chaque paire état-action reçoit la même position temporelle et deux identifiants de modalité distincts. L’attention du transformeur partagé autorise les deux jetons de l’instant courant et tous ceux du passé dans la fenêtre. La sortie du jeton d’état sert à prédire Z au pas suivant. Au-delà de la taille de l’historique, la fenêtre glisse et les positions repartent de zéro.

Le modèle utilise l’objectif LeWM du dépôt SADL. La perte est `MSE(prédiction, Z suivant) + 0,015 × SIGReg(Z) + 0,01 × SADL(H, Z)`. Les deux arguments de la MSE sont différentiables. SIGReg calcule ses statistiques sur le lot à chaque instant. Seule la branche SADL détache Z. Pour la comparaison, `Objective { sadl: None, ..Objective::default() }` conserve la MSE et SIGReg.

Pendant `loss`, les deux projecteurs normalisent par lot comme dans le code des auteurs. Les statistiques agrègent plusieurs instants pendant l’entraînement. Les trois méthodes d’inférence utilisent des statistiques figées. Lors de l’évaluation, les images cibles sont encodées séparément après les simulations.

```rust
use candle_core::{Result, Tensor};
use candle_jepa::lewm::LeWM;

fn prevoir(modele: &LeWM, images: &Tensor, actions: &Tensor) -> Result<Tensor> {
    // Pour 3 images observées et 5 blocs de commandes, on prédit 3 états.
    let (_, z) = modele.encode(images)?;
    modele.rollout(&z, actions)
}
```

Le modèle est entraîné à partir de zéro avec le ViT local. Il ne charge pas les checkpoints PyTorch des auteurs. Il produit des représentations latentes et ne comporte ni décodeur vidéo ni acteur INTACT.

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
