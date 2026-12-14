# Vérification du 14 décembre 2026

Environnement d'essai Linux x86-64, CPU AMD EPYC 9V45 virtualisé, rustc 1.96.0, profil release. Aucun accès à une GTX 1080 Max-Q ni exécution CUDA.

## J5 · LeJEPA avec et sans SADL

Depuis la racine du dépôt, `./candle-jepa/run.sh --sadl` exécute les [six tests](tests/sadl.rs) et la [comparaison sur MNIST](examples/sadl.rs). L’option `--tests-only` à la suite de `--sadl` permet de sauter le téléchargement et les entraînements.

| Moyenne sur 10 graines | LeJEPA | LeJEPA + SADL |
|---|---:|---:|
| Rang effectif de H, encodeur de largeur 16 | 2,80 | 2,95 |
| Rang effectif de Z, projection de largeur 8 | 2,26 | 2,37 |
| Chiffres correctement classés par 1-NN sur H | 35,47 % | 35,21 % |

Le rang effectif de H augmente pour les dix graines. La pénalité s’active sur 488 des 640 étapes avec SADL. La précision s’améliore pour deux graines et baisse pour huit, avec un écart moyen de −0,26 point. Dans cet essai court, la variance se répartit donc sur davantage de directions sans gain moyen de classification. Deux exécutions CPU successives ont donné les mêmes résultats affichés pour chaque graine.

### Protocole

- Graines 0 à 9. Dans chaque paire, les poids initiaux, l’ordre des images, les translations et les directions de SIGReg sont identiques. Seule la seconde exécution ajoute la pénalité SADL de poids 0,01.
- Les 2 048 premières images du jeu d’entraînement de MNIST sont présentées une fois, par lots de 32, sans utiliser leurs étiquettes. La seconde vue est translatée de −2 à +2 pixels par axe avec remplissage à zéro.
- ViT à une couche et quatre têtes, blocs de 7 × 7 pixels, largeur 16 et couche interne de largeur 32. AdamW au taux de 0,005 pendant 64 étapes. SIGReg avec λ = 0,1, 17 points de quadrature et 32 directions renouvelées à chaque étape.
- Après entraînement, les rangs sont mesurés sur les 1 000 premières images du jeu de test. Chaque chiffre de test reçoit l’étiquette de son plus proche voisin parmi les 2 048 exemples d’entraînement, en distance euclidienne sur H avec l’encodeur figé.

Cette expérience évalue la pénalité dans le petit modèle LeJEPA de Candle. Elle ne mesure ni les performances en robotique ni celles des modèles de monde LeWM et INTACT.

### Vérifications numériques

Deux cas issus du [code PyTorch des auteurs](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) couvrent respectivement une excitation et une transmission insuffisantes. Les tests comparent les valeurs à 2 × 10⁻⁵ près et les gradients à 3 × 10⁻⁵ près, en erreur absolue. Un second contrôle compare les 40 dérivées par rapport à H aux différences finies en F64 à 10⁻⁶ près. Les valeurs de référence sont incluses dans les tests Rust.

Les 21 tests CPU passent avec toutes les fonctionnalités activées et les poids Pioupiou présents. Les pertes des quatre exercices ci-dessous restent identiques à la précision affichée et la comparaison Pioupiou donne encore 600 premiers choix identiques sur 600.

## Version 0.2.0 · Quatre variantes JEPA

Les **15 tests CPU** passent avec les crates de la branche et avec [Candle R1.27](https://github.com/haricot/candle/commit/94e214b15a0c157478132ce08cf28af428cadc8c) par substitution des deux dépendances locales. Ils couvrent dix tests des variantes et cinq contrôles de Pioupiou et du calcul des scores. La comparaison Pioupiou avec la référence Rust redonne 600 premiers choix identiques sur 600 et 495 réponses attendues sur 600 dans les deux configurations.

### Entraînements synthétiques

Depuis la racine, `./candle-jepa/run.sh --variants` exécute [les tests](tests/variants.rs) puis [les quatre exercices](examples/variants.rs). L’optimiseur est AdamW avec un taux de 0,005. Les poids sont initialisés dans un ordre stable, avec la graine 2026. La dernière colonne est mesurée après la dernière mise à jour, sur le lot d’entraînement.

| Variante | Étapes | Perte initiale | Perte finale |
|---|---:|---:|---:|
| I-JEPA | 32 | 0,597327 | 0,299592 |
| LeJEPA | 32 | 0,612926 | 0,092534 |
| Discrete-JEPA | 32 | 5,372396 | 1,659361 |
| Causal-JEPA | 512 | 3,449687 | 0,001700 |

Les trois premiers exercices utilisent douze images à rayures de 8 × 8 pixels. I-JEPA et Discrete-JEPA prédisent les quatre blocs centraux sur une grille de 4 × 4 blocs. LeJEPA utilise deux vues, 32 directions fixes, 17 points de quadrature et λ = 0,1. Le gradient de SIGReg en F64 a aussi été vérifié par différences finies sur une intégrale scalaire indépendante. Pour Discrete-JEPA, les 36 jetons sémantiques mobilisent 9 des 16 prototypes du dictionnaire après entraînement.

L’exercice Causal-JEPA utilise deux objets. À l’instant initial, seule leur identité est disponible. À l’instant suivant, un objet visible reçoit un signal et l’autre est masqué. Le modèle doit prédire la valeur transférée à cet objet au troisième instant. Onze valeurs sont utilisées pour l’entraînement. Sur six valeurs de développement, 128 étapes donnaient une erreur quadratique moyenne de 0,440240, supérieure à la référence zéro de 0,383333. Après 512 étapes, elle descend à 0,011285. Sur **dix autres valeurs** réservées au contrôle final, l’erreur est de **0,009843** contre **0,382500** pour la prédiction zéro. La mesure porte sur la coordonnée qui transporte le signal dans le futur de l’objet masqué.

Ces exercices vérifient que l’optimisation fonctionne. Les pertes ont des définitions différentes et leurs valeurs ne permettent aucun classement des architectures. L’exercice d’interaction mesure une interpolation sur une règle synthétique. Il ne valide pas l’inférence causale sur vidéo.

### Encodeur I-JEPA préentraîné

La commande `./candle-jepa/run.sh --ijepa` a été exécutée avec les [poids ViT-H/14 de Meta](https://huggingface.co/facebook/ijepa_vith14_1k/tree/f157467ea509bc356ff9f61fd3c0d840eec5e04e) de 2 523 108 984 octets et [cat.jpg](../candle-examples/examples/wuerstchen/assets/cat.jpg). La sortie est de forme `[1, 256, 1280]`. La norme L2 de la moyenne des blocs vaut 14,740088.

Un second calcul F32 avec NumPy et SciPy a repris les 32 couches à partir des mêmes poids et des mêmes pixels redimensionnés. Sur les 327 680 composantes, l’écart absolu moyen est de 1,98 × 10⁻⁶ et l’écart maximal de 4,22 × 10⁻⁴. La similarité cosinus minimale des 256 paires de vecteurs est de 0,9999999986. Cette comparaison isole le calcul de l’encodeur. Elle ne vérifie ni le redimensionnement contre une autre bibliothèque ni le prédicteur de régions.

Pour les exécutions suivantes, le script sans image fournie contrôle 16 composantes réparties sur quatre blocs et la norme du vecteur moyen avec une tolérance absolue de 0,001. Les poids et le calcul indépendant complet restent hors du dépôt.

## Version 0.1.0 · Pioupiou JEPA 1.8.0

Les mesures suivantes décrivent la première version du portage. La version 0.2.0 conserve le même adaptateur textuel.

### Chargement

- [Référence Rust 8cd13098](https://github.com/ricuicui/pioupiou-jepa/tree/8cd13098dd3cda2d4c9576ac67f4ff29997bb8c8) compilée sans modification. Les deux fragments correspondent au manifeste SHA-256. L'extraction a produit 57 fichiers de poids. Le contrôle `--verifier` s'est terminé avec succès.
- La commande officielle a produit un courriel adressé à Monsieur Martin demandant le report du rendez-vous à jeudi. Le programme Candle a été évalué séparément sur la prédiction de la phrase suivante.
- Le fichier téléchargé par plage HTTP depuis Hugging Face est identique octet pour octet au fichier extrait des deux fragments GitHub. Les essais ont couvert le fichier extrait et le second fragment complet. Pour le monolithe, un fichier creux a reproduit l'index et la plage de poids réels. Les autres plages du monolithe n'ont pas été téléchargées.
- Un index altéré, un octet du modèle modifié et le premier fragment seul ont été refusés.

### Comparaison des prédictions

Le générateur officiel `jeu::generer` utilise sa configuration par défaut, graine 2026. La partie test regroupe 120 lettres synthétiques, 77 en français et 43 en anglais. La fonction officielle `redacteur::paires_masquees` masque les champs. Pour chacune des cinq positions, le modèle reçoit la demande et la dernière phrase de référence. Les cinq phrases de la lettre sont proposées comme suites. Les prédictions successives ne sont pas réinjectées dans le contexte.

| Mesure | Candle 0.11.1 publié | haricot/candle R1.27 sur CPU |
|---|---:|---:|
| Tests unitaires et d'intégration | 5/5 | 5/5 |
| Même premier choix que le moteur d'origine | 600/600 | 600/600 |
| Phrase attendue choisie | 495/600 | 495/600 |
| Scores cosinus comparés | 3 000 | 3 000 |
| Écart absolu maximal de l'encodeur de contexte | 2,38 × 10⁻⁷ | 2,38 × 10⁻⁷ |
| Écart absolu maximal de l'encodeur cible | 3,28 × 10⁻⁷ | 3,28 × 10⁻⁷ |
| Écart absolu maximal du prédicteur | 1,55 × 10⁻⁶ | 1,55 × 10⁻⁶ |
| Écart absolu maximal sur les cosinus | 8,64 × 10⁻⁷ | 8,64 × 10⁻⁷ |

Le taux de réussite de 82,5 % concerne cet exercice à cinq choix. Les 105 erreurs sont communes aux deux implémentations. Cette mesure ne permet pas de déduire la capacité de dialogue de l'assistant, sa généralisation hors de ce générateur ou les performances des quatre autres architectures.

La seconde colonne de résultats utilise [haricot/candle 94e214b1](https://github.com/haricot/candle/commit/94e214b15a0c157478132ce08cf28af428cadc8c) par substitution locale de dépendance. Cargo a compilé la dépendance de construction `dkr-kernel-registry`. Aucune fonctionnalité CUDA ou catalogue de noyaux n'a été activée. La compilation des projets externes émet des avertissements. Le contrôle Clippy du paquet autonome passe avec `-D warnings`.

### Temps par prédiction

Chaque valeur est la médiane des temps moyens de sept passages de 600 paires, après un passage de chauffe. L'ordre des deux implémentations alterne. Le test utilise `RAYON_NUM_THREADS=1`. Il mesure l'encodage des deux textes et le prédicteur. Il exclut le chargement, l'encodage des candidats, le classement et le reste de l'assistant.

| Exécution indépendante | Référence spécialisée | Portage Candle |
|---|---:|---:|
| Avec Candle publié | 20,81 µs | 39,02 µs |
| Avec le dépôt R1.27 | 17,21 µs | 33,81 µs |

Les deux exécutions ont eu lieu à des moments différents sur une machine partagée. Les variations du moteur de référence lui-même interdisent d'attribuer l'écart entre lignes à R1.27. Dans chaque essai le code spécialisé reste plus rapide à l'unité.

### Format des poids

Les 57 entrées GGUF représentent au total 1 925 256 554 octets de données. Leur type I8 décrit les fichiers emballés. Ce total ne donne pas le nombre de paramètres appris. Dans `poids/jepa.bin` uniquement, l'en-tête PJEPA1 occupe 26 octets, puis viennent 4 751 680 valeurs F32, encodeur cible compris.

| Partie | Formes |
|---|---|
| Encodeur de contexte | table 65 536 × 64, projection 64 × 64 et biais |
| Encodeur cible | table 8 192 × 64, projection 64 × 64 et biais |
| Prédicteur | concaténation de deux vecteurs de 64, couche 128 × 128 avec ReLU, sortie de 64 |

SHA-256 de `poids/jepa.bin` vérifié dans les deux distributions

```text
1e853c43858c09414e0718917169ae4569ee757bdfe1671568ed24c2eb6a7fab
```
