# candle-jepa · Pioupiou et quatre variantes JEPA

Cette crate Rust possède son propre espace de travail Cargo. Elle utilise `../candle-core` et `../candle-nn` sur la branche `feature/jepa-standalone`. Les autres crates et DKR restent inchangés. Les exemples utilisent le CPU en F32.

## Démarrer depuis la racine du dépôt

```bash
git clone --depth 1 --branch feature/jepa-standalone https://github.com/haricot/candle.git candle-jepa-dev
cd candle-jepa-dev
./candle-jepa/run.sh --variants
```

Si le dépôt est déjà cloné sur cette branche, utiliser `git pull --ff-only` à sa racine. Il suffit ensuite de relancer le script.

| Commande depuis la racine | Ce qui est exécuté | Poids téléchargés au premier essai |
|---|---|---|
| `./candle-jepa/run.sh --variants` | 10 tests, puis entraînement de petits modèles I-JEPA, LeJEPA, Discrete-JEPA et Causal-JEPA sur données synthétiques | Aucun |
| `./candle-jepa/run.sh` | 15 tests, classement Pioupiou 1.8 et les quatre exercices ci-dessus | 19 Mo |
| `./candle-jepa/run.sh --ijepa` | Encodeur I-JEPA ViT-H/14 de Meta sur l’image fournie dans Candle, avec vérification numérique | 2,52 Go |
| `./candle-jepa/run.sh --full` | Assistant Pioupiou officiel et comparaison des 600 choix avec le composant Candle | 1,93 Go |

Prévoir Rust stable, Cargo, Bash et les outils GNU sous Linux. Les scripts qui récupèrent des poids utilisent curl. La première compilation télécharge les dépendances Cargo. Aucun script Python n’est requis. Les essais sont détaillés dans [RESULTATS.md](RESULTATS.md) et les interfaces dans [JEPA.md](JEPA.md).

## Encoder sa propre image

```bash
./candle-jepa/run.sh --ijepa photo.jpg vecteurs.safetensors
```

L’entrée peut être un JPEG ou un PNG. La sortie facultative contient `patches` de forme `[1,256,1280]` et leur moyenne `pooled` de forme `[1,1280]`. Choisir un nouveau nom de fichier. Le script contrôle le SHA-256 des [poids de Meta](https://huggingface.co/facebook/ijepa_vith14_1k) sous [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). On peut réutiliser un téléchargement existant avec `IJEPA_WEIGHTS=/chemin/model.safetensors`. Prévoir plus de 5 Go de RAM pour le chargement F32. Cette commande extrait des représentations avec l’encodeur préentraîné. Le prédicteur de régions est entraîné séparément dans l’exercice miniature.

## Classer des suites de phrases avec Pioupiou

Candle encode la demande et la dernière phrase, prédit la suite dans un espace de dimension 64 et compare cette prédiction aux représentations des phrases proposées. Le moteur officiel reste nécessaire pour faire fonctionner l’assistant complet.

Les commandes suivantes partent du répertoire `candle-jepa/` qui contient ce fichier. Version testée de rustc, 1.96.0.

```bash
./scripts/get-core.sh
cargo test --release --locked -- --include-ignored
cargo run --release --locked -- jepa.bin \
  "Écris un courriel à M. Martin pour décaler notre rendez-vous à jeudi." \
  "Bonjour Monsieur Martin," \
  "Seriez-vous disponible jeudi pour notre rendez-vous ?" \
  "Veuillez régler la facture de 127 euros." \
  "Il fait beau à Paris."
```

Le script extrait par requête HTTP Range les 19 006 746 octets de `poids/jepa.bin` du [GGUF monolithique épinglé](https://huggingface.co/Ricuicui/pioupiou-jepa-1.8/tree/ced0ec1732b40a4190cd37da6bf476acbca99108). Il contrôle le SHA-256 et conserve tout fichier existant différent. Le téléchargement est distinct de la compilation.

| Phrase proposée | Cosinus observé |
|---|---:|
| Seriez-vous disponible jeudi pour notre rendez-vous ? | +0,569603 |
| Veuillez régler la facture de 127 euros. | +0,259181 |
| Il fait beau à Paris. | −0,216509 |

Le score est une similarité. La première phrase est celle que le modèle retient parmi les trois possibilités fournies. Pour commencer sans phrase précédente, passer la demande deux fois, comme dans le rédacteur de référence.

Avec les fichiers déjà téléchargés, remplacer `jepa.bin` dans la commande par le chemin du fichier extrait, du GGUF unique officiel ou du fragment `00002-of-00002`. Les deux tests d'intégration utilisent `JEPA_FILE` si la variable est définie. Les treize tests sans poids se lancent avec `cargo test --release --locked`.

## Assistant complet et comparaison numérique

Lancer cette étape optionnelle pour tester l'application de Ricuicui et le portage l'un après l'autre. Prévoir Git, un éditeur de liens, environ 6 Go libres et plusieurs minutes de compilation. Le script télécharge le dépôt et les deux GGUF officiels de la version 1.8.0. Il vérifie la révision, les sources et les empreintes des fragments, compile l'assistant, le lance avec `--verifier`, lui demande un courriel et compile le test comparatif. Le moteur d'origine déploie les 57 fichiers et incorpore une partie des poids lors de sa compilation.

```bash
./scripts/reference.sh
```

Le répertoire par défaut est `reference-cache`. Un autre répertoire dédié peut être donné en premier argument et un autre texte en deuxième argument. Une fois la compilation terminée, on peut réutiliser l'assistant directement.

```bash
export PIOUPIOU_GGUF="$PWD/reference-cache/weights"
./reference-cache/refmodel/pioupiou-jepa/target/release/pioupiou-jepa \
  "Écris un court message de remerciement."
```

## Essai facultatif avec un autre dépôt Candle local

Après l'essai rapide, exécuter la commande suivante en renseignant le chemin du dépôt Candle 0.11.1. Si la référence est déjà compilée, la comparaison des 600 choix suit les quinze tests. Si un autre cache a été utilisé pour la référence, le donner en deuxième argument.

```bash
./scripts/check-candle.sh /chemin/vers/candle
```

Le script redirige les dépendances `candle-core` et `candle-nn` dans une copie temporaire de la crate, contrôle que Cargo utilise le dépôt indiqué et conserve les artefacts compilés sous `target/compat`. Les deux dépôts et leurs fichiers Cargo.lock restent intacts. Le contrôle utilise le CPU, sans activer CUDA.

## Contenu et limites du portage Pioupiou

- `src/lib.rs` compare une prédiction à une matrice de candidats avec des opérations Candle.
- `src/pioupiou.rs` traite le format PJEPA1 de la version 1.8.0. La segmentation et le hachage sont en Rust. Candle réalise la sélection de lignes, la réduction, les projections, les activations et le calcul des scores. Le prédicteur accepte aussi deux matrices de représentations de taille `[B,64]`.
- La disposition des deux GGUF est épinglée à cette publication. Le chargeur contrôle l'empreinte de l'index puis celle du composant lu. Il ne valide pas les 56 autres fichiers. Un conteneur réécrit peut être refusé même si les poids sont identiques. Dans ce cas, passer le fichier extrait.
- `scripts/parity.rs` compare séparément les deux encodeurs, la prédiction, les scores et les choix. Le critère de réussite exige des résultats finis, des écarts absolus au plus égaux à 0,0001 et tous les choix identiques à la référence.
- Le paquet exclut les poids, les sources de Ricuicui et les binaires. Le projet se limite à l'inférence du composant textuel. Le routage, la traduction, les spécialistes, la génération complète et l’entraînement de Pioupiou restent dans le périmètre du moteur d’origine.

## Provenance

Pioupiou JEPA 1.8, © 2026 Tony dev web, Ricuicui. Les [poids](https://huggingface.co/Ricuicui/pioupiou-jepa-1.8) sont publiés sous [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Le [code de référence](https://github.com/ricuicui/pioupiou-jepa/tree/v1.8.0) relève de [PolyForm Noncommercial 1.0.0](https://github.com/ricuicui/pioupiou-jepa/blob/v1.8.0/LICENSE). Préserver cette attribution et les restrictions d'usage non commercial lors des essais. Le test rapide extrait un composant inchangé. Le code du programme officiel est téléchargé séparément pour le test complet.
