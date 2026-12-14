# candle-jepa · Pioupiou, variantes JEPA, LeWM et SADL

Cette crate Rust possède son propre espace de travail Cargo. Elle utilise `../candle-core` et `../candle-nn` sur la branche `feature/jepa-standalone`. Les autres crates et DKR restent inchangés. Les exemples utilisent le CPU en F32, avec des calculs de covariance en F64 pour SADL.

## Démarrer depuis la racine du dépôt

```bash
git clone --depth 1 --branch feature/jepa-standalone https://github.com/haricot/candle.git candle-jepa-dev
cd candle-jepa-dev
./candle-jepa/run.sh --variants
```

Si le dépôt est déjà cloné sur cette branche, utiliser `git pull --ff-only` à sa racine. Il suffit ensuite de relancer le script.

| Commande depuis la racine | Ce qui est exécuté | Données ou poids téléchargés au premier essai |
|---|---|---|
| `./candle-jepa/run.sh --variants` | 10 tests, puis entraînement de petits modèles I-JEPA, LeJEPA, Discrete-JEPA et Causal-JEPA sur données synthétiques | Aucun |
| `./candle-jepa/run.sh --sadl --tests-only` | 6 tests de SADL, dont les valeurs et gradients de référence | Aucun |
| `./candle-jepa/run.sh --sadl` | Les 6 tests puis LeJEPA avec et sans SADL sur 10 graines identiques | MNIST, 11,6 Mo |
| `./candle-jepa/run.sh --lewm --tests-only` | 5 tests du prédicteur temporel, sans FFmpeg | Aucun |
| `./candle-jepa/run.sh --lewm` | Les 5 tests puis LeWM avec et sans SADL sur 3 graines identiques | PushT, 7,6 Mo |
| `./candle-jepa/run.sh` | 15 tests, classement Pioupiou 1.8 et les quatre exercices ci-dessus | 19 Mo |
| `./candle-jepa/run.sh --ijepa` | Encodeur I-JEPA ViT-H/14 de Meta sur l’image fournie dans Candle, avec vérification numérique | 2,52 Go |
| `./candle-jepa/run.sh --chat` | Conversation locale avec Pioupiou 1.8 et historique en mémoire | 1,93 Go |
| `./candle-jepa/run.sh --full` | Assistant Pioupiou officiel et comparaison des 600 choix avec le composant Candle | 1,93 Go |

Prévoir Rust stable, Cargo, Bash et les outils GNU sous Linux. Les scripts qui récupèrent des poids utilisent curl. La première compilation télécharge les dépendances Cargo. Aucun script Python n’est requis. Les essais sont détaillés dans [RESULTATS.md](RESULTATS.md) et les interfaces dans [JEPA.md](JEPA.md).

## Prédire les conséquences des actions avec LeWM

```bash
./candle-jepa/run.sh --lewm
```

Le script récupère les actions et la vidéo du jeu de données [LeRobot PushT](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19). Dans ce simulateur, un poussoir déplace une pièce en T. Il faut curl et FFmpeg avec décodeur AV1. Les deux fichiers sont vérifiés par SHA-256 puis conservés dans `candle-jepa/target/pusht/`. Les images décodées sont temporaires. Aucun poids préentraîné ni environnement Python ne sont nécessaires.

Après trois images observées, LeWM prédit les trois états suivants à partir des commandes. Il réutilise ses propres prédictions pendant 0,9 seconde simulée. La commande entraîne six petits modèles sur CPU. Les colonnes se lisent ainsi.

- **0,3 s et 0,9 s** donnent l’erreur de prédiction dans l’espace latent divisée par celle obtenue en recopiant le dernier état. Une valeur inférieure à 1 bat cette référence.
- **Témoin** donne la même mesure quand seules les commandes futures sont remplacées par celles d’autres séquences. Une erreur plus basse avec les vraies commandes indique qu’elles aident la prédiction.
- **Choix** donne la fréquence à laquelle le modèle retrouve la séquence enregistrée parmi quatre propositions en comparant leurs états finaux prédits à l’objectif. Le hasard donne 25 %.
- **Rang H** décrit la diversité des représentations de l’encodeur. **SADL actif** compte les étapes où la demande dépasse la capacité.

Voir le [protocole et les résultats](RESULTATS.md) et [l’interface Rust](JEPA.md#lewm). Cette expérience évalue des prédictions sur des trajectoires enregistrées. Elle ne pilote pas le simulateur.

## Comparer LeJEPA avec et sans SADL

```bash
./candle-jepa/run.sh --sadl
```

Le script active la fonctionnalité Cargo `sadl` pour cette commande. Il télécharge les quatre archives de MNIST avec curl, vérifie leur SHA-256 et les conserve dans `candle-jepa/target/mnist/`. La décompression temporaire nécessite gzip. Les poids de Pioupiou et de Meta ne sont pas utilisés.

Dans chaque paire de colonnes, la première valeur correspond à LeJEPA seul et la seconde à LeJEPA avec SADL. H est la sortie de l’encodeur et Z celle du projecteur. Le rang effectif indique comment la variance se répartit entre les directions. Le score 1-NN mesure la proportion de chiffres de test dont le voisin le plus proche dans H porte la bonne étiquette. Voir le [protocole et les résultats](RESULTATS.md) et [l’interface Rust](JEPA.md#sadl).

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

## Discuter avec Pioupiou

Depuis la racine du dépôt, sur la branche `feature/jepa-standalone` déjà clonée, lancer

```bash
git pull --ff-only
./candle-jepa/run.sh --chat
```

Le premier lancement récupère les sources et les deux fragments GGUF officiels de Ricuicui puis compile le programme Rust. Prévoir Git, un éditeur de liens, environ 6 Go libres et plusieurs minutes de compilation. Les options `--chat` et `--full` partagent les mêmes fichiers dans `candle-jepa/reference-cache/`. Si vous avez déjà lancé `--full`, conservez ce dossier. Le changement de compilation peut demander de reconstruire les binaires. Les fragments présents sont vérifiés et réutilisés.

Le mode conversation utilise l’interface `Assistant::traiter` du moteur Pioupiou. Le modèle reste chargé entre les demandes. Saisissez une ligne à la fois, par exemple

```text
Bonjour
Mon chien s'appelle Filou.
Comment s'appelle mon chien ?
/reset
Écris un courriel à M. Martin pour décaler notre rendez-vous à jeudi.
/quit
```

Le simple message « Bonjour » déclenche la présentation. Pioupiou peut garder un fait dans le fil sans répondre au message qui le fournit. Dans cet exemple, c’est la question suivante qui vérifie le rappel de « Filou ».

L’adaptateur conserve les derniers échanges en mémoire dans la limite de 20 tours et 8 000 caractères. `/reset` vide le fil transmis au moteur. `/quit`, `exit` ou Ctrl+D ferment la session. Pioupiou peut proposer de préciser une demande ou ne fournir aucune réponse. Les actions de navigateur, la recherche web et les commandes système ne sont pas exécutées.

## Comparaison numérique avec le programme officiel

Depuis la racine du dépôt, cette commande vérifie la révision, les sources et les empreintes des fragments, lance le programme officiel avec `--verifier`, lui demande un courriel et compare le composant Candle au moteur de référence.

```bash
./candle-jepa/run.sh --full
```

On peut aussi transmettre une demande entre guillemets après `--full`. L’exécutable officiel appelle `Assistant::repondre` une seule fois. La mention `(pas de réponse)` signifie que cette méthode n’a renvoyé aucun texte. Le banc de 600 choix utilise ses propres entrées et continue indépendamment de ce message. Rechercher `top1_agreement=600/600` puis `PASS` dans le journal.

Le projet Cargo séparé dans `scripts/` compile l’entrée officielle inchangée et résout les deux bibliothèques nécessaires au comparateur. Cela évite de relier manuellement des fichiers `.rlib` issus de compilations distinctes. Les autres commandes Candle restent utilisables sans le dépôt de Ricuicui. Depuis le répertoire `candle-jepa/`, un second cache peut être indiqué ainsi

```bash
./scripts/reference.sh /chemin/vers/cache "Écris un court message de remerciement."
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
