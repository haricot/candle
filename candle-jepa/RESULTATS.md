# Vérification du 14 décembre 2026

Environnement d'essai Linux x86-64, CPU AMD EPYC 9V45 virtualisé, rustc 1.96.0, profil release. L'essai porte sur les poids publics de Pioupiou JEPA 1.8.0. Aucun accès à une GTX 1080 Max-Q ni exécution CUDA.

## Chargement

- [Référence Rust 8cd13098](https://github.com/ricuicui/pioupiou-jepa/tree/8cd13098dd3cda2d4c9576ac67f4ff29997bb8c8) compilée sans modification. Les deux fragments correspondent au manifeste SHA-256. L'extraction a produit 57 fichiers de poids. Le contrôle `--verifier` s'est terminé avec succès.
- La commande officielle a produit un courriel adressé à Monsieur Martin demandant le report du rendez-vous à jeudi. Le programme Candle a été évalué séparément sur la prédiction de la phrase suivante.
- Le fichier téléchargé par plage HTTP depuis Hugging Face est identique octet pour octet au fichier extrait des deux fragments GitHub. Les essais ont couvert le fichier extrait et le second fragment complet. Pour le monolithe, un fichier creux a reproduit l'index et la plage de poids réels. Les autres plages du monolithe n'ont pas été téléchargées.
- Un index altéré, un octet du modèle modifié et le premier fragment seul ont été refusés.

## Comparaison des prédictions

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

## Temps par prédiction

Chaque valeur est la médiane des temps moyens de sept passages de 600 paires, après un passage de chauffe. L'ordre des deux implémentations alterne. Le test utilise `RAYON_NUM_THREADS=1`. Il mesure l'encodage des deux textes et le prédicteur. Il exclut le chargement, l'encodage des candidats, le classement et le reste de l'assistant.

| Exécution indépendante | Référence spécialisée | Portage Candle |
|---|---:|---:|
| Avec Candle publié | 20,81 µs | 39,02 µs |
| Avec le dépôt R1.27 | 17,21 µs | 33,81 µs |

Les deux exécutions ont eu lieu à des moments différents sur une machine partagée. Les variations du moteur de référence lui-même interdisent d'attribuer l'écart entre lignes à R1.27. Dans chaque essai le code spécialisé reste plus rapide à l'unité.

## Format des poids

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
