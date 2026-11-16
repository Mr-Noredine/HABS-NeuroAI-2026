# HABS v3 — signaux, règles et NOESIS

Demande validée : une architecture modulaire, extraction améliorée sur tout
PREPROCESSED, apprentissage de règles/contre-exemples/priorités, régénération
des graphes et exécution HABS depuis GitHub. La cible principale reste les
12 émotions. Il s'agit d'une nouvelle expérience exploratoire : les 304 sujets
locaux ont déjà servi au développement, et ne constituent pas un test inédit.

## Choix

La façade `process.py` appelle `habs.pipeline`. Configuration JSON validée,
couches `data`, `features`, `learning`, `reasoning`, `evaluation` indépendantes.
Les expériences antérieures restent rejouables via `experiments.legacy` et les
anciens arguments CLI. Un déplacement intégral du monolithe seul ne suffirait
pas ; réécrire tous les anciens protocoles risquerait d'en changer les résultats.
Le nouveau pipeline utilise les briques partagées, les protocoles historiques
restent isolés. Un seul noyau booléen NOESIS et un seul compilateur de graphes.

## Données et features

Appariement strict participant/jour/marqueur/vidéo ; ambiguïtés et essais
signalés exclus avec audit. Temps issus des métadonnées du segment et unités
du record_map. Pas de métadonnée vidéo, note ou identité parmi les prédicteurs.
Lecture partielle, traitement d'une session à la fois, cache signé par session
avec identité des sources et configuration, écritures atomiques et reprise.

Un extracteur configurable produit EEG spectral régional et spatial, puissances
relatives, asymétries, entropie spectrale ; ECG, EDA, respiration ; pupille si
l'alignement empaqueté du capteur est documenté. Fenêtres début/fin et évolution
fin-début pour représenter la dynamique des vidéos de dix secondes. Les
caractéristiques de qualité sont séparées, jamais utilisées pour prédire une
émotion ; une modalité inutilisable produit des valeurs absentes. Les mesures
ECG sur dix secondes sont des descripteurs courts, pas une estimation clinique
de HRV. Pas de normalisation utilisant les étiquettes ou les sujets de test.

## Apprentissage

Quatre plis externes par participant, avec sous-groupes discovery/validation
disjoints dans chaque train. Ridge EEG et multimodal comparés sur les mêmes
essais. Extraction de règles depuis des arbres peu profonds entraînés sur
discovery, seuils et conjonctions physiques explicites ; sélection stable par
participant et couverture marginale des exemples positifs. Nombre de règles,
profondeur et critères fixés dans la configuration avant le job. Validation
indépendante accepte ou rejette les propositions figées. Aucun seuil de secours
ne sera choisi sur le test pour remplir artificiellement les douze classes.

Les exceptions et préférences contextuelles réutilisent le mécanisme éprouvé,
avec provenance et validation séparée, puis sont compilées en graphe réifié.
Les exceptions peuvent cibler d'autres exceptions. Tous les essais obtiennent
une décision ou une abstention motivée ; les conflits non résolus sont mesurés.
La rétropropagation, les anciens U2 et réseaux sont des expériences optionnelles,
pas des couches imposées au nouveau pipeline.

Choix d'implémentation : forêts one-vs-rest peu profondes, 48 arbres par classe,
conditions de chemin exportées en seuils numériques. Classement sur discovery
par gain de couverture positive, stabilité par ID et pénalité de complexité.
La liste de quatre propositions par classe est figée avant validation, ainsi
que tous ses contextes. Un rejet ne déclenche aucun candidat de remplacement.
Les catalogues complets des propositions et les catalogues exécutables réduits
sont tous deux conservés. Maximum 48 règles émotionnelles par graphe dans le
profil principal, sans supprimer les conflits réciproques nécessaires.

## Mesures et artefacts

Critère principal : macro-F1 externe des 12 émotions, abstentions comptées comme
erreurs. Aussi accuracy, précision sélective, couverture, métriques par sujet,
matrice de confusion, couverture des règles pour chaque vraie classe, calibration
des probabilités ridge et comparaison ridge à couverture égale. Incertitude
par bootstrap de participants ; permutations optionnelles rejouent les modèles
sur discovery/validation permutés, le test externe reste fixe.

Chaque pli sauvegarde partition, modèles, catalogue, graphes, provenance et
prédictions. Un graphe final est réappris sur des rôles discovery/validation de
tous les sujets admissibles ; il est destiné au déploiement, jamais présenté
comme évalué sur ces mêmes sujets. Les trois étapes et chaque pli ont des
points de reprise. Un budget épuisé est marqué incomplet, jamais succès complet.
La reprise suppose le même répertoire de sortie : le montage des résultats
d'un ancien job dans un nouveau job GPU n'est pas garanti par HABS. Les caches
identifient les BDF par taille et date nanoseconde, les sidecars, annotations,
code et valeurs extraites par SHA256 ; ils ne relisent pas entièrement 171 Go
de BDF pour en calculer un hachage. La séparation est garantie par ID ; aucune
table d'équivalence des personnes présentes sous plusieurs IDs n'est fournie.

## Exécution GitHub

Le profil embarqué `configs/full_clean.json` est la valeur par défaut GPU,
sans variable d'environnement à transmettre. Source PREPROCESSED, tous les
sujets admissibles, aucune limite d'essais ou de participants. Vérification
locale des contrats et d'un BDF du sample avant soumission ; workflow de
vérification avant `habs submit`. Aucun dataset ou résultat volumineux ajouté
au dépôt. Le graphe final, les caches, erreurs, configuration et versions sont
dans le répertoire de sortie conservé par HABS. Le GPU fournit les données
complètes ; elles ne sont pas montées sur la machine locale.

Budget applicatif coopératif de 55 minutes ; la limite HABS installée est une
heure. Les workers vérifient le délai entre essais, les étapes entre calculs,
avec cinq minutes réservées pour terminer un calcul indivisible et sauvegarder.
Quatre processus d'extraction, un thread BLAS chacun. Le GPU n'est pas nécessaire
aux arbres/ridge/NOESIS : ce job utilise surtout le montage du dataset complet.
Les anciens réseaux GPU et la rétropropagation restent des expériences séparées.
Les permutations sont disponibles mais désactivées sur ce premier job complet ;
bootstrap par ID activé (1000 réplications). Macro-F1 comparé sur douze classes
y compris celles sans règle retenue ; aucun score parfait n'est présumé.

Commandes historiques conservées :

```bash
python process.py --legacy --data data --out out/h4
python process.py --cohort304 --data data --out out/cohort
python process.py --resolve-conflicts --data data --out out/contexts
python process.py --backprop-graph --data data --out out/backprop
python process.py --rank-conflicts --data data --out out/ranked
python process.py --self-test
```

Artefacts principaux : `extraction/features.tsv`, `extraction/extraction.json`,
`evaluation/report.json`, `evaluation/subjects.json`, `evaluation/predictions.json`,
`evaluation/fold_*/graph/`, `evaluation/final_graph/`. Chaque bundle contient
graphe réifié, catalogue, provenance, modèles de référence et manifeste signé.
`rules.md` rend les conditions lisibles et `graph.mmd` montre les arguments.
Les clés et liens SAS restent externes au dépôt.
