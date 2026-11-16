# Intégration HABS / KAIROS : objectif 12 émotions

Objectif choisi par l'utilisateur : prédire les 12 émotions à partir des
modalités physiologiques HABS. « Meilleure IA » devient un critère mesurable :
améliorer les comparateurs sur des participants absents de l'entraînement,
avec couverture, incertitude et coût de calcul publiés. Aucun résultat de
supériorité générale n'est actuellement établi.

## Base disponible et audit du 15 novembre 2026

- `out/noesis_full/expertise_graph.json` : 1 312 nœuds, 1 164 relations réifiées,
  34 règles, 39 prémisses, 12 candidats émotionnels.
- `graph_coverage.json` : 1 411 essais de 23 participants ; aucune règle pour
  sadness, surprise et relaxation dans ce graphe global.
- `subjects/evaluation.json` : couverture du graphe 2,20 %, précision sur ses
  décisions 12,90 % ; macro-F1 toutes observations 0,00469. Le ridge de cette
  évaluation a une macro-F1 de 0,1020 à couverture entière. Ces nombres
  décrivent cette ancienne expérience physique, pas tous les modèles neuraux.
- `diagnostic.json` : 1 369 conflits non résolus, 31 conclusions uniques,
  11 observations sans preuve suffisante. Le diagnostic n'est pas un échec de
  convergence du point fixe.
- Vérification indépendante sur les trois premières traces HABS du pli 0 :
  complétion des observations, transformation des relations en attaques Dung,
  puis solveur de référence de KAIROS. Zéro différence avec les 2 093 à 2 099
  états de chaque trace, et zéro différence avec le noyau NOESIS actuel.
  Les trois décisions restent ABSTAIN. Ce contrôle n'établit aucun gain
  prédictif. Résultat : `out/habs_kairos_audit/compatibility_3_trials.json`.

## Architecture retenue comme proposition d'intégration

1. Perception : conserver les encodeurs EEG et physiologiques du projet et les
   comparateurs ridge, EEGNet, ShallowConvNet et riemanniens disponibles.
   Relier leurs sorties aux 12 catégories ; vérifier les têtes réellement
   entraînées avant de réutiliser un modèle valence/arousal.
2. Fusion : produire des probabilités calibrées sur un groupe de validation
   interne, avec masques explicites des capteurs absents ou bruités.
3. Concepts et expertise : conserver les graphes et leur provenance ; apprendre
   les règles, exceptions et préférences uniquement dans les partitions train.
   Les graphes du curateur à deux conclusions high/low restent des sources
   auxiliaires ; ils ne deviennent pas automatiquement des règles Emotion12.
4. Arbitrage : confronter les arguments de perception aux règles applicables,
   à leurs contre-arguments et aux diagnostics de qualité du signal.
5. Certification : exécuter localement la sémantique NOESIS / KAIROS ; exporter
   observations, arguments retenus ou rejetés, objections et témoins de décision.
   Un certificat porte sur le graphe instancié, pas sur la vérité émotionnelle.
6. Sortie : une prédiction à 12 classes avec sa confiance ; expliciter la
   différence entre suggestion de la perception et conclusion certifiée.
   Une abstention logique ne doit pas être présentée comme une prédiction
   certifiée simplement parce que le réseau a une classe maximale.

## Contrats à préserver

Les graphes HABS utilisent une complétion close des prémisses. Leur présence
comme nœuds ne suffit pas à représenter les observations vraies ou fausses.
Les IDs de relation sont déjà inclus dans `nodes` : ne pas les dupliquer
comme entités à l'entrée du solveur. Le garde-fou de 512 nœuds du notebook
KAIROS doit être adapté et testé pour les graphes HABS de plus de 2 000 nœuds
après complétion. La vérification de compatibilité ci-dessus utilise la
transformation mathématique explicite, sans modifier ce garde-fou.

L'expertise globale ajustée sur les 23 participants ne doit pas servir à
annoncer une performance hors sujet sur ces mêmes personnes. Employer les
graphes propres à chaque pli, puis entraîner un bundle final pour l'inférence.
Les normalisations, calibrations et priorités suivent la même séparation.

## Évaluation avant toute revendication

Critère principal proposé : macro-F1 sur 12 classes, toutes observations,
participants exclus de l'entraînement. Comparer les mêmes essais pour :
perception seule ; fusion statistique ; fusion + expertise ; système complet.
Rapporter séparément précision/couverture des décisions certifiées et un
comparateur à couverture égale. Contrôle secondaire : sujets et vidéos exclus,
puis pertes de capteurs et bruit. Intervalles calculés par participant.

Les résultats synthétiques KAIROS 3/3 ne constituent pas une évaluation HABS.
Le premier livrable d'intégration est un adaptateur de graphes et de
certificats fidèle ; l'amélioration de la perception et de l'apprentissage des
conflits est ensuite nécessaire pour rechercher un gain d'exactitude réel.

## Implémentation et résultats du 15 novembre 2026

Deux modes exploratoires sont disponibles dans `process.py`, sans changer
le lancement HABS habituel et sans appel à une API de langage :

```bash
# Réapprendre les règles puis valider exceptions et priorités contextuelles.
.venv/bin/python process.py --resolve-conflicts --data data --out out/noesis_conflicts_v2

# Réutiliser ces bundles et ordonner les conflits avec les scores du ridge
# historique appris sans les participants du pli test.
.venv/bin/python process.py --rank-conflicts --data data \
  --conflicts-root out/noesis_conflicts_v2 --out out/noesis_conflicts_ranked
```

Les graphes propres à chaque pli sont rechargeables via `nf_load`. Les
exceptions à une exception sont prises en charge jusqu'à trois niveaux.
Les candidats de correction sont fixés sur discovery ; un échec sur les
sujets de validation n'entraîne pas une nouvelle recherche sur leurs labels.
Le cache et les annotations sont vérifiés par SHA256 et par identifiant
exact d'essai. Les hashes BDF historiques ne sont pas recalculés ici.

L'expérience locale comporte **quatre** plis extérieurs sauvegardés,
1 411 essais et 23 IDs de participants. Les rôles discovery/validation/test
sont disjoints. Chaque modèle de perception est lié aux mêmes plis et au
même ordre des 12 classes ; son bundle est vérifié avant usage.

| Politique | UNDEC de conflit | Décisions | Correctes | Macro-F1 toutes observations |
|---|---:|---:|---:|---:|
| Graphe de base du contrôle | 1 376 | 29 | 3 | 0,00431 |
| Exceptions + priorités validées | 1 375 | 30 | 3 | 0,00431 |
| Ordre proposé par la perception | 0 | 1 405 | 147 | 0,10083 |
| Ridge de référence | sans objet | 1 411 | 146 | 0,10200 |

Sept exceptions et une priorité contextuelle supplémentaires sont retenues
au total sur les quatre modèles de pli ; ce ne sont pas huit nouvelles
règles d'un même graphe final. La correction logique seule ne démontre
aucun gain : son unique décision nouvelle est fausse.

Le mode d'ordonnancement conserve les décisions uniques existantes et les
exceptions apprises. En cas de conflit, il remplace les préférences de
cette variante par un ordre strict entre les classes d'après les scores du
modèle de perception hors sujet. Cet ordre ne contient aucun label test.
Les égalités exactes restent indécises ; une observation absente n'est
jamais inventée. Six essais restent sans preuve suffisante. Les traces
portent explicitement `MODEL_SCORE_ORDER_NOT_INDEPENDENT_PHYSIOLOGICAL_PROOF`.
Il s'agit donc d'une politique statistique explicable, pas d'une expertise
physiologique indépendante démontrée par les certificats.

Le bootstrap apparié de 1 000 réplications resample les 23 participants.
L'écart de macro-F1 du mode ordonné au ridge est −0,00116, IC95 %
[−0,01980 ; +0,01442]. Aucune supériorité au ridge n'est démontrée.
La précision des décisions ordonnées est 147/1 405 = 10,46 %.
Ces résultats restent exploratoires sur des sujets déjà utilisés pour
le développement. L'élimination des conflits observés n'établit pas une
meilleure identification des émotions.

Résultats : `out/noesis_conflicts_v2/evaluation.json`,
`out/noesis_conflicts_ranked/evaluation.json`, traces `reasoning.jsonl`,
prédictions TSV, bundles par pli et intervalles dans `paired_uncertainty.json`.
Des snapshots du code exécuté sont conservés et vérifiés contre leurs hashes.

## Rétropropagation des méta-effets : expérience du 16 novembre 2026

Le profil `--backprop-graph` importe le graphe réifié dans un module PyTorch
CPU float64. Les prédicats physiques et les règles de base restent figés.
Seuls les poids des effets d'exceptions et de préférences reçoivent un gradient.
Les candidats viennent des propositions discovery archivées : au plus16
exceptions nouvelles, parents inclus, et32priorités nouvelles par pli.
Les corrections précédemment retenues sur validation sont retirées avant
cette sélection. Les effets originaux du graphe de base sont aussi entraînables.

```bash
# Utiliser l'environnement du dépôt, qui contient PyTorch CPU.
.venv/bin/python process.py --backprop-graph --data data \
  --conflicts-root out/noesis_conflicts_v2 --out out/noesis_backprop_run
```

Le calcul continu est une relaxation, avec24itérations amorties à0,5.
Les attaques de conflit ont un poids fixe0,9, les autres liens structurels1.
Les gates sont initialisées à0,1(candidats) ou0,95(effets existants).
L'apprentissage utilise Adam et une entropie croisée pondérée par classe,
avec une faible pénalité de parcimonie. Les produits et unions sont calculés
de façon stable pour conserver les très petits supports des graphes denses.
Les gradients des méta-effets sont vérifiés par différences finies.
À poids1 et suffisamment d'itérations, le test retrouve les états booléens.

Maximum12époques et90s de budget d'entraînement par pli ; arrêt après3époques
sans meilleur checkpoint. Le checkpoint inclut l'état initial et est choisi
par macro-F1 de validation, puis NLL en cas d'égalité. Le test extérieur ne
choisit ni poids, ni époque, ni topologie. Les4plis couvrent1 411essais.

| Modèle | Bonnes réponses / tous les essais | Macro-F1 |
|---|---:|---:|
| Relaxation figée, avant gradients | 8,93 % | 0,07869 |
| Méta-effets entraînés | 9,21 % | 0,08071 |
| Ridge de référence | 10,35 % | 0,10200 |

L'écart de macro-F1 entraîné−figé est+0,00203, IC95% par participant
[−0,00064 ; +0,00516] : gain non établi. L'écart entraîné−ridge est−0,02128,
IC95%[−0,03984 ; −0,00235] : ce premier réglage est inférieur au ridge.
Les gradients sont finis et non nuls dans les quatre plis ; le checkpoint
sélectionné est l'époque1/0/4/3respectivement.

La calibration reste mauvaise : confiance maximale moyenne69,1% pour9,2%
de bonnes réponses, ECE≈0,599, Brier≈1,423 et NLL≈108,793. Le grand NLL vient
notamment de probabilités presque nulles sur des classes sans règle activée.
Ce modèle ne doit pas être présenté comme un expert fiable.

Diagnostic supplémentaire : seuls52,6% des essais possèdent une règle
applicable qui soutient la bonne classe. Les47,4% restants nécessitent de
nouvelles règles ou une meilleure perception, pas seulement de nouveaux poids
sur les objections existantes. Ce diagnostic utilise les labels après la
prédiction et n'est jamais une entrée du réseau.

La discrétisation à0,5 est exportée séparément. Elle conserve29décisions,
dont3correctes, et ne préserve pas les décisions du réseau continu. Ses
certificats booléens ne certifient donc pas les sorties du réseau.
Le résidu de l'itération n'établit pas un point fixe exact après24pas.

Artefacts : `out/noesis_backprop_v1/evaluation.json`, `probabilities.tsv`,
prédictions TSV, courbes d'entraînement, poids initiaux/appris, graphes
pondérés et graphes discrétisés dans les checkpoints. Le rechargement des
modèles reproduit exactement les1 411prédictions sauvegardées. L'identité du
code d'entraînement est conservée dans `training_source.py` et vérifiée par
SHA256 ; l'analyse de calibration ajoutée après calcul porte son propre hash.
Ces résultats sont exploratoires ; aucune précision parfaite ni supériorité
à une référence n'est revendiquée.

## Lancement sur la cohorte élargie de 304 participants

Le profil `--cohort304` réalise la préparation et les nouveaux entraînements :

```bash
.venv/bin/python process.py --cohort304 --data data --out out/habs_304_nouveau
```

Le dossier de sortie doit être nouveau pour préserver les expériences.
Les sources sont les caches signés de l'inventaire
`out/habs_cohort_audit/summary.json`. La jointure exacte aux annotations donne
20 238essais pour304identifiants. Les anciens labels binaires, les notes et
les identifiants ne sont jamais des caractéristiques prédictives.

Les47variables physiologiques sont conservées sous `cached__` avec une
identité d'extracteur spécifique ; elles ne sont pas rebaptisées comme les
445variables de l'expérience précédente. Trois indicateurs de qualité
restent sous `quality__`, utilisables comme contexte d'exception. Le changement
de représentation interdit d'attribuer un éventuel gain à la seule taille
d'échantillon.

Quatre plis extérieurs de76participants sont figés avant entraînement.
Chaque modèle de graphe apprend sur152participants, avec76participants de
validation indépendants et76de test. Le ridge de référence choisit son alpha
sur discovery/validation puis est réajusté sur les228participants train.
Les modèles et les graphes à23participants ne sont pas réutilisés.

Étapes : `prepare` (fusion signée et nouveaux ridge) →
`learn_rules_and_contexts` (règles, exceptions et priorités) →
`backprop` (méta-effets différentiables) → `complete`.
Le budget de rétropropagation est de900secondes maximum par pli,12époques,
avec arrêt anticipé interne ; `--cohort-backprop-budget` permet de le régler.
Ce budget n'inclut pas le coût de préparation des graphes et de l'évaluation.

Le lancement courant est `out/habs_304_v1`, sous garde mémoire3Go et4threads.
Son journal est `execution.log`, son état d'étape `pipeline_status.json`,
son état de processus `process_status.json`. Les résultats intermédiaires
et les checkpoints sont conservés par étape. Aucune performance sur la
cohorte complète n'est revendiquée avant lecture des résultats terminés.
