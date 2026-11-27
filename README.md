# NOESIS-Trace — une IA multimodale traçable de l'émotion (HABS Neuro-AI 2026)

Université Paris-Saclay · 2–30 novembre 2026 · [hackathon.habs.ai](https://hackathon.habs.ai/)

**Question.** Peut-on prédire si une vidéo est vécue comme agréable ou non (valence), activante ou calme (arousal), à
partir de l'EEG, du cœur, de la peau et de la respiration, **en montrant pour chaque prédiction quelles règles
physiologiques l'ont produite et à quel point chacune est fiable** ?

**Réponse courte.** Oui, pour des personnes et des thèmes vidéo jamais vus (AUC par sujet ≈ 0,71 dans les deux
dimensions), à une condition : lire la physiologie **de la foule**, c'est-à-dire des autres spectateurs de la même vidéo.
Le corps propre d'une personne, seul, reste faible (≈ 0,55). Chaque prédiction se décompose en arguments nommés, par
exemple « la conductance cutanée phasique de la foule est élevée → activation forte », et chaque règle a une fiabilité
mesurée hors échantillon.

## Ce que fait le modèle

```
BDF (EEG 64 voies, ECG, GSR, respiration)
  → 47 mesures par essai : puissances EEG par bande et région, rapports, asymétrie alpha, FC, RR, RMSSD,
    conductance cutanée (niveau, variabilité, pente, phasique), respiration ; fenêtre d'extrait et fin d'extrait
  → 141 traces nommées, sans aucune note :
       corps propre   z robuste de la mesure chez la personne (médiane / MAD de tous ses essais)
       foule vidéo    moyenne de ce z chez les AUTRES spectateurs de la même vidéo
       foule thème    idem sur les 3 vidéos du thème
  → pondération apprise (ridge, α = 1e4 fixé au développement) vers la note centrée-réduite par personne
  → lecture NOESIS : chaque trace est un argument POUR (c = β·z > 0) ou CONTRE (c < 0) le pôle haut ;
    score = C+ − C− (marge, limite de faible évidence de l'opérateur CDLFP) ; I_haut / I_bas en forme close
  → sorties : verdict + 3 arguments les plus forts de chaque côté, et table de fiabilité de chaque règle
```

Une seule étape est apprise : il n'y a ni couche d'empilement ni réseau boîte noire, donc aucun chemin de fuite de
second ordre. Le modèle est entièrement lisible (141 poids nommés par cellule).

**Protocole anti-fuite.** 4 plis de participants × 4 groupes de thèmes = 16 cellules. Le modèle de la cellule (f, g)
apprend sur les participants hors du pli f **et** les thèmes hors du groupe g. Les notes des vidéos testées ne servent
jamais, ni celles de la personne testée, ni celles des autres spectateurs. 3 tirages des groupes de thèmes ; AUC
moyenne par sujet (classement des vidéos d'une même personne), IC 95 % bootstrap. Les tests unitaires vérifient
l'invariance aux notes des personnes testées et aux notes de tout le monde sur les vidéos tenues à part.

## Résultats (304 participants, 20 227 essais, 252 vidéos, 84 thèmes)

Run GPU officiel `cce6f6` (commit 8fb338b, 221 s) : extraction identique à l'octet près à celle du job F2, chiffres
identiques au rejeu local. Agrégats dans [`resultats/`](resultats/) (aucune donnée individuelle).

AUC par sujet, tirages 0 / 1 / 2 :

| Modèle | Valence | Arousal |
|---|---|---|
| **NOESIS-Trace (141 traces, traçable)** | **0,731 / 0,671 / 0,723** (moy. 0,708) | **0,722 / 0,705 / 0,712** (moy. 0,713) |
| Corps propre seul (47 traces) | 0,558 / 0,540 / 0,554 | 0,567 / 0,562 / 0,564 |
| Foule seule (94 traces) | 0,730 / 0,671 / 0,723 | 0,722 / 0,706 / 0,713 |
| Référence boîte noire S2 + décalage (empilement de modèles, réseaux au tirage 0) | 0,762 / 0,670 / 0,731 | 0,702 / 0,695 / 0,694 |

![Ce qui porte la prédiction](resultats/fig_sources.png)

- La foule apporte +0,17 (valence) et +0,16 (arousal) d'AUC sur le corps propre seul (IC excluant 0).
- La traçabilité totale ne coûte rien en arousal (meilleure que la référence boîte noire aux 3 tirages) et
  0,013 d'AUC en moyenne en valence.
- **Abstention** : en ne gardant que les verdicts aux marges les plus nettes, l'AUC monte (tirage 0) de 0,731 à 0,820
  (50 % des essais) et 0,843 (25 %) en valence, de 0,722 à 0,764 et 0,805 en arousal.

### Les règles physiologiques fiables

Une règle est « fiable » si son sens est le même dans au moins 90 % des 48 cellules et si, seule, elle classe les
essais de test mieux que le hasard (borne basse de l'IC 95 % > 0,5) sur chacun des 3 tirages. Tables complètes :
[`resultats/regles_valence.tsv`](resultats/regles_valence.tsv), [`resultats/regles_arousal.tsv`](resultats/regles_arousal.tsv).

![Règles physiologiques les plus fiables](resultats/fig_regles.png)

| Arousal | AUC seule |
|---|---|
| foule du thème : conductance cutanée phasique (fin d'extrait) ↑ → activation forte | 0,685 |
| foule du thème : EEG alpha temporal ↑ → calme | 0,669 |
| foule de la vidéo : conductance cutanée phasique (fin d'extrait) ↑ → activation forte | 0,668 |
| corps propre : EEG alpha postérieur ↑ → calme | 0,541 |

| Valence | AUC seule |
|---|---|
| foule du thème : EEG alpha relatif ↑ → agréable | 0,695 |
| foule du thème : EEG delta frontal ↑ → désagréable | 0,671 |
| foule du thème : EEG bêta frontal ↑ → désagréable | 0,666 |
| corps propre : EEG delta frontal ↑ → désagréable | 0,535 |

83 règles d'arousal et 86 de valence passent le critère, dont 18 et 25 sur le corps propre : ces dernières sont
fiables dans leur sens, mais faibles. Ce sont les mêmes règles que chez la foule, vues à l'échelle d'une seule personne.

### Exemple d'explication (une ligne de `explications_valence.jsonl`, sortie du job)

> valence : agréable (marge +0,318, foule de 79 spectateurs). Pour « agréable » : foule du thème : EEG alpha temporal
> (+0,044) ; foule du thème : EEG rapport thêta/bêta frontal (+0,038) ; foule du thème : respiration lente (fin
> d'extrait) (+0,036). Pour « désagréable » : foule du thème : EEG gamma relatif (−0,048) ; …

## Ce qu'on a réussi pendant le hackathon

AUC par sujet (hasard = 0,5), sans fuite. **Confirmé** : critère écrit avant le calcul, testé sur des données non utilisées pour le
concevoir. **Exploratoire** : mesuré sur des données déjà vues. L'historique complet du code est dans l'étiquette
`archive-avant-nettoyage`.

| Réussite | Résultat | Statut |
|---|---|---|
| Arousal par une théorie experte écrite avant le run (montée de la conductance, FC, alpha postérieur), 281 participants jamais vus | 0,532, p = 0,005 | confirmé (9 nov.) |
| Valence par une ridge sur le corps propre, 281 participants jamais vus | 0,558, p = 0,005 | confirmé (9 nov.) |
| Réseau hybride + couche NOESIS, face à la théorie experte et à la ridge | +0,023 [0,009 ; 0,038] et +0,013 [0,004 ; 0,022] | confirmé (9 nov.) |
| La foule plutôt que le corps propre, sur des thèmes jamais vus | 0,560 → 0,706 / 0,682 | critère atteint (23 nov.) |
| Plus la foule est grande, plus c'est juste | 0,54 avec 1 autre spectateur → 0,65 avec 64 | exploratoire |
| Foule du thème et modèles EEG spectraux | 0,763 / 0,701 | exploratoire |
| Décalage en échelle brute (S2) | 0,759 / 0,703, gain IC > 0 | critère atteint (24 nov.) |
| NOESIS-X avec témoignages neuronaux (meilleur score, tirage 0) | **0,775 / 0,730** | critère atteint (25 nov.) |
| **NOESIS-Trace, 100 % traçable** (moyenne de 3 tirages) | 0,708 / 0,713 ; arousal meilleur que la boîte noire sur les 3 | exploratoire |
| Règles physiologiques fiables | 86 (valence), 83 (arousal) | critère fixé avant le run |
| Abstention sur les cas nets (1 sur 2, puis 1 sur 4) | 0,788 / 0,758, puis 0,843 / 0,804 | exploratoire |
| Mêmes règles dans un seul corps et dans la foule | même sens dans 48/48 cellules | exploratoire |
| Capteurs de peau défaillants repérés | 5 participants sur 23 (P026 plat à 1,000 µS) | découverte |
| Unité de la conductance (µS annoncés, µV stockés) | trouvée, corrigée, confirmée par les organisateurs | découverte |
| Les 12 émotions officielles découlent des notes et des mots | reconstruites à 95,1 % ; avec valence et arousal seuls, plafond 41 % | découverte |
| Fuite par les notes des autres spectateurs | repérée et corrigée (0,826 annoncé → 0,763 réel), test ajouté | méthode |
| Fuite de second ordre dans une couche de fusion | repérée par audit (0,594 → 0,449) | méthode |
| Dépôt propre et reproductible | −13 662 lignes ; run officiel 221 s ; extraction identique à l'octet ; tests en 6 s | ingénierie |

Ce que le projet ne fait pas : nommer une émotion parmi 12 à partir du corps. Même avec les vraies notes de valence et d'arousal,
on plafonne à 41 %, car plusieurs émotions partagent la même zone de la carte et ce sont les mots de la personne qui les
départagent.

## Reproduire

```bash
pip install -r requirements.txt
python -m unittest discover -s tests            # anti-fuite, cohérence, chaîne complète (synthétique), ~10 s
python process.py --data sample --out out/demo  # sample/ sans notes : lecture des BDF (DEMO_ONLY)
python -m noesis_trace --table rated_features.tsv --out out/trace   # rejeu d'une table extraite (~3 min, CPU)
```

**GPU HABS** : un push sur `main` dont le message commence par `HABS RUN: ` lance `process.process` sur le jeu complet.
On obtient l'extraction (`rated_features.tsv`), `metrics.json`, les tables de règles, les explications, les figures
`fig_regles.png` et `fig_sources.png`, et `status.json`. Le job dure moins de 4 minutes, sans calcul GPU.
`job.json` `{"job": "gates"}` lance à la place le job du coéquipier (`gates/`, voir `docs/GATES_JOB.md`).

## Structure

```
process.py                 entrée officielle HABS
noesis_trace/extraction.py BDF → 47 mesures par essai
noesis_trace/traces.py     141 traces nommées : corps propre, foule vidéo, foule thème (sans note)
noesis_trace/protocole.py  plis de participants × groupes de thèmes, AUC par sujet, IC bootstrap
noesis_trace/modele.py     pondération traçable et lecture NOESIS pour / contre
noesis_trace/regles.py     fiabilité hors échantillon de chaque règle, explications par essai
noesis_trace/pipeline.py   chaîne complète, figures, démonstration sur sample/
tests/                     anti-fuite et chaîne complète (NOESIS-Trace), job gates
resultats/                 agrégats du run officiel : métriques, tables de règles, figures
gates/                     job du coéquipier (FC, conductance, clignements)
```

## Ce qui a été retiré, et pourquoi

Tout ce qui n'apportait pas d'effet mesuré a été retiré de la version finale. L'historique complet reste dans git
(étiquette `archive-avant-nettoyage`).

| Retiré | Effet mesuré |
|---|---|
| Règles booléennes LPP, point fixe et certificats du solveur ICCMA | poids ≤ 0,03, scores inchangés ; les certificats ne signalaient que l'ambiguïté |
| Synchronie inter-spectateurs | gain nul une fois la foule présente |
| NOESIS-AI v2 (banques, vacuité / dissonance, isolation) | sous une ridge simple en valence ; isolation limitée à la GSR plate |
| Réseaux neuronaux (ShallowConvNet, EEGNet) en témoins | +0,04 en valence au tirage 0 seulement, au prix de la traçabilité |
| Empilement S2 + décalage | remplacé par une seule étape, sans perte en arousal |
| Pipeline v3 et protocoles historiques | remplacés |

## Limites

- Les 304 participants ont tous servi au développement. Le jeu de confirmation, mis de côté jusqu'au 9 novembre, a été
  consommé à cette date (critères pré-enregistrés atteints). La forme finale est donc exploratoire.
- La foule suppose que d'autres personnes ont vu la même vidéo : le modèle prédit comment une personne vit une vidéo
  à partir de la façon dont les corps des autres y réagissent. Au-delà de la foule, la physiologie individuelle n'ajoute
  presque rien.
- Les règles sont corrélées entre elles (plusieurs mesures EEG ou cutanées portent le même signal) ; leur fiabilité est
  individuelle, pas additive.
