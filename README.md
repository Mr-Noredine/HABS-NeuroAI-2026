# NOESIS-Trace — une IA multimodale traçable de l'émotion (HABS Neuro-AI 2026)

Université Paris-Saclay · 2 novembre – 6 décembre 2026 · [hackathon.habs.ai](https://hackathon.habs.ai/)

**Équipe** : Noureddine Mohammedi, Youssef El Otmani, Sukhjot Kaur, Bilal Mokeddem

**Question.** Peut-on prédire si une vidéo est vécue comme agréable ou non (valence), activante ou calme (arousal), à
partir de l'EEG, des muscles du visage, du cœur, de la peau, de la respiration et des clignements, **en montrant pour chaque prédiction quelles
règles physiologiques l'ont produite et à quel point chacune est fiable** ?

**Réponse courte.** Oui, pour des personnes et des thèmes vidéo jamais vus : AUC par sujet **0,836 en valence** et
**0,752 en arousal**. La condition est de lire la physiologie **de la foule**, c'est-à-dire des autres spectateurs de la
même vidéo. Le dernier gain (0,722 → 0,836 en valence) vient de l'EMG du visage : il est effacé dans les fichiers
PREPROCESSED (filtrés sous ~45 Hz), et nous l'avons mesuré dans CURATED (70–240 Hz). Le corps propre d'une personne,
seul, reste faible (≈ 0,59). Chaque prédiction se décompose en arguments nommés, par exemple « les spectateurs de ce thème
froncent les sourcils (EMG Fp1) → désagréable ». Chaque règle a une fiabilité mesurée hors échantillon.

## Ce que fait le modèle

```
BDF (EEG 64 voies, ECG, GSR, respiration ; PREPROCESSED, et CURATED pour l'EMG du visage)
  → 47 mesures par essai : puissances EEG par bande et région, rapports, asymétrie alpha, FC, RR, RMSSD,
    conductance cutanée (niveau, variabilité, pente, phasique), respiration ; fenêtre d'extrait et fin d'extrait
  + 5 signaux « gates » de Youssef El Otmani (gates/) : variation de FC (vidéo − avant), conductance avant la
    vidéo, réponse cutanée pendant la vidéo, clignements et rafales de clignements (Fp1/Fp2 bruts)
  + 80 mesures d'EMG du visage (noesis_trace/corps.py, CURATED) : puissance 70–240 Hz sur 20 électrodes du front, des
    tempes, des joues et de la nuque, moins la ligne de base, sur 0,5–3,5 s, 3,5–6,5 s, 6,5–9,5 s, et niveau absolu
  → 396 traces nommées, sans aucune note :
       corps propre   z robuste de la mesure chez la personne (médiane / MAD de tous ses essais)
       foule vidéo    moyenne de ce z chez les AUTRES spectateurs de la même vidéo
       foule thème    idem sur les 3 vidéos du thème
  → pondération apprise (ridge, α = 1e4 fixé au développement) vers la note centrée-réduite par personne
  → lecture NOESIS : chaque trace est un argument POUR (c = β·z > 0) ou CONTRE (c < 0) le pôle haut ;
    score = C+ − C− (marge, limite de faible évidence de l'opérateur CDLFP) ; I_haut / I_bas en forme close
  → sorties : verdict + 3 arguments les plus forts de chaque côté, et table de fiabilité de chaque règle
```

Une seule étape est apprise : il n'y a ni couche d'empilement ni réseau boîte noire, donc aucun chemin de fuite de
second ordre. Le modèle est entièrement lisible (396 poids nommés par cellule).

**Protocole anti-fuite.** 4 plis de participants × 4 groupes de thèmes = 16 cellules. Le modèle de la cellule (f, g)
apprend sur les participants hors du pli f **et** les thèmes hors du groupe g. Les notes des vidéos testées ne servent
jamais, ni celles de la personne testée, ni celles des autres spectateurs. 3 tirages des groupes de thèmes ; AUC
moyenne par sujet (classement des vidéos d'une même personne), IC 95 % bootstrap. Les tests unitaires vérifient
l'invariance aux notes des personnes testées et aux notes de tout le monde sur les vidéos tenues à part.

## Résultats (304 participants, 20 227 essais, 252 vidéos, 84 thèmes)

Run GPU officiel `0011d5` (commit 4356f01, 947 s avec l'extraction de Youssef et l'EMG du visage) : chiffres, règles et
explications identiques au rejeu local, EMG identique au job exploratoire du 27 novembre. Agrégats dans
[`resultats/`](resultats/) (aucune donnée individuelle). Le run précédent `03398b` (156 traces, sans EMG) donnait
0,722 / 0,746.

AUC par sujet, tirages 0 / 1 / 2 :

| Modèle | Valence | Arousal |
|---|---|---|
| **NOESIS-Trace final (396 traces, traçable)** | **0,853 / 0,806 / 0,849** (moy. 0,836) | **0,755 / 0,755 / 0,746** (moy. 0,752) |
| Sans l'EMG du visage (156 traces, run 03398b) | 0,748 / 0,689 / 0,729 (moy. 0,722) | 0,744 / 0,750 / 0,743 (moy. 0,746) |
| EMG du visage seul (240 traces) | 0,825 / 0,818 / 0,851 (moy. 0,831) | 0,622 / 0,644 / 0,661 (moy. 0,643) |
| Nos 47 mesures seules (141 traces) | 0,731 / 0,671 / 0,723 (moy. 0,708) | 0,722 / 0,705 / 0,712 (moy. 0,713) |
| Signaux gates de Youssef seuls (15 traces) | 0,601 / 0,559 / 0,597 (moy. 0,586) | 0,715 / 0,708 / 0,711 (moy. 0,711) |
| Corps propre seul, visage compris (132 traces) | 0,594 / 0,581 / 0,592 (moy. 0,589) | 0,585 / 0,577 / 0,587 (moy. 0,583) |
| Corps propre seul, sans le visage (47 traces) | 0,558 / 0,540 / 0,554 | 0,567 / 0,562 / 0,564 |
| Référence boîte noire S2 + décalage (empilement, réseaux au tirage 0) | 0,762 / 0,670 / 0,731 (moy. 0,721) | 0,702 / 0,695 / 0,694 (moy. 0,697) |

![Ce qui porte la prédiction](resultats/fig_sources.png)

- **L'EMG du visage apporte un plus sur chacun des 3 tirages en valence** (critère fixé avant le calcul) :
  +0,105 / +0,117 / +0,120, IC 95 % > 0 ; en arousal +0,011 / +0,005 / +0,004 (aucun tirage en baisse). Contrôles :
  calculée seulement sur les personnes d'entraînement, la foule « EMG » vaut encore 0,784 en valence ; prise sur une
  autre vidéo tirée au hasard, 0,482. Une variante plus compacte (18 moyennes front / tempe) faisait baisser l'arousal :
  rejetée.
- La foule apporte l'essentiel : le corps propre seul, visage compris, ne dépasse pas 0,59.
- **Les signaux de Youssef apportent un plus sur chacun des 3 tirages** (critère fixé avant le calcul, IC 95 % > 0) :
  valence +0,017 / +0,017 / +0,006, arousal +0,022 / +0,045 / +0,031. Seuls, ils valent déjà 0,711 en arousal.
- La traçabilité totale ne coûte rien : le modèle dépasse la boîte noire (0,721 / 0,697) et NOESIS-X avec réseaux
  neuronaux (0,775 / 0,730 au tirage 0). Ces deux références n'avaient pas l'EMG du visage.
- **Abstention** : en ne gardant que les verdicts aux marges les plus nettes, l'AUC monte en moyenne à 0,909 (valence) et
  0,807 (arousal) sur la moitié des essais, à 0,949 et 0,837 sur un quart.

### Les règles physiologiques fiables

Une règle est « fiable » si son sens est le même dans au moins 90 % des 48 cellules et si, seule, elle classe les
essais de test mieux que le hasard (borne basse de l'IC 95 % > 0,5) sur chacun des 3 tirages. Tables complètes :
[`resultats/regles_valence.tsv`](resultats/regles_valence.tsv), [`resultats/regles_arousal.tsv`](resultats/regles_arousal.tsv).

![Règles physiologiques les plus fiables](resultats/fig_regles.png)

| Arousal | AUC seule |
|---|---|
| foule du thème : clignements ↑ → calme (signal de Youssef) | 0,697 |
| foule du thème : conductance cutanée phasique (fin d'extrait) ↑ → activation forte | 0,685 |
| foule du thème : réponse cutanée pendant la vidéo ↑ → activation forte (signal de Youssef) | 0,680 |
| foule du thème : rafales de clignements ↑ → calme (signal de Youssef) | 0,679 |
| foule du thème : EEG alpha temporal ↑ → calme | 0,669 |
| corps propre : EEG alpha postérieur ↑ → calme | 0,541 |

| Valence | AUC seule |
|---|---|
| foule du thème : EMG du visage Fp1 (front), 6,5–9,5 s ↑ → désagréable | 0,799 |
| foule du thème : EMG du visage Fp2 (front), 6,5–9,5 s ↑ → désagréable | 0,787 |
| foule de la vidéo : EMG du visage Fp1 (front), 6,5–9,5 s ↑ → désagréable | 0,726 |
| foule du thème : EEG alpha relatif ↑ → agréable | 0,695 |
| foule du thème : EEG delta frontal ↑ → désagréable | 0,671 |
| corps propre : EMG du visage Fp1 (front), 6,5–9,5 s ↑ → désagréable | 0,553 |

139 règles d'arousal et 211 de valence passent le critère sur 396, dont 45 et 114 d'EMG du visage, et 11 des 15 de
Youssef pour chaque cible. 27 et 55 portent sur le corps propre : elles sont fiables dans leur sens, mais faibles. Ce
sont les mêmes règles que chez la foule, vues à l'échelle d'une seule personne. Les règles d'arousal les plus fiables
n'ont pas changé.

Deux logiques connues : on cligne moins quand une scène capte l'attention, donc la foule cligne peu devant les vidéos
activantes ; et l'activité musculaire du front monte, sans doute par le froncement des sourcils, devant une vidéo
désagréable, surtout en fin d'extrait. Les électrodes Fp1 / Fp2 ne sont pas posées sur un muscle précis : nous parlons
d'EMG du front, pas d'un muscle identifié.

### Exemples d'explication (sortie du job, `explications_*.jsonl`)

> valence : désagréable (marge −1,229, foule de 81 spectateurs). Pour « agréable » : foule du thème : EMG du visage T10
> (joue), 3,5–6,5 s (+0,121) ; … Pour « désagréable » : foule du thème : EMG du visage Fp2 (front), niveau (−0,107) ;
> foule du thème : EMG du visage Fp2 (front), 6,5–9,5 s (−0,104) ; foule du thème : EMG du visage Fp1 (front), 6,5–9,5 s
> (−0,103).

> arousal : activation forte (marge +0,877, foule de 140 spectateurs). Pour « activation forte » : foule du thème : EEG
> alpha temporal (+0,078) ; foule du thème : clignements (+0,063) ; foule du thème : conductance cutanée phasique (fin
> d'extrait) (+0,052). Pour « calme » : foule du thème : fréquence cardiaque (−0,022) ; …

## Ce qu'on a réussi pendant le hackathon

AUC par sujet (hasard = 0,5), sans fuite. **Confirmé** : critère écrit avant le calcul, testé sur des données non utilisées pour le
concevoir. **Exploratoire** : mesuré sur des données déjà vues. L'historique complet du code est dans l'étiquette
`archive-avant-nettoyage`.

| Réussite | Résultat | Statut |
|---|---|---|
| Arousal par une théorie experte écrite avant le run (montée de la conductance, FC, alpha postérieur), 281 participants jamais vus | 0,532, p = 0,005 | confirmé (9 nov.) |
| Valence par une ridge sur le corps propre, 281 participants jamais vus | 0,558, p = 0,005 | confirmé (9 nov.) |
| Réseau hybride + couche NOESIS, face à la théorie experte et à la ridge | +0,023 [0,009 ; 0,038] et +0,013 [0,004 ; 0,022] | confirmé (9 nov.) |
| Job gates de Youssef El Otmani : FC, conductance, clignements et contrôle qualité pour les 354 participants | 30 252 essais en 2,3 min | ingénierie (21 nov.) |
| La foule plutôt que le corps propre, sur des thèmes jamais vus | 0,560 → 0,706 / 0,682 | critère atteint (23 nov.) |
| Plus la foule est grande, plus c'est juste | 0,54 avec 1 autre spectateur → 0,65 avec 64 | exploratoire |
| Foule du thème et modèles EEG spectraux | 0,763 / 0,701 | exploratoire |
| Décalage en échelle brute (S2) | 0,759 / 0,703, gain IC > 0 | critère atteint (24 nov.) |
| NOESIS-X avec témoignages neuronaux (tirage 0) | 0,775 / 0,730 | critère atteint (25 nov.) |
| **NOESIS-Trace, 100 % traçable** (moyenne de 3 tirages) | **0,836 / 0,752** ; record sur les deux notes | exploratoire |
| Apport des signaux de Youssef au modèle traçable | +0,012 / +0,033 en moyenne, IC > 0 sur les 3 tirages | critère atteint (27 nov.) |
| EMG du visage, retrouvé dans CURATED (70–240 Hz) | valence 0,722 → 0,836, IC > 0 sur les 3 tirages ; arousal 0,746 → 0,752 | critère atteint (30 nov.) |
| Règles physiologiques fiables | 211 (valence), 139 (arousal) ; n°1 : le front de la foule (EMG Fp1, 0,799) et ses clignements (0,697) | critère fixé avant le run |
| Abstention sur les cas nets (1 sur 2, puis 1 sur 4) | 0,909 / 0,807, puis 0,949 / 0,837 | exploratoire |
| Mêmes règles dans un seul corps et dans la foule | même sens dans 48/48 cellules | exploratoire |
| Capteurs de peau défaillants repérés | 5 participants sur 23 (P026 plat à 1,000 µS) ; 20 % d'échantillons saturés en moyenne (contrôle qualité de Youssef) | découverte |
| Unité de la conductance (µS annoncés, µV stockés) | trouvée, corrigée, confirmée par les organisateurs | découverte |
| Les 12 émotions officielles découlent des notes et des mots | reconstruites à 95,1 % ; avec valence et arousal seuls, plafond 41 % | découverte |
| Fuite par les notes des autres spectateurs | repérée et corrigée (0,826 annoncé → 0,763 réel), test ajouté | méthode |
| Fuite de second ordre dans une couche de fusion | repérée par audit (0,594 → 0,449) | méthode |
| Dépôt propre et reproductible | −13 662 lignes ; tests en 10 s ; extraction identique à l'octet | ingénierie |

Ce que le projet ne fait pas : nommer une émotion parmi 12 à partir du corps. Même avec les vraies notes de valence et d'arousal,
on plafonne à 41 %, car plusieurs émotions partagent la même zone de la carte et ce sont les mots de la personne qui les
départagent.

## Reproduire

```bash
pip install -r requirements.txt
python -m unittest discover -s tests            # anti-fuite, cohérence, chaîne complète (synthétique), ~10 s
python process.py --data sample --out out/demo  # sample/ sans notes : lecture des BDF (DEMO_ONLY)
python -m noesis_trace --table rated_features.tsv --gates gates_all.csv.gz \
    --emg corps_features.csv.gz --out out/trace                                # rejeu (~7 min, CPU)
```

**GPU HABS** : un push sur `main` dont le message commence par `HABS RUN: ` lance `process.process` sur le jeu complet :
notre extraction (`rated_features.tsv`), celle de Youssef (`gates_all.csv.gz`, `gsr_qc.csv`), l'EMG du visage
(`corps_features.csv.gz`, CURATED), puis `metrics.json`, les
tables de règles, les explications, les figures `fig_regles.png` et `fig_sources.png`, et `status.json`.

## Structure

```
process.py                      entrée officielle HABS
noesis_trace/extraction.py      BDF → 47 mesures par essai
noesis_trace/signaux_gates.py   les 5 signaux gates de Youssef → 15 traces nommées
noesis_trace/corps.py           extraction CURATED : EMG du visage 70–240 Hz (et signaux dynamiques exploratoires)
noesis_trace/signaux_emg.py     80 mesures d'EMG du visage → 240 traces nommées
noesis_trace/traces.py          traces nommées : corps propre, foule vidéo, foule thème (sans note)
noesis_trace/protocole.py       plis de participants × groupes de thèmes, AUC par sujet, IC bootstrap
noesis_trace/modele.py          pondération traçable et lecture NOESIS pour / contre
noesis_trace/regles.py          fiabilité hors échantillon de chaque règle, explications par essai
noesis_trace/pipeline.py        chaîne complète, figures, démonstration sur sample/
gates/                          job gates de Youssef El Otmani (FC, conductance, clignements, contrôle qualité)
personnalisation/               agent personnel (mélange d'émotions d'une personne), test verrouillé, page de démonstration (README dedans)
tests/                          anti-fuite et chaîne complète (NOESIS-Trace), signaux gates, fonctions gates
resultats/                      agrégats du run officiel : métriques, tables de règles, figures
scripts/verify_submission.py    vérification de l'archive du commit sur sample/ (CI)
sample/                         un participant d'exemple fourni par les organisateurs (CI, démonstration)
```

## Contributions

Équipe : Noureddine Mohammedi, Youssef El Otmani, Sukhjot Kaur, Bilal Mokeddem.

- **Youssef El Otmani** : job gates (`gates/`) — variation de fréquence cardiaque, conductance et
  réponse cutanée avec contrôle qualité du capteur, détection des clignements sur Fp1/Fp2 bruts. Ses signaux sont intégrés
  au modèle final et portent la règle la plus fiable de l'arousal.
- **Youssef El Otmani** : personnalisation ([`personnalisation/`](personnalisation/README.md)) — prévision du *mélange*
  d'émotions d'une personne (pourcentages, KL), agent qui apprend de ses clips précédents, protocole prequentiel,
  découpage figé par hachage, pré-enregistrement et test verrouillé ouvert une seule fois : KL 0,892 contre 0,977 pour le
  prior vidéo seul (40 personnes jamais vues, meilleur pour 38 sur 40). Les signaux du corps (FC, clignements, sueur) n'y
  ajoutent rien (−0,0005 nat), ce qui rejoint le constat de NOESIS-Trace : le corps d'une personne seul reste faible, la
  foule porte l'information sur la vidéo. [Page de démonstration](personnalisation/demo.html).

## Ce qui a été retiré, et pourquoi

Tout ce qui n'apportait pas d'effet mesuré a été retiré de la version finale. L'historique complet reste dans git
(étiquette `archive-avant-nettoyage`).

| Retiré | Effet mesuré |
|---|---|
| Règles booléennes LPP, point fixe et certificats du solveur ICCMA | poids ≤ 0,03, scores inchangés ; les certificats ne signalaient que l'ambiguïté |
| Synchronie inter-spectateurs | gain nul une fois la foule présente |
| NOESIS-AI v2 (banques, vacuité / dissonance, isolation) | sous une ridge simple en valence ; isolation limitée à la GSR plate |
| Réseaux neuronaux (ShallowConvNet, EEGNet) en témoins | +0,04 en valence au tirage 0 seulement, au prix de la traçabilité |
| Empilement S2 + décalage | remplacé par une seule étape, sans perte |
| Masquage de nos traces de conductance par le contrôle qualité gates | de −0,007 à 0 selon le tirage : non retenu |
| Pipeline v3 et protocoles historiques | remplacés |

## Limites

- Les 304 participants ont tous servi au développement. Le jeu de confirmation, mis de côté jusqu'au 9 novembre, a été
  consommé à cette date (critères pré-enregistrés atteints). La forme finale est donc exploratoire ; l'apport des signaux
  de Youssef et celui de l'EMG du visage ont été jugés sur un critère fixé avant le calcul, mais sur ces mêmes
  participants. Pour l'EMG, la variante retenue (20 électrodes) a été choisie entre deux, sur ces mêmes cellules de test :
  léger optimisme possible.
- La foule suppose que d'autres personnes ont vu la même vidéo : le modèle prédit comment une personne vit une vidéo
  à partir de la façon dont les corps des autres y réagissent. Au-delà de la foule, la physiologie individuelle n'ajoute
  presque rien.
- Les règles sont corrélées entre elles (plusieurs mesures EEG ou cutanées portent le même signal ) ; leur fiabilité est
  individuelle, pas additive.
