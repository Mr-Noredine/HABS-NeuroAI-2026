"""HABS Neuro-AI — un seul fichier à remplacer dans le template officiel.

Objectif
--------
1. Démontrer dès maintenant une analyse EEG + physiologie et un raisonnement
   symbolique traçable sur les tâches resting-state / artefact du dossier sample/.
2. Si labels_train.csv (ou labels.csv) et les BDF emotion-video sont là, apprendre un
   classifieur simple, puis comparer EEG seul et EEG + ECG/GSR/respiration sur
   des participants jamais vus à l'entraînement.
3. Ajouter une couche inspirée du noyau logique NOESIS : preuves à deux canaux,
   attaques réifiées, exceptions et calcul d'un plus petit point fixe. Cette
   couche sert à CONTRÔLER / EXPLIQUER / REFUSER une prédiction; elle ne crée
   pas une preuve que l'émotion réelle du sujet est connue.
4. Apprendre des règles ET des exceptions depuis la table des essais du train
   (port de hackathon_agent_lab/noesis_policy_agent/rule_learning.py), puis
   décider chaque essai test par le point fixe NOESIS : out/learned_rules.json.

Compatibilité
-------------
- Contrat officiel : process(data_dir: Path, out_dir: Path) -> None.
- Aucune modification de requirements.txt : numpy, pandas, scipy, pyedflib
  sont déjà déclarés par le template HABS.
- Lecture partielle des BDF par fenêtres pour limiter la RAM.
- Seul fichier source à copier dans le dépôt : process.py.

Commande locale : habs run --data ./sample --out ./out
Auto-tests sans données BDF : python process.py --self-test

Expérience indépendante à 12 émotions (hors ligne, exploratoire, H4 inchangé) :
HABS_SOURCE=CURATED HABS_E12_SUBSET=dev python process.py --emotion12 --data data --out out/emotion12
Contrat HABS : HABS_EXPERIMENT=emotion12 active la même voie dans process().
Cache réutilisable : HABS_E12_FEATURES=out/emotion12/features.tsv.
Sorties : scores/classes TSV, probabilités, confusion, rapport, PDF et PowerPoint
(rendu facultatif via matplotlib et python-pptx). Les performances ne sont pas garanties.

Pour un jeu de données complet, les plafonds sont configurables sans éditer le
code : HABS_MAX_PARTICIPANTS=20 HABS_MAX_TRIALS=18 habs run --data ./data --out ./out

Test sur un participant fixé, validation croisée sur les autres :
HABS_TEST_PARTICIPANTS=P004 HABS_MAX_TRIALS=100 python process.py --data data --out out
Même protocole sur la valence haute (> 5) / basse (< 5) : ajouter HABS_TARGET=valence

Évaluation complète (découpage aléatoire de 25 % des participants, graine fixe,
normalisation robuste par sujet, règles brutes vs stables inter-sujets, AUC et
balanced accuracy moyennes par sujet, test par permutation) :
HABS_TARGET=valence HABS_MAX_PARTICIPANTS=30 HABS_MAX_TRIALS=100 \
    HABS_PERMUTATIONS=200 python process.py --data data --out out/valence_cohort1

Techniques reprises des notebooks HABS (~/HABS/notebooks_exp) : calibration
sujet médiane/MAD et filtre de stabilité inter-sujets des règles (v27.1),
lecture empirique logit des règles NOESIS (v27), AUC/BA par sujet au point de
fonctionnement « prévalence du train » (v24.3), test nul de la chaîne (v15).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from scipy.stats import rankdata


# Valeurs par défaut = l'expérience lancée sur le GPU, car `habs submit` ne
# transmet aucune variable d'environnement. Étape H4 (confirmation
# pré-enregistrée) : données PREPROCESSED (ICA, 0,5-48 Hz, référence moyenne),
# tous les participants notés SAUF les 23 de développement, valence puis
# arousal dans le même job, 4 plis par participant, 200 permutations,
# extraction et permutations en parallèle. Chaque essai prélève une fenêtre de
# 6 s, pas un BDF entier. Toute variable HABS_* les remplace en local, ex.
# HABS_SUBSET=dev pour le jeu de développement, HABS_SOURCE=CURATED pour les
# données non nettoyées.
SEED = 2026
WINDOW_SECONDS = 6.0
# Étape H4 (confirmation pré-enregistrée) : les 23 participants de la cohorte 1
# explorés pendant le développement sont EXCLUS par défaut ; le job lit tous
# les autres participants notés. HABS_SUBSET=dev retrouve exactement le jeu de
# développement, HABS_SUBSET=all prend tout le monde.
DEV_PARTICIPANTS = ("P001", "P002", "P004", "P005", "P006", "P007", "P008", "P009", "P011",
                    "P013", "P014", "P016", "P017", "P018", "P020", "P024", "P026", "P027",
                    "P028", "P036", "P038", "P040", "P043")
SUBSET = os.getenv("HABS_SUBSET", "confirmation").strip().lower()
if SUBSET not in ("confirmation", "dev", "all"):
    raise ValueError(f"HABS_SUBSET inconnu : {SUBSET!r} (confirmation, dev ou all)")
# 0 = aucune limite sur le nombre de participants lus.
MAX_PARTICIPANTS = max(0, int(os.getenv("HABS_MAX_PARTICIPANTS", "0")))
MAX_TRIALS = max(1, int(os.getenv("HABS_MAX_TRIALS", "100")))
# Dossier lu sous data_dir : CURATED (brut) ou PREPROCESSED (nettoyé).
SOURCE = os.getenv("HABS_SOURCE", "PREPROCESSED").strip().upper()
if SOURCE not in ("CURATED", "PREPROCESSED"):
    raise ValueError(f"HABS_SOURCE inconnu : {SOURCE!r} (CURATED ou PREPROCESSED)")
# Cible apprise : "emotion" (12 classes, final_emotion_label), "valence" ou
# "arousal" (haute / basse d'après rating_valence / rating_arousal, note 5 exclue).
# Plusieurs cibles dans un même job (H4) : extraction unique, puis une analyse
# complète par cible (HABS_TARGETS, défaut valence puis arousal). HABS_TARGET
# seul garde l'ancien comportement à une cible. TARGET / BINARY désignent la
# cible EN COURS : process() les met à jour avant chaque analyse.
TARGETS = [s.strip().lower() for s in os.getenv(
    "HABS_TARGETS", os.getenv("HABS_TARGET", "valence,arousal")).split(",") if s.strip()]
if not TARGETS or any(x not in ("emotion", "valence", "arousal") for x in TARGETS) or (
        "emotion" in TARGETS and len(TARGETS) > 1):
    raise ValueError(f"HABS_TARGETS invalide : {TARGETS!r} (valence, arousal ; ou emotion seule)")
TARGET = TARGETS[0]
BINARY = TARGET in ("valence", "arousal")
VALENCE_MIDPOINT = 5.0
# Théorie EXPERTE de l'arousal, fixée AVANT toute évaluation et jamais ajustée
# (zero-shot : aucun entraînement). Seuils en écarts robustes intra-sujet.
# Corrélats physiologiques classiques : montée de conductance cutanée (réponse
# électrodermale sympathique), accélération cardiaque, désynchronisation alpha
# postérieure -> HIGH ; conductance décroissante, ou cœur lent avec alpha
# élevé (relaxation) -> LOW. En conflit, l'électrodermal, marqueur le plus
# spécifique du sympathique, prime sur le cardiaque (aussi sensible à la
# décélération d'orientation) et sur l'EEG. Poids fixés pour la lecture v27.
EXPERT_AROUSAL = {
    "rules": [
        {"id": "E_gsr_rise", "conclusion": "high", "quality": {"weight": 1.0},
         "conditions": [{"field": "gsr_slope_us_s", "op": "gt", "value": 0.5}]},
        {"id": "E_hr_up", "conclusion": "high", "quality": {"weight": 0.7},
         "conditions": [{"field": "ecg_bpm", "op": "gt", "value": 0.5}]},
        {"id": "E_alpha_down", "conclusion": "high", "quality": {"weight": 0.5},
         "conditions": [{"field": "eeg_alpha_posterior", "op": "lte", "value": -0.5}]},
        {"id": "E_gsr_fall", "conclusion": "low", "quality": {"weight": 1.0},
         "conditions": [{"field": "gsr_slope_us_s", "op": "lte", "value": -0.5}]},
        {"id": "E_relax", "conclusion": "low", "quality": {"weight": 0.7},
         "conditions": [{"field": "ecg_bpm", "op": "lte", "value": -0.5},
                        {"field": "eeg_alpha_posterior", "op": "gt", "value": 0.5}]}],
    "priorities": [
        {"id": f"P_{s}_OVER_{w}", "stronger": s, "weaker": w, "conditions": [],
         "source": {"type": "expert: electrodermal > cardiac > EEG"}}
        for s, w in (("E_gsr_rise", "E_relax"), ("E_gsr_fall", "E_hr_up"),
                     ("E_gsr_fall", "E_alpha_down"))],
    "conflict_groups": [["high", "low"]]}
# Théorie EXPERTE de la valence (étape H3), écrite d'après la littérature le
# 2026-11-04 AVANT toute évaluation, jamais ajustée ensuite ; même convention
# de seuils (±0,5 écart robuste intra-sujet) que l'arousal. Sources vérifiées :
# (1) asymétrie alpha frontale, modèle approche/retrait (Coan & Allen 2004,
# Biol. Psychol. 67:7-50) : alpha droit (F4) > gauche (F3) = activation
# frontale gauche relative = approche -> HIGH ; l'inverse -> LOW ; les
# auteurs notent que la preuve n'est pas univoque. (2) bêta ET gamma
# temporaux latéraux plus élevés pour les émotions positives (Zheng, Zhu & Lu
# 2017, IEEE TAC, base SEED) -> HIGH. (3) décélération cardiaque plus marquée
# devant les images déplaisantes (Bradley et al. 2001, cité de seconde main)
# -> LOW, poids faible. Priorité : l'asymétrie frontale l'emporte sur le
# gamma temporal, le plus exposé à l'EMG des muscles temporaux.
EXPERT_VALENCE = {
    "rules": [
        {"id": "V_faa_left", "conclusion": "high", "quality": {"weight": 1.0},
         "conditions": [{"field": "eeg_alpha_asymmetry", "op": "gt", "value": 0.5}]},
        {"id": "V_temporal_fast", "conclusion": "high", "quality": {"weight": 0.7},
         "conditions": [{"field": "eeg_beta_temporal", "op": "gt", "value": 0.5},
                        {"field": "eeg_gamma_temporal", "op": "gt", "value": 0.5}]},
        {"id": "V_faa_right", "conclusion": "low", "quality": {"weight": 1.0},
         "conditions": [{"field": "eeg_alpha_asymmetry", "op": "lte", "value": -0.5}]},
        {"id": "V_hr_decel", "conclusion": "low", "quality": {"weight": 0.5},
         "conditions": [{"field": "ecg_bpm", "op": "lte", "value": -0.5}]}],
    "priorities": [
        {"id": "P_V_faa_right_OVER_V_temporal_fast", "stronger": "V_faa_right",
         "weaker": "V_temporal_fast", "conditions": [],
         "source": {"type": "expert: asymétrie frontale > gamma temporal (EMG)"}}],
    "conflict_groups": [["high", "low"]]}
# Résultat NÉGATIF sur le jeu de développement (23 sujets, 200 permutations) :
# AUC sujet 0,476 (p 0,92). Désactivée par défaut, rejouable avec
# HABS_EXPERT_VALENCE=1 (citée comme résultat négatif, jamais ajustée).
EXPERT_THEORIES = {"arousal": EXPERT_AROUSAL,
                   **({"valence": EXPERT_VALENCE} if os.getenv("HABS_EXPERT_VALENCE", "0") == "1" else {})}
# Normalisation des caractéristiques avant modèles et règles : "participant"
# (z-score intra-participant) ou "none" (valeurs brutes, résultats d'origine).
NORMALIZE = os.getenv("HABS_NORMALIZE", "participant").strip().lower()
if NORMALIZE not in ("participant", "none"):
    raise ValueError(f"HABS_NORMALIZE inconnu : {NORMALIZE!r} (participant ou none)")
# Participants réservés au test final (ex. "P004" ou "P004,P005"). Vide :
# tirage aléatoire de 25 % des participants avec la graine SEED.
TEST_PARTICIPANTS = [p.strip() for p in
                     os.getenv("HABS_TEST_PARTICIPANTS", "").split(",") if p.strip()]
# Grille de régularisation ridge choisie par validation croisée sur le train.
RIDGE_ALPHAS = (1.0, 8.0, 64.0, 512.0)
# Apprentissage de règles NOESIS : mêmes valeurs par défaut que
# learn_rules_from_csv du hackathon_agent_lab.
RULE_MIN_SUPPORT = int(os.getenv("HABS_RULE_MIN_SUPPORT", "3"))
RULE_MIN_PRECISION = float(os.getenv("HABS_RULE_MIN_PRECISION", "0.85"))
RULE_MAX_CONDITIONS = min(3, max(1, int(os.getenv("HABS_RULE_MAX_CONDITIONS", "2"))))
RULE_MAX_PER_CLASS = int(os.getenv("HABS_RULE_MAX_PER_CLASS", "8"))
# Filtre de stabilité inter-sujets des règles, seuils repris de HABS v27.1 :
# une règle doit toucher max(5, 25 %) des sujets du train, améliorer la
# précision de sa classe chez >= 3 sujets et >= 60 % des sujets touchés, et
# rester valide quand on retire un sujet du train dans >= 70 % des cas.
STABILITY = {"min_subject_fraction": .25, "min_subject_floor": 5,
             "min_improving_subjects": 3, "min_improving_fraction": .60,
             "min_jackknife_fraction": .70}
# Priorités entre règles apprises À TRAVERS le point fixe U2 (article NOESIS
# v6, §7.2) + référence Bradley-Terry ; réglages du lab (priority_learning.py).
LEARN_PRIORITIES = os.getenv("HABS_LEARN_PRIORITIES", "1") == "1"
PRIORITY_EPOCHS = int(os.getenv("HABS_PRIORITY_EPOCHS", "200"))
PRIORITY_STEPS, PRIORITY_DAMPING, PRIORITY_LR = 60, 0.5, 0.05
# Arguments épistémiques appris sur la tâche artefact (repos/yeux/tête/muscle).
EPISTEMIC = os.getenv("HABS_EPISTEMIC", "1") == "1"
# Test par permutation (labels mélangés dans chaque participant) ; 0 = off.
PERMUTATIONS = max(0, int(os.getenv("HABS_PERMUTATIONS", "200")))
# Budget de temps total : les jobs GPU sont coupés à 1 h et les résultats ne
# sont écrits qu'à la fin ; au-delà de 45 min, on arrête les permutations.
START = time.monotonic()
TIME_BUDGET_S = float(os.getenv("HABS_TIME_BUDGET_S", "2700"))
# Instant (time.monotonic) où les permutations de la cible EN COURS s'arrêtent ;
# process() le fixe pour partager le budget entre les cibles (None = START +
# TIME_BUDGET_S). L'arrêt dépend du temps seul, jamais des résultats.
PERM_DEADLINE = None
# Temps réservé, sur la part d'une cible, à l'expérience de pannes (arousal).
FAILURE_RESERVE_S = float(os.getenv("HABS_FAILURE_RESERVE_S", "300"))
# Processus parallèles pour l'extraction et les permutations (0 = automatique :
# cœurs alloués moins un, au plus 32, et au plus un par 500 Mo disponibles).
WORKERS = max(0, int(os.getenv("HABS_WORKERS", "0")))
# Validation croisée par participant en K plis (chaque sujet testé une fois) ;
# 0 ou 1 = un seul découpage (HABS_TEST_PARTICIPANTS ou 25 % aléatoires).
FOLDS = int(os.getenv("HABS_FOLDS", "4"))
FOLDS = FOLDS if FOLDS >= 2 else 0
# Caractéristiques retirées du SEUL apprentissage des règles (ablation), ex.
# HABS_RULE_EXCLUDE=eeg_bad_channel_fraction,eeg_flat_channel_fraction
RULE_EXCLUDE = {f.strip() for f in os.getenv("HABS_RULE_EXCLUDE", "").split(",") if f.strip()}
MAX_DEMO_FILES = 2
MAX_DEMO_EVENTS = 8
# Seuil de l'indice EMG (eeg_muscle_index). Sur P001 du sample, « serrer la
# mâchoire » donne 0,30 et les autres fenêtres 0,06-0,23 : seuil provisoire,
# calibré sur UN seul participant, à revalider sur davantage de sujets.
MUSCLE_THRESHOLD = .25
# Idées reprises de NOESIS-HABS V30.2 (~/HABS/NOESIS_HABS_V302_SUBMISSION.zip) :
# (1) porte qualité : seuil de confiance appris en validation, couverture
#     minimale GATE_MIN_COVERAGE ; (2) toute abstention est comparée à un seuil
#     de confiance de même couverture ; (3) tri optionnel des canaux EEG avant
#     agrégation spectrale (écart-type 0,05-150 µV, étendue 1-99 % < 450 µV).
#     Désactivé par défaut : pensé pour PREPROCESSED (CURATED dérive) et le
#     pipeline de confirmation doit rester celui qui a donné l'AUC 0,546.
GATE_MIN_COVERAGE = float(os.getenv("HABS_GATE_MIN_COVERAGE", "0.20"))
CHANNEL_SCREEN = os.getenv("HABS_CHANNEL_SCREEN", "0") == "1"

# Les bandes sont des DESCRIPTEURS du signal, pas des marqueurs exclusifs
# d'une émotion. Les densités spectrales sont intégrées en microvolts².
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 42.0),
}
REGIONS = ("frontal", "central", "posterior", "temporal")
EEG_FEATURES = [f"eeg_{band}_{region}" for band in BANDS for region in REGIONS]
EEG_FEATURES += [f"eeg_{band}_relative" for band in BANDS]
EEG_FEATURES += ["eeg_alpha_asymmetry"]
# Pipeline v2 : les caractéristiques de QUALITÉ décrivent la mesure (canaux
# saturés > 350 µV, canaux plats, contamination EMG), pas l'activité cérébrale.
# Séparation épistémique / pratique (cours de P. Moraitis) : elles ne servent
# jamais de prédicteurs (ridge, règles) et ne sont jamais z-scorées (leurs
# seuils sont physiques) ; elles sont lues brutes par la fiabilité des
# capteurs, la porte qualité et l'apprentissage des arguments épistémiques.
# Choix fait a priori ; HABS_QUALITY_AS_PREDICTORS=1 rétablit la v1.
QUALITY_FEATURES = ["eeg_bad_channel_fraction", "eeg_flat_channel_fraction", "eeg_muscle_index"]
QUALITY_AS_PREDICTORS = os.getenv("HABS_QUALITY_AS_PREDICTORS", "0") == "1"
PIPELINE = "v1" if QUALITY_AS_PREDICTORS else "v2"
if QUALITY_AS_PREDICTORS:
    EEG_FEATURES += QUALITY_FEATURES
PHYSIO_FEATURES = ["ecg_bpm", "ecg_rr_variability", "gsr_median_us",
                   "gsr_std_us", "gsr_slope_us_s", "resp_std", "resp_slow_power"]
# Évaluation H3d (EXPLORATOIRE, défaut : aucun changement) : promouvoir un
# groupe de colonnes exploratoires au rang de prédicteurs
# (HABS_EXTRA_PREDICTORS=a,b, rangées dans leur capteur d'après le préfixe),
# ou remplacer la physiologie 1-7 s par la fenêtre décalée (HABS_PHYSIO_LATE=1).
EXTRA_PREDICTORS = [f.strip() for f in os.getenv("HABS_EXTRA_PREDICTORS", "").split(",") if f.strip()]
PHYSIO_LATE = os.getenv("HABS_PHYSIO_LATE", "0") == "1"
SENSOR_PHYSIO = {"ecg": ["ecg_bpm", "ecg_rr_variability"],
                 "gsr": ["gsr_median_us", "gsr_std_us", "gsr_slope_us_s"],
                 "resp": ["resp_std", "resp_slow_power"]}
if PHYSIO_LATE:
    SENSOR_PHYSIO = {m: [f"{f}_late" for f in fs] for m, fs in SENSOR_PHYSIO.items()}
for _f in EXTRA_PREDICTORS:
    if _f.split("_")[0] not in ("eeg", "ecg", "gsr", "resp"):
        raise ValueError(f"HABS_EXTRA_PREDICTORS : capteur inconnu pour {_f!r}")
    (EEG_FEATURES if _f.startswith("eeg_") else SENSOR_PHYSIO[_f.split("_")[0]]).append(_f)
ALL_FEATURES = EEG_FEATURES + [f for fs in SENSOR_PHYSIO.values() for f in fs]   # prédicteurs
# Étape H3 (EXPLORATOIRE) : colonnes calculées et écrites dans les tables,
# JAMAIS utilisées comme prédicteurs tant qu'elles ne sont pas validées sur le
# jeu de développement puis figées. Asymétrie alpha moyenne sur toutes les
# paires frontales homologues (Coan & Allen 2004), rapports θ/β frontal et β/α
# postérieur, RMSSD (variabilité battement à battement, au lieu du seul SDNN),
# énergie phasique GSR (dérivée positive moyenne du signal lissé 0,5 s), et
# toute la physiologie recalculée sur une fenêtre DÉCALÉE (3-10 s après le
# début de la vidéo) pour la latence de 2-5 s de la réponse électrodermale.
FRONTAL_PAIRS = [("Fp1", "Fp2"), ("AF3", "AF4"), ("AF7", "AF8"), ("F1", "F2"), ("F3", "F4"),
                 ("F5", "F6"), ("F7", "F8"), ("FC1", "FC2"), ("FC3", "FC4"), ("FC5", "FC6")]
LATE_PHYSIO_WINDOW = (3.0, 10.0)
EXTRA_PHYSIO = ["ecg_rmssd", "gsr_phasic_us_s"]
EXPLORATORY_FEATURES = (["eeg_alpha_asymmetry_pairs", "eeg_theta_beta_frontal",
                         "eeg_beta_alpha_posterior"] + EXTRA_PHYSIO
                        + [f"{f}_late" for f in PHYSIO_FEATURES + EXTRA_PHYSIO])
# Colonnes des tables écrites et des fenêtres artefact : prédicteurs + qualité
# + colonnes exploratoires.
TABLE_FEATURES = list(dict.fromkeys(ALL_FEATURES + PHYSIO_FEATURES + QUALITY_FEATURES
                                    + EXPLORATORY_FEATURES))
if set(EXTRA_PREDICTORS) - set(EXPLORATORY_FEATURES):
    raise ValueError(f"HABS_EXTRA_PREDICTORS inconnues : {sorted(set(EXTRA_PREDICTORS) - set(EXPLORATORY_FEATURES))}")
# z-score par sujet : toutes les colonnes sauf la qualité (seuils physiques) ;
# les colonnes exploratoires le sont aussi, sans jamais devenir prédicteurs.
NORM_FEATURES = [f for f in TABLE_FEATURES if QUALITY_AS_PREDICTORS or f not in QUALITY_FEATURES]
# Arguments épistémiques : prédicteurs + qualité, comme en v2 (pas les colonnes
# exploratoires, pour ne pas changer la couche épistémique en douce).
EPISTEMIC_FEATURES = list(dict.fromkeys(EEG_FEATURES + PHYSIO_FEATURES + QUALITY_FEATURES))
if RULE_EXCLUDE - set(TABLE_FEATURES):      # une faute de frappe ne doit pas passer
    raise ValueError(f"HABS_RULE_EXCLUDE inconnues : {sorted(RULE_EXCLUDE - set(TABLE_FEATURES))}")
RULE_FEATURES = [f for f in ALL_FEATURES if f not in RULE_EXCLUDE]
# Experts par capteur (famille « multimodal ») et ablations leave-one-out.
MODALITY_FEATURES = {"eeg": EEG_FEATURES, **SENSOR_PHYSIO}
MODEL_SETS = {"eeg": EEG_FEATURES, "multi": ALL_FEATURES,
              **{m: f for m, f in MODALITY_FEATURES.items() if m != "eeg"},
              **{f"multi_minus_{m}": [c for c in ALL_FEATURES if c not in f]
                 for m, f in MODALITY_FEATURES.items()}}

# Facteurs de conversion : le spectre EEG est calculé en µV²/Hz.
TO_UV = {"v": 1e6, "mv": 1e3, "uv": 1.0, "µv": 1.0,
         "μv": 1.0, "nv": 1e-3}


# Rôle : associer un nom d'électrode à une région anatomique APPROXIMATIVE.
# Méthode : on applique les préfixes conventionnels 10-20 du jeu HABS. Cela
# permet d'agréger 64 canaux en groupes stables sans supposer qu'une région
# particulière représente à elle seule une émotion.
def electrode_region(name: str) -> str:
    n = name.strip().upper()
    if n.startswith(("FT", "TP", "T9", "T7", "T8", "T10")):
        return "temporal"
    if n.startswith(("PO", "P", "O")):
        return "posterior"
    if n.startswith(("FC", "CP", "C")):
        return "central"
    return "frontal"


# Rôle : analyser le fichier .record_map sans charger un BDF entier.
# Méthode : les groupes de canaux du sidecar indiquent leur modalité, leurs
# indices et leur vrai nom. On conserve uniquement les canaux EEG, ECG, GSR et
# respiration. Les canaux oculométriques sont volontairement exclus : leurs
# échantillons empaquetés à fréquence différente doivent être réalignés avec
# leur origine temporelle, et les lire comme du 1 kHz serait incorrect.
def sensor_layout(bdf: Path, reader) -> dict:
    sidecar = bdf.with_suffix(".record_map")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Sidecar indispensable manquant : {sidecar}")
    info = json.loads(sidecar.read_text(encoding="utf-8"))
    labels = reader.getSignalLabels()
    rates = reader.getSampleFrequencies()
    units = reader.getPhysicalDimension
    result = {"eeg": [], "ecg": [], "gsr": [], "resp": []}
    for stream in info.get("stream_map", {}).values():
        for name, spec in stream.items():
            if name.lower() in ("bdf annotations", "edf annotations"):
                continue
            if "channel_ranges" in spec:
                first, last = spec["channel_ranges"]
                indices = list(range(int(first), int(last) + 1))
            else:
                indices = [int(i) for i in spec.get("channel_indices", [])]
            corr = spec.get("correction", {})
            kind = str(corr.get("RecordType", name)).lower()
            if kind == "eeg":
                target = "eeg"
            elif kind == "ecg":
                target = "ecg"
            elif kind in ("gsr", "eda"):
                target = "gsr"
            elif kind in ("resp", "respiration"):
                target = "resp"
            else:
                continue
            details = corr.get("Channels", [])
            if len(details) != len(indices):
                raise ValueError(f"Record map incohérente : {kind}")
            for idx, detail in zip(indices, details):
                if not 0 <= idx < len(labels):
                    raise ValueError(f"Indice de canal hors limites : {idx}")
                name_full = str(detail.get("name", ""))
                if not (name_full == labels[idx] or
                        (len(labels[idx]) == 16 and name_full.startswith(labels[idx]))):
                    raise ValueError(f"Canal {idx} : désaccord BDF / record_map")
                result[target].append((idx, name_full, float(rates[idx]),
                                       str(units(idx)).strip()))
    if not result["eeg"]:
        raise ValueError(f"Aucune électrode EEG répertoriée dans {sidecar}")
    rates_eeg = [x[2] for x in result["eeg"]]
    if not np.allclose(rates_eeg, rates_eeg[0], rtol=1e-4):
        raise ValueError("Les canaux EEG n'ont pas une fréquence commune")
    return result


# Rôle : ne lire que la portion utile d'un BDF multimodal.
# Méthode : pyedflib décode chaque canal directement à son propre taux
# d'échantillonnage; la fenêtre est spécifiée en SECONDES relatives au segment.
# Les EEG sont convertis en µV. ECG, GSR et respiration conservent leur unité
# BDF pour être traités séparément avec leur fréquence propre.
def read_window(reader, layout: dict, start_s: float, seconds: float) -> dict:
    sample_counts = reader.getNSamples()
    result = {"eeg_names": [], "eeg": None, "eeg_fs": 0.0}
    eeg_samples = []
    for idx, name, fs, unit in layout["eeg"]:
        factor = TO_UV.get(unit.lower())
        if factor is None:
            raise ValueError(f"Unité EEG inconnue : {name}={unit!r}")
        a, n = max(0, round(start_s * fs)), round(seconds * fs)
        if n < round(fs * 2) or a + n > sample_counts[idx]:
            raise ValueError(f"Fenêtre hors bornes pour EEG {name}")
        values = np.asarray(reader.readSignal(idx, a, n), dtype=float) * factor
        eeg_samples.append(values)
        result["eeg_names"].append(name)
        result["eeg_fs"] = fs
    result["eeg"] = np.vstack(eeg_samples)
    result.update(read_physio(reader, layout, start_s, seconds))
    return result


def read_physio(reader, layout: dict, start_s: float, seconds: float) -> dict:
    sample_counts = reader.getNSamples()
    result = {}
    for sensor in ("ecg", "gsr", "resp"):
        result[sensor] = None
        if not layout[sensor]:
            continue
        idx, name, fs, unit = layout[sensor][0]
        a, n = max(0, round(start_s * fs)), round(seconds * fs)
        if n < 8 or a + n > sample_counts[idx]:
            continue
        result[sensor] = (np.asarray(reader.readSignal(idx, a, n), dtype=float),
                          fs, unit)
    return result


# Exploratoire (H3) : physiologie de la fenêtre décalée LATE_PHYSIO_WINDOW
# (bornée par la fin de l'événement et de l'enregistrement), suffixe _late.
def late_physio(reader, layout: dict, onset: float, event_duration: float,
                recording_duration: float) -> dict:
    lo, hi = LATE_PHYSIO_WINDOW
    start = onset + lo
    seconds = min(hi, event_duration) - lo
    seconds = min(seconds, recording_duration - start - .03)
    if seconds < 3.0:
        return {}
    feats = physiological_features(read_physio(reader, layout, start, seconds))
    return {f"{k}_late": v for k, v in feats.items()}


# Rôle : extraire des caractéristiques EEG informatives et un indicateur de
# qualité, sans avoir accès à la véritable étiquette de l'essai.
# Méthode : après suppression de la moyenne temporelle et référence commune
# médiane, Welch estime la densité spectrale par canal. On intègre les bandes,
# puis on agrège par région et calcule les proportions d'énergie. On surveille
# aussi amplitudes extrêmes, électrodes plates et un indice musculaire (EMG).
def eeg_features(data: np.ndarray, names: list[str], fs: float) -> dict:
    result = {k: float("nan") for k in EEG_FEATURES + QUALITY_FEATURES}
    if data.ndim != 2 or data.shape[0] < 4 or data.shape[1] < 2 * fs:
        raise ValueError("EEG trop court ou nombre de canaux insuffisant")
    finite = np.isfinite(data).all(axis=1)
    clean = data[finite]
    names = [n for n, ok in zip(names, finite) if ok]
    if clean.shape[0] < 4:
        raise ValueError("EEG non fini sur trop de canaux")
    p2p = np.ptp(clean, axis=1)
    result["eeg_bad_channel_fraction"] = float(np.mean(p2p > 350.0))
    result["eeg_flat_channel_fraction"] = float(np.mean(p2p < 0.5))
    if CHANNEL_SCREEN:
        # Les fractions ci-dessus décrivent TOUS les canaux ; les spectres ne
        # sont calculés que sur les canaux plausibles (critère V30.2).
        sd = clean.std(axis=1)
        spread = np.percentile(clean, 99, axis=1) - np.percentile(clean, 1, axis=1)
        keep = (sd >= .05) & (sd <= 150.0) & (spread < 450.0)
        if keep.sum() < 4:
            raise ValueError("moins de 4 canaux EEG plausibles après tri")
        clean, names = clean[keep], [n for n, k in zip(names, keep) if k]
    reref = clean - np.median(clean, axis=0, keepdims=True)
    reref -= reref.mean(axis=1, keepdims=True)
    nperseg = min(reref.shape[1], max(256, round(2 * fs)))
    f, psd = welch(reref, fs=fs, nperseg=nperseg,
                   noverlap=nperseg // 2, axis=1)
    total_mask = (f >= 1) & (f <= 42)
    total_power = np.trapezoid(psd[:, total_mask], x=f[total_mask], axis=1)
    # Indice EMG : 30-42 Hz rapporté à 4-42 Hz, SANS le delta (la dérive des
    # données CURATED non filtrées écrasait le ratio 30-42 / 1-42, qui valait
    # alors exactement eeg_gamma_relative). L'EMG est localisé (temporaux,
    # mâchoire) : on prend le 90e percentile des canaux, pas la médiane.
    emg_mask = (f >= 30) & (f <= 42)
    ref_mask = (f >= 4) & (f <= 42)
    emg_power = np.trapezoid(psd[:, emg_mask], x=f[emg_mask], axis=1)
    ref_power = np.trapezoid(psd[:, ref_mask], x=f[ref_mask], axis=1)
    result["eeg_muscle_index"] = float(
        np.quantile(emg_power / np.maximum(ref_power, 1e-12), .9))
    regions = np.asarray([electrode_region(n) for n in names])
    band_power = {}
    for band, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f <= hi)
        power = np.trapezoid(psd[:, mask], x=f[mask], axis=1)
        band_power[band] = power
        for region in REGIONS:
            values = power[regions == region]
            result[f"eeg_{band}_{region}"] = (
                float(np.log1p(np.median(values))) if len(values)
                else float("nan"))
        result[f"eeg_{band}_relative"] = float(np.median(
            power / np.maximum(total_power, 1e-12)))
    # Ce contraste frontal gauche/droite est descriptif, non un diagnostic.
    try:
        p = dict(zip(names, band_power["alpha"]))
        result["eeg_alpha_asymmetry"] = float(
            np.log1p(p["F4"]) - np.log1p(p["F3"]))
    except KeyError:
        pass
    # Exploratoire (H3) : même contraste moyenné sur les paires disponibles,
    # rapports de bandes (différences de log1p des médianes régionales).
    alpha = {n.lower(): v for n, v in zip(names, band_power["alpha"])}
    pairs = [np.log1p(alpha[r.lower()]) - np.log1p(alpha[l.lower()])
             for l, r in FRONTAL_PAIRS if l.lower() in alpha and r.lower() in alpha]
    result["eeg_alpha_asymmetry_pairs"] = float(np.mean(pairs)) if pairs else float("nan")
    result["eeg_theta_beta_frontal"] = result["eeg_theta_frontal"] - result["eeg_beta_frontal"]
    result["eeg_beta_alpha_posterior"] = result["eeg_beta_posterior"] - result["eeg_alpha_posterior"]
    return result


# Rôle : calculer quelques caractéristiques physiologiques tout en respectant
# les unités propres à l'ECG, la conductance cutanée et la respiration.
# Méthode : ECG filtré puis recherche de pics R approximatifs, GSR converti
# selon la table de calibration HABS (µV -> µS), respiration résumée par sa
# dispersion et son énergie lente. Un capteur absent reste NaN : jamais zéro.
def physiological_features(raw: dict) -> dict:
    output = {k: float("nan") for k in PHYSIO_FEATURES + EXTRA_PHYSIO}
    ecg = raw.get("ecg")
    if ecg is not None:
        values, fs, _ = ecg
        if len(values) >= 3 * fs and np.isfinite(values).all():
            try:
                sos = butter(3, [5.0, min(20.0, fs * .4)],
                             fs=fs, btype="bandpass", output="sos")
                sig = sosfiltfilt(sos, values)
                # On évalue les deux polarités, car les dérivations ECG varient.
                peaks_a, _ = find_peaks(sig, distance=int(.32 * fs),
                                        prominence=max(float(np.std(sig)), 1e-12))
                peaks_b, _ = find_peaks(-sig, distance=int(.32 * fs),
                                        prominence=max(float(np.std(sig)), 1e-12))
                peaks = peaks_a if len(peaks_a) >= len(peaks_b) else peaks_b
                rr = np.diff(peaks) / fs
                rr = rr[(rr >= .35) & (rr <= 1.5)]
                if len(rr) >= 2:
                    output["ecg_bpm"] = float(60 / np.median(rr))
                    output["ecg_rr_variability"] = float(np.std(rr))
                if len(rr) >= 3:
                    output["ecg_rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
            except (ValueError, FloatingPointError):
                pass
    gsr = raw.get("gsr")
    if gsr is not None:
        values, fs, unit = gsr
        if np.isfinite(values).all() and len(values) >= 5:
            unit = unit.lower()
            # sample/ annonce "uS" (en-tête ET record_map) alors que ses valeurs
            # brutes (~ -1,9e6) sont des µV, comme dans la release Hugging Face
            # qui annonce "uV". Une conductance cutanée réelle reste < 100 µS.
            if unit in ("us", "µs", "μs") and np.median(np.abs(values)) > 1000:
                unit = "uv"
            if unit in ("uv", "µv", "μv"):
                # Table tension -> résistance (SenseBox ANT Neuro). ATTENTION :
                # source introuvable dans bdf_loader.py, les .record_map et le
                # Dataset Paper ; à confirmer auprès des mentors HABS.
                voltage_v = [-2.14, -1.99755, -1.59528, .0167, 1.70074, 2.00199]
                resistance_kohm = [1000, 500, 250, 125, 50, 25]
                resistance = np.interp(values / 1e6, voltage_v, resistance_kohm)
                us = 1000 / resistance
            elif unit in ("us", "µs", "μs"):
                us = values
            else:
                us = None
            if us is not None:
                output["gsr_median_us"] = float(np.median(us))
                output["gsr_std_us"] = float(np.std(us))
                x = np.arange(len(us), dtype=float) / fs
                x -= x.mean()
                output["gsr_slope_us_s"] = float(
                    np.dot(x, us - us.mean()) / max(np.dot(x, x), 1e-12))
                k = max(1, int(round(.5 * fs)))
                smooth = np.convolve(us, np.ones(k) / k, mode="valid")
                if len(smooth) > 1:
                    output["gsr_phasic_us_s"] = float(np.mean(np.clip(np.diff(smooth) * fs, 0, None)))
    resp = raw.get("resp")
    if resp is not None:
        values, fs, _ = resp
        if np.isfinite(values).all() and len(values) > 3 * fs:
            output["resp_std"] = float(np.std(values))
            freqs, power = welch(values, fs=fs,
                                 nperseg=min(len(values), round(4 * fs)))
            mask = (freqs >= .1) & (freqs <= .6)
            output["resp_slow_power"] = float(np.trapezoid(
                power[mask], x=freqs[mask]))
    return output


# Rôle : constituer une ligne de caractéristiques pour une fenêtre de signaux.
# Méthode : on garde les blocs EEG et physiologie indépendants, puis on ajoute
# leurs valeurs dans l'ordre fixe des colonnes. Le modèle peut ainsi être
# entraîné avec EEG seul ou avec l'ensemble, sans modifier la lecture BDF.
def featurize_window(reader, layout: dict, start_s: float, seconds: float) -> dict:
    raw = read_window(reader, layout, start_s, seconds)
    f = eeg_features(raw["eeg"], raw["eeg_names"], raw["eeg_fs"])
    f.update(physiological_features(raw))
    return f


# Rôle : convertir les valeurs de temps et les identifiants de jour de
# différentes tables vers un format comparable (ex. day-1, day1, 1 -> 1).
# Méthode : on extrait les chiffres de façon défensive ; les valeurs absentes
# donnent une chaîne vide, qui ne pourra pas être appariée par erreur.
def normal_day(x) -> str:
    if pd.isna(x):
        return ""
    found = re.search(r"\d+", str(x))
    return str(int(found.group())) if found else ""


# Rôle : retrouver les événements et leur origine temporelle dans le segment.
# Méthode : le JSON HABS exprime les onsets relativement à la session complète.
# On soustrait dataset_export.segments[task].metadata_time_origin_s avant de
# découper un BDF propre à la tâche. L'absence d'alignement fait abandonner la
# session plutôt que d'inventer un temps.
def session_events(bdf: Path, task: str) -> list[tuple[dict, float]]:
    session_name = bdf.name.split("_task-")[0] + "_metadata.json"
    meta_path = bdf.with_name(session_name)
    if not meta_path.exists():
        return []
    d = json.loads(meta_path.read_text(encoding="utf-8"))
    segment = d.get("dataset_export", {}).get("segments", {}).get(task)
    if not segment or segment.get("file") != bdf.name:
        return []
    try:
        origin = float(segment["metadata_time_origin_s"])
        duration = float(segment["duration_s"])
    except (ValueError, KeyError, TypeError):
        return []
    events = []
    for e in d.get("events", []):
        if task == "emotion-video" and e.get("trial_type") != "emotion_video":
            continue
        if task == "artefact" and e.get("trial_type") != "artefact":
            continue
        onset = float(e.get("onset_s", -1)) - origin
        event_duration = float(e.get("duration_s") or 0)
        if onset >= -0.02 and onset + min(event_duration, 2) <= duration + .02:
            events.append((e, max(onset, 0)))
    return events


# Rôle : choisir une fenêtre physiologiquement stable dans un événement.
# Méthode : on ignore la première seconde lorsque la durée le permet pour
# réduire les transitions vidéo/consignes. On s'assure qu'il reste au moins
# 2 secondes, que la fenêtre tient dans le BDF, et on retourne les secondes
# relatives AU SEGMENT, sans toucher aux marqueurs de la session entière.
def choose_window(onset: float, event_duration: float,
                  recording_duration: float) -> tuple[float, float] | None:
    delay = 1.0 if event_duration >= 4.5 else 0.0
    start = onset + delay
    seconds = min(WINDOW_SECONDS, event_duration - delay,
                  recording_duration - start - .03)
    if seconds < 2.5:
        return None
    return max(0.0, start), seconds


# Rôle : explorer le sample/ sans inventer des labels d'émotion inexistants.
# Méthode : on lit au maximum deux BDF par tâche resting-state / artefact,
# découpe les événements documentés et écrit une ligne par fenêtre. Ce mode
# permet immédiatement de comparer les rythmes alpha, ECG, GSR, respiration,
# la qualité des données et les consignes d'artefacts du sujet P001.
def explore_unlabeled(data_dir: Path) -> list[dict]:
    import pyedflib

    rows = []
    for task in ("resting-state", "artefact"):
        paths = sorted(data_dir.glob(f"{SOURCE}/P*/P*_task-{task}_*.bdf"))
        for bdf in paths[:MAX_DEMO_FILES]:
            print(f"[DEMO] {task}: {bdf.name}", flush=True)
            try:
                with pyedflib.EdfReader(str(bdf)) as reader:
                    layout = sensor_layout(bdf, reader)
                    seconds_total = float(reader.getFileDuration())
                    items = session_events(bdf, task)[:MAX_DEMO_EVENTS]
                    if not items:
                        items = [({"instruction_text": "fenêtre sans marqueur",
                                   "duration_s": min(10, seconds_total)}, 0.0)]
                    for e, onset in items:
                        w = choose_window(onset, float(e.get("duration_s") or 0),
                                          seconds_total)
                        if w is None:
                            continue
                        try:
                            feat = featurize_window(reader, layout, *w)
                            rows.append({"participant": bdf.parent.name,
                                         "recording": bdf.stem, "task": task,
                                         "instruction": e.get("instruction_text", ""),
                                         "onset_s": round(w[0], 3), **feat})
                        except (ValueError, OSError) as exc:
                            print(f"  [SKIP fenêtre] {exc}")
            except (OSError, ValueError, FileNotFoundError) as exc:
                print(f"  [SKIP BDF] {exc}")
    return rows


# Rôle : construire un dictionnaire de labels SANS divulguer les labels au
# calcul des caractéristiques.
# Méthode : on utilise la clé (participant, jour, start_marker, nom du fichier
# vidéo). Les doublons sont considérés comme ambigus et supprimés; les essais
# flagged_outliers=1 et les labels TESTSUBJECT/manquants sont exclus. On ne
# remplace jamais le label final par l'étiquette de la vidéo ou une heuristique.
# Cible : final_emotion_label (TARGET=emotion) ou valence auto-rapportée
# binarisée (TARGET=valence) : "high" si > 5, "low" si < 5 ; la note 5, milieu
# neutre de l'échelle 1-9, est exclue plutôt qu'attribuée arbitrairement.
def target_label(row: dict) -> str | None:
    if BINARY:
        v = pd.to_numeric(row.get(f"rating_{TARGET}"), errors="coerce")
        if pd.isna(v) or v == VALENCE_MIDPOINT:
            return None
        return "high" if v > VALENCE_MIDPOINT else "low"
    return str(row["final_emotion_label"]).strip().lower()


def index_labels(path: Path) -> dict:
    if not path.exists():
        return {}
    df = pd.read_csv(path, na_values=["TESTSUBJECT"], low_memory=False)
    required = {"participant_id", "day", "video", "start_marker",
                "final_emotion_label"} | ({f"rating_{TARGET}"} if BINARY else set())
    if not required.issubset(df.columns):
        print("[LABELS] colonnes obligatoires absentes")
        return {}
    unique = {}
    duplicates = set()
    for row in df.to_dict("records"):
        if pd.isna(row.get("final_emotion_label")) or pd.isna(row.get("start_marker")):
            continue
        flagged = pd.to_numeric(row.get("flagged_outliers", 0), errors="coerce")
        if pd.notna(flagged) and flagged == 1:
            continue
        try:
            key = (str(row["participant_id"]).strip(), normal_day(row["day"]),
                   int(float(row["start_marker"])),
                   str(row["video"]).strip().lower().split("/")[-1])
        except (ValueError, TypeError):
            continue
        if not key[1] or not key[3] or key[3] == "nan":
            continue
        # Tous les essais notés sont gardés avec leurs deux notes (table
        # rated_features.tsv : valence ET arousal évaluables sur les mêmes
        # lignes) ; label = cible courante, None si la note vaut 5 ou manque.
        info = {"label": target_label(row),
                **{f"rating_{d}": pd.to_numeric(row.get(f"rating_{d}"), errors="coerce")
                   for d in ("valence", "arousal")}}
        if info["label"] is None and all(pd.isna(info[f"rating_{d}"]) for d in ("valence", "arousal")):
            continue
        if key in unique:
            duplicates.add(key)
        else:
            unique[key] = info
    for key in duplicates:
        unique.pop(key, None)
    print(f"[LABELS] cible={TARGET} : {sum(v['label'] is not None for v in unique.values())} "
          f"étiquettes uniques fiables ({len(unique)} essais notés) ; "
          f"{len(duplicates)} clés ambiguës exclues")
    return unique


# Rôle : transformer les sessions emotion-video autorisées en exemples
# supervisés, en limitant mémoire et temps de calcul.
# Méthode : appariement STRICT (participant, jour, code de marqueur, vidéo),
# conversion session -> segment, lecture de 6 s par essai, extraction EEG et
# physiologie sans regarder l'étiquette. Maximum : 12 sujets x 18 essais par
# défaut; ces limites se changent via les variables HABS_MAX_*.
def participant_allowed(participant: str) -> bool:
    if SUBSET == "dev":
        return participant in DEV_PARTICIPANTS
    if SUBSET == "confirmation":
        return participant not in DEV_PARTICIPANTS
    return True


# Rôle : appliquer une fonction à une liste dans des processus parallèles (fork),
# résultats dans l'ORDRE de la liste : les tables obtenues sont identiques à
# celles d'une boucle séquentielle. Repli séquentiel si le fork est impossible.
def parallel_map(func, items: list, workers: int | None = None) -> list:
    workers = min(workers or permutation_workers(), len(items))
    if workers > 1:
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                return pool.map(func, items, chunksize=1)
        except (OSError, ValueError) as err:
            print(f"[PARALLELE] indisponible ({err}) : séquentiel", flush=True)
    return [func(x) for x in items]


# Une session emotion-video : caractéristiques de ses essais notés appariés.
def _featurize_recording(job: tuple) -> tuple[list[dict], float]:
    import pyedflib
    bdf, participant, matches = job
    rows, started = [], time.monotonic()
    try:
        with pyedflib.EdfReader(str(bdf)) as reader:
            layout = sensor_layout(bdf, reader)
            duration = float(reader.getFileDuration())
            for event, onset, info in matches:
                w = choose_window(onset, float(event.get("duration_s") or 0), duration)
                if w is None:
                    continue
                try:
                    feat = featurize_window(reader, layout, *w)
                    feat.update(late_physio(reader, layout, onset,
                                            float(event.get("duration_s") or 0), duration))
                    rows.append({"participant": participant, "recording": bdf.stem,
                                 "marker": int(event["marker_id"]),
                                 "video": event.get("media_file"), **info, **feat})
                except (ValueError, OSError) as exc:
                    print(f"  [SKIP essai] {bdf.name}: {exc}")
    except (OSError, ValueError, FileNotFoundError) as exc:
        print(f"  [SKIP session] {bdf.name}: {exc}")
    return rows, time.monotonic() - started


def collect_labeled(data_dir: Path, labels: dict, timing: dict | None = None) -> list[dict]:
    if not labels:
        return []
    jobs, used = [], []
    recordings = sorted(data_dir.glob(f"{SOURCE}/P*/P*_task-emotion-video_*.bdf"))
    for bdf in recordings:
        participant = bdf.parent.name
        if not participant_allowed(participant):
            continue
        if MAX_PARTICIPANTS and participant not in used and len(used) >= MAX_PARTICIPANTS:
            break
        day = normal_day(bdf.name.split("_day-")[-1].split("_")[0])
        events = session_events(bdf, "emotion-video")
        matches = []
        for event, onset in events:
            try:
                marker = int(event.get("marker_id"))
            except (ValueError, TypeError):
                continue
            video = str(event.get("media_file") or "").strip().lower().split("/")[-1]
            info = labels.get((participant, day, marker, video))
            if info is not None:
                matches.append((event, onset, info))
        if not matches:
            continue
        print(f"[TRAIN] {bdf.name} : {len(matches)} essais notés appariés")
        if participant not in used:
            used.append(participant)
        jobs.append((bdf, participant, matches[:MAX_TRIALS]))
    # Lecture des BDF en parallèle, une session par tâche, ordre conservé.
    print(f"[EXTRACTION] {len(jobs)} sessions, {len(used)} participants "
          f"({SUBSET}), {min(permutation_workers(), max(1, len(jobs)))} processus", flush=True)
    rows = []
    for (bdf, participant, _), (part, seconds) in zip(jobs, parallel_map(_featurize_recording, jobs)):
        rows += part
        if timing is not None:      # chronométrage (dimensionnement des jobs GPU)
            entry = timing.setdefault(participant, {"seconds": 0.0, "trials": 0, "recordings": 0})
            entry["seconds"] += seconds
            entry["trials"] += len(part)
            entry["recordings"] += 1
    return rows


# Rôle : séparer l'entraînement et l'évaluation par PARTICIPANT, jamais par
# essai aléatoire individuel.
# Méthode : tous les enregistrements d'un individu restent dans un seul côté
# du découpage. Le test est soit fixé (HABS_TEST_PARTICIPANTS), soit tiré par
# un RNG à graine fixe. Il faut >= 2 participants d'entraînement pour que la
# validation croisée leave-one-participant-out ait au moins deux plis.
def participant_split(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    people = sorted(set(str(r["participant"]) for r in rows))
    if TEST_PARTICIPANTS:
        held_out = set(TEST_PARTICIPANTS) & set(people)
        missing = sorted(set(TEST_PARTICIPANTS) - held_out)
        if missing:
            raise ValueError(f"Participants de test sans essai étiqueté : {missing}")
    else:
        if len(people) < 3:
            raise ValueError("Il faut >= 3 participants distincts (2 train + 1 test)")
        order = np.random.default_rng(SEED).permutation(people)
        held_out = set(order[:max(1, round(.25 * len(people)))])
    if len(set(people) - held_out) < 2:
        raise ValueError("Il faut >= 2 participants d'entraînement pour la validation croisée")
    train = np.asarray([i for i, r in enumerate(rows)
                        if str(r["participant"]) not in held_out], dtype=int)
    test = np.asarray([i for i, r in enumerate(rows)
                       if str(r["participant"]) in held_out], dtype=int)
    return train, test


# Rôle : validation croisée par participant où CHAQUE sujet est testé une fois
# (protocole des plis fixes de HABS sur DEAP).
# Méthode : participants mélangés avec la graine SEED, répartis en FOLDS plis
# de tailles égales à 1 près ; chaque pli sert une fois de test, les autres
# d'entraînement. Il faut >= 2 participants d'entraînement dans chaque pli.
def participant_folds(rows: list[dict], k: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    k = k or FOLDS
    people = sorted(set(str(r["participant"]) for r in rows))
    order = np.random.default_rng(SEED).permutation(people)
    splits = []
    for held in np.array_split(order, k):
        held = set(held)
        if len(set(people) - held) < 2 or not held:
            raise ValueError(f"{k} plis impossibles avec {len(people)} participants")
        splits.append((np.asarray([i for i, r in enumerate(rows)
                                   if str(r["participant"]) not in held], dtype=int),
                       np.asarray([i for i, r in enumerate(rows)
                                   if str(r["participant"]) in held], dtype=int)))
    return splits


# Rôle : entraîner une référence légère sans changer requirements.txt.
# Méthode : imputation des NaN PAR LA MÉDIANE D'ENTRAÎNEMENT, normalisation
# PAR LES SEULES STATISTIQUES DU TRAIN, régression ridge sur les labels one-hot
# et normalisation softmax des scores. Les scores ne sont PAS des probabilités
# calibrées. Aucun label de test ne sert à calculer ces transformations.
def feature_matrix(rows: list[dict], cols: list[str]) -> np.ndarray:
    x = np.asarray([[r.get(c, np.nan) for c in cols] for r in rows], float)
    x[~np.isfinite(x)] = np.nan
    return x


def ridge_scores(train_rows: list[dict], test_rows: list[dict],
                 cols: list[str], alpha: float = 8.0) -> tuple[np.ndarray, list[str]]:
    return ridge_arrays(feature_matrix(train_rows, cols), [r["label"] for r in train_rows],
                        feature_matrix(test_rows, cols), alpha)


# Même calcul sur des tableaux déjà construits : la validation croisée et les
# experts par capteur réutilisent une seule matrice par jeu de features.
def ridge_arrays(xtr: np.ndarray, labels_tr: list[str], xte: np.ndarray,
                 alpha: float = 8.0) -> tuple[np.ndarray, list[str]]:
    ztr, zte = ridge_prepare(xtr, xte)
    labels = sorted(set(labels_tr))
    return ridge_solve(ztr.T @ ridge_targets(labels_tr, labels), ridge_gram(ztr, alpha), zte), labels


# Partie du ridge INDÉPENDANTE des labels : imputation par la médiane du
# train, standardisation, écrêtage à ±5, colonne d'intercept. Chaque colonne
# est traitée seule : préparer une matrice puis en extraire des colonnes
# donne les mêmes valeurs que préparer directement ces colonnes.
def ridge_prepare(xtr: np.ndarray, xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = np.sum(np.isfinite(xtr), axis=0)
    # Pas de RuntimeWarning pour les colonnes totalement manquantes.
    median = np.asarray([np.median(xtr[np.isfinite(xtr[:, j]), j]) if count[j] else 0
                         for j in range(xtr.shape[1])])
    xtr = np.where(np.isfinite(xtr), xtr, median)
    xte = np.where(np.isfinite(xte), xte, median)
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    xtr = np.clip((xtr - mu) / sd, -5, 5)
    xte = np.clip((xte - mu) / sd, -5, 5)
    return (np.column_stack([np.ones(len(xtr)), xtr]),
            np.column_stack([np.ones(len(xte)), xte]))


# Ridge, intercept non pénalisé ; alpha choisi par validation croisée.
def ridge_gram(ztr: np.ndarray, alpha: float) -> np.ndarray:
    reg = np.eye(ztr.shape[1]) * alpha
    reg[0, 0] = 0.0
    return ztr.T @ ztr + reg


def ridge_targets(labels_tr: list[str], labels: list[str]) -> np.ndarray:
    return (np.asarray(labels_tr, dtype=object)[:, None] == np.asarray(labels, dtype=object)[None, :]
            ).astype(float)


# Partie qui DÉPEND des labels : xty = Zᵀ·Y (une colonne par classe), puis
# résolution du système et softmax des scores de test.
def ridge_solve(xty: np.ndarray, gram: np.ndarray, zte: np.ndarray) -> np.ndarray:
    scores = zte @ np.linalg.solve(gram, xty)
    scores -= scores.max(axis=1, keepdims=True)
    scores = np.exp(np.clip(scores, -50, 0))
    scores /= scores.sum(axis=1, keepdims=True)
    return scores


# ---------------------------------------------------------------------------
# Noyau NOESIS : port de hackathon_agent_lab/noesis_policy_agent/noesis_core.py
# Une relation (id, source, cible) est elle-même un nœud, donc attaquable.
# ---------------------------------------------------------------------------
STATE_LABELS = {(1, 0): "IN", (0, 1): "OUT", (0, 0): "UNDEC", (1, 1): "BOTH"}


# Rôle : encoder STRUCTURELLEMENT la valeur des prémisses (Définition 22).
# Méthode : chaque prémisse p est attaquée par completion:not:p ; si p est
# affirmée, completion:sigma:p attaque à son tour completion:not:p. Ainsi p
# finit IN si affirmée, OUT sinon, sans figer d'état à la main. Les prémisses
# doivent être des entités non attaquées (condition du Théorème 23).
def closed_completion(nodes, relations, premises, asserted):
    nodes, rels = set(nodes), list(relations)
    for rid, src, dst in rels:
        nodes.update((rid, src, dst))
    premises, asserted = set(premises), set(asserted)
    if not asserted <= premises or not premises <= nodes:
        raise ValueError("Les prémisses affirmées doivent être déclarées dans le graphe")
    if premises & ({r[0] for r in rels} | {r[2] for r in rels}):
        raise ValueError("Les prémisses doivent être des entités non attaquées")
    for p in sorted(premises):
        neg, attack, assertion, defence = (f"completion:{k}:{p}"
                                           for k in ("not", "alpha", "sigma", "beta"))
        nodes.update((neg, attack))
        rels.append((attack, neg, p))
        if p in asserted:
            nodes.update((assertion, defence))
            rels.append((defence, assertion, neg))
    return nodes, rels


# Rôle : calculer le plus petit point fixe booléen NOESIS depuis (0, 0).
# Méthode : eff(r) = I(source) ET I(r) ; dis(r) = O(source) OU O(r) ;
# Acc(t) = ET des attaques neutralisées (vide = 1) ; Rej(t) = OU des attaques
# efficaces ; I' = I OU Acc, O' = O OU Rej. Borne : 2*|nœuds|+1 itérations.
def solve_fixed_point(nodes, relations) -> tuple[dict, int, bool]:
    nodes = set(nodes)
    for rid, src, dst in relations:
        nodes.update((rid, src, dst))
    incoming = {n: [] for n in nodes}
    for rid, src, dst in relations:
        incoming[dst].append((rid, src))
    state = {n: (0, 0) for n in nodes}
    limit = 2 * len(nodes) + 1
    for step in range(1, limit + 1):
        new = {}
        for node, inc in incoming.items():
            acc = all(state[s][1] or state[r][1] for r, s in inc)
            rej = any(state[s][0] and state[r][0] for r, s in inc)
            i, o = state[node]
            new[node] = (int(i or acc), int(o or rej))
        if new == state:
            return new, step, True
        state = new
    return state, limit, False


# Rôle : appliquer le noyau à un graphe dont les faits sont des prémisses.
# Méthode : faits vrais = prémisses affirmées, faits faux = prémisses non
# affirmées, puis complétion close et point fixe. Les nœuds techniques
# completion:* sont retirés de la sortie pour garder une trace lisible.
def noesis_fixed_point(nodes: set[str], relations: list[tuple[str, str, str]],
                       facts: dict[str, bool]) -> dict:
    asserted = {k for k, v in facts.items() if v}
    graph_nodes, rels = closed_completion(set(nodes) | set(facts), relations,
                                          set(facts), asserted)
    states, iterations, reached = solve_fixed_point(graph_nodes, rels)
    return {"states": {n: STATE_LABELS[v] for n, v in sorted(states.items())
                       if not n.startswith("completion:")},
            "iterations": iterations, "fixed_point_reached": reached}


# ---------------------------------------------------------------------------
# Apprentissage de règles et d'exceptions : port de
# hackathon_agent_lab/noesis_policy_agent/rule_learning.py + knowledge.py
# ---------------------------------------------------------------------------

# Rôle : proposer les prédicats candidats d'une colonne numérique.
# Méthode (identique au lab) : <= 8 valeurs distinctes -> chaque valeur sauf
# la plus grande sert de seuil ; sinon les valeurs aux positions 25/50/75 %
# de la liste triée des valeurs distinctes. Chaque seuil donne "<=" et ">".
# Écart assumé : le lab trie avec key=str (ordre lexicographique, donc
# "10" < "9") ; ici le tri est numérique, ce qui est l'intention déclarée.
def candidate_predicates(table: np.ndarray, features: list[str]) -> list[tuple]:
    predicates = []
    for j, field in enumerate(features):
        unique = np.unique(table[np.isfinite(table[:, j]), j])
        if not len(unique):
            continue
        if len(unique) <= 8:
            thresholds = unique[:-1]
        else:
            positions = sorted({max(0, min(len(unique) - 2, round((len(unique) - 1) * q)))
                                for q in (.25, .5, .75)})
            thresholds = unique[positions]
        for t in thresholds:
            predicates += [(field, "lte", float(t)), (field, "gt", float(t))]
    return predicates


# Rôle : tester une condition ; une valeur absente (NaN) ne la satisfait
# jamais, comme un champ manquant dans le lab (monde clos).
def condition_holds(condition: dict, facts: dict) -> bool:
    value = float(facts.get(condition["field"], np.nan))
    if not np.isfinite(value):
        return False
    return value <= condition["value"] if condition["op"] == "lte" else value > condition["value"]


def logit(p: float) -> float:
    p = min(max(float(p), 1e-3), 1 - 1e-3)
    return float(np.log(p / (1 - p)))


# Rôle : énumérer, dans l'ordre exact du lab (taille 1, puis 2 en ordre
# lexicographique), les conjonctions dont au moins une classe atteint la
# précision minimale ; les autres ne produisent aucune candidate.
# Méthode : supports et comptes par classe de TOUTES les paires d'un coup par
# produit matriciel (P·Pᵀ et P·diag(y = k)·Pᵀ) au lieu d'une boucle sur ~20 000
# conjonctions. Le préfiltre est relâché de 1e-9 (sur-ensemble garanti), puis
# masque, support et comptes de chaque conjonction gardée sont recalculés
# EXACTEMENT comme avant : les candidates sont identiques. Taille >= 3 : boucle.
def _passing_combos(predicates: list[tuple], masks: list[np.ndarray], y_idx: np.ndarray,
                    n_classes: int, min_support: int, min_precision: float):
    if not predicates:
        return
    p = np.asarray(masks, float)                        # (prédicats, lignes)
    y = np.eye(n_classes)[y_idx]                        # (lignes, classes)
    fields = np.asarray([f for f, _, _ in predicates], dtype=object)
    loose = min_precision - 1e-9
    for size in range(1, RULE_MAX_CONDITIONS + 1):
        if size == 1:
            support, counts = p.sum(axis=1), p @ y
            keep = (support >= min_support) & (
                counts / np.maximum(support, 1)[:, None] >= loose).any(axis=1)
            combos = [(int(a),) for a in np.flatnonzero(keep)]
        elif size == 2:
            support = p @ p.T
            counts = np.stack([(p * y[:, k]) @ p.T for k in range(n_classes)], axis=-1)
            keep = (np.triu(np.ones(support.shape, bool), 1) & (fields[:, None] != fields[None, :])
                    & (support >= min_support)
                    & (counts / np.maximum(support, 1)[..., None] >= loose).any(axis=-1))
            combos = [(int(a), int(b)) for a, b in zip(*np.nonzero(keep))]
        else:
            combos = [c for c in itertools.combinations(range(len(predicates)), size)
                      if len({predicates[i][0] for i in c}) == size]
        for combo in combos:
            matched = np.logical_and.reduce([masks[i] for i in combo])
            n_match = int(matched.sum())
            if n_match < min_support:
                continue
            exact = np.bincount(y_idx[matched], minlength=n_classes)
            if (exact / n_match >= min_precision).any():
                yield combo, matched, n_match, exact


# Rôle : apprendre des règles conjonctives transparentes ET leurs exceptions.
# Méthode : on énumère les conjonctions de 1 à max_conditions prédicats sur
# des colonnes distinctes ; une règle "conditions -> classe" est candidate si
# support >= min_support et précision empirique >= min_precision. Par classe,
# on garde les max_per_class meilleures (support positif, précision, moins de
# conditions). Exception = priorité de spécificité : une règle de conclusion
# différente, dont les lignes couvertes forment un sous-ensemble STRICT de
# celles d'une règle plus générale, avec une précision au moins égale, gagne
# contre elle. Les classes d'une cible unique sont mutuellement exclusives.
# Les identifiants de colonnes (participant, vidéo, marqueur) sont exclus :
# le marqueur code l'émotion de la vidéo et créerait une fuite directe.
# Si subjects est fourni, chaque candidate doit en plus passer le filtre de
# stabilité inter-sujets (HABS v27.1, constantes STABILITY) : une règle qui
# ne décrit qu'un participant est rejetée avant le classement. Chaque règle
# reçoit aussi le poids empirique v27 : clip((logit(précision) - logit(prior))
# * sqrt(support / n), 0.05, 3), utilisé seulement par la lecture rule_score.
def learn_rules(rows: list[dict], features: list[str], target: str,
                line_numbers: list[int], min_support: int = RULE_MIN_SUPPORT,
                min_precision: float = RULE_MIN_PRECISION,
                subjects: list[str] | None = None) -> dict:
    table = np.asarray([[r.get(c, np.nan) for c in features] for r in rows], float)
    table[~np.isfinite(table)] = np.nan
    y = np.asarray([str(r[target]) for r in rows])
    classes = sorted(set(y))
    y_idx = np.searchsorted(classes, y)
    prior = np.bincount(y_idx, minlength=len(classes)) / len(y)
    if subjects is not None:
        names = sorted(set(subjects))
        s_idx = np.searchsorted(names, np.asarray(subjects))
        n_s = len(names)
        s_prior = np.zeros((n_s, len(classes)))
        np.add.at(s_prior, (s_idx, y_idx), 1)
        s_prior /= np.maximum(s_prior.sum(axis=1, keepdims=True), 1)
        need = min(n_s, max(STABILITY["min_subject_floor"],
                            int(np.ceil(STABILITY["min_subject_fraction"] * n_s))))
    rejects = 0
    predicates = candidate_predicates(table, features)
    column = {f: j for j, f in enumerate(features)}
    with np.errstate(invalid="ignore"):
        masks = [table[:, column[f]] <= t if op == "lte" else table[:, column[f]] > t
                 for f, op, t in predicates]
    candidates = []
    for combo, matched, support, counts in _passing_combos(predicates, masks, y_idx, len(classes),
                                                           min_support, min_precision):
        for k in np.flatnonzero(counts / support >= min_precision):
            positives = matched & (y_idx == k)
            stability = None
            if subjects is not None:
                sup_s = np.bincount(s_idx[matched], minlength=n_s)
                pos_s = np.bincount(s_idx[positives], minlength=n_s)
                hit = sup_s > 0
                better = pos_s[hit] / sup_s[hit] > s_prior[hit, k]
                loo_sup = support - sup_s          # sans chaque sujet du train
                loo_ok = (loo_sup >= min_support) & (
                    counts[k] - pos_s >= min_precision * loo_sup)
                stability = {"affected_subjects": int(hit.sum()), "required_subjects": need,
                             "improving_subjects": int(better.sum()),
                             "improving_fraction": round(float(better.mean()), 4),
                             "jackknife_valid_fraction": round(float(loo_ok.mean()), 4)}
                if not (hit.sum() >= need
                        and better.sum() >= min(STABILITY["min_improving_subjects"], n_s)
                        and better.mean() >= STABILITY["min_improving_fraction"]
                        and loo_ok.mean() >= STABILITY["min_jackknife_fraction"]):
                    rejects += 1
                    continue
            precision = float(counts[k] / support)
            weight = np.clip(max(0.0, logit(precision) - logit(prior[k]))
                             * np.sqrt(support / len(y)), .05, 3.0)
            conditions = [{"field": predicates[i][0], "op": predicates[i][1],
                           "value": predicates[i][2]} for i in combo]
            signature = repr((classes[k], sorted((c["field"], c["op"], repr(c["value"]))
                                                 for c in conditions)))
            candidates.append({
                "id": "R_" + hashlib.sha1(signature.encode()).hexdigest()[:10],
                "conditions": conditions, "conclusion": classes[k],
                "source": {"type": "labeled_features (cf. dataset.feature_table)",
                           "target_column": target,
                           "supporting_rows": [line_numbers[i] for i in np.flatnonzero(positives)],
                           "matched_rows": [line_numbers[i] for i in np.flatnonzero(matched)]},
                "quality": {"support": support, "positive_support": int(counts[k]),
                            "empirical_precision": round(precision, 6),
                            "weight": round(float(weight), 6)},
                **({"subject_stability": stability} if stability else {}),
                "_matched": matched})
    retained = []
    for conclusion in classes:
        group = [r for r in candidates if r["conclusion"] == conclusion]
        group.sort(key=lambda r: (r["quality"]["positive_support"],
                                  r["quality"]["empirical_precision"],
                                  -len(r["conditions"])), reverse=True)
        retained += group[:RULE_MAX_PER_CLASS]
    priorities = {}
    for strong in retained:
        for weak in retained:
            if strong["conclusion"] == weak["conclusion"]:
                continue
            s, w = strong["_matched"], weak["_matched"]
            strict_subset = s.any() and not (s & ~w).any() and s.sum() < w.sum()
            if strict_subset and (strong["quality"]["empirical_precision"]
                                  >= weak["quality"]["empirical_precision"]):
                pid = f"P_{strong['id']}_OVER_{weak['id']}"
                priorities[pid] = {"id": pid, "stronger": strong["id"], "weaker": weak["id"],
                                   "conditions": strong["conditions"],
                                   "source": {"type": "learned_specificity_heuristic"}}
    for rule in retained:
        rule.pop("_matched")
    return {"rules": retained, "priorities": list(priorities.values()),
            "conflict_groups": [classes] if len(classes) > 1 else [],
            "dataset": {"rows": len(rows), "features": features, "target_column": target,
                        "candidate_predicates": len(predicates),
                        "candidate_rules": len(candidates),
                        "subject_stability": STABILITY if subjects is not None else None,
                        "stability_rejects": rejects,
                        "min_support": min_support, "min_precision": min_precision,
                        "max_conditions": RULE_MAX_CONDITIONS,
                        "max_rules_per_class": RULE_MAX_PER_CLASS}}


# Rôle : décider d'un cas par le point fixe NOESIS sur les règles apprises.
# Méthode (port de build_argumentation_graph / reason_over_knowledge) :
# chaque règle est un argument arg:R attaqué par sa prémisse inapplicable:R,
# affirmée si ses conditions ne tiennent pas. Deux règles de conclusions
# différentes s'attaquent mutuellement. Une priorité applicable (ses
# conditions tiennent et ses deux règles s'appliquent) attaque l'ATTAQUE de
# la règle faible contre la forte. Complétion close, puis point fixe.
# Une seule conclusion acceptée -> SUPPORTED ; aucune -> UNDECIDED ;
# plusieurs -> INCONSISTENT. Les deux derniers cas valent abstention.
# Le graphe est restreint aux règles applicables et aux priorités entre
# elles : une règle inapplicable finit OUT (sa prémisse affirmée n'est jamais
# neutralisée) et ses attaques ne sont alors jamais efficaces. Résultat
# identique au graphe complet du lab (vérifié sur 12 bases apprises, avec et
# sans exceptions), 50 à 80 fois plus rapide : indispensable aux permutations.
# contaminated : croyance épistémique apprise (« cet essai ressemble à un
# mouvement de tête », etc.). Elle SAPE (undermining, cours de P. Moraitis,
# Amgoud-Dimopoulos-Moraitis KR'08) chaque règle pratique applicable dont une
# prémisse est une caractéristique EEG : attaque à sens unique, l'épistémique
# l'emporte toujours, et aucune règle pratique ne peut attaquer la croyance.
# sapped : identifiants d'arguments sapés nommément (ex. le vote d'un capteur
# jugé défaillant), par la même attaque épistémique à sens unique.
def reason_with_rules(knowledge: dict, facts: dict, contaminated: str | None = None,
                      sapped: set[str] | None = None) -> dict:
    applicable = {r["id"] for r in knowledge["rules"]
                  if all(condition_holds(c, facts) for c in r["conditions"])}
    rules = [r for r in knowledge["rules"] if r["id"] in applicable]
    prefs = [p for p in knowledge["priorities"]
             if {p["stronger"], p["weaker"]} <= applicable]
    nodes = {f"arg:{r['id']}" for r in rules}
    relations, premises, asserted = [], set(), set()
    for rule in rules:
        premise = f"inapplicable:{rule['id']}"
        nodes.add(premise)
        premises.add(premise)
        if rule["id"] not in applicable:
            asserted.add(premise)
        relations.append((f"applicability:{rule['id']}", premise, f"arg:{rule['id']}"))
    for i, left in enumerate(rules):
        for right in rules[i + 1:]:
            if left["conclusion"] != right["conclusion"]:
                for a, b in ((left, right), (right, left)):
                    relations.append((f"atk:{a['id']}->{b['id']}",
                                      f"arg:{a['id']}", f"arg:{b['id']}"))
    active = []
    for pref in prefs:
        premise = f"pref:{pref['id']}"
        nodes.add(premise)
        premises.add(premise)
        if (all(condition_holds(c, facts) for c in pref["conditions"])
                and {pref["stronger"], pref["weaker"]} <= applicable):
            asserted.add(premise)
            active.append(pref["id"])
        relations.append((f"meta:{pref['id']}", premise,
                          f"atk:{pref['weaker']}->{pref['stronger']}"))
    undermined = []
    if contaminated:
        belief = f"epistemic:{contaminated}"
        nodes.add(belief)
        premises.add(belief)
        asserted.add(belief)
        for rule in rules:
            if any(c["field"].startswith("eeg_") for c in rule["conditions"]):
                relations.append((f"undermine:{rule['id']}", belief, f"arg:{rule['id']}"))
                undermined.append(rule["id"])
    targets = [r["id"] for r in rules if sapped and r["id"] in sapped and r["id"] not in undermined]
    if targets:
        nodes.add("epistemic:invalid")
        premises.add("epistemic:invalid")
        asserted.add("epistemic:invalid")
        for rid in targets:
            relations.append((f"undermine:{rid}", "epistemic:invalid", f"arg:{rid}"))
            undermined.append(rid)
    nodes, relations = closed_completion(nodes, relations, premises, asserted)
    states, iterations, reached = solve_fixed_point(nodes, relations)
    traces = [{"rule_id": r["id"], "conclusion": r["conclusion"],
               "state": STATE_LABELS[states[f"arg:{r['id']}"]],
               "quality": r["quality"]}
              for r in rules if r["id"] in applicable]
    accepted = sorted({t["conclusion"] for t in traces if t["state"] == "IN"})
    status = ("SUPPORTED" if len(accepted) == 1 else
              "UNDECIDED" if not accepted else "INCONSISTENT")
    effective = [p for p in active if states[f"pref:{p}"][0] and states[f"meta:{p}"][0]]
    return {"status": status,
            "decision": accepted[0] if status == "SUPPORTED" else "ABSTAIN",
            "accepted_conclusions": accepted, "applicable_rules": traces,
            "applicable_priorities": active, "effective_priorities": effective,
            "epistemic_belief": contaminated, "undermined_rules": undermined,
            "fixed_point_reached": reached, "fixed_point_iterations": iterations}


# ---------------------------------------------------------------------------
# Priorités apprises À TRAVERS le point fixe : N. Mohammedi, « Reified
# Dual-Channel Semantics for Higher-Order Nonmonotonic Reasoning: Fixed
# Points, Trainability, and Limits » (arXiv v6), §7.2 et Proposition 6 ;
# port numpy de noesis_policy_agent/priority_learning.py (sans PyTorch).
# ---------------------------------------------------------------------------

# Rôle : transformer les conflits du train en cas d'apprentissage.
# Méthode : pour chaque essai d'entraînement, règles applicables ; on garde
# les essais où au moins deux conclusions différentes s'affrontent. Cible :
# (I, O) = (1, 0) pour une règle qui conclut le bon label, (0, 1) sinon.
# Les règles inapplicables sont exactement OUT quel que soit θ (leur prémisse
# d'inapplicabilité gagne et leurs attaques ne sont jamais efficaces) : les
# omettre ne change ni la perte ni le gradient.
def conflict_cases(knowledge: dict, rows: list[dict]) -> list[tuple[list[int], list[float]]]:
    rules = knowledge["rules"]
    cases = []
    for row in rows:
        app = [i for i, r in enumerate(rules)
               if all(condition_holds(c, row) for c in r["conditions"])]
        if len({rules[i]["conclusion"] for i in app}) >= 2:
            cases.append((app, [float(rules[i]["conclusion"] == row["label"]) for i in app]))
    return cases


# Rôle : empaqueter des cas de tailles différentes pour un calcul vectorisé.
# Les cas identiques (mêmes règles applicables, mêmes cibles) sont regroupés
# avec un poids égal à leur nombre : perte et gradient strictement identiques,
# calcul beaucoup plus court (4 capteurs -> au plus 3^4 x 2 configurations).
def _pack(cases: list, conclusions: list[str]) -> dict:
    counts = Counter((tuple(app), tuple(target)) for app, target in cases)
    unique = list(counts)
    k = max(len(app) for app, _ in unique)
    R = np.zeros((len(unique), k), int)
    M = np.zeros((len(unique), k), bool)
    T = np.zeros((len(unique), k))
    for c, (app, target) in enumerate(unique):
        R[c, :len(app)], M[c, :len(app)], T[c, :len(app)] = app, True, target
    concl = np.asarray(conclusions, dtype=object)[R]
    A = M[:, :, None] & M[:, None, :] & (concl[:, :, None] != concl[:, None, :])
    return {"R": R, "M": M, "T": T, "A": A,
            "w": np.asarray([counts[u] for u in unique], float)}


def _exclusive_prod(x: np.ndarray) -> np.ndarray:
    """Produit sur l'axe 1 de tous les éléments sauf celui de la position."""
    before = np.ones_like(x)
    np.cumprod(x[:, :-1], axis=1, out=before[:, 1:])
    after = np.ones_like(x)
    after[:, :-1] = np.cumprod(x[:, :0:-1], axis=1)[:, ::-1]
    return before * after


# Rôle : dynamique U2 amortie et clampée, avec gradient exact (article §6.3, §7.2).
# Méthode : la relation r_ij : A_i -> A_j a pour prior clampé (w_ij, 1 - w_ij),
# w_ij = σ(β(θ_i - θ_j)) ; eff = I_s·I_r, dis = 1 - (1 - O_s)(1 - O_r)
# = 1 - (1 - O_i) w_ij ; Acc = Π dis, Rej = 1 - Π(1 - eff) ; x <- (1-λ)x + λG(x)
# depuis ⊥ pendant K pas. Perte : erreur quadratique sur les deux canaux des
# règles applicables. Gradient en mode inverse écrit à la main à travers les
# K pas déroulés (vérifié par différences finies dans --self-test).
def _u2_loss_grad(theta: np.ndarray, rho: float, pack: dict, steps: int,
                  damping: float, grad: bool = True):
    beta = float(np.log1p(np.exp(rho)))
    th = theta[pack["R"]]
    W = 1 / (1 + np.exp(-beta * (th[:, :, None] - th[:, None, :])))
    A, M, T = pack["A"], pack["M"], pack["T"]
    # W nul hors des attaques : eff = 0 et dis = 1 exactement là, comme le
    # np.where d'origine ; les valeurs du passage avant sont gardées pour le
    # passage arrière au lieu d'être recalculées (mêmes nombres, au bit près).
    Af = A.astype(float)
    Wa = W * Af
    I = np.zeros(M.shape)
    O = np.zeros(M.shape)
    history = []
    for _ in range(steps):
        not_eff = 1 - I[:, :, None] * Wa
        dis = 1 - (1 - O[:, :, None]) * Wa
        history.append((I, O, not_eff, dis))
        I = (1 - damping) * I + damping * dis.prod(axis=1)
        O = (1 - damping) * O + damping * (1 - not_eff.prod(axis=1))
    Mw = M * pack.get("w", np.ones(len(M)))[:, None]          # poids des cas regroupés
    n = 2 * Mw.sum()
    loss = float((((I - T) ** 2 + (O - (1 - T)) ** 2) * Mw).sum() / n)
    if not grad:
        return loss, I, O
    gI, gO = 2 * (I - T) * Mw / n, 2 * (O - (1 - T)) * Mw / n
    gW = np.zeros(W.shape)
    for I_t, O_t, not_eff, dis in reversed(history):
        gdis = damping * gI[:, None, :] * _exclusive_prod(dis) * Af
        geff = damping * gO[:, None, :] * _exclusive_prod(not_eff) * Af
        gI = (1 - damping) * gI + (geff * W).sum(axis=2)
        gO = (1 - damping) * gO + (gdis * W).sum(axis=2)
        gW += geff * I_t[:, :, None] - gdis * (1 - O_t[:, :, None])
    gz = gW * W * (1 - W)
    gtheta = np.zeros_like(theta)
    np.add.at(gtheta, pack["R"][M], (beta * (gz.sum(axis=2) - gz.sum(axis=1)))[M])
    gbeta = float((gz * (th[:, :, None] - th[:, None, :])).sum())
    return loss, gtheta, gbeta / (1 + np.exp(-rho))


# Rôle : apprendre θ (un score par règle) et β par descente de gradient à
# travers le point fixe, réglages du lab : Adam, pas 0,05, 200 époques, K = 60,
# λ = 0,5, θ ~ N(0, 0,1²), β = softplus(1). θ est recentré après chaque pas
# (jauge de l'article : seules les N - 1 différences sont identifiables).
# Référence obligatoire de l'article : Bradley-Terry (une utilité par règle,
# log σ(φ_gagnant - φ_perdant)) entraîné sur les MÊMES paires, mêmes réglages.
def train_priorities(knowledge: dict, rows: list[dict]) -> dict:
    rules = knowledge["rules"]
    cases = conflict_cases(knowledge, rows)
    rng = np.random.default_rng(SEED)
    out = {"conflict_cases": len(cases), "theta": np.zeros(len(rules)), "beta": 1.0,
           "bt_theta": np.zeros(len(rules)), "trained": False}
    if not cases or not rules:
        return out
    pack = _pack(cases, [r["conclusion"] for r in rules])
    pairs = [(app[i], app[j]) for app, t in cases for i in range(len(app))
             for j in range(len(app)) if t[i] == 1 and t[j] == 0
             and rules[app[i]]["conclusion"] != rules[app[j]]["conclusion"]]

    def adam(params, grads, state, t, lr=PRIORITY_LR, b1=.9, b2=.999):
        for key in params:
            state[key + "m"] = b1 * state.get(key + "m", 0) + (1 - b1) * grads[key]
            state[key + "v"] = b2 * state.get(key + "v", 0) + (1 - b2) * grads[key] ** 2
            m_hat = state[key + "m"] / (1 - b1 ** t)
            v_hat = state[key + "v"] / (1 - b2 ** t)
            params[key] = params[key] - lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    params, state = {"theta": rng.normal(0, .1, len(rules)), "rho": 1.0}, {}
    first = None
    for t in range(1, PRIORITY_EPOCHS + 1):
        loss, gth, grho = _u2_loss_grad(params["theta"], params["rho"], pack,
                                        PRIORITY_STEPS, PRIORITY_DAMPING)
        first = loss if first is None else first
        adam(params, {"theta": gth, "rho": grho}, state, t)
        params["theta"] = params["theta"] - params["theta"].mean()
    loss, I, O = _u2_loss_grad(params["theta"], params["rho"], pack,
                               PRIORITY_STEPS, PRIORITY_DAMPING, grad=False)
    exact = (((I >= .5) == (pack["T"] == 1)) & ((O >= .5) == (pack["T"] == 0)) | ~pack["M"]).all(axis=1)
    exact = float((exact * pack["w"]).sum() / pack["w"].sum())       # part des cas d'origine
    bt, bt_state = {"theta": rng.normal(0, .1, len(rules))}, {}
    win = np.asarray([p[0] for p in pairs], int)
    lose = np.asarray([p[1] for p in pairs], int)
    for t in range(1, PRIORITY_EPOCHS + 1):
        if not len(win):
            break
        s = 1 / (1 + np.exp(-(bt["theta"][win] - bt["theta"][lose])))
        g = np.zeros(len(rules))
        np.add.at(g, win, -(1 - s) / len(win))
        np.add.at(g, lose, (1 - s) / len(win))
        adam(bt, {"theta": g}, bt_state, t)
        bt["theta"] = bt["theta"] - bt["theta"].mean()
    order = [r for r in range(len(rules)) if r in set(pack["R"][pack["M"]])]
    agree = (float(np.corrcoef(rankdata(params["theta"][order]), rankdata(bt["theta"][order]))[0, 1])
             if len(order) > 2 else None)
    return {"conflict_cases": len(cases), "pairs": len(pairs), "trained": True,
            "theta": params["theta"], "beta": float(np.log1p(np.exp(params["rho"]))),
            "bt_theta": bt["theta"], "loss_initial": round(first, 6), "loss_final": round(loss, 6),
            "train_exact_match": round(exact, 4), "distinct_cases": int(len(pack["w"])),
            "u2_vs_bt_rank_correlation": None if agree is None or not np.isfinite(agree) else round(agree, 4)}


# Rôle : décider un essai avec les priorités apprises (U2) ou Bradley-Terry.
# Méthode U2 : même dynamique que l'entraînement sur les règles applicables ;
# une conclusion est acceptée si une de ses règles finit I >= 0,5 et O < 0,5
# (lecture par seuil de l'article, Corollaire 32). Score HIGH continu tiré du
# canal I : (max I_high + 1 - max I_low) / 2. Méthode BT : la règle applicable
# de plus grande utilité gagne (arg max φ, comme la référence de l'article).
def decide_with_priorities(knowledge: dict, learned: dict, facts: dict) -> dict:
    rules = knowledge["rules"]
    app = [i for i, r in enumerate(rules) if all(condition_holds(c, facts) for c in r["conditions"])]
    concl = [rules[i]["conclusion"] for i in app]
    result = {}
    if len(set(concl)) >= 2:
        # Même ensemble de règles applicables -> même point fixe : mis en cache.
        cache = learned.setdefault("_cache", {})
        if tuple(app) not in cache:
            pack = _pack([(app, [0.0] * len(app))], [r["conclusion"] for r in rules])
            rho = float(np.log(np.expm1(max(learned["beta"], 1e-6))))
            _, I, O = _u2_loss_grad(learned["theta"], rho, pack, PRIORITY_STEPS,
                                    PRIORITY_DAMPING, grad=False)
            cache[tuple(app)] = (I[0, :len(app)], O[0, :len(app)])
        I, O = cache[tuple(app)]
    else:
        I, O = np.ones(len(app)), np.zeros(len(app))
    accepted = sorted({c for c, i, o in zip(concl, I, O) if i >= .5 and o < .5})
    status = "SUPPORTED" if len(accepted) == 1 else "UNDECIDED" if not accepted else "INCONSISTENT"
    best = lambda label: max([i for c, i in zip(concl, I) if c == label], default=0.0)
    result["u2"] = {"status": status, "decision": accepted[0] if status == "SUPPORTED" else "ABSTAIN",
                    "accepted_conclusions": accepted, "score_high": (best("high") + 1 - best("low")) / 2,
                    "applicable_rules": [{"rule_id": rules[i]["id"], "conclusion": c,
                                          "I": round(float(x), 4), "O": round(float(o), 4)}
                                         for i, c, x, o in zip(app, concl, I, O)]}
    if app:
        top = max(app, key=lambda i: learned["bt_theta"][i])
        util = lambda label: max([learned["bt_theta"][i] for i in app if rules[i]["conclusion"] == label],
                                 default=-6.0)
        result["bt"] = {"status": "SUPPORTED", "decision": rules[top]["conclusion"],
                        "score_high": float(1 / (1 + np.exp(-(util("high") - util("low"))))),
                        "applicable_rules": [{"rule_id": rules[i]["id"], "conclusion": rules[i]["conclusion"],
                                              "utility": round(float(learned["bt_theta"][i]), 4)} for i in app]}
    else:
        result["bt"] = {"status": "UNDECIDED", "decision": "ABSTAIN", "score_high": .5,
                        "applicable_rules": []}
    return result


# ---------------------------------------------------------------------------
# Arguments épistémiques APPRIS sur la tâche artefact du dataset (actions
# demandées : repos, yeux, tête, mâchoire/déglutition) au lieu de seuils fixés.
# ---------------------------------------------------------------------------

# Rôle : regrouper les 11 consignes de la tâche artefact en 4 classes.
def artefact_category(text: str) -> str | None:
    t = str(text or "").lower()
    if "repos" in t:
        return "rest"
    if "cligner" in t or "yeux" in t:       # avant "tete" : « sans bouger la tete, deplacer les yeux »
        return "ocular"
    if "tete" in t:
        return "head"
    if "machoire" in t or "deglutir" in t:
        return "muscle"
    return None


# Rôle : extraire les fenêtres de la tâche artefact des participants étudiés.
# Méthode : mêmes fenêtres (6 s, 1 s après le début de la consigne) et mêmes
# caractéristiques que les essais émotionnels ; étiquette = classe d'artefact
# de la consigne. Aucun label émotionnel n'est lu ici.
def _featurize_artefact_session(job: tuple) -> list[dict]:
    import pyedflib
    bdf, task = job
    rows = []
    try:
        with pyedflib.EdfReader(str(bdf)) as reader:
            layout = sensor_layout(bdf, reader)
            duration = float(reader.getFileDuration())
            for event, onset in session_events(bdf, task):
                label = artefact_category(event.get("instruction_text"))
                w = choose_window(onset, float(event.get("duration_s") or 0), duration)
                if label is None or w is None:
                    continue
                try:
                    rows.append({"participant": bdf.parent.name, "recording": bdf.stem,
                                 "instruction": event.get("instruction_text", ""),
                                 "label": label, "onset_s": round(w[0], 3),
                                 **featurize_window(reader, layout, *w)})
                except (ValueError, OSError):
                    continue
    except (OSError, ValueError) as exc:
        print(f"  [SKIP artefact] {bdf.name}: {exc}")
    return rows


def collect_artefacts(data_dir: Path, participants: set[str]) -> list[dict]:
    # La tâche artefact ne contient qu'environ une fenêtre de repos par session ;
    # les consignes « repos calme… » de la tâche resting-state complètent cette
    # classe (yeux ouverts, fermés, sans clignements). Sessions lues en
    # parallèle, ordre conservé.
    paths = [(bdf, task) for task in ("artefact", "resting-state")
             for bdf in sorted(data_dir.glob(f"{SOURCE}/P*/P*_task-{task}_*.bdf"))
             if bdf.parent.name in participants]
    rows = [r for part in parallel_map(_featurize_artefact_session, paths) for r in part]
    print(f"[ARTEFACTS] {len(rows)} fenêtres, classes {dict(Counter(r['label'] for r in rows))}")
    return rows


# Rôle : croyance épistémique d'un essai d'après les règles d'artefact apprises.
def epistemic_belief(knowledge: dict | None, facts: dict) -> str | None:
    if not knowledge or not knowledge["rules"]:
        return None
    verdict = reason_with_rules(knowledge, facts)
    return verdict["decision"] if verdict["status"] == "SUPPORTED" and verdict["decision"] != "rest" else None


# Rôle : faire fonctionner le moteur NOESIS même avec le seul sample HABS,
# qui ne contient aucune étiquette d'émotion ni BDF emotion-video.
# Méthode : les métriques EEG produisent trois constats (amplitudes anormales,
# canaux plats, forte énergie haute fréquence). Chaque constat attaque le
# nœud "signal_usable". Le constat "signal_clean" permet des méta-attaques
# contre les attaques de qualité lorsqu'elles ne sont pas fondées. Les états
# IN/OUT/BOTH/UNDEC proviennent du point fixe et sont enregistrés avec les
# règles actives. Ce diagnostic est UNE HEURISTIQUE DE TRI, non une vérité
# physiologique ni une étiquette d'émotion.
def reason_signal_quality(example: dict) -> dict:
    p2p = float(example.get("eeg_bad_channel_fraction", np.nan))
    flat = float(example.get("eeg_flat_channel_fraction", np.nan))
    muscle = float(example.get("eeg_muscle_index", np.nan))
    finite = bool(np.isfinite([p2p, flat, muscle]).all())
    facts = {
        "abnormal_amplitude": not finite or p2p > .30,
        "flat_electrodes": not finite or flat > .25,
        "muscle_contamination": not finite or muscle > MUSCLE_THRESHOLD,
        "signal_clean": (finite and p2p <= .30 and flat <= .25
                         and muscle <= MUSCLE_THRESHOLD),
    }
    relation = [
        ("attack_amplitude", "abnormal_amplitude", "signal_usable"),
        ("attack_flat", "flat_electrodes", "signal_usable"),
        ("attack_hf", "muscle_contamination", "signal_usable"),
        ("meta_amplitude", "signal_clean", "attack_amplitude"),
        ("meta_flat", "signal_clean", "attack_flat"),
        ("meta_hf", "signal_clean", "attack_hf"),
    ]
    solved = noesis_fixed_point({"signal_usable"}, relation, facts)
    verdict = solved["states"]["signal_usable"]
    return {
        "assessment": "QUALITY_OK" if verdict == "IN" else "QUALITY_REVIEW",
        "logical_status": verdict,
        "facts": facts,
        "logic": solved,
        "edges": [{"node": rid, "source": src, "target": dst}
                  for rid, src, dst in relation],
    }


# Rôle : construire un graphe reifié retraçant pourquoi une prédiction ridge
# multimodale est acceptée ou refusée (porte qualité).
# Méthode : deux faits, (i) anomalie EEG (seuils absolus sur valeurs brutes),
# (ii) score sous le seuil de confiance APPRIS EN VALIDATION (select_threshold,
# idée V30.2 ; plus aucun seuil de score fixé à la main). Une preuve d'artefact
# attaque la décision, une méta-attaque issue du signal propre neutralise
# l'ARÊTE de qualité ; un score confiant attaque l'alternative. On accepte si
# le candidat est IN et l'alternative OUT au point fixe, sinon on s'abstient.
def reason_prediction(scores: np.ndarray, labels: list[str], example: dict,
                      threshold: float) -> dict:
    ranking = np.argsort(scores)[::-1]
    first = int(ranking[0])
    second = int(ranking[1]) if len(ranking) > 1 else None
    top = str(labels[first])
    alternative = str(labels[second]) if second is not None else "none"
    score = float(scores[first])
    margin = score - (float(scores[second]) if second is not None else 0)
    bad_fraction = float(example.get("eeg_bad_channel_fraction", 1.0))
    flat_fraction = float(example.get("eeg_flat_channel_fraction", 1.0))
    muscle = float(example.get("eeg_muscle_index", 1.0))
    bad_quality = (not all(np.isfinite((bad_fraction, flat_fraction, muscle)))
                   or bad_fraction > .30 or flat_fraction > .25
                   or muscle > MUSCLE_THRESHOLD)
    weak = score < threshold
    facts = {"poor_eeg_quality": bad_quality, "clean_eeg_quality": not bad_quality,
             "weak_model_score": weak, "confident_model_score": not weak}
    top_node, alt_node = "candidate_top", "candidate_alternative"
    relation = [
        ("attack_quality_top", "poor_eeg_quality", top_node),
        ("attack_score_top", "weak_model_score", top_node),
        ("attack_confident_alt", "confident_model_score", alt_node),
        # Exception de second ordre : l'attaque est elle-même un nœud.
        ("meta_quality_top", "clean_eeg_quality", "attack_quality_top"),
    ]
    graph = noesis_fixed_point({top_node, alt_node}, relation, facts)
    accepted = (graph["fixed_point_reached"] and graph["states"][top_node] == "IN"
                and graph["states"][alt_node] == "OUT")
    return {"raw_prediction": top, "alternative": alternative,
            "score_uncalibrated": round(score, 5),
            "margin": round(margin, 5),
            "threshold_from_validation": round(float(threshold), 6),
            "final_decision": top if accepted else "ABSTAIN",
            "why": ("ACCEPTED" if accepted else
                    "POOR_QUALITY" if bad_quality else
                    "LOW_SCORE" if weak else "LOGICAL_CONFLICT"),
            "logic": graph, "facts": facts,
            "edges": [{"node": rid, "source": src, "target": dst}
                      for rid, src, dst in relation]}


# Rôle : fixer le seuil de confiance de la porte qualité SANS voir le test.
# Méthode (idée V30.2) : prédictions hors-pli de la validation croisée par
# participant du train ; parmi les seuils qui gardent au moins min_coverage
# des essais, celui de meilleure accuracy de validation (à égalité, la plus
# grande couverture). Si aucun seuil n'est admissible : 1.0, abstention totale.
def select_threshold(conf: np.ndarray, correct: np.ndarray,
                     min_coverage: float = GATE_MIN_COVERAGE) -> dict:
    best = None
    for t in np.unique(conf):
        mask = conf >= t
        coverage = float(mask.mean())
        if coverage < min_coverage:
            continue
        key = (float(correct[mask].mean()), coverage)
        if best is None or key > best[0]:
            best = (key, float(t))
    if best is None:
        return {"threshold": 1.0, "validation_accuracy": None,
                "validation_coverage": 0.0, "min_coverage": min_coverage}
    (acc, coverage), t = best
    return {"threshold": t, "validation_accuracy": round(acc, 4),
            "validation_coverage": round(coverage, 4), "min_coverage": min_coverage}


# Rôle : comparateur équitable de toute abstention (idée V30.2).
# Méthode : pour une couverture donnée (k essais décidés), on prend les k
# essais où le ridge multimodal est le plus confiant et on renvoie s'il a
# raison sur chacun. Une abstention n'apporte quelque chose que si elle bat
# CE comparateur, pas seulement l'accuracy totale.
def confidence_at_coverage(conf: np.ndarray, correct: np.ndarray, k: int) -> list[bool]:
    order = np.argsort(-conf, kind="stable")[:k]
    return [bool(correct[i]) for i in order]


# Rôle : compter les classifications correctes, sans exclure les erreurs.
def accuracy(preds, truth) -> float:
    return round(float(np.mean(np.asarray(preds) == np.asarray(truth))), 4)


# Rôle : ROC-AUC binaire sans dépendance supplémentaire.
# Méthode : statistique de Mann-Whitney sur rangs moyens (ex aequo comptés
# pour moitié) ; 0,5 si une seule classe est présente (convention HABS v27).
def auc_score(positive, score) -> float:
    positive = np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return 0.5
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# Rôle : métriques par sujet du protocole HABS (v24.3) pour la valence.
# Méthode : par participant de test, AUC du score HIGH et balanced accuracy
# au point de fonctionnement « prior du train » : rang centile intra-sujet
# (ex aequo moyennés), HIGH si centile > 1 - p_train, p_train étant la
# prévalence moyenne de HIGH chez les sujets d'entraînement. Aucun seuil
# n'est ajusté sur le test ; on rapporte la MOYENNE sur les sujets.
def subject_metrics(test: list[dict], score: np.ndarray, p_train: float) -> dict:
    people = np.asarray([r["participant"] for r in test])
    truth = np.asarray([r["label"] == "high" for r in test])
    per = {}
    for person in sorted(set(people)):
        ix = people == person
        pred = (rankdata(score[ix]) - .5) / ix.sum() > 1 - p_train
        recalls = [float(np.mean(pred[truth[ix] == c] == c)) for c in (True, False)
                   if np.any(truth[ix] == c)]
        per[person] = {"auc": round(auc_score(truth[ix], score[ix]), 4),
                       "ba": round(float(np.mean(recalls)), 4), "trials": int(ix.sum())}
    return {"mean_subject_auc": round(float(np.mean([v["auc"] for v in per.values()])), 4),
            "mean_subject_ba": round(float(np.mean([v["ba"] for v in per.values()])), 4),
            "per_subject": per}


# Rôle : convertir le verdict NOESIS en score continu (lecture empirique v27).
# Méthode : logit du prior HIGH du train + somme signée des poids des règles
# applicables restées IN ; aucune règle IN -> score = prior. NOESIS décide
# quelles règles survivent, les poids statistiques restent hors de NOESIS.
def rule_score(ruled: dict, prior_high: float) -> float:
    evidence = logit(prior_high) + sum(
        (1.0 if t["conclusion"] == "high" else -1.0) * t["quality"]["weight"]
        for t in ruled["applicable_rules"] if t["state"] == "IN")
    return float(1 / (1 + np.exp(-np.clip(evidence, -30, 30))))


# Rôle : choisir la régularisation ridge SANS jamais regarder le test.
# Méthode : leave-one-participant-out sur les seuls participants du train.
# Pour chaque pli et chaque alpha, on entraîne sur les autres participants et
# on mesure l'accuracy sur le participant retiré, à côté du classifieur
# majoritaire du pli. On retient l'alpha de meilleure moyenne ; à égalité, le
# plus régularisé. Chaque jeu de MODEL_SETS (EEG, multimodal, chaque capteur,
# ablations) a son alpha. Les prédictions HORS-PLI de l'alpha retenu sont
# gardées (clé "_oof", non écrite dans metrics.json) : elles fixent le seuil de
# la porte qualité et entraînent l'arbitrage entre capteurs sans optimisme.
# cache : dictionnaire propre à UN pli externe (mêmes essais, mêmes features ;
# seuls les labels changent d'une permutation à l'autre). Il garde ce qui ne
# dépend pas des labels : matrices préparées de chaque sous-pli et matrices
# de Gram de chaque (jeu de features, alpha). Ne reste à refaire que Zᵀ·Y et
# la résolution des petits systèmes, d'où les permutations bien plus rapides.
# H3c (RETENUE pour la théorie experte arousal, jeu de développement) : lecture CONTINUE d'une base de règles, pour que les
# essais sans décision ne soient plus tous ex aequo (AUC). Activation douce de
# chaque condition σ(marge / τ), marge = distance signée au seuil en écarts
# robustes, τ = 0,25 fixé a priori ; score = Σ poids x (+1 high, -1 low) x
# activation, ramené dans [0, 1] par σ. Lecture seulement : les décisions et
# leur justification restent celles du point fixe NOESIS.
SOFT_TAU = 0.25


def soft_rule_score(knowledge: dict, facts: dict, tau: float = SOFT_TAU) -> float:
    total = 0.0
    for rule in knowledge["rules"]:
        act = 1.0
        for c in rule["conditions"]:
            x = float(facts.get(c["field"], np.nan))
            if not np.isfinite(x):
                act = 0.0
                break
            margin = x - c["value"] if c["op"] == "gt" else c["value"] - x
            act *= float(1 / (1 + np.exp(-np.clip(margin / tau, -50, 50))))
        total += (1.0 if rule["conclusion"] == "high" else -1.0) * rule["quality"].get("weight", 1.0) * act
    return float(1 / (1 + np.exp(-total)))



def cross_validate(train: list[dict], verbose: bool = True, cache: dict | None = None) -> dict:
    labels_all = [r["label"] for r in train]
    people = np.asarray([r["participant"] for r in train])
    prep = (cache or {}).get("cv")
    if prep is None or not np.array_equal(prep["people"], people):
        union = list(dict.fromkeys(c for cols in MODEL_SETS.values() for c in cols))
        pos = {c: j + 1 for j, c in enumerate(union)}          # 0 = intercept
        cols = {name: [0] + [pos[c] for c in feats] for name, feats in MODEL_SETS.items()}
        x = feature_matrix(train, union)
        prep = {"people": people, "persons": []}
        for person in sorted(set(people)):
            fit, val = np.flatnonzero(people != person), np.flatnonzero(people == person)
            zfit, zval = ridge_prepare(x[fit], x[val])
            prep["persons"].append({
                "person": person, "fit": fit, "val": val, "zfit": zfit,
                "sets": {name: (c, zval[:, c], {a: ridge_gram(zfit[:, c], a) for a in RIDGE_ALPHAS})
                         for name, c in cols.items()}})
        if cache is not None:
            cache["cv"] = prep
    folds = []
    oof = {name: {a: [None] * len(train) for a in RIDGE_ALPHAS} for name in MODEL_SETS}
    for sub in prep["persons"]:
        person, fit, val = sub["person"], sub["fit"], sub["val"]
        truth = [labels_all[i] for i in val]
        fit_labels = [labels_all[i] for i in fit]
        majority = Counter(fit_labels).most_common(1)[0][0]
        fold = {"held_out": person, "fit_trials": len(fit), "val_trials": len(val),
                "majority_baseline": accuracy([majority] * len(val), truth)}
        labels = sorted(set(fit_labels))
        xty = sub["zfit"].T @ ridge_targets(fit_labels, labels)
        high = labels.index("high") if "high" in labels else None
        for name, (c, zval, grams) in sub["sets"].items():
            fold[name] = {}
            for alpha in RIDGE_ALPHAS:
                scores = ridge_solve(xty[c], grams[alpha], zval)
                pred = [labels[i] for i in np.argmax(scores, axis=1)]
                fold[name][str(alpha)] = accuracy(pred, truth)
                conf = scores.max(axis=1)
                p_high = scores[:, high] if high is not None else np.full(len(val), np.nan)
                for j, i in enumerate(val):
                    oof[name][alpha][i] = (pred[j], float(conf[j]), float(p_high[j]))
        folds.append(fold)
        if verbose:
            print(f"[CV] pli {person} : majorité {fold['majority_baseline']}, "
                  f"EEG {fold['eeg']}, multimodal {fold['multi']}")
    mean = {name: {str(a): round(float(np.mean([f[name][str(a)] for f in folds])), 4)
                   for a in RIDGE_ALPHAS} for name in MODEL_SETS}
    selected = {name: max(RIDGE_ALPHAS, key=lambda a: (mean[name][str(a)], a))
                for name in MODEL_SETS}
    best = {name: oof[name][selected[name]] for name in MODEL_SETS}
    conf = np.asarray([o[1] for o in best["multi"]])
    correct = np.asarray([o[0] == t for o, t in zip(best["multi"], labels_all)])
    return {"scheme": "leave-one-participant-out sur le train uniquement",
            "folds": folds, "mean_accuracy": mean,
            "mean_majority_baseline": round(float(np.mean(
                [f["majority_baseline"] for f in folds])), 4),
            "selected_alpha": selected,
            "quality_gate_threshold": select_threshold(conf, correct),
            "_oof": best}


# Rôle : retirer ce qui distingue un participant d'un autre (rythme cardiaque
# de base, conductance, amplitude EEG liée aux impédances...) pour que modèles
# et règles décrivent un écart à SA PROPRE référence, pas l'identité du sujet.
# Méthode (calibration robuste de HABS v27) : (x - médiane) / (1,4826 * MAD)
# sur tous les essais d'un même participant ; si la MAD est nulle, écart-type ;
# constante -> 0, absente -> NaN. Les labels ne sont jamais utilisés, mais les
# caractéristiques du participant de test le sont : calibration transductive
# sans label, qui suppose plusieurs essais d'un sujet avant de décider.
# reference : lignes dont on tire médiane/MAD (par défaut rows). Les fenêtres
# de la tâche artefact sont exprimées par rapport aux essais émotionnels du
# même participant, pour que les règles épistémiques apprises sur elles
# s'appliquent telles quelles aux essais émotionnels.
def group_indices(rows: list[dict]) -> dict[str, list[int]]:
    """Indices des lignes de chaque participant, dans l'ordre des lignes."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["participant"], []).append(i)
    return groups


def subject_prior_high(rows: list[dict]) -> float:
    """Moyenne, sur les participants, de leur proportion de HIGH (p_train)."""
    groups = group_indices(rows)
    return float(np.mean([np.mean([rows[i]["label"] == "high" for i in groups[p]])
                          for p in sorted(groups)]))


def normalize_by_participant(rows: list[dict], reference: list[dict] | None = None) -> list[dict]:
    out = [dict(r) for r in rows]
    groups = group_indices(rows)
    ref_rows = rows if reference is None else reference
    ref_groups = group_indices(ref_rows)
    for person in sorted(groups):
        idx = groups[person]
        ref = [ref_rows[i] for i in ref_groups.get(person, [])] or [rows[i] for i in idx]
        x = np.asarray([[rows[i].get(c, np.nan) for c in NORM_FEATURES] for i in idx], float)
        x[~np.isfinite(x)] = np.nan
        xr = np.asarray([[r.get(c, np.nan) for c in NORM_FEATURES] for r in ref], float)
        xr[~np.isfinite(xr)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # colonnes toutes NaN
            med = np.nanmedian(xr, axis=0)
            scale = 1.4826 * np.nanmedian(np.abs(xr - med), axis=0)
            scale = np.where(scale > 1e-12, scale, np.nanstd(xr, axis=0))
        z = (x - med) / np.where(scale > 1e-12, scale, 1.0)
        for k, i in enumerate(idx):
            out[i].update(zip(NORM_FEATURES, z[k].tolist()))
    return out


# ---------------------------------------------------------------------------
# Famille « multimodal » : un expert ridge par capteur, arbitré par NOESIS.
# ---------------------------------------------------------------------------

# Rôle : argument épistémique « ce capteur est-il digne de confiance pour cet
# essai ? », sur les valeurs BRUTES. EEG : croyance apprise sur la tâche
# artefact, ou invraisemblance (> 30 % de canaux > 350 µV crête-à-crête, ou
# > 25 % de canaux plats) ; ECG : rythme non mesuré ou hors 35-200 bpm ; GSR :
# absent, plat (écart-type < 1e-3 µS) ou hors 0,05-100 µS ; respiration :
# absente ou plate. Seuils de plausibilité physique, pas ajustés aux labels.
def sensor_reliability(raw: dict, belief: str | None) -> dict[str, bool]:
    def val(key):
        x = float(raw.get(key, np.nan))
        return x if np.isfinite(x) else None
    bad, flat = val("eeg_bad_channel_fraction"), val("eeg_flat_channel_fraction")
    bpm, gsd, gmed, rsd = val("ecg_bpm"), val("gsr_std_us"), val("gsr_median_us"), val("resp_std")
    return {"eeg": belief is None and bad is not None and flat is not None and bad <= .30 and flat <= .25,
            "ecg": bpm is not None and 35 <= bpm <= 200,
            "gsr": gsd is not None and gmed is not None and gsd >= 1e-3 and .05 <= gmed <= 100,
            "resp": rsd is not None and rsd > 1e-6}


# Rôle : arbitrage par QUORUM (idée HABS v8.4) écrit comme graphe NOESIS.
# Méthode : chaque capteur vote pour la classe de son expert ; le vote d'un
# capteur non fiable est sapé. Si au moins max(2, ⌈75 %⌉) des capteurs fiables
# s'accordent, leurs votes reçoivent priorité sur les autres (méta-attaques) ;
# sinon tous les votes sont sapés (« quorum non atteint ») : abstention.
# Score HIGH (lecture hors NOESIS) : moyenne des P(high) des capteurs fiables.
def modal_quorum(votes: dict, reliable: dict) -> dict:
    voters = [(m, v[0]) for m, v in votes.items()]
    trusted = [(m, c) for m, c in voters if reliable[m]]
    need = max(2, int(np.ceil(.75 * len(trusted))))
    counts = Counter(c for _, c in trusted)
    winner = next((c for c, n in counts.items() if n >= need), None)
    key = tuple((m, c, bool(reliable[m])) for m, c in voters)
    if key not in _QUORUM_CACHE:
        _QUORUM_CACHE[key] = _quorum_graph(voters, trusted, winner, reliable)
    p_high = [votes[m][2] for m, _ in trusted if np.isfinite(votes[m][2])]
    return {**_QUORUM_CACHE[key], "score_high": float(np.mean(p_high)) if p_high else .5,
            "quorum": {"trusted": len(trusted), "needed": need, "winner": winner}}


# Le verdict NOESIS du quorum ne dépend que des votes (capteur, classe) et de
# la fiabilité de chaque capteur (au plus 2^4 x 2^4 configurations) : il est
# calculé une fois par configuration, puis réutilisé tel quel.
_QUORUM_CACHE: dict = {}


def _quorum_graph(voters: list, trusted: list, winner: str | None, reliable: dict) -> dict:
    kb = {"rules": [{"id": f"{m}:{c}", "conclusion": c, "conditions": [], "quality": {}} for m, c in voters],
          "priorities": [{"id": f"Q_{a}_OVER_{b}", "stronger": f"{a}:{ca}", "weaker": f"{b}:{cb}",
                          "conditions": []} for a, ca in trusted for b, cb in voters
                         if winner is not None and ca == winner and cb != winner]}
    sapped = {f"{m}:{c}" for m, c in voters if not reliable[m] or winner is None}
    return reason_with_rules(kb, {}, sapped=sapped)


# Rôle : ligne de « votes » pour apprendre l'ordre de confiance entre capteurs
# avec le même learner U2 / Bradley-Terry (article §7.2) : une pseudo-règle par
# (capteur, classe), applicable si ce capteur est fiable et vote cette classe.
def vote_row(votes: dict, reliable: dict, classes: list[str], label: str | None = None) -> dict:
    row = {f"vote_{m}_{c}": float(reliable[m] and votes[m][0] == c) for m in votes for c in classes}
    return {**row, "label": label}


def vote_knowledge(classes: list[str]) -> dict:
    return {"rules": [{"id": f"vote_{m}_{c}", "conclusion": c, "quality": {"weight": 1.0},
                       "conditions": [{"field": f"vote_{m}_{c}", "op": "gt", "value": .5}]}
                      for m in MODALITY_FEATURES for c in classes], "priorities": []}


MODALITY_OF = {f: m for m, fs in MODALITY_FEATURES.items() for f in fs}
_ROUTE_CACHE: dict = {}


# Rôle : décider QUELS capteurs croire pour un essai, par le point fixe NOESIS.
# Méthode : un argument « use:S » par sous-ensemble non vide S de capteurs ;
# deux sous-ensembles différents sont des choix incompatibles (attaque
# mutuelle) ; use:S est SAPÉ (attaque épistémique à sens unique) si S contient
# un capteur jugé non fiable ; si S ⊃ T, use:S a priorité sur use:T
# (méta-attaque : à validité égale, plus d'information). Le point fixe
# accepte exactement S = {capteurs fiables} (vérifié pour les 16
# configurations par --self-test) ; aucun capteur fiable -> () = abstention.
# Le verdict ne dépend que de la fiabilité : un calcul par configuration.
def trusted_modalities(reliable: dict) -> tuple[str, ...]:
    key = tuple(bool(reliable[m]) for m in MODALITY_FEATURES)
    if key not in _ROUTE_CACHE:
        mods = list(MODALITY_FEATURES)
        subsets = [s for n in range(1, len(mods) + 1) for s in itertools.combinations(mods, n)]
        name = lambda s: "use:" + "+".join(s)
        kb = {"rules": [{"id": name(s), "conclusion": "+".join(s), "conditions": [], "quality": {}}
                        for s in subsets],
              "priorities": [{"id": f"P_{name(s)}_OVER_{name(t)}", "stronger": name(s),
                              "weaker": name(t), "conditions": []}
                             for s in subsets for t in subsets if set(t) < set(s)]}
        sapped = {name(s) for s in subsets if not all(reliable[m] for m in s)}
        verdict = reason_with_rules(kb, {}, sapped=sapped)
        _ROUTE_CACHE[key] = (tuple(verdict["decision"].split("+"))
                             if verdict["status"] == "SUPPORTED" else ())
    return _ROUTE_CACHE[key]


# Ridge restreint aux capteurs gardés : réutilise un modèle déjà ajusté
# (multi, multi_minus_X, capteur seul) et son alpha validé ; sinon ajuste un
# ridge sur ces seules colonnes avec l'alpha du multimodal.
def ridge_on_modalities(train: list[dict], test: list[dict], kept: tuple, alphas: dict,
                        fitted: dict | None = None) -> tuple[np.ndarray, list[str]]:
    dropped = [m for m in MODALITY_FEATURES if m not in kept]
    name = ("multi" if not dropped else f"multi_minus_{dropped[0]}" if len(dropped) == 1
            else kept[0] if len(kept) == 1 else None)
    if fitted is not None and name in fitted:
        return fitted[name]
    cols = [c for c in ALL_FEATURES if MODALITY_OF[c] in kept]
    return ridge_arrays(feature_matrix(train, cols), [r["label"] for r in train],
                        feature_matrix(test, cols), alphas.get(name, alphas["multi"]))


# Rôle : ridge multimodal ROUTÉ (famille multimodal / temps réel) : chaque essai
# est décidé par le ridge des seuls capteurs que NOESIS juge fiables pour lui.
# Aucun capteur fiable : scores = fréquences du train (pas d'information).
def routed_ridge(train: list[dict], test: list[dict], reliable: list[dict], alphas: dict,
                 fitted: dict | None = None) -> tuple[np.ndarray, list[str]]:
    labels = sorted(set(r["label"] for r in train))
    prior = np.asarray([np.mean([r["label"] == c for r in train]) for c in labels])
    scores = np.tile(prior, (len(test), 1))
    groups = {}
    for j, rel in enumerate(reliable):
        groups.setdefault(trusted_modalities(rel), []).append(j)
    for kept, idx in groups.items():
        if kept:
            s, lab = ridge_on_modalities(train, test, kept, alphas, fitted)
            assert lab == labels, (lab, labels)
            scores[idx] = s[idx]
    return scores, labels


# Rôle : entraîner TOUS les modèles sur le train puis décider chaque essai test.
# Méthode : ridge EEG seul et multimodal (alpha par validation croisée),
# règles + exceptions brutes (port fidèle du lab) et mêmes règles filtrées par
# stabilité inter-sujets (HABS v27.1), chacune décidée par le point fixe.
# Variantes ajoutées sur la base stable : stable_epistemic (sape par les
# croyances apprises sur la tâche artefact), stable_u2 (priorités apprises à
# travers le point fixe, article §7.2) et stable_bt (référence Bradley-Terry).
# Multimodal : un expert ridge par capteur (et ablations leave-one-out), puis
# arbitrage NOESIS modal_quorum (v8.4) et modal_u2 / modal_bt (ordre de
# confiance entre capteurs appris sur les prédictions HORS-PLI du train).
def fit_and_predict(train: list[dict], test: list[dict], lines: list[int],
                    verbose: bool = True, epistemic_kb: dict | None = None,
                    raw_train: list[dict] | None = None, raw_test: list[dict] | None = None,
                    beliefs_train: list | None = None, beliefs_test: list | None = None,
                    cache: dict | None = None) -> dict:
    cv = cross_validate(train, verbose, cache)
    alpha = cv["selected_alpha"]
    kb = {"raw": learn_rules(train, RULE_FEATURES, "label", lines),
          "stable": learn_rules(train, RULE_FEATURES, "label", lines,
                                subjects=[r["participant"] for r in train])}
    if verbose:
        for name, k in kb.items():
            print(f"[REGLES {name}] {len(k['rules'])} règles et {len(k['priorities'])} "
                  f"exceptions retenues sur {k['dataset']['candidate_rules']} candidates ; "
                  f"{k['dataset']['stability_rejects']} rejetées pour instabilité inter-sujets")
    labels_tr = [r["label"] for r in train]
    models = {name: ridge_arrays(feature_matrix(train, cols), labels_tr,
                                 feature_matrix(test, cols), alpha[name])
              for name, cols in MODEL_SETS.items()}
    ruled = {name: [reason_with_rules(k, r) for r in test] for name, k in kb.items()}
    beliefs = (beliefs_test if beliefs_test is not None
               else [epistemic_belief(epistemic_kb, r) for r in test])
    raw_train, raw_test = raw_train or train, raw_test or test
    beliefs_train = beliefs_train if beliefs_train is not None else [None] * len(train)
    classes = sorted(set(labels_tr))

    def votes_of(j):
        out = {}
        for m in MODALITY_FEATURES:
            scores, labels = models[m]
            out[m] = (labels[int(np.argmax(scores[j]))], float(scores[j].max()),
                      float(scores[j][labels.index("high")]) if "high" in labels else float("nan"))
        return out
    rel_test = [sensor_reliability(r, b) for r, b in zip(raw_test, beliefs)]
    test_votes = [votes_of(j) for j in range(len(test))]
    # Ridge routé : capteurs choisis essai par essai par le point fixe NOESIS.
    models["multi_routed"] = routed_ridge(train, test, rel_test, alpha, fitted=models)
    ruled["modal_quorum"] = [modal_quorum(v, rel) for v, rel in zip(test_votes, rel_test)]
    if EPISTEMIC:
        ruled["stable_epistemic"] = [reason_with_rules(kb["stable"], r, b)
                                     for r, b in zip(test, beliefs)]
    if TARGET in EXPERT_THEORIES:
        # Théorie experte zero-shot : rien n'est appris, le train n'est pas lu.
        # expert_soft : mêmes décisions, lecture continue soft_rule_score
        # (seule idée H3 retenue sur le jeu de développement, arousal).
        theory = EXPERT_THEORIES[TARGET]
        ruled["expert"] = [reason_with_rules(theory, r) for r in test]
        ruled["expert_soft"] = [dict(v, score_high=soft_rule_score(theory, r))
                                for v, r in zip(ruled["expert"], test)]
    learned = train_priorities(kb["stable"], train) if LEARN_PRIORITIES else None
    if learned is not None:
        decided = [decide_with_priorities(kb["stable"], learned, r) for r in test]
        ruled["stable_u2"] = [d["u2"] for d in decided]
        ruled["stable_bt"] = [d["bt"] for d in decided]
        if verbose:
            print(f"[PRIORITES U2] {learned['conflict_cases']} conflits d'entraînement ; perte "
                  f"{learned.get('loss_initial')} -> {learned.get('loss_final')} ; exact "
                  f"{learned.get('train_exact_match')} ; corrélation de rang U2/BT "
                  f"{learned.get('u2_vs_bt_rank_correlation')}")
    modal_learned = None
    if LEARN_PRIORITIES:
        # Ordre de confiance entre capteurs : appris sur les votes HORS-PLI du
        # train (validation croisée par participant), jamais sur le test.
        oof = cv["_oof"]
        rel_train = [sensor_reliability(r, b) for r, b in zip(raw_train, beliefs_train)]
        train_votes = [vote_row({m: oof[m][i] for m in MODALITY_FEATURES}, rel_train[i],
                                classes, labels_tr[i]) for i in range(len(train))]
        vkb = vote_knowledge(classes)
        modal_learned = train_priorities(vkb, train_votes)
        decided = [decide_with_priorities(vkb, modal_learned, vote_row(v, rel, classes))
                   for v, rel in zip(test_votes, rel_test)]
        ruled["modal_u2"] = [d["u2"] for d in decided]
        ruled["modal_bt"] = [d["bt"] for d in decided]
        if verbose:
            print(f"[CAPTEURS U2] {modal_learned['conflict_cases']} désaccords entre capteurs ; "
                  f"exact {modal_learned.get('train_exact_match')} ; corrélation U2/BT "
                  f"{modal_learned.get('u2_vs_bt_rank_correlation')} ; fiabilité test "
                  f"{ {m: round(float(np.mean([r[m] for r in rel_test])), 3) for m in MODALITY_FEATURES} }")
    return {"cv": cv, "kb": kb, "learned": learned, "modal_learned": modal_learned,
            "beliefs": beliefs, "reliability": rel_test, "models": models,
            "eeg": models["eeg"], "multi": models["multi"], "ruled": ruled}


# Rôle : extraire, pour UN pli, les sorties par essai et les métriques par sujet.
# Méthode : prédictions ridge, décisions et statuts des règles ; pour la
# valence, scores HIGH continus et métriques par sujet calculées avec le
# p_train DE CE PLI : le point de fonctionnement ne voit que son propre train.
# La porte qualité lit les valeurs BRUTES (raw_test) et le seuil appris en
# validation ; chaque abstention (règles, porte) reçoit son comparateur
# « ridge le plus confiant à couverture égale », calculé dans le pli.
def fold_outputs(fit: dict, train: list[dict], test: list[dict],
                 raw_test: list[dict]) -> dict:
    out = {"y": [r["label"] for r in test],
           "majority": [Counter(r["label"] for r in train).most_common(1)[0][0]] * len(test)}
    out["model_names"] = list(fit["models"])
    for name, (scores, labels) in fit["models"].items():   # eeg, multi, capteurs, ablations
        out[name] = [labels[i] for i in np.argmax(scores, axis=1)]
    for name, ruled in fit["ruled"].items():
        out[f"rules_{name}"] = [d["decision"] for d in ruled]
        out[f"status_{name}"] = [d["status"] for d in ruled]
    out["reliability"] = fit["reliability"]
    multi, multi_labels = fit["multi"]
    threshold = fit["cv"]["quality_gate_threshold"]["threshold"]
    out["gate_decisions"] = [reason_prediction(multi[j], multi_labels, raw_test[j], threshold)
                             for j in range(len(test))]
    out["gate"] = [d["final_decision"] for d in out["gate_decisions"]]
    conf = multi.max(axis=1)
    correct = np.asarray([p == t for p, t in zip(out["multi"], out["y"])])
    decided = {f"rules_{name}": [s == "SUPPORTED" for s in out[f"status_{name}"]]
               for name in fit["ruled"]}
    decided["gate"] = [d != "ABSTAIN" for d in out["gate"]]
    for name, mask in decided.items():
        out[f"confmatch_{name}"] = confidence_at_coverage(conf, correct, int(sum(mask)))
    # Part des essais émotionnels jugés contaminés par les règles épistémiques.
    out["beliefs"] = fit["beliefs"]
    if BINARY:
        p_train = subject_prior_high(train)
        prior = float(np.mean([r["label"] == "high" for r in train]))
        scores = {name: s[:, labels.index("high")] for name, (s, labels) in fit["models"].items()}
        # U2 et BT fournissent leur propre score HIGH ; les autres variantes
        # passent par la lecture empirique v27 des règles restées IN.
        scores.update({f"rules_{name}": np.asarray([d["score_high"] if "score_high" in d
                                                    else rule_score(d, prior) for d in ruled])
                       for name, ruled in fit["ruled"].items()})
        out.update(p_train=round(p_train, 4), scores=scores,
                   subjects={name: subject_metrics(test, s, p_train)["per_subject"]
                             for name, s in scores.items()})
    return out


# Rôle : résumer un ou plusieurs plis par des nombres comparables entre modèles.
# Méthode : accuracy totale (abstention = erreur) sur tous les essais de test
# réunis ; couverture et accuracy sur décisions pour les règles ; pour la
# valence, AUC et balanced accuracy moyennées sur TOUS les sujets testés.
def summarize(outs: list[dict]) -> tuple[dict, dict]:
    def cat(key):
        return [v for o in outs for v in o[key]]
    y = cat("y")
    headline = {"accuracy_majority": accuracy(cat("majority"), y)}
    for name in outs[0]["model_names"]:
        headline[f"accuracy_{name}"] = accuracy(cat(name), y)
    variants = [k[len("status_"):] for k in outs[0] if k.startswith("status_")]
    for name in variants:
        decisions, status = cat(f"rules_{name}"), cat(f"status_{name}")
        decided = [(d, t) for d, s, t in zip(decisions, status, y) if s == "SUPPORTED"]
        headline[f"accuracy_rules_{name}"] = accuracy(decisions, y)
        headline[f"coverage_rules_{name}"] = round(len(decided) / len(y), 4)
        headline[f"accuracy_on_decided_rules_{name}"] = (
            accuracy(*zip(*decided)) if decided else None)
    gate = cat("gate")
    accepted = [(d, t) for d, t in zip(gate, y) if d != "ABSTAIN"]
    headline["coverage_gate"] = round(len(accepted) / len(y), 4)
    headline["accuracy_on_decided_gate"] = accuracy(*zip(*accepted)) if accepted else None
    # Comparateur V30.2 : ridge le plus confiant, même nombre d'essais décidés.
    for name in [f"rules_{v}" for v in variants] + ["gate"]:
        hits = cat(f"confmatch_{name}")
        headline[f"accuracy_confidence_at_coverage_{name}"] = (
            round(float(np.mean(hits)), 4) if hits else None)
    beliefs = cat("beliefs")
    headline["epistemic_flagged_fraction"] = round(float(np.mean([b is not None for b in beliefs])), 4)
    reliability = cat("reliability")
    for m in MODALITY_FEATURES:     # préfixe epistemic_ : hors test par permutation
        headline[f"epistemic_reliable_{m}"] = round(float(np.mean([r[m] for r in reliability])), 4)
    subjects = {}
    if BINARY:
        for o in outs:
            for name, per in o["subjects"].items():
                subjects.setdefault(name, {}).update(per)
        for name, per in subjects.items():
            headline[f"subject_auc_{name}"] = round(float(np.mean([v["auc"] for v in per.values()])), 4)
            headline[f"subject_ba_{name}"] = round(float(np.mean([v["ba"] for v in per.values()])), 4)
    return headline, subjects


# Rôle : apprendre les arguments épistémiques d'un pli et les évaluer.
# Méthode : règles + exceptions + filtre de stabilité inter-sujets (même
# learner que les règles pratiques) sur les fenêtres artefact des seuls
# participants d'entraînement ; classes repos/oculaire/tête/muscle. Contrôle :
# accuracy de ces règles sur les fenêtres artefact des participants de TEST
# (consigne réellement exécutée), seule preuve qu'elles détectent l'artefact.
def learn_epistemic(artefacts: list[dict], train_people: set[str]) -> tuple[dict | None, dict]:
    idx = [i for i, a in enumerate(artefacts) if a["participant"] in train_people]
    train = [artefacts[i] for i in idx]
    if len({a["label"] for a in train}) < 2:
        return None, {"status": "NO_ARTEFACT_TRAINING_DATA", "train_windows": len(train)}
    kb = learn_rules(train, EPISTEMIC_FEATURES, "label", [i + 2 for i in idx],
                     subjects=[a["participant"] for a in train])
    held = [a for a in artefacts if a["participant"] not in train_people]
    verdicts = [reason_with_rules(kb, a) for a in held]
    decided = [(v["decision"], a["label"]) for v, a in zip(verdicts, held) if v["status"] == "SUPPORTED"]
    contaminated = [a["label"] != "rest" for a in held]
    flagged = [epistemic_belief(kb, a) is not None for a in held]
    diag = {"train_windows": len(train), "rules": len(kb["rules"]),
            "rules_by_class": dict(Counter(r["conclusion"] for r in kb["rules"])),
            "heldout_windows": len(held),
            "heldout_coverage": round(len(decided) / len(held), 4) if held else None,
            "heldout_accuracy_on_decided": accuracy(*zip(*decided)) if decided else None,
            # artefact (oculaire/tête/muscle) contre repos, sur les sujets de test
            "heldout_artefact_recall": (round(float(np.mean([f for f, c in zip(flagged, contaminated) if c])), 4)
                                        if any(contaminated) else None),
            "heldout_rest_false_alarm": (round(float(np.mean([f for f, c in zip(flagged, contaminated) if not c])), 4)
                                         if not all(contaminated) else None)}
    return kb, diag


# Rôle : entraîner et évaluer chaque pli indépendamment ; raw = valeurs
# brutes, mêmes lignes que scaled, lues par la seule porte qualité. Les
# règles épistémiques ne dépendent pas des labels de valence : elles sont
# apprises une fois par pli et réutilisées telles quelles par les permutations.
def evaluate_splits(scaled: list[dict], splits: list, raw: list[dict],
                    verbose: bool = True, artefacts: list[dict] | None = None,
                    cache: dict | None = None) -> list:
    results = []
    cache = {} if cache is None else cache
    for k, (ids_train, ids_test) in enumerate(splits):
        train, test = [scaled[i] for i in ids_train], [scaled[i] for i in ids_test]
        if verbose and len(splits) > 1:
            print(f"[PLI {k + 1}/{len(splits)}] test = "
                  f"{sorted(set(r['participant'] for r in test))}", flush=True)
        if k not in cache:
            epi = (learn_epistemic(artefacts, {r["participant"] for r in train})
                   if EPISTEMIC and artefacts else (None, {"status": "NO_ARTEFACT_DATA"}))
            # Croyances épistémiques des essais train/test : indépendantes du
            # label, calculées une fois par pli et réutilisées par les permutations.
            cache[k] = (*epi, [epistemic_belief(epi[0], r) for r in train],
                        [epistemic_belief(epi[0], r) for r in test])
            if verbose:
                print(f"[EPISTEMIQUE] {cache[k][1]}")
        raw_test = [raw[i] for i in ids_test]
        fit = fit_and_predict(train, test, [int(i) + 2 for i in ids_train], verbose,
                              epistemic_kb=cache[k][0], raw_train=[raw[i] for i in ids_train],
                              raw_test=raw_test, beliefs_train=cache[k][2], beliefs_test=cache[k][3],
                              cache=cache.setdefault(("ridge", k), {}))
        fit["epistemic"] = cache[k][:2]
        results.append((fit, train, test, fold_outputs(fit, train, test, raw_test)))
    return results


# Rôle : estimer le niveau de hasard de TOUTE la chaîne, choix d'alpha compris.
# Méthode : labels permutés À L'INTÉRIEUR de chaque participant (ses
# proportions de classes sont conservées), puis on refait tous les plis :
# validation croisée, ridge, règles et raisonnement, mêmes découpages. Par
# métrique : p = (1 + #{nul >= observé}) / (1 + B), B = réplicats définis.
def permutation_workers() -> int:
    if WORKERS:
        return WORKERS
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    avail = None
    try:
        with open("/proc/meminfo") as f:
            avail = next(int(line.split()[1]) / 1024 for line in f if line.startswith("MemAvailable"))
        with open("/sys/fs/cgroup/memory.max") as f:      # limite d'un conteneur
            limit = f.read().strip()
        if limit != "max":
            with open("/sys/fs/cgroup/memory.current") as f:
                avail = min(avail, (int(limit) - int(f.read())) / 2 ** 20)
    except (OSError, ValueError, StopIteration):
        pass
    by_memory = int(avail // 500) if avail is not None else 2
    return max(1, min(cpus - 1, 32, by_memory))


def machine_profile() -> dict:
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = None
    try:
        with open("/proc/meminfo") as f:
            mem = {line.split(":")[0]: int(line.split()[1]) // 1024 for line in f
                   if line.startswith(("MemTotal", "MemAvailable"))}
    except (OSError, ValueError):
        mem = {}
    return {"cpus_allocated": cpus, "cpu_count": os.cpu_count(), "workers_auto": permutation_workers(),
            "mem_total_mb": mem.get("MemTotal"), "mem_available_mb": mem.get("MemAvailable")}


# État partagé avec les processus de permutation (hérité par fork).
_PERM_STATE: dict = {}


def _permutation_replicate(labels: list[str]) -> dict:
    s = _PERM_STATE
    rows = [dict(r, label=lab) for r, lab in zip(s["scaled"], labels)]
    headline, _ = summarize([o for *_, o in evaluate_splits(rows, s["splits"], s["raw"],
                                                             verbose=False, cache=s["cache"])])
    return headline


def permutation_test(scaled: list[dict], splits: list, observed: dict,
                     raw: list[dict], cache: dict | None = None) -> dict:
    rng = np.random.default_rng(SEED + 1)
    groups = {}
    for i, r in enumerate(scaled):
        groups.setdefault(r["participant"], []).append(i)
    # Couvertures et part d'essais contaminés ne dépendent pas (ou pas
    # seulement) du label : elles ne sont pas des statistiques de test.
    keys = [k for k, v in observed.items()
            if v is not None and not k.startswith(("coverage", "epistemic_"))
            and k != "accuracy_majority"]
    null = {k: [] for k in keys}
    # Tous les tirages d'abord, dans le même ordre et avec la même graine que
    # la boucle séquentielle : le réplicat b est le même quel que soit le
    # nombre de processus, donc les p-values aussi.
    base = [r["label"] for r in scaled]
    draws = []
    for _ in range(PERMUTATIONS):
        labels = list(base)
        for idx in groups.values():
            for i, lab in zip(idx, rng.permutation([base[i] for i in idx])):
                labels[i] = str(lab)
        draws.append(labels)
    _PERM_STATE.update(scaled=scaled, splits=splits, raw=raw, cache=cache)
    deadline = PERM_DEADLINE if PERM_DEADLINE is not None else START + TIME_BUDGET_S
    if TARGET == "arousal" and os.getenv("HABS_FAILURES", "1") == "1":
        deadline -= FAILURE_RESERVE_S       # l'expérience de pannes passe après
    workers = min(permutation_workers(), max(1, PERMUTATIONS))
    pool = None
    if workers > 1:
        try:      # fork : les caches déjà remplis sont partagés sans copie
            pool = multiprocessing.get_context("fork").Pool(workers)
        except (OSError, ValueError) as err:
            print(f"[PERMUTATIONS] parallélisme indisponible ({err}) : séquentiel", flush=True)
    print(f"[PERMUTATIONS] {PERMUTATIONS} réplicats sur {workers if pool else 1} processus",
          flush=True)
    results = pool.imap(_permutation_replicate, draws) if pool else map(_permutation_replicate, draws)
    done = 0
    try:
        for b in range(PERMUTATIONS):
            # Arrêt sur le TEMPS écoulé, jamais sur les résultats : les réplicats
            # restent indépendants et le p calculé sur ceux réalisés reste valide.
            if time.monotonic() > deadline:
                print(f"[PERMUTATIONS] budget de temps atteint après {b} réplicats", flush=True)
                break
            headline = next(results)
            for k in keys:
                if headline.get(k) is not None:
                    null[k].append(headline[k])
            done = b + 1
            if (b + 1) % 10 == 0 or b + 1 == PERMUTATIONS:
                print(f"[PERMUTATIONS] {b + 1}/{PERMUTATIONS}", flush=True)
    finally:
        if pool:
            pool.terminate()
            pool.join()
        _PERM_STATE.clear()
    return {"replicates": done, "requested_replicates": PERMUTATIONS, "workers": workers if pool else 1,
            "scheme": "labels permutés dans chaque participant, tous les plis refaits",
            "metrics": {k: {"observed": observed[k],
                            "null_mean": round(float(np.mean(v)), 4) if v else None,
                            "null_q95": round(float(np.quantile(v, .95)), 4) if v else None,
                            "p_value": round((1 + sum(x >= observed[k] for x in v))
                                             / (1 + len(v)), 4),
                            "defined_replicates": len(v)} for k, v in null.items()}}


# Rôle : évaluer honnêtement les variantes EEG seul, multimodal et règles.
# Méthode : (1) découpage par participant, unique ou en FOLDS plis où chaque
# sujet est testé une fois, (2) dans chaque pli, entraînement de tout sur le
# train (alpha par validation croisée interne), (3) évaluation sur le test du
# pli, (4) test par permutation de la chaîne complète, tous plis compris.
# Modèles et règles voient les caractéristiques normalisées (scaled) ; la
# porte qualité NOESIS garde les valeurs brutes, car ses seuils sont absolus.
# L'accuracy conditionnelle ne remplace JAMAIS l'accuracy totale.
def supervised_experiment(rows: list[dict], scaled: list[dict],
                          artefacts: list[dict] | None = None,
                          artefacts_raw: list[dict] | None = None) -> tuple:
    started = time.monotonic()
    splits = participant_folds(rows) if FOLDS else [participant_split(rows)]
    cache = {}
    results = evaluate_splits(scaled, splits, rows, artefacts=artefacts, cache=cache)
    headline, subjects = summarize([o for *_, o in results])
    trace, predictions, folds = [], [], []
    for k, (fit, train, test, out) in enumerate(results):
        (eeg, eeg_labels), (multi, multi_labels) = fit["eeg"], fit["multi"]
        for j, row in enumerate(test):
            decision = out["gate_decisions"][j]
            pred = {"fold": k, "participant": row["participant"], "recording": row["recording"],
                    "marker": row["marker"], "true_label": row["label"],
                    "eeg_only_prediction": eeg_labels[int(np.argmax(eeg[j]))],
                    "multimodal_raw_prediction": multi_labels[int(np.argmax(multi[j]))],
                    "final_decision": decision["final_decision"], "reason": decision["why"],
                    "score_uncalibrated": decision["score_uncalibrated"],
                    "margin": decision["margin"], "epistemic_belief": fit["beliefs"][j]}
            for name, ruled in fit["ruled"].items():
                pred[f"rules_{name}_status"] = ruled[j]["status"]
                pred[f"rules_{name}_decision"] = ruled[j]["decision"]
                trace.append({"reasoning_type": f"LEARNED_RULES_{name.upper()}", "fold": k,
                              "participant": row["participant"], "marker": row["marker"],
                              "true_label": row["label"], **ruled[j]})
            for name, score in out.get("scores", {}).items():
                pred[f"score_high_{name}"] = round(float(score[j]), 5)
            predictions.append(pred)
            trace.append({"reasoning_type": "RIDGE_QUALITY_GATE", "fold": k,
                          "participant": row["participant"], "marker": row["marker"], **decision})
        seen_videos = set(str(r["video"]).lower() for r in train)
        folds.append({
            "fold": k,
            "train_participant_ids": sorted(set(r["participant"] for r in train)),
            "test_participant_ids": sorted(set(r["participant"] for r in test)),
            "train_trials": len(train), "test_trials": len(test),
            "test_class_counts": dict(Counter(r["label"] for r in test)),
            # Fuite possible : part des essais test dont la vidéo a été vue au train.
            "test_videos_seen_in_train_fraction": round(float(np.mean(
                [str(r["video"]).lower() in seen_videos for r in test])), 4),
            "rules": {name: {"rules": len(kb["rules"]), "exceptions": len(kb["priorities"]),
                             "candidate_rules": kb["dataset"]["candidate_rules"],
                             "stability_rejects": kb["dataset"]["stability_rejects"],
                             "status_counts": dict(Counter(d["status"] for d in fit["ruled"][name]))}
                      for name, kb in fit["kb"].items()},
            "variant_status_counts": {name: dict(Counter(d["status"] for d in ruled))
                                      for name, ruled in fit["ruled"].items()},
            "epistemic": fit["epistemic"][1],
            "epistemic_beliefs_on_test": dict(Counter(str(b) for b in fit["beliefs"])),
            **({"learned_priorities": {
                **{k: v for k, v in fit["learned"].items() if k not in ("theta", "bt_theta") and not k.startswith("_")},
                "theta_by_rule": {r["id"]: round(float(t), 4) for r, t in
                                  zip(fit["kb"]["stable"]["rules"], fit["learned"]["theta"])},
                "bt_utility_by_rule": {r["id"]: round(float(t), 4) for r, t in
                                       zip(fit["kb"]["stable"]["rules"], fit["learned"]["bt_theta"])}}}
               if fit["learned"] else {}),
            **({"p_train": out["p_train"]} if BINARY else {}),
            **({"sensor_trust_order": {
                "u2_theta": {r["id"]: round(float(t), 4) for r, t in
                             zip(vote_knowledge(sorted(set(r["label"] for r in train)))["rules"],
                                 fit["modal_learned"]["theta"])},
                "bt_utility": {r["id"]: round(float(t), 4) for r, t in
                               zip(vote_knowledge(sorted(set(r["label"] for r in train)))["rules"],
                                   fit["modal_learned"]["bt_theta"])},
                **{k: v for k, v in fit["modal_learned"].items() if k not in ("theta", "bt_theta") and not k.startswith("_")}}}
               if fit["modal_learned"] else {}),
            "quality_gate_threshold": fit["cv"]["quality_gate_threshold"],
            "cross_validation": {k: v for k, v in fit["cv"].items() if not k.startswith("_")}})
    metrics = {
        "status": "EVALUATED_ON_HELD_OUT_PARTICIPANTS",
        "target": TARGET,
        "data_source": SOURCE,
        "feature_normalization": NORMALIZE,
        "rule_features_excluded": sorted(RULE_EXCLUDE),
        "pipeline": {"version": PIPELINE, "quality_features_reserved_for_reliability":
                     None if QUALITY_AS_PREDICTORS else QUALITY_FEATURES},
        "split": (f"participant {FOLDS}-fold (seed {SEED})" if FOLDS else
                  "fixed (HABS_TEST_PARTICIPANTS)" if TEST_PARTICIPANTS else f"random (seed {SEED})"),
        "test_participant_ids": sorted(set(p["participant"] for p in predictions)),
        "test_trials": len(predictions),
        "test_class_counts": dict(Counter(p["true_label"] for p in predictions)),
        "headline": headline,
        "channel_screen": CHANNEL_SCREEN,
        "folds": folds,
        "caveat": ("Hold-out par participant ; normalisation par sujet transductive sans "
                   "label ; vidéos potentiellement vues au train et au test ; scores ridge "
                   "non calibrés ; règles de qualité expérimentales ; labels dérivés."),
    }
    if BINARY:
        metrics["operating_point"] = {"rule": "HIGH si centile intra-sujet > 1 - p_train du pli",
                                      "p_train_by_fold": [f["p_train"] for f in folds]}
        metrics["per_subject"] = subjects
        metrics["secondary"] = secondary_metrics(results, subjects, rows)
    metrics["timing"] = {"evaluation_s": round(time.monotonic() - started, 1)}
    # Permutations d'abord (critères principaux), pannes ensuite (secondaire) :
    # chacune a ses propres graines, l'ordre ne change aucun résultat.
    if PERMUTATIONS:
        clock = time.monotonic()
        metrics["permutation_test"] = permutation_test(scaled, splits, headline, rows, cache=cache)
        metrics["timing"]["permutations_s"] = round(time.monotonic() - clock, 1)
    verdict = preregistered_verdict(metrics)
    if verdict:
        metrics["preregistered"] = verdict
        print(f"[CRITERE {verdict['criterion']}] {verdict['statement']} : AUC {verdict['observed_auc']} "
              f"p = {verdict['p_value']} ({verdict['replicates']} réplicats) -> "
              f"{'ATTEINT' if verdict['met'] else 'NON ATTEINT'}", flush=True)
    if TARGET == "arousal" and os.getenv("HABS_FAILURES", "1") == "1":
        # Famille « temps réel » (critère C fixé le 2026-11-04, falsifié en dev).
        clock = time.monotonic()
        metrics["sensor_failure"] = failure_experiment(
            rows, splits, artefacts_raw=artefacts_raw,
            epistemic_kbs=[cache[k][0] for k in range(len(splits))] if EPISTEMIC else None)
        metrics["timing"]["failure_experiment_s"] = round(time.monotonic() - clock, 1)
    knowledge = {name: [fit["kb"][name] for fit, *_ in results] for name in ("raw", "stable")}
    knowledge["epistemic"] = [fit["epistemic"][0] for fit, *_ in results]
    return predictions, metrics, trace, knowledge


# Étape H4 : critères principaux PRÉ-ENREGISTRÉS (tasks/todo.md, 2026-11-05),
# évalués automatiquement : arousal (A) = théorie experte en lecture continue,
# valence (B) = ridge multimodal appris ; AUC sujet moyenne > 0,5 et p < 0,05.
PREREGISTERED = {"arousal": ("A", "rules_expert_soft"), "valence": ("B", "multi")}
SECONDARY_MODELS = ("multi", "eeg", "rules_stable", "rules_expert", "rules_expert_soft")


def preregistered_verdict(metrics: dict) -> dict | None:
    if TARGET not in PREREGISTERED:
        return None
    crit, name = PREREGISTERED[TARGET]
    key = f"subject_auc_{name}"
    observed = metrics["headline"].get(key)
    perm = metrics.get("permutation_test", {})
    p = perm.get("metrics", {}).get(key, {}).get("p_value")
    return {"criterion": crit, "target": TARGET, "model": name,
            "statement": f"AUC sujet moyenne de {name} > 0,5 avec p < 0,05",
            "observed_auc": observed, "p_value": p, "replicates": perm.get("replicates"),
            "met": bool(observed is not None and p is not None and observed > .5 and p < .05),
            "frozen_pipeline": "v3 (c11447b)", "subset": SUBSET}


def bootstrap_ci(values, n: int = 2000) -> list[float] | None:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return None
    idx = np.random.default_rng(SEED + 11).integers(0, len(v), (n, len(v)))
    return [round(float(q), 4) for q in np.quantile(v[idx].mean(axis=1), [.025, .975])]


# Métriques SECONDAIRES (descriptives, sans test de permutation) : IC 95 %
# bootstrap des AUC sujet, différence théorie experte - ridge (arousal),
# moyennes par cohorte et par échelle de notes, corrélation de Spearman
# intra-sujet entre le score et la note brute (équivalent continu de l'AUC).
def secondary_metrics(results: list, subjects: dict, rows: list[dict]) -> dict:
    names = [n for n in SECONDARY_MODELS if n in subjects]
    out = {"subject_auc_ci95": {n: bootstrap_ci([v["auc"] for v in subjects[n].values()]) for n in names}}
    if "rules_expert_soft" in subjects and "multi" in subjects:
        common = sorted(set(subjects["rules_expert_soft"]) & set(subjects["multi"]))
        d = [subjects["rules_expert_soft"][p]["auc"] - subjects["multi"][p]["auc"] for p in common]
        out["expert_soft_minus_ridge_multi"] = {"mean": round(float(np.mean(d)), 4),
                                                "ci95": bootstrap_ci(d), "subjects": len(d)}
    info = {}
    for r in rows:
        info.setdefault(r["participant"], (r.get("cohort"), r.get("rating_scale")))
    for key, pos in (("cohort", 0), ("rating_scale", 1)):
        groups = {}
        for person, values in info.items():
            if values[pos] is not None and values[pos] == values[pos]:
                groups.setdefault(str(values[pos]), []).append(person)
        if groups:
            out[f"by_{key}"] = {g: {"subjects": len(ps), **{
                n: round(float(np.mean([subjects[n][p]["auc"] for p in ps if p in subjects[n]])), 4)
                for n in names if any(p in subjects[n] for p in ps)}} for g, ps in sorted(groups.items())}
    rating = f"rating_{TARGET}"
    rho = {n: [] for n in names}
    for _, _, test, o in results:
        people = np.asarray([r["participant"] for r in test])
        y = np.asarray([float(pd.to_numeric(r.get(rating), errors="coerce")) for r in test])
        for n in names:
            s = o.get("scores", {}).get(n)
            if s is None:
                continue
            for person in np.unique(people):
                ix = (people == person) & np.isfinite(y)
                if ix.sum() >= 5 and np.ptp(y[ix]) > 0 and np.ptp(s[ix]) > 0:
                    rho[n].append(float(np.corrcoef(rankdata(s[ix]), rankdata(y[ix]))[0, 1]))
    out["spearman_within_subject"] = {n: {"mean": round(float(np.mean(v)), 4), "ci95": bootstrap_ci(v),
                                          "subjects": len(v)} for n, v in rho.items() if v}
    return out


# ---------------------------------------------------------------------------
# Famille « temps réel » : continuer à décider quand un capteur lâche.
# ---------------------------------------------------------------------------
FAILURE_LEVELS = (0.0, .25, .5, .75, 1.0)
FAILURE_SEEDS = 5


# Rôle : panne de capteur simulée sur un essai, au niveau des caractéristiques.
# GSR débranché = signal collé à la butée basse de la calibration (1 000 kΩ,
# soit 1,0 µS), exactement ce qu'enregistre le capteur de P026 : médiane 1,0,
# écart-type 0, pente 0 -> simulation EXACTE (un signal constant donne ces
# valeurs). ECG perdu = aucun battement détecté : caractéristiques absentes.
# Pannes TROMPEUSES (exploratoire, spécifiées avant tout run le 2026-11-04) :
# gsr_short = électrode en court-circuit / saturée : conductance hors de la
# plage physique (150 µS > borne de plausibilité 100 µS), signal instable
# (écart-type 5 µS) et pente forte de signe aléatoire (±1 µS/s), qui ferait
# conclure à tort « hausse » ou « baisse » d'activation ; eeg_movement = l'EEG
# de l'essai est remplacé par une VRAIE fenêtre de la tâche artefact (yeux,
# tête, mâchoire) du même participant, caractéristiques de qualité comprises.
def inject_failure(row: dict, kind: str, rng: np.random.Generator | None = None,
                   artefact_pool: list[dict] | None = None) -> dict:
    out = dict(row)
    if kind == "gsr_disconnected":
        out.update(gsr_median_us=1.0, gsr_std_us=0.0, gsr_slope_us_s=0.0)
    elif kind == "ecg_lost":
        out.update(ecg_bpm=float("nan"), ecg_rr_variability=float("nan"))
    elif kind == "gsr_short":
        sign = 1.0 if rng is None or rng.random() < .5 else -1.0
        out.update(gsr_median_us=150.0, gsr_std_us=5.0, gsr_slope_us_s=sign)
    elif kind == "eeg_movement" and artefact_pool:
        window = artefact_pool[int(rng.integers(len(artefact_pool))) if rng is not None else 0]
        out.update({f: window.get(f, np.nan) for f in EEG_FEATURES + QUALITY_FEATURES})
    return out


# Rôle : règles dont une prémisse lit un capteur jugé non fiable (à saper).
def rules_on_unreliable(knowledge: dict, reliable: dict) -> set[str]:
    # Capteur d'une prémisse = préfixe du nom (eeg_, ecg_, gsr_, resp_).
    return {r["id"] for r in knowledge["rules"]
            if any(not reliable.get(c["field"].split("_")[0], reliable["eeg"])
                   for c in r["conditions"])}


# État partagé avec les processus de l'expérience de pannes (hérité par fork).
_FAIL_STATE: dict = {}


# Une tâche de l'expérience de pannes : une panne, un niveau, une graine ; pour
# chaque pli, détections et métriques par sujet de chaque système.
def _failure_replicate(task: tuple) -> list:
    kind, level, seed = task
    st = _FAIL_STATE
    raw_rows, by_person, pools, norm = st["raw_rows"], st["by_person"], st["pools"], st["norm"]
    rng = np.random.default_rng(SEED + 1000 + seed)
    inject_rng = np.random.default_rng(SEED + 2000 + seed)   # tirages propres à la panne
    broken = [dict(r) for r in raw_rows]
    hit = np.zeros(len(raw_rows), bool)
    for person in sorted(by_person):
        idx = by_person[person]
        chosen = rng.choice(idx, int(round(level * len(idx))), replace=False) if idx else []
        hit[list(chosen)] = True
    for i in np.flatnonzero(hit):
        broken[i] = inject_failure(raw_rows[i], kind, inject_rng, pools.get(raw_rows[i]["participant"]))
    folds = []
    for train, ids_test, alphas, p_train, prior, kb in st["prepared"]:
        test_raw = [broken[i] for i in ids_test]
        test = norm(test_raw)
        reliable = [sensor_reliability(r, epistemic_belief(kb, z)) for r, z in zip(test_raw, test)]
        detected = [not rel[st["sensor"][kind]] for rel, i in zip(reliable, ids_test) if hit[i]]
        xtr, ytr = feature_matrix(train, ALL_FEATURES), [r["label"] for r in train]
        xte = feature_matrix(test, ALL_FEATURES)
        s, lab = ridge_arrays(xtr, ytr, xte, alphas["multi"])
        scores = {"ridge_blind": s[:, lab.index("high")]}
        masked = xte.copy()
        for j, rel in enumerate(reliable):
            for c, f in enumerate(ALL_FEATURES):
                if not rel[MODALITY_OF[f]]:
                    masked[j, c] = np.nan
        s, lab = ridge_arrays(xtr, ytr, masked, alphas["multi"])
        scores["ridge_imputed"] = s[:, lab.index("high")]
        s, lab = routed_ridge(train, test, reliable, alphas)
        scores["ridge_routed"] = s[:, lab.index("high")]
        scores["noesis_sapping"] = np.asarray([rule_score(reason_with_rules(
            EXPERT_AROUSAL, r, sapped=rules_on_unreliable(EXPERT_AROUSAL, rel)), prior)
            for r, rel in zip(test, reliable)])
        scores["noesis_no_sapping"] = np.asarray([rule_score(reason_with_rules(
            EXPERT_AROUSAL, r), prior) for r in test])
        folds.append((detected, {name: subject_metrics(test, sc, p_train)["per_subject"]
                                 for name, sc in scores.items()}))
    return folds


# Rôle : expérience de pannes (critère principal « temps réel »).
# Méthode : modèles appris sur des participants PROPRES ; pannes injectées sur
# une fraction des essais de TEST de chaque participant (graines fixes), puis
# normalisation par sujet recalculée (la panne contamine aussi les médianes,
# comme en vrai). Fiabilité de chaque capteur = plausibilité + croyance
# épistémique apprise sur la tâche artefact des sujets d'ENTRAÎNEMENT du pli
# (si disponible). Systèmes : ridge multimodal aveugle ; ridge avec imputation
# (caractéristiques d'un capteur non fiable -> absentes -> médiane du train) ;
# ridge routé (capteurs choisis par NOESIS, trusted_modalities) ; théorie
# experte NOESIS avec sape des règles du capteur non fiable ; même théorie
# sans sape (ablation). Balanced accuracy et AUC moyennes par sujet ; critère
# principal (gsr_disconnected) : dégradation 0 % -> 50 % de NOESIS <= 2 pts ET
# inférieure d'au moins 3 pts à celle du ridge aveugle, IC 95 % par bootstrap
# sur les sujets. Pannes trompeuses (gsr_short, eeg_movement) : exploratoires ;
# bénéfice de la sape = perte sans sape - perte avec sape ; bénéfice du
# routage = perte du ridge aveugle - perte du ridge routé.
def failure_experiment(raw_rows: list[dict], splits: list,
                       kinds: tuple = ("gsr_disconnected", "ecg_lost", "gsr_short", "eeg_movement"),
                       artefacts_raw: list[dict] | None = None,
                       epistemic_kbs: list | None = None) -> dict:
    norm = normalize_by_participant if NORMALIZE == "participant" else (lambda r: [dict(x) for x in r])
    clean = norm(raw_rows)
    systems = ("ridge_blind", "ridge_imputed", "ridge_routed", "noesis_sapping", "noesis_no_sapping")
    sensor = {"gsr_disconnected": "gsr", "gsr_short": "gsr", "ecg_lost": "ecg", "eeg_movement": "eeg"}
    by_person = group_indices(raw_rows)
    pools = {}
    for a in artefacts_raw or []:
        if a.get("label") != "rest":
            pools.setdefault(a["participant"], []).append(a)
    prepared = []
    for k, (ids_train, ids_test) in enumerate(splits):   # alpha et prior appris une fois, sur le train propre
        train = [clean[i] for i in ids_train]
        cv = cross_validate(train, verbose=False)
        p_train = subject_prior_high(train)
        prior = float(np.mean([r["label"] == "high" for r in train]))
        kb = epistemic_kbs[k] if epistemic_kbs else None
        prepared.append((train, ids_test, cv["selected_alpha"], p_train, prior, kb))
    report = {"protocol": "train propre ; pannes sur les essais de test ; 5 graines ; "
                          "normalisation par sujet recalculée après panne ; fiabilité = "
                          "plausibilité + croyance épistémique apprise (sujets d'entraînement)",
              "pipeline": PIPELINE, "epistemic": bool(epistemic_kbs), "kinds": {}}
    # Une tâche par (panne, niveau, graine), calculée en parallèle : chacune a
    # ses propres tirages (graines fixes), les sorties sont réassemblées dans
    # l'ordre de la boucle séquentielle d'origine -> résultats identiques.
    run = [k for k in kinds if not (k == "eeg_movement" and not pools)]
    tasks = [(kind, level, seed) for kind in run for level in FAILURE_LEVELS
             for seed in range(1 if level in (0.0, 1.0) else FAILURE_SEEDS)]
    _FAIL_STATE.update(raw_rows=raw_rows, by_person=by_person, pools=pools,
                       prepared=prepared, norm=norm, sensor=sensor)
    try:
        outputs = dict(zip(tasks, parallel_map(_failure_replicate, tasks)))
    finally:
        _FAIL_STATE.clear()
    for kind in kinds:
        if kind not in run:
            report["kinds"][kind] = {"status": "SKIPPED_NO_ARTEFACT_WINDOWS"}
            continue
        per_level = {}
        for level in FAILURE_LEVELS:
            seeds = 1 if level in (0.0, 1.0) else FAILURE_SEEDS
            ba = {s: {} for s in systems}
            auc = {s: {} for s in systems}
            detected = []
            for seed in range(seeds):
                for fold_detected, fold_subjects in outputs[(kind, level, seed)]:
                    detected += fold_detected
                    for name, subj in fold_subjects.items():
                        for person, v in subj.items():
                            ba[name].setdefault(person, []).append(v["ba"])
                            auc[name].setdefault(person, []).append(v["auc"])
            per_level[level] = {"ba": {s: {p: float(np.mean(v)) for p, v in ba[s].items()} for s in systems},
                                "auc": {s: {p: float(np.mean(v)) for p, v in auc[s].items()} for s in systems},
                                "failure_detected": round(float(np.mean(detected)), 4) if detected else None}
        people = sorted(per_level[0.0]["ba"]["ridge_blind"])
        mean = lambda lv, metric, s: round(float(np.mean([per_level[lv][metric][s][p] for p in people])), 4)
        drop = {s: np.asarray([per_level[0.0]["ba"][s][p] - per_level[.5]["ba"][s][p] for p in people])
                for s in systems}
        gap = drop["ridge_blind"] - drop["noesis_sapping"]
        sapping = drop["noesis_no_sapping"] - drop["noesis_sapping"]
        routing = drop["ridge_blind"] - drop["ridge_routed"]
        boot = np.random.default_rng(SEED + 7).integers(0, len(people), (2000, len(people)))
        ci = lambda x: [round(float(q), 4) for q in np.quantile(x[boot].mean(axis=1), [.025, .975])]
        report["kinds"][kind] = {
            "role": "critère principal" if kind == "gsr_disconnected" else
                    "exploratoire (panne trompeuse)" if kind in ("gsr_short", "eeg_movement") else "secondaire",
            "mean_subject_ba": {s: {str(lv): mean(lv, "ba", s) for lv in FAILURE_LEVELS} for s in systems},
            "mean_subject_auc": {s: {str(lv): mean(lv, "auc", s) for lv in FAILURE_LEVELS} for s in systems},
            "failure_detected_fraction": {str(lv): per_level[lv]["failure_detected"] for lv in FAILURE_LEVELS},
            "ba_drop_0_to_50": {s: round(float(drop[s].mean()), 4) for s in systems},
            "noesis_drop_ci95": ci(drop["noesis_sapping"]),
            "ridge_minus_noesis_drop": round(float(gap.mean()), 4), "ridge_minus_noesis_drop_ci95": ci(gap),
            "sapping_benefit": round(float(sapping.mean()), 4), "sapping_benefit_ci95": ci(sapping),
            "routing_benefit": round(float(routing.mean()), 4), "routing_benefit_ci95": ci(routing),
            "criterion_point": bool(drop["noesis_sapping"].mean() <= .02 and gap.mean() >= .03),
            "criterion_ci": bool(ci(drop["noesis_sapping"])[1] <= .02 and ci(gap)[0] >= .03)}
        r = report["kinds"][kind]
        print(f"[PANNES {kind}] BA 0→50 % : " + ", ".join(
            f"{s} {r['ba_drop_0_to_50'][s]:+.4f}" for s in systems)
            + f" | sape {r['sapping_benefit']:+.4f} {r['sapping_benefit_ci95']}"
            + f" | routage {r['routing_benefit']:+.4f} {r['routing_benefit_ci95']}"
            + f" | détectée à 50 % {r['failure_detected_fraction']['0.5']}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Piste « structure logique » : reconstruire final_emotion_label à partir des
# sources d'annotation par une théorie argumentative EXPERTE, zero-shot.
# ---------------------------------------------------------------------------
EMOTIONS = ("anger", "fear", "disgust", "sadness", "joy", "surprise", "excitement",
            "relaxation", "guilt", "sensuality", "curiosity", "neutral")
SOURCES = ("default_emotion_label", "expected_emotion_label", "self_reported_emotion_1",
           "self_reported_emotion_2", "self_reported_emotion_3")


# Rôle : perception valence-arousal du Dataset Paper (Supplementary) : une KDE
# gaussienne 2D par émotion (facteur de bande 0,2), ajustée sur les essais où
# l'émotion est l'auto-déclaration de rang 1 ; appartenance normalisée M_e,
# émotion prédite (argmax) et plus petit ensemble cumulant >= 78 %. Ajustée
# sur les participants d'entraînement du pli : le label final n'est pas lu.
def kde_memberships(train: list[dict], test: list[dict]) -> list[tuple[str | None, set, list]]:
    from scipy.stats import gaussian_kde

    kdes = {}
    for e in EMOTIONS:
        pts = np.asarray([(r["v"], r["a"]) for r in train
                          if r["s1"] == e and np.isfinite(r["v"]) and np.isfinite(r["a"])]).T
        if pts.size and pts.shape[1] >= 5 and np.linalg.matrix_rank(np.cov(pts)) == 2:
            kdes[e] = gaussian_kde(pts, bw_method=0.2)
    pairs = sorted({(r["v"], r["a"]) for r in test if np.isfinite(r["v"]) and np.isfinite(r["a"])})
    dens = (np.stack([kdes[e](np.asarray(pairs).T) if e in kdes else np.zeros(len(pairs))
                      for e in EMOTIONS], axis=1) if pairs and kdes else np.zeros((0, 12)))
    lookup = {}
    for pair, d in zip(pairs, dens):
        m = d / (d.sum() + 1e-12)
        order = np.argsort(-m)
        k = int(np.searchsorted(np.cumsum(m[order]), .78) + 1)
        lookup[pair] = (EMOTIONS[order[0]] if d.sum() > 0 else None,
                        {EMOTIONS[i] for i in order[:k]} if d.sum() > 0 else set(), m.tolist())
    return [lookup.get((r["v"], r["a"]), (None, set(), [0.0] * 12)) for r in test]


# Rôle : la procédure du Dataset Paper (Supplementary Fig. 3) écrite comme une
# théorie NOESIS, SANS AUCUN entraînement sur le label final. Chaque source
# applicable est un argument pour son émotion ; deux émotions différentes
# s'attaquent ; l'ordre de la procédure devient des priorités (méta-attaques) :
# accord KDE/attendu > auto-déclaration 1 > 2 > 3 (retenue si = KDE, dans
# l'ensemble 78 % ou = attendu) > attendu s'il est dans l'ensemble 78 % >
# défaut de la vidéo. Sans KDE valide, le repli n'est pas documenté : on prend
# auto-déclaration 1 puis attendu (choix déclaré). Décision par point fixe.
def expert_label_theory(row: dict, kde: tuple) -> dict:
    pred, members, _ = kde
    exp, s = row["expected"], [row["s1"], row["s2"], row["s3"]]
    args = []
    if pred is not None:
        if exp and pred == exp:
            args.append(("K_kde_agrees_expected", exp))
        for k, sk in enumerate(s, 1):
            if sk and (sk == pred or sk in members or sk == exp):
                args.append((f"S{k}_self_report", sk))
        if exp and exp in members:
            args.append(("X_expected_in_kde_set", exp))
    else:
        args += [(n, x) for n, x in (("F_self_report_1", s[0]), ("F_expected", exp)) if x]
    if row["default"]:
        args.append(("D_video_default", row["default"]))
    kb = {"rules": [{"id": a, "conclusion": lab, "conditions": [], "quality": {}} for a, lab in args],
          "priorities": [{"id": f"P_{a}_OVER_{b}", "stronger": a, "weaker": b, "conditions": []}
                         for i, (a, la) in enumerate(args) for b, lb in args[i + 1:] if la != lb]}
    verdict = reason_with_rules(kb, {})
    winner = next((t["rule_id"] for t in verdict["applicable_rules"] if t["state"] == "IN"), None)
    return {"decision": verdict["decision"], "status": verdict["status"], "winning_source": winner}


# Rôle : comparer, sur des participants jamais vus, la théorie experte
# zero-shot à des modèles ENTRAÎNÉS sur les mêmes sources : ridge one-hot
# (avec ou sans les scores KDE), règles NOESIS apprises (learn_rules +
# stabilité inter-sujets), et chaque source prise seule. Plis par participant.
def label_theory_experiment(label_path: Path) -> dict:
    df = pd.read_csv(label_path, na_values=["TESTSUBJECT"], low_memory=False)
    df = df[df["final_emotion_label"].notna()]
    clean = lambda x: str(x).strip().lower() if pd.notna(x) and str(x).strip().lower() in EMOTIONS else None
    rows = [{"participant": str(r["participant_id"]), "label": clean(r["final_emotion_label"]),
             "default": clean(r["default_emotion_label"]), "expected": clean(r["expected_emotion_label"]),
             "s1": clean(r["self_reported_emotion_1"]), "s2": clean(r["self_reported_emotion_2"]),
             "s3": clean(r["self_reported_emotion_3"]),
             "v": float(pd.to_numeric(r.get("rating_valence"), errors="coerce")),
             "a": float(pd.to_numeric(r.get("rating_arousal"), errors="coerce"))}
            for r in df.to_dict("records")]
    rows = [r for r in rows if r["label"]]
    onehot = [f"{k}={e}" for k in ("default", "expected", "s1", "s2", "s3") for e in EMOTIONS]
    for r in rows:
        r.update({f"{k}={e}": float(r[k] == e) for k in ("default", "expected", "s1", "s2", "s3")
                  for e in EMOTIONS})
        r.update(valence=r["v"], arousal=r["a"])
    hits = {k: [] for k in ("expert_theory", "ridge_sources", "ridge_sources_kde", "learned_rules",
                            "default_only", "expected_only", "self_report_1_else_default")}
    winners, learned_cov = Counter(), []
    for tr_i, te_i in participant_folds(rows, 4):
        train, test = [rows[i] for i in tr_i], [rows[i] for i in te_i]
        kde_tr, kde_te = kde_memberships(train, train), kde_memberships(train, test)
        for r, (_, _, m) in zip(train, kde_tr):
            r.update({f"kde_{e}": x for e, x in zip(EMOTIONS, m)})
        for r, (_, _, m) in zip(test, kde_te):
            r.update({f"kde_{e}": x for e, x in zip(EMOTIONS, m)})
        y = [r["label"] for r in test]
        expert = [expert_label_theory(r, k) for r, k in zip(test, kde_te)]
        winners.update(e["winning_source"] for e in expert)
        hits["expert_theory"] += [e["decision"] == t for e, t in zip(expert, y)]
        for name, cols in (("ridge_sources", onehot + ["valence", "arousal"]),
                           ("ridge_sources_kde", onehot + ["valence", "arousal"] + [f"kde_{e}" for e in EMOTIONS])):
            scores, labels = ridge_scores(train, test, cols, 1.0)
            hits[name] += [labels[i] == t for i, t in zip(np.argmax(scores, axis=1), y)]
        kb = learn_rules(train, onehot, "label", [int(i) + 2 for i in tr_i],
                         subjects=[r["participant"] for r in train])
        ruled = [reason_with_rules(kb, r) for r in test]
        learned_cov += [v["status"] == "SUPPORTED" for v in ruled]
        hits["learned_rules"] += [v["decision"] == t for v, t in zip(ruled, y)]
        hits["default_only"] += [r["default"] == t for r, t in zip(test, y)]
        hits["expected_only"] += [r["expected"] == t for r, t in zip(test, y)]
        hits["self_report_1_else_default"] += [(r["s1"] or r["default"]) == t for r, t in zip(test, y)]
    result = {"rows": len(rows), "participants": len({r["participant"] for r in rows}),
              "protocol": "4 plis par participant ; la théorie experte n'est entraînée sur rien "
                          "(seule la KDE valence-arousal est estimée, sur les auto-déclarations)",
              "accuracy": {k: round(float(np.mean(v)), 4) for k, v in hits.items()},
              "learned_rules_coverage": round(float(np.mean(learned_cov)), 4),
              "expert_winning_source": dict(winners.most_common())}
    print("[THEORIE LABEL]", json.dumps(result["accuracy"], ensure_ascii=False))
    return result


# Rôle : point d'entrée demandé exactement par le template HABS.
# Méthode : (1) exploration des BDF sample resting-state / artefact, (2) si
# présents, appariement strict et entraînement sur les labels emotion-video,
# (3) évaluation sans fuite d'identité, (4) écriture de résultats dans out_dir.
# Un seul code fonctionne localement et sur H100; le dossier de données
# reste en lecture seule. Les fichiers générés sont des RÉSULTATS, non des
# modules Python à ajouter au dépôt.
# Rôle : analyser UNE cible (TARGET en cours) à partir des essais notés déjà
# extraits ; sorties dans tdir. Renvoie l'évaluation et les traces de décision.
def run_target(rated: list[dict], artefacts_raw: list[dict], tdir: Path) -> tuple[dict, list]:
    tdir.mkdir(parents=True, exist_ok=True)
    labeled = [dict(r, label=target_label(r) if BINARY else r["label"]) for r in rated]
    labeled = [r for r in labeled if r["label"] is not None]
    id_cols = ["participant", "recording", "marker", "video", "label", "cohort", "rating_scale"]
    pd.DataFrame(labeled, columns=[*id_cols, *TABLE_FEATURES]).to_csv(
        tdir / "labeled_features.tsv", sep="\t", index=False)
    # Mêmes lignes, même ordre : les seuils des règles apprises s'y lisent.
    scaled = normalize_by_participant(labeled) if NORMALIZE == "participant" else labeled
    if NORMALIZE == "participant":
        pd.DataFrame(scaled, columns=[*id_cols, *TABLE_FEATURES]).to_csv(
            tdir / "labeled_features_zscore.tsv", sep="\t", index=False)
    print(f"[CIBLE {TARGET}] {len(labeled)} essais étiquetés, "
          f"{len({r['participant'] for r in labeled})} participants", flush=True)
    if len({r["participant"] for r in labeled}) < 3 or len({r["label"] for r in labeled}) < 2:
        print("[INFO] Pas assez de données étiquetées : aucune accuracy inventée.")
        return {"status": "NO_SUPERVISED_EMOTION_EVALUATION", "labeled_windows": len(labeled),
                "reason": ("Aucun modèle d'émotion n'est entraîné sur sample/ s'il manque "
                           "labels(_train).csv et/ou emotion-video BDF.")}, []
    artefacts = artefacts_raw
    if NORMALIZE == "participant" and artefacts_raw:
        # Fenêtres artefact exprimées par rapport aux essais émotionnels du sujet.
        artefacts = normalize_by_participant(artefacts_raw, reference=labeled)
        columns = ["participant", "recording", "instruction", "label", "onset_s", *TABLE_FEATURES]
        pd.DataFrame(artefacts, columns=columns).to_csv(
            tdir / "artefact_features_zscore.tsv", sep="\t", index=False)
    try:
        predictions, result, trace, knowledge = supervised_experiment(
            labeled, scaled, artefacts, artefacts_raw)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"status": "INSUFFICIENT_TRAINING_DATA", "reason": str(exc)}, []
    result["labeled_windows"] = len(labeled)
    pd.DataFrame(predictions).to_csv(tdir / "predictions.tsv", sep="\t", index=False)
    # Bases de connaissances apprises, au format du knowledge.json du lab :
    # brute (port fidèle) et filtrée par stabilité inter-sujets (v27.1) ;
    # une base par pli si HABS_FOLDS est actif.
    for name, filename in (("raw", "learned_rules.json"),
                           ("stable", "learned_rules_subject_stable.json")):
        for kb in knowledge[name]:
            kb["dataset"]["feature_table"] = (
                "labeled_features_zscore.tsv" if NORMALIZE == "participant" else "labeled_features.tsv")
        payload = {"folds": knowledge[name]} if FOLDS else knowledge[name][0]
        (tdir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                                allow_nan=False), encoding="utf-8")
    # Arguments épistémiques appris sur la tâche artefact, un par pli.
    (tdir / "learned_epistemic_rules.json").write_text(
        json.dumps({"folds": knowledge["epistemic"]}, ensure_ascii=False, indent=2,
                   allow_nan=False), encoding="utf-8")
    print(f"[RESULTATS {TARGET}]", json.dumps(result["headline"], ensure_ascii=False))
    for k, v in result.get("permutation_test", {}).get("metrics", {}).items():
        print(f"[PERMUTATION {TARGET}] {k}: observé {v['observed']} | nul moyen "
              f"{v['null_mean']} | q95 {v['null_q95']} | p = {v['p_value']}")
    return result, trace


# Rôle : point d'entrée de la plateforme. Une seule extraction des essais notés
# (deux notes par essai) et de la tâche artefact, puis une analyse complète par
# cible de TARGETS (valence, puis arousal), le budget de temps étant partagé.
def process(data_dir: Path, out_dir: Path) -> None:
    global TARGET, BINARY, PERM_DEADLINE
    if os.getenv('HABS_EXPERIMENT', '').lower() == 'noesis_full':
        noesis_full_process(Path(data_dir), Path(out_dir))
        return
    if os.getenv('HABS_EXPERIMENT', '').lower() == 'emotion12':
        emotion12_process(Path(data_dir), Path(out_dir))
        return
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Répertoire des données introuvable : {data_dir}")
    print("[HABS] Pipeline single-file multimodal + raisonnement NOESIS")
    print(f"[HABS] Racine={data_dir}, sortie={out_dir}, participants={SUBSET}, cibles={TARGETS}")
    # Chronométrage par étape et par participant, écrit dans metrics.json.
    timing, clock = {}, time.monotonic()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.monotonic()
        timing[f"{name}_s"] = round(now - clock, 1)
        clock = now
    demo = explore_unlabeled(data_dir)
    lap("demo")
    print(f"[DEMO] {len(demo)} fenêtres descriptives")

    # Hugging Face livre labels_train.csv ; DATASET.md annonce labels.csv dans
    # /data sur le GPU. On accepte les deux pour ne pas sauter l'apprentissage
    # en silence sur la plateforme.
    label_path = next((data_dir / n for n in ("labels_train.csv", "labels.csv")
                       if (data_dir / n).is_file()), None)
    print(f"[LABELS] fichier : {label_path.name if label_path else 'AUCUN'}")
    TARGET, BINARY = TARGETS[0], TARGETS[0] in ("valence", "arousal")
    labels = index_labels(label_path) if label_path else {}
    per_participant = {}
    rated = collect_labeled(data_dir, labels, per_participant)
    lap("extraction")
    if per_participant:
        secs = [v["seconds"] for v in per_participant.values()]
        timing["extraction_per_participant"] = {
            "participants": len(secs), "trials": sum(v["trials"] for v in per_participant.values()),
            "mean_s": round(float(np.mean(secs)), 2), "median_s": round(float(np.median(secs)), 2),
            "max_s": round(float(np.max(secs)), 2), "workers": permutation_workers(),
            "by_participant": {k: {**v, "seconds": round(v["seconds"], 2)} for k, v in per_participant.items()}}
    # Cohorte (labels) et échelle de notes (entière / continue) de chaque participant.
    cohort = {}
    if label_path is not None and rated:
        meta = pd.read_csv(label_path, usecols=["participant_id", "cohort"], low_memory=False)
        meta = meta[["participant_id", "cohort"]].dropna().drop_duplicates("participant_id")
        cohort = {str(k).strip(): int(v) for k, v in meta.values}
    scale = {}
    for r in rated:
        for d in ("valence", "arousal"):
            v = r.get(f"rating_{d}")
            if v is not None and v == v:
                scale[r["participant"]] = scale.get(r["participant"], True) and float(v).is_integer()
    for r in rated:
        r["cohort"] = cohort.get(r["participant"])
        r["rating_scale"] = None if r["participant"] not in scale else (
            "integer" if scale[r["participant"]] else "continuous")
    pd.DataFrame(rated, columns=["participant", "recording", "marker", "video", "label", "cohort",
                                 "rating_scale", "rating_valence", "rating_arousal", *TABLE_FEATURES]).to_csv(
        out_dir / "rated_features.tsv", sep="\t", index=False)
    report = {"mode": "LOCAL_SAMPLE_OR_SUPERVISED", "demo_windows": len(demo),
              "labels_file": label_path.name if label_path else None,
              "rated_windows": len(rated), "participants": len({r["participant"] for r in rated}),
              "participant_subset": SUBSET, "targets": TARGETS,
              "sampling": {"max_participants": MAX_PARTICIPANTS or None,
                           "max_trials_per_recording": MAX_TRIALS,
                           "window_seconds": WINDOW_SECONDS},
              "source_code": "process.py only"}
    # Théorie experte du label final (Dataset Paper) : tableau seul, sans BDF.
    if label_path is not None and os.getenv("HABS_LABEL_THEORY", "1") == "1":
        try:
            report["label_theory"] = label_theory_experiment(label_path)
            (out_dir / "label_theory.json").write_text(json.dumps(
                report["label_theory"], ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        except (ValueError, np.linalg.LinAlgError) as exc:
            report["label_theory"] = {"status": "FAILED", "reason": str(exc)}
        lap("label_theory")
    # Le sample déclenche déjà le raisonneur, même sans classification d'émotions.
    trace = []
    for row in demo:
        quality = reason_signal_quality(row)
        row["quality_assessment"] = quality["assessment"]
        trace.append({"task": row["task"], "participant": row["participant"],
                      "recording": row["recording"], "onset_s": row["onset_s"],
                      "reasoning_type": "SIGNAL_QUALITY_ONLY", **quality})
    report["sample_quality"] = dict(Counter(r["quality_assessment"] for r in demo))
    pd.DataFrame(demo, columns=["participant", "recording", "task", "instruction",
                                "onset_s", "quality_assessment", *TABLE_FEATURES]).to_csv(
        out_dir / "demo_features.tsv", sep="\t", index=False)
    # Tâche artefact des mêmes participants (une seule lecture pour toutes les
    # cibles) : base des arguments épistémiques.
    artefacts_raw = []
    if EPISTEMIC and len({r["participant"] for r in rated}) >= 3:
        artefacts_raw = collect_artefacts(data_dir, {r["participant"] for r in rated})
        pd.DataFrame(artefacts_raw, columns=["participant", "recording", "instruction", "label",
                                             "onset_s", *TABLE_FEATURES]).to_csv(
            out_dir / "artefact_features.tsv", sep="\t", index=False)
    report["artefact_windows"] = len(artefacts_raw)
    lap("artefacts")
    evaluations = {}
    for i, target in enumerate(TARGETS):
        TARGET, BINARY = target, target in ("valence", "arousal")
        # Budget restant partagé à parts égales entre les cibles restantes.
        now = time.monotonic()
        PERM_DEADLINE = now + max(0.0, START + TIME_BUDGET_S - now) / (len(TARGETS) - i)
        tdir = out_dir / target if len(TARGETS) > 1 else out_dir
        evaluations[target], target_trace = run_target(rated, artefacts_raw, tdir)
        if len(TARGETS) > 1:
            with (tdir / "reasoning.jsonl").open("w", encoding="utf-8") as f:
                for entry in target_trace:
                    f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            trace.extend(target_trace)
        lap(f"analysis_{target}")
    PERM_DEADLINE = None
    report["evaluations"] = evaluations
    if len(TARGETS) == 1:
        report["evaluation"] = evaluations[TARGETS[0]]
    report["preregistered"] = {t: e["preregistered"] for t, e in evaluations.items() if "preregistered" in e}
    with (out_dir / "reasoning.jsonl").open("w", encoding="utf-8") as f:
        for entry in trace:
            f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    lap("writing")
    timing["total_s"] = round(time.monotonic() - START, 1)
    report["timing"] = timing
    report["machine"] = machine_profile()
    print(f"[TEMPS] { {k: v for k, v in timing.items() if k != 'extraction_per_participant'} } | "
          f"extraction par participant : "
          f"{ {k: v for k, v in timing.get('extraction_per_participant', {}).items() if k != 'by_participant'} } "
          f"| machine {report['machine']}", flush=True)
    for t, v in report["preregistered"].items():
        print(f"[PRE-ENREGISTRE] {t} critère {v['criterion']} : {'ATTEINT' if v['met'] else 'NON ATTEINT'} "
              f"(AUC {v['observed_auc']}, p = {v['p_value']}, {v['replicates']} réplicats)", flush=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    print("[HABS] Terminé. Consulter metrics.json (critères pré-enregistrés), puis, par cible, "
          "predictions.tsv / learned_rules.json / reasoning.jsonl.")


# Rôle : vérifier sans EEG externe les invariants déterministes essentiels.
# Méthode : une sinusoïde 10 Hz synthétique doit être dominée par l'alpha;
# une attaque NOESIS doit bloquer un candidat, tandis qu'une méta-attaque
# doit neutraliser l'arête attaquée. Un contrôle de découpage vérifie que les
# participants du train et du test restent disjoints.
# ---------------------------------------------------------------------------
# Expérience indépendante : 12 émotions, double lecture EEG et fusion temporelle.
# H4 reste inchangé. --emotion12 ou HABS_EXPERIMENT=emotion12 active cette voie.
# Candidat de recherche, pas une preuve d'invention ou de supériorité.
# ---------------------------------------------------------------------------
E12_EXPERTS = ('raw', 'clean', 'spatial', 'ecg', 'gsr', 'resp')
E12_ALPHAS = (8., 64., 512.)


def e12_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    cm = np.zeros((12, 12), dtype=int)
    np.add.at(cm, (y, pred), 1)
    support, predicted = cm.sum(1), cm.sum(0)
    tp = cm.diagonal()
    recall = np.divide(tp, support, out=np.zeros(12), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(12), where=(support + predicted) > 0)
    return {'accuracy': float(tp.sum() / max(1, len(y))),
            'macro_f1_12': float(f1.mean()),
            'balanced_accuracy_present': float(recall[support > 0].mean()) if support.any() else None,
            'classes_present': int((support > 0).sum()),
            'classes_predicted': int((predicted > 0).sum()),
            'confusion': cm.tolist(),
            'per_class': {c: {'support': int(support[i]), 'predicted': int(predicted[i]),
                              'recall': float(recall[i]) if support[i] else None,
                              'f1': float(f1[i])} for i, c in enumerate(EMOTIONS)}}


def e12_splits(rows: list[dict], joint: bool = False, k: int = 4) -> list:
    people = sorted({r['participant'] for r in rows})
    if len(people) < 4:
        raise ValueError('Emotion12 exige au moins 4 participants pour la CV imbriquée.')
    subjects = np.random.default_rng(SEED).permutation(people)
    videos = sorted({str(r['video']).lower().split('/')[-1] for r in rows})
    buckets = [set(v) for v in np.array_split(np.random.default_rng(SEED + 1).permutation(videos), 2)]
    splits = []
    for held in np.array_split(subjects, min(k, len(people))):
        held = set(held)
        for vb in (buckets if joint else [set()]):
            tr, te = [], []
            for i, r in enumerate(rows):
                video = str(r['video']).lower().split('/')[-1]
                if r['participant'] in held and (not joint or video in vb):
                    te.append(i)
                elif r['participant'] not in held and (not joint or video not in vb):
                    tr.append(i)
            if not te or len({rows[i]['participant'] for i in tr}) < 2:
                raise ValueError('Pli vide ou trop peu de sujets après exclusion des vidéos.')
            splits.append((np.asarray(tr, int), np.asarray(te, int)))
    return splits


def e12_fit(x: np.ndarray, y: np.ndarray, test: np.ndarray, alpha: float,
            balanced: bool = True) -> np.ndarray:
    z, ztest = ridge_prepare(x, test)
    counts = np.bincount(y, minlength=12)
    weights = 1 / np.maximum(counts[y], 1) if balanced else np.ones(len(y))
    weights /= weights.mean()
    zw = z * np.sqrt(weights[:, None])
    gram = zw.T @ zw + np.diag([0.] + [alpha] * (z.shape[1] - 1))
    targets = np.eye(12)[y]
    logits = ztest @ np.linalg.solve(gram, z.T @ (targets * weights[:, None]))
    logits[:, counts == 0] = -np.inf
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def e12_temperature(p: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.maximum(p, 1e-30)) / temperature
    logits -= logits.max(1, keepdims=True)
    out = np.exp(logits) * (p > 0)
    return out / out.sum(1, keepdims=True)


def e12_fuse(p: np.ndarray, q: np.ndarray, weights: np.ndarray,
             prior: np.ndarray, penalty: float) -> np.ndarray:
    """Deux premières lectures = EEG avant/après nettoyage ; aucune étiquette ici."""
    effective = np.clip(q, 0, 1) * weights[None, :]
    midpoint = (p[:, 0] + p[:, 1]) / 2
    js = sum(np.sum(v * (np.log(np.maximum(v, 1e-30)) -
                        np.log(np.maximum(midpoint, 1e-30))), axis=1)
             for v in (p[:, 0], p[:, 1])) / 2
    # L'absence d'une lecture ne doit pas pénaliser arbitrairement l'autre.
    both = (q[:, 0] > 0) & (q[:, 1] > 0)
    effective[:, :min(3, p.shape[1])] *= np.exp(-penalty * js * both)[:, None]
    total = effective.sum(1, keepdims=True)
    out = np.sum(p * effective[:, :, None], axis=1) / np.maximum(total, 1e-30)
    return np.where(total > 0, out, prior[None, :])


def e12_clean(x: np.ndarray, fs: float) -> tuple:
    """Filtre hors ligne ; rejette les canaux plats/saturés sans inventer de signal."""
    from scipy.signal import detrend
    finite = np.isfinite(x).all(1)
    safe = np.where(np.isfinite(x), x, 0.)
    centered = detrend(safe, axis=1)
    sd = centered.std(1)
    spread = np.percentile(centered, 99, axis=1) - np.percentile(centered, 1, axis=1)
    keep = finite & (sd > .05) & (sd < 150.) & (spread < 450.)
    if keep.sum() < 4 or fs <= 90:
        return np.empty((0, x.shape[1])), keep * False, 0.
    filtered = sosfiltfilt(butter(3, [1., 42.], fs=fs, btype='bandpass', output='sos'),
                         centered[keep], axis=1)
    filtered -= np.median(filtered, axis=0, keepdims=True)
    return filtered, keep, float(keep.mean())


def e12_signal_features(raw: dict) -> tuple[dict, dict]:
    """Caractéristiques uniquement du signal. Fenêtres alignées 0–4, 3–7, 6–10 s."""
    x, names, fs = raw['eeg'], raw['eeg_names'], raw['eeg_fs']
    features, quality = {}, {m: 0. for m in E12_EXPERTS}
    legacy = eeg_features(x[:, round(fs):round(7 * fs)], names, fs)
    features.update({f'raw__{k}': legacy.get(k, np.nan) for k in EEG_FEATURES})
    clean, keep, q = e12_clean(x, fs)
    quality['raw'] = max(0., 1 - legacy['eeg_bad_channel_fraction'] - legacy['eeg_flat_channel_fraction'])
    quality['clean'] = quality['spatial'] = q
    if q:
        selected = [n for n, ok in zip(names, keep) if ok]
        for j, (a, b) in enumerate(((0, 4), (3, 7), (6, 10))):
            part = clean[:, round(a * fs):round(b * fs)]
            f = eeg_features(part, selected, fs)
            features.update({f'clean__w{j}_{k}': f.get(k, np.nan) for k in EEG_FEATURES})
        freq, psd = welch(clean, fs=fs, nperseg=round(2 * fs), axis=1)
        band_mask = (freq >= 1) & (freq <= 42)
        total = np.trapezoid(psd[:, band_mask], x=freq[band_mask], axis=1)
        for band, (lo, hi) in BANDS.items():
            mask = (freq >= lo) & (freq <= hi)
            power = np.trapezoid(psd[:, mask], x=freq[mask], axis=1)
            # Spectres relatifs par électrode : conserve la topographie perdue par les médianes.
            for name, value in zip(selected, power / np.maximum(total, 1e-20)):
                features[f'spatial__{name}_{band}'] = float(np.log(max(value, 1e-12)))
    for modality in ('ecg', 'gsr', 'resp'):
        stream = raw.get(modality)
        if stream is None:
            continue
        signal, rate, unit = stream
        if not np.isfinite(signal).all() or np.ptp(signal) <= 1e-10:
            continue
        quality[modality] = 1.
        if modality == 'gsr':
            # La tension n'est PAS une conductance. Descripteurs de forme invariants
            # à une transformation affine positive ; pas de table tension->µS supposée.
            if unit.lower() not in ('uv', 'µv', 'μv', 'mv', 'v', 'us', 'µs', 'μs'):
                quality[modality] = 0.
                continue
            scale = max(float(np.std(signal)), 1e-12)
            v = (signal - np.median(signal)) / scale
            for j, (a, b) in enumerate(((0, 4), (3, 7), (6, 10))):
                part = v[round(a * rate):round(b * rate)]
                t = np.arange(len(part)) / rate; t -= t.mean()
                features[f'gsr__w{j}_level'] = float(np.median(part))
                features[f'gsr__w{j}_slope'] = float(t @ (part - part.mean()) / max(t @ t, 1e-12))
                features[f'gsr__w{j}_spread'] = float(np.std(part))
        elif modality == 'ecg':
            for j, (a, b) in enumerate(((0, 6), (4, 10), (0, 10))):
                part = signal[round(a * rate):round(b * rate)]
                f = physiological_features({'ecg': (part, rate, unit)})
                for name in ('ecg_bpm', 'ecg_rr_variability'):
                    features[f'ecg__w{j}_{name}'] = f[name]
            quality[modality] = float(np.isfinite(features.get('ecg__w2_ecg_bpm', np.nan)))
        else:
            # 10 s restent courts pour la respiration : descripteurs, pas une HRV clinique.
            v = (signal - np.median(signal)) / max(float(np.std(signal)), 1e-12)
            for j, (a, b) in enumerate(((0, 4), (3, 7), (6, 10))):
                part = v[round(a * rate):round(b * rate)]
                features[f'resp__w{j}_level'] = float(np.mean(part))
                features[f'resp__w{j}_spread'] = float(np.std(part))
    return features, quality


def e12_collect(data_dir: Path, out_dir: Path) -> tuple[list[dict], dict]:
    import pyedflib
    global TARGET, BINARY
    label_path = next((data_dir / n for n in ('labels_train.csv', 'labels.csv')
                       if (data_dir / n).is_file()), None)
    if label_path is None:
        raise ValueError('Emotion12 nécessite labels_train.csv ou labels.csv et les BDF emotion-video.')
    previous = TARGET, BINARY
    try:
        TARGET, BINARY = 'emotion', False
        labels = index_labels(label_path)
    finally:
        TARGET, BINARY = previous
    source = os.getenv('HABS_SOURCE', 'PREPROCESSED' if (data_dir / 'PREPROCESSED').is_dir() else 'CURATED').upper()
    subset = os.getenv('HABS_E12_SUBSET', 'dev').lower()
    if source not in ('CURATED', 'PREPROCESSED') or subset not in ('dev', 'confirmation', 'all'):
        raise ValueError('HABS_SOURCE / HABS_E12_SUBSET invalide.')
    audit = {'source': source, 'subset': subset, 'skipped': [], 'recordings': [],
             'calibration': Counter(), 'class_order': list(EMOTIONS), 'extraction_version': 1,
             'labels_sha256': hashlib.sha256(label_path.read_bytes()).hexdigest()}
    rows, people = [], set()
    for bdf in sorted(data_dir.glob(f'{source}/P*/P*_task-emotion-video_*.bdf')):
        person = bdf.parent.name
        if (subset == 'dev' and person not in DEV_PARTICIPANTS) or (
                subset == 'confirmation' and person in DEV_PARTICIPANTS):
            continue
        if MAX_PARTICIPANTS and person not in people and len(people) >= MAX_PARTICIPANTS:
            continue
        people.add(person)
        day = normal_day(bdf.name.split('_day-')[-1].split('_')[0])
        events = session_events(bdf, 'emotion-video')
        meta = json.loads(bdf.with_name(bdf.name.split('_task-')[0] + '_metadata.json').read_text())
        segments = meta['dataset_export']['segments']
        reference = {}
        rest = segments.get('resting-state', {})
        # Le repos doit être entièrement antérieur au segment vidéo. L'artefact de
        # P001 est POSTÉRIEUR : interdit ici comme calibration personnalisée causale.
        rest_path = bdf.with_name(rest.get('file', 'missing.bdf'))
        if (rest_path.is_file() and rest.get('metadata_time_origin_s', np.inf) +
                rest.get('duration_s', 0) <= segments['emotion-video']['metadata_time_origin_s']):
            try:
                with pyedflib.EdfReader(str(rest_path)) as reader:
                    layout = sensor_layout(rest_path, reader)
                    samples = []
                    for start in np.arange(0, min(60., reader.getFileDuration()) - 10., 10.):
                        f, _ = e12_signal_features(read_window(reader, layout, float(start), 10.))
                        samples.append(f)
                    if samples:
                        for key in set().union(*(r.keys() for r in samples)):
                            values = [r[key] for r in samples if key in r and np.isfinite(r[key])]
                            if values:
                                reference[key] = float(np.median(values))
            except (OSError, ValueError) as exc:
                audit['skipped'].append({'file': rest_path.name, 'reason': str(exc)})
        count = 0
        with pyedflib.EdfReader(str(bdf)) as reader:
            layout = sensor_layout(bdf, reader)
            duration = reader.getFileDuration()
            for event, onset in events:
                video = str(event.get('media_file', '')).strip().lower().split('/')[-1]
                info = labels.get((person, day, int(event['marker_id']), video))
                if info is None or info['label'] not in EMOTIONS or count >= MAX_TRIALS:
                    continue
                if float(event.get('duration_s') or 0) < 9.99 or onset + 10 > duration:
                    audit['skipped'].append({'file': bdf.name, 'marker': event['marker_id'], 'reason': 'moins de 10 s'})
                    continue
                try:
                    raw = read_window(reader, layout, onset, 10.)
                    f, q = e12_signal_features(raw)
                    # Référence Claude extraite sur exactement les mêmes essais.
                    old = featurize_window(reader, layout, onset + 1, 6.)
                    f.update({f'baseline__{key}': old.get(key, np.nan) for key in ALL_FEATURES})
                    f.update({key.split('__')[0] + '__rest_' + key.split('__', 1)[1]: value - reference[key]
                              for key, value in list(f.items()) if key in reference and not key.startswith('raw__')})
                    rows.append({'participant': person, 'recording': bdf.stem, 'day': day,
                                 'marker': int(event['marker_id']), 'video': video, 'label': info['label'],
                                 'onset_s': onset, 'rest_available': bool(reference), **f,
                                 **{f'quality__{m}': q[m] for m in E12_EXPERTS}})
                    audit['calibration']['preceding_rest' if reference else 'train_statistics_only'] += 1
                    count += 1
                except (ValueError, OSError) as exc:
                    audit['skipped'].append({'file': bdf.name, 'marker': event['marker_id'], 'reason': str(exc)})
        audit['recordings'].append({'file': bdf.name, 'trials': count})
        print(f'[EMOTION12] {bdf.name}: {count} essais, repos antérieur={bool(reference)}', flush=True)
    if not rows:
        raise ValueError(f'Aucun essai dans {source}, sous-ensemble {subset}. Vérifier les fichiers locaux.')
    path = out_dir / 'features.tsv'
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False)
    audit['features_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    audit['class_counts'] = dict(Counter(r['label'] for r in rows))
    (out_dir / 'extraction.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    return rows, audit


def e12_tuned_model(x: np.ndarray, y: np.ndarray, people: np.ndarray, test: np.ndarray,
                    balanced: bool = True) -> tuple:
    from scipy.optimize import minimize_scalar
    inner = np.array_split(np.random.default_rng(SEED + 2).permutation(sorted(set(people))),
                           min(3, len(set(people))))
    oof = {a: np.zeros((len(y), 12)) for a in E12_ALPHAS}
    for held in inner:
        val = np.isin(people, held); train = ~val
        for a in E12_ALPHAS:
            oof[a][val] = e12_fit(x[train], y[train], x[val], a, balanced)
    score = {a: e12_metrics(y, p.argmax(1))['macro_f1_12'] for a, p in oof.items()}
    alpha = max(E12_ALPHAS, key=lambda a: (score[a], a))
    def loss(log_temperature):
        p = e12_temperature(oof[alpha], np.exp(log_temperature))
        return -float(np.log(np.maximum(p[np.arange(len(y)), y], 1e-30)).mean())
    opt = minimize_scalar(loss, bounds=(-3., 3.), method='bounded')
    temperature = float(np.exp(opt.x))
    return (e12_temperature(e12_fit(x, y, test, alpha, balanced), temperature),
            e12_temperature(oof[alpha], temperature),
            {'alpha': alpha, 'temperature': temperature, 'inner_macro_f1_12': score[alpha]})


def e12_evaluate(rows: list[dict], joint: bool = False) -> tuple[dict, dict]:
    """Toute sélection est imbriquée. Les labels des lignes test ne sont lus qu'au bilan."""
    keys = sorted(set().union(*(r.keys() for r in rows)))
    columns = {m: [c for c in keys if c.startswith(m + '__')] for m in E12_EXPERTS}
    columns['claude_ridge'] = [f'baseline__{c}' for c in ALL_FEATURES]
    columns['claude_balanced'] = columns['claude_ridge']
    columns['early_fusion'] = sum((columns[m] for m in E12_EXPERTS), [])
    matrices = {m: feature_matrix(rows, cols) for m, cols in columns.items()}
    y = np.asarray([EMOTIONS.index(r['label']) for r in rows])
    people = np.asarray([r['participant'] for r in rows])
    q = feature_matrix(rows, [f'quality__{m}' for m in E12_EXPERTS])
    q = np.clip(np.nan_to_num(q), 0, 1)
    # Un expert sans caractéristiques observées n'obtient jamais de poids.
    for j, m in enumerate(E12_EXPERTS):
        q[:, j] *= np.isfinite(matrices[m]).any(1)
    names = [*columns, 'majority', 'uniform_fusion', 'quality_fusion', 'stability_fusion']
    probabilities = {m: np.zeros((len(rows), 12)) for m in names}
    seen = np.zeros(len(rows), int); folds = []
    for fi, (tr, te) in enumerate(e12_splits(rows, joint=joint)):
        model_info, val_predictions, test_predictions = {}, {}, {}
        for name, x in matrices.items():
            pt, pv, info = e12_tuned_model(x[tr], y[tr], people[tr], x[te], balanced=name != 'claude_ridge')
            model_info[name], val_predictions[name], test_predictions[name] = info, pv, pt
            probabilities[name][te] = pt
        pval = np.stack([val_predictions[m] for m in E12_EXPERTS], axis=1)
        ptest = np.stack([test_predictions[m] for m in E12_EXPERTS], axis=1)
        scores = np.asarray([model_info[m]['inner_macro_f1_12'] for m in E12_EXPERTS])
        weights = np.exp(6 * (scores - scores.max()))
        counts = np.bincount(y[tr], minlength=12).astype(float)
        prior = (counts + 1) / (len(tr) + 12)
        penalties = (0., 2., 8.)
        chosen = max(penalties, key=lambda penalty: (
            e12_metrics(y[tr], e12_fuse(pval, q[tr], weights, prior, penalty).argmax(1))['macro_f1_12'], -penalty))
        probabilities['majority'][te, counts.argmax()] = 1.
        probabilities['uniform_fusion'][te] = e12_fuse(ptest, (q[te] > 0).astype(float), np.ones(6), prior, 0.)
        probabilities['quality_fusion'][te] = e12_fuse(ptest, q[te], weights, prior, 0.)
        probabilities['stability_fusion'][te] = e12_fuse(ptest, q[te], weights, prior, chosen)
        seen[te] += 1
        folds.append({'fold': fi, 'train_participants': sorted(set(people[tr])),
                      'test_participants': sorted(set(people[te])), 'train_trials': len(tr), 'test_trials': len(te),
                      'train_classes': [EMOTIONS[i] for i in np.flatnonzero(counts)],
                      'test_videos_seen_in_train_fraction': float(np.mean([
                          rows[i]['video'] in {rows[j]['video'] for j in tr} for i in te])),
                      'penalty': chosen, 'weights': dict(zip(E12_EXPERTS, weights.tolist())), 'models': model_info})
        print(f'[EMOTION12 CV] {"sujets+vidéos" if joint else "sujets"} pli {fi + 1}, '
              f'train={len(tr)} test={len(te)} pénalité={chosen}', flush=True)
    if not np.all(seen == 1):
        raise AssertionError('Chaque essai doit être testé exactement une fois.')
    metrics = {name: e12_metrics(y, p.argmax(1)) for name, p in probabilities.items()}
    for name, p in probabilities.items():
        metrics[name]['log_loss'] = -float(np.log(np.maximum(p[np.arange(len(y)), y], 1e-30)).mean())
        metrics[name]['brier'] = float(np.mean(np.sum((p - np.eye(12)[y]) ** 2, axis=1)))
    # Incertitude par rééchantillonnage des SUJETS, évaluée sur les prédictions OOF figées.
    # Ce CI ne réentraîne pas les modèles et n'est pas un test par permutation.
    cms = {}
    comparators = ('claude_ridge', 'claude_balanced', 'early_fusion', 'quality_fusion')
    for name in (*comparators, 'stability_fusion'):
        cms[name] = np.asarray([e12_metrics(y[people == person], probabilities[name][people == person].argmax(1))['confusion']
                                for person in sorted(set(people))])
    def macro(cm):
        denom = cm.sum(0) + cm.sum(1)
        return float(np.divide(2 * cm.diagonal(), denom, out=np.zeros(12), where=denom > 0).mean())
    rng = np.random.default_rng(SEED + 3)
    boot = {name: [] for name in comparators}
    for _ in range(1000):
        ix = rng.integers(0, len(cms['stability_fusion']), len(cms['stability_fusion']))
        candidate = macro(cms['stability_fusion'][ix].sum(0))
        for name in boot:
            boot[name].append(candidate - macro(cms[name][ix].sum(0)))
    comparisons = {name: {'delta_macro_f1_12': metrics['stability_fusion']['macro_f1_12'] - metrics[name]['macro_f1_12'],
                          'paired_subject_bootstrap_ci95': np.quantile(values, [.025, .975]).tolist()}
                   for name, values in boot.items()}
    return {'protocol': 'crossed participant/video holdout' if joint else 'participant holdout',
            'folds': folds, 'metrics': metrics, 'comparisons': comparisons,
            'feature_counts': {m: len(c) for m, c in columns.items()}}, probabilities


def e12_documents(report: dict, out_dir: Path) -> None:
    """Livrables de recherche, générés à partir des résultats, jamais de chiffres inventés."""
    evaluation = report['evaluations']['subjects']
    metrics = evaluation['metrics']; candidate = metrics['stability_fusion']
    primary = evaluation['comparisons']['claude_ridge']
    ci = primary['paired_subject_bootstrap_ci95']
    interpretation = ('Le gain principal reste incertain : son intervalle inclut zéro.' if ci[0] <= 0 <= ci[1]
                      else 'Le contraste exploratoire doit être confirmé sur de nouveaux sujets.')
    score_rows, class_rows = [], []
    for protocol, result in report['evaluations'].items():
        for model, result_metrics in result['metrics'].items():
            score_rows.append({'protocol': protocol, 'model': model,
                               **{k: result_metrics[k] for k in ('macro_f1_12', 'accuracy', 'classes_predicted', 'log_loss', 'brier')}})
            for emotion, values in result_metrics['per_class'].items():
                class_rows.append({'protocol': protocol, 'model': model, 'class': emotion, **values})
    pd.DataFrame(score_rows).to_csv(out_dir / 'scores.tsv', sep='\t', index=False)
    pd.DataFrame(class_rows).to_csv(out_dir / 'classes.tsv', sep='\t', index=False)
    lines = ['# Emotion12 : double lecture EEG et fusion temporelle', '',
             '**Statut : étude exploratoire de développement.**', '',
             f"{report['trials']} essais, {report['participants']} identifiants participants, source {report['extraction']['source']}.",
             '', '## Résumé',
             'Nous évaluons une fusion de lectures EEG avant/après nettoyage et de signaux ECG, GSR et respiration. '
             'La qualité physique et le désaccord EEG modulent les contributions. Les fenêtres temporelles '
             'décrivent la dynamique de la réponse, sans prétendre identifier un délai physiologique causal.',
             f"Macro-F1 de la méthode proposée : {candidate['macro_f1_12']:.4f}. "
             f"Classes prédites : {candidate['classes_predicted']}/12. {interpretation}",
             '', '## Introduction',
             'Question : cette double lecture améliore-t-elle la reconnaissance de 12 catégories sur des '
             'participants exclus de l’apprentissage ? Le score de reconstruction des annotations de Claude '
             '(95,12 %) concerne une autre tâche et ne constitue pas du décodage physiologique.',
             '', '## Méthodes',
             'Appariement participant/jour/marqueur/vidéo ; final_emotion_label comme cible, TESTSUBJECT et '
             'essais signalés exclus. Aucun nom de vidéo, code marqueur, note ou auto-déclaration ne sert '
             'de prédicteur. Les fenêtres restent dans les 10 secondes de vidéo ; une ligne par essai.',
             'Référence : ridge utilisant les caractéristiques de Claude, avec standardisation apprise sur '
             'le train uniquement. Il s’agit d’une adaptation à 12 classes, pas d’une reproduction du '
             'score binaire historique. Nouvelle EEG : retrait de dérive, rejet des canaux plats/saturés, '
             'filtre 1–42 Hz bidirectionnel ; spectres par électrode et fenêtres 0–4, 3–7 et 6–10 s. '
             'La GSR utilise des descripteurs de forme normalisés et aucune conversion tension/conductance '
             'non documentée. Les statistiques physiologiques sur 10 s restent descriptives.',
             'Un repos entièrement antérieur au segment vidéo fournit des contrastes quand il existe. '
             'Sinon, les statistiques d’entraînement sont utilisées. Aucun artefact ultérieur du sujet '
             'test n’est utilisé comme calibration. L’oculométrie est exclue tant que son alignement '
             'temporel n’est pas vérifié.',
             'Six experts ridge équilibrés ; référence Claude non équilibrée, contrôle Claude équilibré et concaténation équilibrée. '
             'Régularisation {8,64,512} choisie en 3 plis internes par participant sur le macro-F1. '
             'Température ajustée par log-loss sur les prédictions internes hors pli. Poids de fusion '
             'exp(6×macro-F1 interne), qualité physique, pénalité de divergence Jensen–Shannon EEG '
             '{0,2,8}, sélectionnée dans le train uniquement. Calibration évaluée par Brier/log-loss ; '
             'une température ajustée ne garantit pas des probabilités bien calibrées.',
             'Évaluation : 4 plis par identifiant participant ; contrôle supplémentaire croisant '
             '4 groupes participants et 2 groupes vidéos. Toutes les prédictions sont hors pli. '
             'Macro-F1 sur les 12 classes fixes, rappels, supports, matrice de confusion. Intervalle '
             'apparié à 95 % par 1000 bootstraps de sujets sur prédictions figées ; il ne représente '
             'ni un réentraînement bootstrap ni un test nul de toute la chaîne.',
             '', '## Résultats', '', '| Modèle | Macro-F1 /12 | Accuracy | Classes prédites |',
             '|---|---:|---:|---:|']
    lines += [f"| {name} | {m['macro_f1_12']:.4f} | {m['accuracy']:.4f} | {m['classes_predicted']} |"
              for name, m in metrics.items()]
    for protocol, result in report['evaluations'].items():
        lines += ['', f'### Comparaisons : {protocol}']
        for name, comp in result['comparisons'].items():
            lo, hi = comp['paired_subject_bootstrap_ci95']
            lines.append(f"- Proposée − {name} : {comp['delta_macro_f1_12']:+.4f}, IC95 sujets [{lo:+.4f}, {hi:+.4f}].")
    lines += ['', '## Discussion et limites',
              'Cette combinaison est une proposition de recherche, pas une invention mondiale établie. '
              'Alignement EEG, nettoyage et fusion robuste ont des antériorités. Les ablations sans '
              'pénalité et sans pondération restent publiées même si elles battent la proposition. '
              'La présence des 12 catégories ne prouve pas leur reconnaissance : vérifier le rappel '
              'de chaque classe. Les sujets locaux ont déjà servi au développement antérieur ; une '
              'confirmation indépendante est nécessaire. Les identifiants peuvent désigner une même '
              'personne dans plusieurs cohortes : sans correspondance fournie par les organisateurs, '
              'l’indépendance interindividuelle complète ne peut être garantie.',
              'Le filtrage bidirectionnel et l’usage de la vidéo entière rendent cette branche hors ligne. '
              'Elle ne démontre ni une performance en streaming ni une correction validée des artefacts. '
              'Le repos et les artefacts sont absents du dossier local des 23 sujets : la personnalisation '
              'par repos n’y est donc pas évaluée. Les labels finaux sont dérivés ; la généralisation '
              'aux auto-déclarations et la robustesse aux corruptions du signal doivent être évaluées séparément.',
              '', '## Reproduction', '```bash',
              'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python process.py --self-test',
              'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HABS_SOURCE=CURATED HABS_E12_SUBSET=dev \\\n  .venv/bin/python process.py --emotion12 --data data --out out/emotion12', '```',
              'Le contrat HABS reste process(data_dir, out_dir). HABS_EXPERIMENT=emotion12 active '
              'cette expérience via ce contrat. Les valeurs par défaut conservent H4 ; la plateforme '
              'ne transmettant pas les variables locales, le choix du profil GPU doit être explicite '
              'avant une soumission. Aucun job distant n’a été soumis par cette analyse.',
              '', '## Prochaine confirmation',
              'Figer la méthode et les comparateurs avant lecture des nouveaux signaux. Utiliser '
              'HABS_E12_SUBSET=confirmation et la même source ; ne pas comparer CURATED et PREPROCESSED '
              'sur des jeux différents. Vérifier la couverture des classes, la correspondance des '
              'personnes entre cohortes et les droits de calibration. Préenregistrer les critères et '
              'rejouer la chaîne complète sous permutations bloquées adaptées au protocole.',
              '', '## Antériorités',
              '- Alignement EEG : https://arxiv.org/abs/1808.05464',
              '- rASR : https://pmc.ncbi.nlm.nih.gov/articles/PMC6499032/',
              '- MMQ-Net : https://papers.miccai.org/miccai-2025/0602-Paper0029.html',
              '- Contrôle des vidéos : https://arxiv.org/abs/2610.28422',
              '', '## Présentation',
              'Le PowerPoint et son PDF constituent le support à commenter. L’enregistrement de la '
              'présentation, demandé par le hackathon, reste à réaliser par l’équipe. Le compte rendu '
              'ne constitue pas encore une soumission finale validée sur la cohorte de confirmation.',
              'Dépendances de rendu facultatives : matplotlib pour les PDF/figures ; python-pptx pour '
              'le PowerPoint éditable. L’analyse NumPy/SciPy fonctionne sans python-pptx.']
    (out_dir / 'RESEARCH_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        import textwrap
        fig1, ax = plt.subplots(figsize=(11, 6))
        labels = list(metrics)
        ax.barh(labels, [metrics[n]['macro_f1_12'] for n in labels], color=['#197c89' if n == 'stability_fusion' else '#617388' for n in labels])
        ax.set_xlabel('Macro-F1 (12 classes)'); ax.set_title('Prédictions hors participant — étude exploratoire')
        fig1.tight_layout(); fig1.savefig(out_dir / 'figure1_models.png', dpi=170)
        fig2, ax = plt.subplots(figsize=(10, 9))
        cm = np.asarray(candidate['confusion']); denom = cm.sum(1, keepdims=True)
        im = ax.imshow(cm / np.maximum(denom, 1), vmin=0, vmax=1, cmap='Blues')
        ax.set_xticks(range(12), EMOTIONS, rotation=55, ha='right'); ax.set_yticks(range(12), EMOTIONS)
        ax.set_xlabel('Classe prédite'); ax.set_ylabel('Classe annotée'); ax.set_title('Rappel par classe — fusion proposée')
        for i in range(12):
            for j in range(12):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=7,
                        color='white' if cm[i, j] / max(1, denom[i, 0]) > .5 else 'black')
        fig2.colorbar(im, ax=ax); fig2.tight_layout(); fig2.savefig(out_dir / 'figure2_confusion.png', dpi=170)
        # 4 pages de texte + 2 figures, dans les limites du guide (2–5 pages + figures).
        results_text = [f"{n} : macro-F1 {m['macro_f1_12']:.4f} ; accuracy {m['accuracy']:.4f}." for n, m in metrics.items()]
        results_text += [interpretation,
                        'Le contrôle sujets + vidéos doit être confronté à la référence équilibrée ; '
                        'un avantage sur la seule référence non équilibrée ne prouve pas un gain dû à la nouvelle méthode.']
        sections = [('Résumé et question', [p.replace('**', '') for p in lines[2:lines.index('## Méthodes')] if not p.startswith('##')]),
                    ('Méthodes', lines[lines.index('## Méthodes') + 1:lines.index('## Résultats')]),
                    ('Résultats', results_text + [f"Différence vs {n} : {c['delta_macro_f1_12']:+.4f}, "
                      f"IC95 [{c['paired_subject_bootstrap_ci95'][0]:+.4f}, {c['paired_subject_bootstrap_ci95'][1]:+.4f}]."
                      for n, c in evaluation['comparisons'].items()]),
                    ('Discussion', lines[lines.index('## Discussion et limites') + 1:lines.index('## Reproduction')] +
                     ['Antériorités : He & Wu, arXiv:1808.05464 ; Blum et al., 2019, rASR, '
                      'PMC6499032 ; Xu et al., MICCAI 2025, MMQ-Net ; Xu & Plataniotis, arXiv:2610.28422.'])]
        def text_page(title, paragraphs, size=(8.27, 11.69), width=100, fontsize=9):
            fig = plt.figure(figsize=size); fig.text(.07, .95, title, fontsize=16, weight='bold', va='top')
            text = '\n\n'.join(textwrap.fill(p, width=width) for p in paragraphs if p)
            fig.text(.07, .90, text, fontsize=fontsize, va='top', linespacing=1.25)
            return fig
        with PdfPages(out_dir / 'research_summary.pdf') as pdf:
            for title, paragraphs in sections:
                fig = text_page(title, paragraphs); pdf.savefig(fig); plt.close(fig)
            pdf.savefig(fig1); pdf.savefig(fig2)
        with PdfPages(out_dir / 'presentation.pdf') as pdf:
            slides = [('12 émotions à partir des signaux', [lines[4], lines[7], lines[8]]),
                      ('Ce que l’audit a changé', ['95,12 % : reconstruction des annotations, pas décodage des capteurs.',
                       'Conversion GSR non confirmée. Normalisation historique transductive. Pas de validation 12 classes complète.',
                       'Décision : séparer une expérience nouvelle du protocole H4 figé.']),
                      ('Méthode proposée', ['Deux lectures EEG avant/après nettoyage ; trajectoires temporelles et topographie.',
                       'Experts EEG, ECG, GSR, respiration ; poids, températures et désaccord réglés dans le train.',
                       'Contrastes de repos seulement si antérieur. Aucun label test comme entrée.']),
                      ('Validation et apprentissages', ['4 plis sujets ; contrôle sujets + vidéos inconnus.',
                       'Macro-F1, 12 rappels, bootstrap sujets. Comparaisons et résultats négatifs conservés.',
                       'Prochaine étape : confirmation sur nouveaux sujets, puis calibration, artefacts et streaming.'])]
            for title, paragraphs in slides:
                fig = text_page(title, paragraphs, (13.33, 7.5), 85, 16); pdf.savefig(fig); plt.close(fig)
            pdf.savefig(fig1); pdf.savefig(fig2)
        plt.close(fig1); plt.close(fig2)
        (out_dir / 'presentation_notes.md').write_text('\n\n'.join(
            f'## Diapositive {i + 1} — {title}\n' + '\n'.join(paragraphs)
            for i, (title, paragraphs) in enumerate(slides)) +
            '\n\n## Figures\nDécrire les ablations, puis les rappels des 12 classes. '
            'Ne pas présenter le fait de prédire toutes les classes comme une reconnaissance fiable.\n' +
            interpretation, encoding='utf-8')
        try:
            from pptx import Presentation
            from pptx.util import Inches, Pt
            from pptx.dml.color import RGBColor
            deck = Presentation(); deck.slide_width = Inches(13.333); deck.slide_height = Inches(7.5)
            for title, paragraphs in slides:
                slide = deck.slides.add_slide(deck.slide_layouts[6])
                box = slide.shapes.add_textbox(Inches(.6), Inches(.4), Inches(12), Inches(1))
                box.text_frame.text = title
                box.text_frame.paragraphs[0].font.size = Pt(32)
                box.text_frame.paragraphs[0].font.color.rgb = RGBColor.from_string('197C89')
                body = slide.shapes.add_textbox(Inches(.6), Inches(1.6), Inches(12), Inches(5.4)).text_frame
                body.word_wrap = True
                for i, paragraph in enumerate(paragraphs):
                    p = body.paragraphs[0] if i == 0 else body.add_paragraph()
                    p.text = paragraph; p.font.size = Pt(22); p.space_after = Pt(24)
                slide.notes_slide.notes_text_frame.text = '\n\n'.join(paragraphs)
            for name in ('figure1_models.png', 'figure2_confusion.png'):
                slide = deck.slides.add_slide(deck.slide_layouts[6])
                picture = slide.shapes.add_picture(str(out_dir / name), 0, 0, height=Inches(7.1))
                if picture.width > Inches(12.6):
                    picture.height = int(picture.height * Inches(12.6) / picture.width)
                    picture.width = Inches(12.6)
                picture.left = int((deck.slide_width - picture.width) / 2)
                picture.top = int((deck.slide_height - picture.height) / 2)
            deck.save(out_dir / 'presentation.pptx')
        except ImportError:
            print('[RENDU] python-pptx absent : présentation PDF disponible, PowerPoint non généré.')
    except ImportError:
        (out_dir / 'FIGURES_UNAVAILABLE.txt').write_text('Installer matplotlib pour produire les figures et PDF.')


def emotion12_process(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    cache = os.getenv('HABS_E12_FEATURES', '')
    if cache:
        path = Path(cache); audit = json.loads(path.with_name('extraction.json').read_text())
        if audit.get('extraction_version') != 1 or hashlib.sha256(path.read_bytes()).hexdigest() != audit['features_sha256']:
            raise ValueError('Cache Emotion12 modifié ou version incompatible ; réextraire les signaux.')
        rows = pd.read_csv(path, sep='\t').to_dict('records')
    else:
        rows, audit = e12_collect(data_dir, out_dir)
    report = {'status': 'EXPLORATORY_NOT_CONFIRMATORY', 'class_order': list(EMOTIONS),
              'trials': len(rows), 'participants': len({r['participant'] for r in rows}),
              'extraction': audit, 'evaluations': {}, 'permutation_test': 'NOT_RUN',
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'numpy_version': np.__version__}
    for name, joint in [('subjects', False), ('subjects_and_videos', True)]:
        result, predictions = e12_evaluate(rows, joint=joint)
        report['evaluations'][name] = result
        table = pd.DataFrame([{k: r[k] for k in ('participant', 'recording', 'marker', 'video', 'label')} for r in rows])
        for model, p in predictions.items():
            table[model] = [EMOTIONS[i] for i in p.argmax(1)]
        table.to_csv(out_dir / f'predictions_{name}.tsv', sep='\t', index=False)
        np.savez_compressed(out_dir / f'probabilities_{name}.npz', **predictions, class_order=np.asarray(EMOTIONS))
        report['seconds'] = time.monotonic() - started
        (out_dir / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    e12_documents(report, out_dir)
    print(f'[EMOTION12] Terminé : {out_dir / "RESEARCH_REPORT.md"}', flush=True)


def emotion12_self_test() -> None:
    """Invariants scientifiques : classes, fuite, masques et nettoyage."""
    rng = np.random.default_rng(21)
    x = rng.normal(size=(48, 4))
    y = np.tile([0, 1], 24)
    scores = e12_fit(x, y, x[:5], 8.0)
    assert scores.shape == (5, 12) and np.isfinite(scores).all()
    assert np.allclose(scores.sum(1), 1) and np.all(scores[:, 2:] == 0)
    m = e12_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert np.isclose(m['balanced_accuracy_present'], .75)
    assert np.isclose(m['macro_f1_12'], (2 / 3 + .8) / 12)
    rows = [{'participant': f'P{i // 12}', 'video': f'v{i % 4}', 'label': EMOTIONS[i % 12]}
            for i in range(72)]
    for tr, te in e12_splits(rows, joint=True):
        assert not {rows[i]['participant'] for i in tr} & {rows[i]['participant'] for i in te}
        assert not {rows[i]['video'] for i in tr} & {rows[i]['video'] for i in te}
    p = rng.dirichlet(np.ones(12), size=(6, 3))
    q = np.ones((6, 3)); q[:, 1] = 0
    prior = np.arange(1, 13, dtype=float); prior /= prior.sum()
    fused = e12_fuse(p, q, np.ones(3), prior, 2.)
    changed = p.copy(); changed[:, 1] = rng.dirichlet(np.ones(12), size=6)
    assert np.allclose(fused, e12_fuse(changed, q, np.ones(3), prior, 2.))
    assert np.allclose(e12_fuse(p, q * 0, np.ones(3), prior, 2.), prior)
    fs = 250.; t = np.arange(2500) / fs
    sig = np.stack([20 * np.sin(2*np.pi*10*t + phase) for phase in [0, .5, 1, 2, 3, 4]])
    sig[0] += 1000 * np.sin(2*np.pi*1.5*t)
    cleaned, keep, quality = e12_clean(sig, fs)
    assert not keep[0] and keep[1:].all() and 0 < quality < 1
    assert cleaned.shape[0] == 5 and np.max(np.abs(cleaned)) < 100
    assert e12_clean(np.zeros_like(sig), fs)[2] == 0
    # Un signal alpha conservé après rejet du canal corrompu.
    freq, power = welch(cleaned, fs=fs, nperseg=500, axis=1)
    assert np.all(np.abs(freq[np.argmax(power, axis=1)] - 10.) < 1.)
    # Classe manquante, features toutes absentes, extrêmes test : train inchangé.
    missing = e12_fit(np.full((24, 3), np.nan), np.tile([0, 1], 12), np.full((2, 3), np.nan), 8.)
    assert np.allclose(missing[:, :2], .5) and np.all(missing[:, 2:] == 0)
    original = e12_fit(x, y, x[:5], 8.)
    with_outlier = e12_fit(x, y, np.vstack([x[:5], [1e12] * 4]), 8.)
    assert np.allclose(original, with_outlier[:5])
    # Identité vidéo invariante au chemin et à la casse.
    aliased = [dict(r, video=('DIR/' + r['video'].upper()) if i % 2 else r['video'])
               for i, r in enumerate(rows)]
    for tr, te in e12_splits(aliased, joint=True):
        canon = lambda i: aliased[i]['video'].lower().split('/')[-1]
        assert not {canon(i) for i in tr} & {canon(i) for i in te}
    # Bout en bout synthétique : les métadonnées/labels test ne doivent pas entrer
    # dans les modèles. Modifier les labels du premier pli ne change pas ses scores.
    toy = []
    for i in range(48):
        c = i % 12
        toy.append({'participant': f'S{i // 12}', 'video': f'v{c}', 'label': EMOTIONS[c],
                    **{f'raw__f{j}': float(c == j) for j in range(12)},
                    **{f'clean__f{j}': float(c == j) for j in range(12)},
                    **{f'quality__{m}': float(m in ('raw', 'clean')) for m in E12_EXPERTS}})
    from contextlib import redirect_stdout
    import io
    first_test = e12_splits(toy)[0][1]
    changed = [dict(r) for r in toy]
    for i in first_test:
        changed[i]['label'] = EMOTIONS[(EMOTIONS.index(changed[i]['label']) + 3) % 12]
    with redirect_stdout(io.StringIO()):
        _, p1 = e12_evaluate(toy)
        _, p2 = e12_evaluate(changed)
    assert np.allclose(p1['stability_fusion'][first_test], p2['stability_fusion'][first_test])
    assert np.mean(p1['raw'].argmax(1) == np.tile(np.arange(12), 4)) == 1.
    print('EMOTION12 SELF-TEST OK : 12 classes, plis sujets/vidéos, capteurs absents, nettoyage.')


# ---------------------------------------------------------------------------
# NOESIS expertise globale, étapes 1–2 : structure apprise, inférence U1 exacte.
# Le catalogue décrit des observations physiques ; I/O sont support/défaite.
# ---------------------------------------------------------------------------

def nf_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def nf_verify(graph: dict, catalog: dict) -> dict:
    """Refuser un graphe incompatible AVANT la complétion (NOESIS v6, §5.1)."""
    if graph.get('schema_version') != 1 or catalog.get('schema_version') != 1:
        raise ValueError('Version de graphe/catalogue incompatible')
    semantics = {'operator': 'U1_boolean', 'initial_state': [0, 0],
                 'premise_policy': 'closed_completion_def23', 'clamps': []}
    if graph.get('semantics') != semantics or graph.get('class_order') != list(EMOTIONS):
        raise ValueError('Sémantique ou ordre des classes incompatible')
    ns = graph['nodes']; ids = [n['id'] for n in ns]
    if len(ids) != len(set(ids)) or any(not n or n.startswith('completion:') for n in ids):
        raise ValueError('Identifiants dupliqués ou réservés')
    kinds = {n['id']: n['kind'] for n in ns}
    rels = graph['relations']; rid = {r['id'] for r in rels}
    if len(rid) != len(rels) or rid != {n for n, k in kinds.items() if k == 'relation'}:
        raise ValueError('Toute relation doit être un nœud distinct réifié')
    for r in rels:
        if r['source'] not in kinds or r['target'] not in kinds or r['source'] in rid:
            raise ValueError('Extrémité absente ou source non entité')
    premises = set(graph['premises'])
    if len(premises) != len(graph['premises']) or not premises <= set(ids):
        raise ValueError('Prémisses invalides')
    if premises & (rid | {r['target'] for r in rels}):
        raise ValueError('Prémisses attaquées avant complétion')
    if premises != set(catalog['predicates']):
        raise ValueError('Prémisses/catalogue désaccordés')
    for name, pred in catalog['predicates'].items():
        if (pred['field'] not in catalog['features'] or pred['op'] not in ('gt', 'lte')
                or not np.isfinite(pred['value']) or kinds.get(name) != 'observation'):
            raise ValueError('Prédicat invalide')
    if set(graph['candidates']) != set(EMOTIONS) or any(
            kinds.get(n) != 'candidate' for n in graph['candidates'].values()):
        raise ValueError('Douze candidats distincts requis')
    if len(set(graph['candidates'].values())) != 12:
        raise ValueError('Candidats dupliqués')
    return {'nodes': len(ids), 'relations': len(rels), 'premises': len(premises),
            'reified': True, 'entity_sources': True, 'classes': 12}


def nf_compile(theory: dict, catalog: dict) -> dict:
    """Compiler AND, soutien par double attaque et exceptions de tout ordre fini.

    Les conflits sont l'ontologie de la tâche mono-étiquette, jamais une loi
    biologique apprise. Une préférence attaque une relation NON clampée.
    """
    nodes, relations = {}, []
    def node(name, kind):
        if name in nodes:
            raise ValueError(f'Identifiant dupliqué : {name}')
        nodes[name] = {'id': name, 'kind': kind}
        return name
    def attack(name, source, target):
        node(name, 'relation')
        relations.append({'id': name, 'source': source, 'target': target})
    for p in sorted(catalog['predicates']):
        node(p, 'observation')
    rules = theory.get('rules', []); exceptions = theory.get('exceptions', [])
    preferences = theory.get('preferences', [])
    ids = [x['id'] for x in rules + exceptions + preferences]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', i) for i in ids):
        raise ValueError('IDs de théorie invalides ou dupliqués')
    by_rule = {r['id']: r for r in rules}
    by_exception = {r['id']: r for r in exceptions}
    by_preference = {r['id']: r for r in preferences}
    def argument(item, kind):
        arg = node('arg:' + item['id'], kind)
        conditions = item['conditions']
        if len(set(conditions)) != len(conditions) or not set(conditions) <= set(catalog['predicates']):
            raise ValueError('Conditions inconnues ou dupliquées')
        for j, p in enumerate(conditions):
            # Un bloqueur PAR CONJOINT : un bloqueur partagé serait un OR.
            blocker = node(f'block:{item["id"]}:{j}', 'applicability_blocker')
            attack(f'enable:{item["id"]}:{j}', p, blocker)
            attack(f'require:{item["id"]}:{j}', blocker, arg)
        return arg
    candidates = {}
    for emotion in EMOTIONS:
        candidates[emotion] = node('candidate:' + emotion, 'candidate')
        blocker = node('unsupported:' + emotion, 'decision_blocker')
        attack('default:' + emotion, blocker, candidates[emotion])
    for rule in rules:
        if rule['conclusion'] not in EMOTIONS or not rule['conditions']:
            raise ValueError('Règle émotionnelle sans condition/conclusion admissible')
        arg = argument(rule, 'emotion_argument')
        attack('support:' + rule['id'], arg, 'unsupported:' + rule['conclusion'])
    for a in rules:
        for b in rules:
            if a['conclusion'] != b['conclusion']:
                attack(f'conflict:{a["id"]}:{b["id"]}', 'arg:' + a['id'], 'arg:' + b['id'])
    for pref in preferences:
        winner, loser = pref['winner'], pref['loser']
        if (winner not in by_rule or loser not in by_rule or
                by_rule[winner]['conclusion'] == by_rule[loser]['conclusion']):
            raise ValueError('Préférence sans conflit admissible')
        arg = argument(pref, 'preference_argument')
        attack('effect:' + pref['id'], arg, f'conflict:{loser}:{winner}')
    for exc in exceptions:
        kind, target = exc['target_kind'], exc['target']
        if kind == 'rule' and target in by_rule:
            dst = 'arg:' + target
        elif kind == 'preference' and target in by_preference:
            dst = 'effect:' + target
        elif kind == 'exception' and target in by_exception:
            dst = 'effect:' + target
        else:
            raise ValueError('Cible d’exception inconnue')
        arg = argument(exc, 'exception_argument')
        attack('effect:' + exc['id'], arg, dst)
    graph = {'schema_version': 1, 'status': theory.get('status', 'COMPILED_THEORY'),
             'semantics': {'operator': 'U1_boolean', 'initial_state': [0, 0],
                           'premise_policy': 'closed_completion_def23', 'clamps': []},
             'class_order': list(EMOTIONS), 'nodes': sorted(nodes.values(), key=lambda n: n['id']),
             'relations': sorted(relations, key=lambda r: r['id']), 'premises': sorted(catalog['predicates']),
             'candidates': candidates, 'argument_conclusions': {'arg:' + r['id']: r['conclusion'] for r in rules},
             'theory': theory, 'catalog_sha256': nf_hash(catalog),
             'ontology': 'mutual_exclusion_of_final_labels_not_emotional_states'}
    nf_verify(graph, catalog)
    return graph


def nf_asserted(catalog: dict, facts: dict) -> set[str]:
    asserted = set()
    for name, pred in catalog['predicates'].items():
        try:
            value = float(facts.get(pred['field'], np.nan))
        except (ValueError, TypeError):
            continue
        if np.isfinite(value) and (value > pred['value'] if pred['op'] == 'gt' else value <= pred['value']):
            asserted.add(name)
    return asserted


def nf_infer(graph: dict, catalog: dict, facts: dict, *, detail: bool = True) -> dict:
    """Instancier des observations, résoudre depuis ⊥, rendre l'abstention explicite.

    Le chargeur/compilateur vérifie le schéma une fois ; le catalogue est lié au
    graphe à chaque appel pour éviter la réinterprétation silencieuse des seuils.
    """
    if graph['catalog_sha256'] != nf_hash(catalog):
        raise ValueError('Catalogue différent de celui du graphe')
    asserted = nf_asserted(catalog, facts)
    relations = [(r['id'], r['source'], r['target']) for r in graph['relations']]
    nodes, completed = closed_completion({n['id'] for n in graph['nodes']}, relations,
                                         graph['premises'], asserted)
    states, iterations, reached = solve_fixed_point(nodes, completed)
    if not reached or any(s == (1, 1) for s in states.values()):
        raise RuntimeError('Violation du point fixe booléen NOESIS')
    accepted = [c for c in EMOTIONS if states[graph['candidates'][c]] == (1, 0)]
    undecided = any(states[a] == (0, 0) for a in graph['argument_conclusions'])
    result = {'decision': accepted[0] if len(accepted) == 1 else 'ABSTAIN',
              'reason': 'unique_conclusion' if len(accepted) == 1 else
                        'incompatible_conclusions' if accepted else
                        'unresolved_conflict' if undecided else 'insufficient_evidence',
              'accepted_classes': accepted, 'iterations': iterations, 'fixed_point_reached': reached}
    if detail:
        result.update(asserted=sorted(asserted), states={n: list(states[n]) for n in sorted(states)},
                      effective_relations=[r for r, src, _ in completed if states[src][0] and states[r][0]],
                      accepted_arguments=[a for a in graph['argument_conclusions'] if states[a] == (1, 0)])
    return result


def nf_save(out_dir: Path, graph: dict, catalog: dict, provenance: dict, perception: dict) -> None:
    """JSON sans code exécutable ; manifeste écrit en dernier, hachages canoniques."""
    nf_verify(graph, catalog)
    if graph['catalog_sha256'] != nf_hash(catalog):
        raise ValueError('Catalogue incompatible')
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {'expertise_graph.json': graph, 'concept_catalog.json': catalog,
             'graph_provenance.json': provenance, 'perception.json': perception}
    manifest = {'schema_version': 1, 'class_order': list(EMOTIONS),
                'files': {name: nf_hash(value) for name, value in files.items()}}
    for name, value in {**files, 'bundle.json': manifest}.items():
        tmp = out_dir / (name + '.tmp')
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
        tmp.replace(out_dir / name)


def nf_load(out_dir: Path) -> dict:
    manifest = json.loads((out_dir / 'bundle.json').read_text())
    expected = {'expertise_graph.json', 'concept_catalog.json', 'graph_provenance.json', 'perception.json'}
    if (manifest.get('schema_version') != 1 or manifest.get('class_order') != list(EMOTIONS)
            or set(manifest.get('files', {})) != expected):
        raise ValueError('Manifeste de bundle incompatible')
    values = {}
    for name, digest in manifest['files'].items():
        value = json.loads((out_dir / name).read_text())
        if nf_hash(value) != digest:
            raise ValueError(f'Intégrité du bundle : {name}')
        values[name] = value
    graph, cat = values['expertise_graph.json'], values['concept_catalog.json']
    nf_verify(graph, cat)
    if graph['catalog_sha256'] != nf_hash(cat):
        raise ValueError('Catalogue incompatible avec le graphe')
    return {'graph': graph, 'catalog': cat, 'provenance': values['graph_provenance.json'],
            'perception': values['perception.json'], 'manifest': manifest}


NF_RECIPE = {'version': 2, 'rules_per_class': 4, 'beam': 6, 'max_conditions': 2,
             'min_support': 8, 'min_positive': 3, 'min_subjects': 2,
             'min_lift': 1.15, 'min_improving_fraction': .6, 'exception_depth': 3,
             'max_preferences': 128, 'seed': SEED}


def nf_trial_id(row: dict) -> str:
    # Vues appariées : la source CURATED/PREPROCESSED n'est PAS un nouvel essai.
    return '|'.join(str(row.get(k, '')) for k in ('participant', 'day', 'marker', 'video'))


def nf_features(rows: list[dict]) -> list[str]:
    """Allowlist de définitions physiques ; un préfixe seul n'autorise rien."""
    eeg = [f'eeg_{b}_{r}' for b in BANDS for r in REGIONS]
    eeg += [f'eeg_{b}_relative' for b in BANDS] + ['eeg_alpha_asymmetry']
    allow = {f'raw__{f}' for f in eeg}
    allow |= {f'clean__w{w}_{f}' for w in range(3) for f in eeg}
    allow |= {f'ecg__w{w}_{f}' for w in range(3) for f in ('ecg_bpm', 'ecg_rr_variability')}
    allow |= {f'gsr__w{w}_{f}' for w in range(3) for f in ('level', 'slope', 'spread')}
    allow |= {f'resp__w{w}_{f}' for w in range(3) for f in ('level', 'spread')}
    allow |= {f'quality__{m}' for m in E12_EXPERTS}
    keys = set().union(*(r.keys() for r in rows))
    for key in keys:
        if re.fullmatch(r'spatial__(Fp|AF|F|FT|FC|T|C|CP|TP|P|PO|O)(z|[0-9]{1,2})_(delta|theta|alpha|beta|gamma)', key):
            allow.add(key)
    allow |= {k.split('__')[0] + '__rest_' + k.split('__', 1)[1]
              for k in list(allow) if not k.startswith(('raw__', 'quality__'))}
    return sorted(keys & allow)


def nf_catalog(rows: list[dict], features: list[str]) -> dict:
    predicates = {}
    for field in features:
        values = np.array([r.get(field, np.nan) for r in rows], float)
        values = values[np.isfinite(values)]
        unique = np.unique(values)
        if len(unique) < 2:
            continue
        thresholds = unique[:-1] if len(unique) <= 4 else np.unique(np.quantile(values, [.25, .5, .75]))
        for threshold in thresholds:
            if threshold >= unique[-1]:
                continue
            for op in ('gt', 'lte'):
                pred = {'field': field, 'op': op, 'value': float(threshold)}
                predicates['obs:' + nf_hash(pred)[:24]] = pred
    return {'schema_version': 1, 'features': features, 'predicates': predicates,
            'extractor': 'e12_signal_features_v1', 'identity': 'physical_features_no_latent_index',
            'missing_policy': 'neither_gt_nor_lte_asserted',
            'threshold_scope': 'discovery_subjects_only'}


def nf_masks(catalog: dict, rows: list[dict]) -> tuple[list[str], np.ndarray]:
    keys = sorted(catalog['predicates'])
    values = {f: np.array([r.get(f, np.nan) for r in rows], float) for f in catalog['features']}
    masks = []
    for k in keys:
        p = catalog['predicates'][k]; x = values[p['field']]
        masks.append(np.isfinite(x) & ((x > p['value']) if p['op'] == 'gt' else (x <= p['value'])))
    return keys, np.asarray(masks, bool).reshape(len(keys), len(rows))


def nf_rule_mask(rule: dict, rows: list[dict], catalog: dict) -> np.ndarray:
    if not rule['conditions']:
        return np.ones(len(rows), bool)
    masks = []
    for key in rule['conditions']:
        p = catalog['predicates'][key]
        x = np.array([r.get(p['field'], np.nan) for r in rows], float)
        masks.append(np.isfinite(x) & ((x > p['value']) if p['op'] == 'gt' else (x <= p['value'])))
    return np.logical_and.reduce(masks)


def nf_evidence(rows: list[dict], mask: np.ndarray, positive: np.ndarray,
                *, ids: bool = False) -> dict:
    """Statistiques descriptives ; stabilité sur sujets, sans IC i.i.d. abusif."""
    good = mask & positive; bad = mask & ~positive
    support, count = int(mask.sum()), int(good.sum())
    people = sorted({r['participant'] for r in rows})
    precision, baseline, improvements, positive_people = [], [], [], []
    for p in people:
        pm = np.array([r['participant'] == p for r in rows])
        if (mask & pm).any():
            p1 = float(positive[mask & pm].mean()); p0 = float(positive[pm].mean())
            precision.append(p1); baseline.append(p0); improvements.append(p1 > p0)
            if (good & pm).any():
                positive_people.append(p)
    sp = float(np.mean(precision)) if precision else 0.
    base = float(np.mean(baseline)) if baseline else 0.
    result = {'support': support, 'positive': count, 'negative': support - count,
              'precision': count / support if support else 0., 'subject_precision': sp,
              'subject_baseline': base, 'lift': sp / max(base, 1e-12),
              'subjects': len(precision), 'positive_subjects': len(positive_people),
              'improving_fraction': float(np.mean(improvements)) if improvements else 0.}
    if ids:
        result.update(supporting_trials=[nf_trial_id(r) for r, ok in zip(rows, good) if ok],
                      counterexamples=[nf_trial_id(r) for r, ok in zip(rows, bad) if ok])
    return result


def nf_pass(evidence: dict, recipe: dict) -> bool:
    return (evidence['support'] >= recipe['min_support'] and
            evidence['positive'] >= recipe['min_positive'] and
            evidence['positive_subjects'] >= recipe['min_subjects'] and
            evidence['lift'] >= recipe['min_lift'] and
            evidence['improving_fraction'] >= recipe['min_improving_fraction'])


def nf_propose(rows: list[dict], catalog: dict, recipe: dict) -> list[dict]:
    """Recherche beam de conjonctions ; le classement n'utilise que discovery."""
    keys, masks = nf_masks(catalog, rows)
    eligible = [i for i, k in enumerate(keys) if not catalog['predicates'][k]['field'].startswith('quality__')]
    if not eligible:
        return []
    keys = [keys[i] for i in eligible]; masks = masks[eligible]
    fields = [catalog['predicates'][k]['field'] for k in keys]
    support = masks.sum(1)
    proposed = []
    for emotion in EMOTIONS:
        y = np.array([r['label'] == emotion for r in rows])
        if y.sum() < recipe['min_positive']:
            continue
        base = float(y.mean())
        def scores(matrix, lengths):
            n = matrix.sum(1); hit = matrix[:, y].sum(1)
            precision = hit / np.maximum(n, 1)
            score = (precision - base) * np.sqrt(hit) / np.sqrt(lengths)
            score[(n < recipe['min_support']) | (hit < recipe['min_positive']) |
                  (precision < base * recipe['min_lift'])] = -np.inf
            return score
        initial = scores(masks, 1.)
        beam = [((int(i),), masks[i], float(initial[i]))
                for i in np.argsort(-initial, kind='stable')[:recipe['beam']] if np.isfinite(initial[i])]
        all_candidates = list(beam)
        for depth in range(2, recipe['max_conditions'] + 1):
            expanded = {}
            for combo, mask, _ in beam:
                options = [i for i in range(len(keys)) if fields[i] not in {fields[j] for j in combo}]
                if not options:
                    continue
                mm = masks[options] & mask
                sc = scores(mm, depth)
                for pos in np.argsort(-sc, kind='stable')[:recipe['beam']]:
                    if np.isfinite(sc[pos]):
                        new = tuple(sorted((*combo, options[pos])))
                        expanded[new] = (new, mm[pos], float(sc[pos]))
            beam = sorted(expanded.values(), key=lambda x: (-x[2], x[0]))[:recipe['beam']]
            all_candidates.extend(beam)
        for combo, mask, score in all_candidates:
            evidence = nf_evidence(rows, mask, y)
            if nf_pass(evidence, recipe):
                proposed.append({'conclusion': emotion, 'conditions': [keys[i] for i in combo],
                                 'discovery_score': score})
    return proposed


def nf_pair_evidence(rules: list[dict], rows: list[dict], catalog: dict) -> list[dict]:
    """Une cible d'ordre existe uniquement si exactement une conclusion est juste.

    Chaque essai répartit un poids total de 1 entre ses paires admissibles.
    Les événements où les deux règles sont fausses ne supervisent aucun ordre.
    """
    masks = [nf_rule_mask(r, rows, catalog) for r in rules]
    pairs = []
    for j, row in enumerate(rows):
        if row.get('label') not in EMOTIONS:
            continue
        active = [r for r, m in zip(rules, masks) if m[j]]
        wins = [r for r in active if r['conclusion'] == row['label']]
        loses = [r for r in active if r['conclusion'] != row['label']]
        n = len(wins) * len(loses)
        for a in wins:
            for b in loses:
                pairs.append({'winner': a['id'], 'loser': b['id'], 'row': j,
                              'trial_id': nf_trial_id(row), 'participant': row['participant'], 'weight': 1. / n})
    return pairs


def nf_exceptions(rule: dict, discovery: list[dict], validation: list[dict],
                  catalog: dict, recipe: dict) -> tuple[list, list]:
    keys, masks = nf_masks(catalog, discovery)
    domain_d = nf_rule_mask(rule, discovery, catalog)
    domain_v = nf_rule_mask(rule, validation, catalog)
    wrong_d = np.array([r['label'] != rule['conclusion'] for r in discovery])
    wrong_v = np.array([r['label'] != rule['conclusion'] for r in validation])
    result, provenance = [], []
    target, kind = rule['id'], 'rule'
    for depth in range(1, recipe['exception_depth'] + 1):
        yd, yv = (wrong_d, wrong_v) if depth % 2 else (~wrong_d, ~wrong_v)
        if not domain_d.any() or not domain_v.any() or not len(keys):
            break
        mm = masks & domain_d
        hit = mm[:, yd].sum(1); total = mm.sum(1)
        precision = hit / np.maximum(total, 1)
        base_d, base_v = float(yd[domain_d].mean()), float(yv[domain_v].mean())
        score = (precision - base_d) * np.sqrt(hit)
        score[(total < recipe['min_support']) | (hit < recipe['min_positive']) |
              (precision < max(.75, base_d + .1))] = -np.inf
        found = None
        # Sélection sur discovery uniquement ; UN candidat vérifié ensuite.
        if np.isfinite(score).any():
            ix = int(np.argmax(score)); p = keys[ix]
            cond = {'conditions': [p]}
            vm = nf_rule_mask(cond, validation, catalog) & domain_v
            ev = nf_evidence(validation, vm, yv, ids=True)
            if (ev['support'] >= recipe['min_support'] and ev['positive_subjects'] >= recipe['min_subjects']
                    and ev['precision'] >= max(.75, base_v + .1)):
                found = (p, mm[ix], vm, ev)
        if found is None:
            break
        p, domain_d, domain_v, ev = found
        eid = f'x_{rule["id"]}_{depth}'
        result.append({'id': eid, 'conditions': [p], 'target_kind': kind, 'target': target})
        provenance.append({'id': eid, 'depth': depth, 'root_rule': rule['id'],
                           'validation': ev, 'validation_context_baseline': base_v,
                           'status': 'internal_exploratory_selection_not_causal'})
        target, kind = eid, 'exception'
    return result, provenance


def nf_preferences(rules: list[dict], discovery: list[dict], validation: list[dict],
                   catalog: dict, recipe: dict, rotation: int) -> tuple[list, list]:
    train_pairs = nf_pair_evidence(rules, discovery, catalog)
    val_pairs = nf_pair_evidence(rules, validation, catalog)
    counts = {}
    for item in train_pairs:
        pair = tuple(sorted((item['winner'], item['loser'])))
        if pair not in counts:
            counts[pair] = [0., 0.]
        counts[pair][int(item['winner'] != pair[0])] += item['weight']
    result, provenance = [], []
    for pair, (left, right) in sorted(counts.items()):
        if left == right:
            continue
        winner, loser = pair if left > right else pair[::-1]
        relevant = [p for p in val_pairs if {p['winner'], p['loser']} == set(pair)]
        if len(relevant) < recipe['min_support'] or len({p['participant'] for p in relevant}) < recipe['min_subjects']:
            continue
        good = sum(p['weight'] for p in relevant if p['winner'] == winner)
        all_weight = sum(p['weight'] for p in relevant)
        # Précision pondérée et majorité dans au moins 60 % des sujets touchés.
        people = sorted({p['participant'] for p in relevant})
        stable = [sum(p['weight'] * (1 if p['winner'] == winner else -1)
                      for p in relevant if p['participant'] == person) > 0 for person in people]
        if good / all_weight < .65 or np.mean(stable) < recipe['min_improving_fraction']:
            continue
        pid = f'pref_{rotation}_{winner}_{loser}'
        # Paire sans contexte : BT à deux items avec lissage, identifiable par différence.
        bt_probability = (max(left, right) + .5) / (left + right + 1.)
        result.append({'id': pid, 'winner': winner, 'loser': loser, 'conditions': []})
        provenance.append({'id': pid, 'discovery_bt_probability': bt_probability,
                           'validation_weighted_precision': good / all_weight,
                           'validation_supporting_trials': [p['trial_id'] for p in relevant if p['winner'] == winner],
                           'validation_counterexamples': [p['trial_id'] for p in relevant if p['winner'] != winner],
                           'supervision': 'exactly_one_conclusion_correct',
                           'weighting': 'unit_mass_per_trial_divided_across_pairs',
                           'kind': 'pairwise_BT_baseline_not_U2_training'})
    return result[:recipe['max_preferences']], provenance[:recipe['max_preferences']]


def nf_learn(rows: list[dict], config: dict | None = None) -> dict:
    recipe = dict(NF_RECIPE, **(config or {}))
    if (not rows or any(r.get('label') not in EMOTIONS or
                       str(r.get('participant', '')).upper().startswith('TEST') for r in rows)):
        raise ValueError('Entraînement limité aux essais train étiquetés admissibles')
    ids = [nf_trial_id(r) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Essais dupliqués (vues appariées à fusionner avant apprentissage)')
    people = sorted({r['participant'] for r in rows})
    if len(people) < 6:
        raise ValueError('Au moins six IDs requis pour trois rôles disjoints')
    if (not 1 <= recipe['max_conditions'] <= 3 or not 0 <= recipe['exception_depth'] <= 3
            or recipe['rules_per_class'] < 1 or recipe['beam'] < 1):
        raise ValueError('Budget d’induction invalide')
    buckets = [set(x) for x in np.array_split(np.random.default_rng(recipe['seed']).permutation(people), 3)]
    features = nf_features(rows)
    catalog = {'schema_version': 1, 'features': features, 'predicates': {},
               'extractor': 'e12_signal_features_v1', 'identity': 'physical_features_no_latent_index',
               'missing_policy': 'neither_gt_nor_lte_asserted', 'threshold_scope': 'discovery_subjects_only'}
    candidates, rejected, provenance, contexts = [], [], {}, {}
    for rotation in range(3):
        groups = [buckets[(rotation + k) % 3] for k in range(3)]
        discovery, validation, pref_rows = [[r for r in rows if r['participant'] in group] for group in groups]
        cat = nf_catalog(discovery, features)
        catalog['predicates'].update(cat['predicates'])
        contexts[rotation] = (discovery, validation, pref_rows, cat)
        for item in nf_propose(discovery, cat, recipe):
            rule_id = 'r_' + nf_hash([rotation, item['conclusion'], item['conditions']])[:16]
            rule = {'id': rule_id, 'conclusion': item['conclusion'], 'conditions': item['conditions']}
            vd = nf_evidence(validation, nf_rule_mask(rule, validation, cat),
                             np.array([r['label'] == rule['conclusion'] for r in validation]), ids=True)
            if not nf_pass(vd, recipe):
                rejected.append({'id': rule_id, 'conclusion': rule['conclusion'],
                                 'reason': 'held_out_group_support_lift_or_stability',
                                 'validation': {k: v for k, v in vd.items() if k not in ('supporting_trials', 'counterexamples')}})
                continue
            dd = nf_evidence(discovery, nf_rule_mask(rule, discovery, cat),
                             np.array([r['label'] == rule['conclusion'] for r in discovery]), ids=True)
            score = (vd['subject_precision'] - vd['subject_baseline']) * np.sqrt(vd['positive']) / np.sqrt(len(rule['conditions']))
            candidates.append((float(score), rotation, rule))
            provenance[rule_id] = {'id': rule_id, 'rotation': rotation,
                                  'discovery_subjects': sorted(groups[0]), 'validation_subjects': sorted(groups[1]),
                                  'preference_subjects': sorted(groups[2]), 'discovery': dd, 'validation': vd,
                                  'selection_status': 'internal_exploratory_not_independent_confirmation'}
    # Fixer les candidats de chaque préférence AVANT la réunion des rotations.
    # Sinon le classement global dépend aussi des labels du troisième groupe.
    preference_candidates, preference_provenance, pools = [], [], []
    for rotation in range(3):
        local_rules, local_counts, local_seen = [], Counter(), set()
        for _, rot, rule in sorted(candidates, key=lambda x: (-x[0], x[2]['id'])):
            signature = (rule['conclusion'], tuple(sorted(rule['conditions'])))
            if (rot != rotation or local_counts[rule['conclusion']] >= recipe['rules_per_class']
                    or signature in local_seen):
                continue
            local_rules.append(rule); local_counts[rule['conclusion']] += 1; local_seen.add(signature)
        d, v, pref_rows, cat = contexts[rotation]
        pr, evidence = nf_preferences(local_rules, d + v, pref_rows, cat, recipe, rotation)
        preference_candidates.extend(pr); preference_provenance.extend(evidence)
        pools.append({'rotation': rotation, 'rule_ids': sorted(r['id'] for r in local_rules),
                      'selection_subjects': sorted({r['participant'] for r in d + v}),
                      'preference_validation_subjects': sorted({r['participant'] for r in pref_rows}),
                      'status': 'candidate_pool_fixed_before_preference_validation'})
    rules, rotations, counts, seen = [], {}, Counter(), set()
    for score, rotation, rule in sorted(candidates, key=lambda x: (-x[0], x[2]['id'])):
        signature = (rule['conclusion'], tuple(sorted(rule['conditions'])))
        if counts[rule['conclusion']] >= recipe['rules_per_class'] or signature in seen:
            continue
        rules.append(rule); rotations[rule['id']] = rotation
        counts[rule['conclusion']] += 1; seen.add(signature)
    exceptions, xp = [], []
    for rule in rules:
        d, v, _, cat = contexts[rotations[rule['id']]]
        exc, evidence = nf_exceptions(rule, d, v, cat, recipe)
        exceptions.extend(exc); xp.extend(evidence)
    kept_rules = {r['id'] for r in rules}
    preferences = [p for p in preference_candidates if p['winner'] in kept_rules and p['loser'] in kept_rules]
    kept_preferences = {p['id'] for p in preferences[:recipe['max_preferences']]}
    pp = [p for p in preference_provenance if p['id'] in kept_preferences]
    # Le catalogue décisionnel ne contient que les observations effectivement retenues.
    used = {p for r in rules + exceptions + preferences for p in r['conditions']}
    catalog['predicates'] = {p: catalog['predicates'][p] for p in sorted(used)}
    theory = {'status': 'LEARNED_EXPLORATORY_PHYSICAL_CONCEPTS', 'rules': rules,
              'exceptions': exceptions, 'preferences': preferences[:recipe['max_preferences']]}
    for rule in rules:
        provenance[rule['id']]['all_train_descriptive'] = nf_evidence(
            rows, nf_rule_mask(rule, rows, catalog), np.array([r['label'] == rule['conclusion'] for r in rows]), ids=True)
    coverage = {'used_trial_ids': ids, 'training_rows': len(rows), 'participants': people,
                'all_rows_used_in_each_role_once': True,
                'class_rule_counts': {c: counts[c] for c in EMOTIONS},
                'classes_without_rules': [c for c in EMOTIONS if not counts[c]],
                'candidates_rejected': len(rejected), 'budget': recipe,
                'note': 'Support, lift et stabilité internes ne garantissent pas la justesse externe.'}
    return {'catalog': catalog, 'theory': theory, 'recipe': recipe, 'coverage': coverage,
            'provenance': {'rules': [provenance[r['id']] for r in rules], 'exceptions': xp,
                           'preferences': pp[:recipe['max_preferences']], 'rejected': rejected,
                           'preference_candidate_pools': pools,
                           'final_union_status': 'cross_rotation_selection_exploratory_external_scores_required'}}


def nf_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Abstention = colonne 13 de la confusion, jamais une émotion ni un succès."""
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    if y.shape != pred.shape or np.any((y < 0) | (y >= 12)) or np.any((pred < -1) | (pred >= 12)):
        raise ValueError('Cibles/prédictions hors des douze classes')
    cm = np.zeros((12, 13), int)
    np.add.at(cm, (y, np.where(pred < 0, 12, pred)), 1)
    support = cm.sum(1); predicted = cm[:, :12].sum(0); tp = np.diag(cm[:, :12])
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(12), where=support + predicted > 0)
    covered = int((pred >= 0).sum())
    return {'rows': len(y), 'coverage': covered / max(1, len(y)),
            'accuracy_all_trials': float(tp.sum() / max(1, len(y))),
            'selective_accuracy': float(tp.sum() / covered) if covered else None,
            'macro_f1_12': float(f1.mean()), 'confusion_with_abstention': cm.tolist(),
            'per_class': {c: {'support': int(support[i]), 'predicted': int(predicted[i]),
                              'recall': float(tp[i] / support[i]) if support[i] else None,
                              'f1': float(f1[i])} for i, c in enumerate(EMOTIONS)}}


def nf_ridge_fit(rows: list[dict]) -> dict:
    """Comparateur appris sérialisable ; hyperparamètres choisis dans le train."""
    features = [f for f in nf_features(rows) if not f.startswith('quality__')]
    x = feature_matrix(rows, features)
    y = np.array([EMOTIONS.index(r['label']) for r in rows])
    people = np.array([r['participant'] for r in rows])
    _, _, config = e12_tuned_model(x, y, people, x[:1])
    median = np.array([np.median(x[np.isfinite(x[:, j]), j]) if np.isfinite(x[:, j]).any() else 0.
                       for j in range(len(features))])
    imputed = np.where(np.isfinite(x), x, median)
    mean = imputed.mean(0); sd = imputed.std(0); sd[sd <= 1e-8] = 1.
    z = np.column_stack([np.ones(len(x)), np.clip((imputed - mean) / sd, -5, 5)])
    counts = np.bincount(y, minlength=12)
    weights = 1. / np.maximum(counts[y], 1); weights /= weights.mean()
    gram = z.T @ (z * weights[:, None]) + np.diag([0.] + [config['alpha']] * len(features))
    beta = np.linalg.solve(gram, z.T @ (np.eye(12)[y] * weights[:, None]))
    return {'kind': 'balanced_ridge_physical_features', 'features': features,
            'median': median.tolist(), 'mean': mean.tolist(), 'sd': sd.tolist(), 'beta': beta.tolist(),
            'counts': counts.tolist(), 'class_order': list(EMOTIONS), **config,
            'normalization_scope': 'training_subjects_only'}


def nf_ridge_predict(model: dict, rows: list[dict]) -> np.ndarray:
    x = feature_matrix(rows, model['features'])
    x = np.where(np.isfinite(x), x, np.array(model['median']))
    z = np.column_stack([np.ones(len(x)), np.clip((x - model['mean']) / model['sd'], -5, 5)])
    logits = z @ np.array(model['beta']); logits[:, np.array(model['counts']) == 0] = -np.inf
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    return e12_temperature(p, model['temperature'])


def nf_predict_fold(learned: dict, ridge: dict, rows: list[dict], *, traces: bool = False) -> dict:
    theory, cat = learned['theory'], learned['catalog']
    variants = {'full': theory, 'without_exceptions': dict(theory, exceptions=[]),
                'rules_only': dict(theory, exceptions=[], preferences=[])}
    decisions, exported, graphs = {}, [], {}
    # Deux variantes identiques réutilisent leurs résultats, sans changer la sémantique.
    computed = {}
    for name, variant in variants.items():
        key = nf_hash(variant)
        graph = nf_compile(variant, cat); graphs[name] = graph
        if key not in computed:
            tt = [nf_infer(graph, cat, r, detail=traces and name == 'full') for r in rows]
            computed[key] = [t['decision'] for t in tt]
            if traces and name == 'full':
                exported = tt
        decisions[name] = computed[key]
    return {'decisions': decisions, 'ridge_probability': nf_ridge_predict(ridge, rows),
            'traces': exported, 'graphs': graphs}


def nf_fit_fold(train: list[dict], test: list[dict], config: dict | None = None,
                *, traces: bool = False) -> dict:
    if {r['participant'] for r in train} & {r['participant'] for r in test}:
        raise ValueError('Fuite de sujet entre entraînement et évaluation')
    learned = nf_learn(train, config); ridge = nf_ridge_fit(train)
    return {'learned': learned, 'ridge': ridge,
            'predictions': nf_predict_fold(learned, ridge, test, traces=traces)}


def nf_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def nf_extractor_hash() -> str:
    """Lier le cache au code et aux paramètres effectifs de son extraction."""
    import inspect
    from importlib.metadata import version
    functions = [e12_collect, e12_clean, e12_signal_features, eeg_features, electrode_region,
                 physiological_features, featurize_window, sensor_layout, read_window,
                 read_physio, session_events, normal_day, index_labels, target_label]
    definitions = {f.__name__: inspect.getsource(f) for f in functions}
    config = {'BANDS': BANDS, 'REGIONS': REGIONS, 'EEG_FEATURES': EEG_FEATURES, 'ALL_FEATURES': ALL_FEATURES,
              'PHYSIO_FEATURES': PHYSIO_FEATURES, 'EXTRA_PHYSIO': EXTRA_PHYSIO,
              'E12_EXPERTS': E12_EXPERTS, 'EMOTIONS': EMOTIONS,
              'QUALITY_FEATURES': QUALITY_FEATURES, 'TO_UV': TO_UV,
              'CHANNEL_SCREEN': CHANNEL_SCREEN, 'FRONTAL_PAIRS': FRONTAL_PAIRS,
              'numpy': np.__version__, 'pandas': pd.__version__,
              'scipy': version('scipy'), 'pyedflib': version('pyedflib')}
    return nf_hash({'functions': definitions, 'config': config})


def nf_source_manifest(data_dir: Path, source: str) -> dict:
    if source not in ('CURATED', 'PREPROCESSED'):
        raise ValueError('Source invalide')
    paths = sorted(p for p in (data_dir / source).glob('P*/*')
                   if p.is_file() and p.suffix in ('.bdf', '.record_map', '.json'))
    return {str(p.relative_to(data_dir)): nf_file_hash(p) for p in paths}


def nf_extract_features(data_dir: Path, out_dir: Path) -> Path:
    """Extraction sans plafond local, avec empreintes avant/après lecture."""
    global MAX_PARTICIPANTS, MAX_TRIALS
    source = os.getenv('HABS_SOURCE', 'PREPROCESSED' if (data_dir / 'PREPROCESSED').is_dir() else 'CURATED').upper()
    previous = MAX_PARTICIPANTS, MAX_TRIALS, os.environ.get('HABS_E12_SUBSET')
    out_dir.mkdir(parents=True, exist_ok=True)
    print('[NOESIS] Empreintes des fichiers bruts avant extraction.', flush=True)
    before = nf_source_manifest(data_dir, source)
    if not before:
        raise ValueError('Aucun fichier source à extraire')
    try:
        MAX_PARTICIPANTS, MAX_TRIALS = 0, 2**31 - 1
        os.environ['HABS_E12_SUBSET'] = 'all'
        _, audit = e12_collect(data_dir, out_dir)
    finally:
        MAX_PARTICIPANTS, MAX_TRIALS = previous[:2]
        if previous[2] is None:
            os.environ.pop('HABS_E12_SUBSET', None)
        else:
            os.environ['HABS_E12_SUBSET'] = previous[2]
    if before != nf_source_manifest(data_dir, source):
        raise ValueError('Sources modifiées pendant l’extraction : cache non vérifié')
    audit.update(raw_source_manifest=before, extractor_sha256=nf_extractor_hash())
    (out_dir / 'extraction.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    return out_dir / 'features.tsv'


def nf_read_features(path: Path, data_dir: Path) -> tuple[list[dict], dict]:
    """Vérifier hash/version ET appariement aux labels actuels avant tout fit."""
    sidecar = path.parent / 'extraction.json'
    if not sidecar.is_file():
        raise ValueError('Le cache doit être accompagné de extraction.json')
    audit = json.loads(sidecar.read_text())
    label_path = next((data_dir / n for n in ('labels_train.csv', 'labels.csv') if (data_dir / n).is_file()), None)
    if label_path is None:
        raise ValueError('Annotations train nécessaires à la vérification du cache')
    if (audit.get('extraction_version') != 1 or audit.get('features_sha256') != hashlib.sha256(path.read_bytes()).hexdigest()
            or audit.get('labels_sha256') != hashlib.sha256(label_path.read_bytes()).hexdigest()):
        raise ValueError('Cache périmé : version, données ou annotations incompatibles')
    source_integrity = 'UNVERIFIED_LEGACY_SNAPSHOT'
    if audit.get('raw_source_manifest'):
        if audit.get('extractor_sha256') != nf_extractor_hash():
            raise ValueError('Cache produit par un autre extracteur ou une autre configuration')
        for name, digest in audit['raw_source_manifest'].items():
            source_path = (data_dir / name).resolve()
            if (not source_path.is_relative_to(data_dir.resolve()) or not source_path.is_file()
                    or nf_file_hash(source_path) != digest):
                raise ValueError(f'Fichier source absent ou modifié : {name}')
        source_integrity = 'SHA256_VERIFIED'
    frame = pd.read_csv(path, sep='\t', dtype={'participant': str, 'day': str})
    required = {'participant', 'day', 'marker', 'video', 'label', 'recording'}
    if not required <= set(frame):
        raise ValueError('Colonnes de provenance absentes du cache')
    labels = pd.read_csv(label_path, low_memory=False)
    expected, duplicates = {}, set()
    for row in labels.to_dict('records'):
        label = str(row.get('final_emotion_label', '')).strip().lower()
        if label not in EMOTIONS or pd.isna(row.get('start_marker')):
            continue
        key = (str(row['participant_id']).strip(), normal_day(row['day']),
               int(float(row['start_marker'])), str(row['video']).strip().lower().split('/')[-1])
        if key in expected:
            duplicates.add(key)
        expected[key] = label
    rows = frame.to_dict('records')
    for r in rows:
        r['day'] = normal_day(r['day']); r['video'] = str(r['video']).strip().lower().split('/')[-1]
        marker = float(r['marker'])
        if not np.isfinite(marker) or marker != int(marker):
            raise ValueError('Marqueur non entier dans le cache')
        r['marker'] = int(marker)
        key = (r['participant'], r['day'], r['marker'], r['video'])
        if key in duplicates or expected.get(key) != r['label'] or r['label'] not in EMOTIONS:
            raise ValueError(f'Essai ambigu ou annotation incompatible : {key}')
    if len({nf_trial_id(r) for r in rows}) != len(rows):
        raise ValueError('Essais dupliqués dans le cache')
    return rows, {'feature_hash_verified': True, 'features_sha256': audit['features_sha256'],
                  'labels_sha256': audit['labels_sha256'], 'source_extraction': audit,
                  'labelled_train_keys': len(expected) - len(duplicates),
                  'available_feature_rows': len(rows), 'cache_path': str(path.resolve()),
                  'excluded_by_upstream_extractor': 'flagged_outliers, ambiguous keys, unavailable recordings; see source_extraction',
                  'raw_source_integrity': source_integrity,
                  'extractor_identity_integrity': source_integrity,
                  'cache_scope': 'labelled emotion-video windows only; not all continuous signals'}


def nf_inventory(data_dir: Path, rows: list[dict], audit: dict) -> dict:
    recordings, counts, subjects = [], Counter(), set()
    for source in ('CURATED', 'PREPROCESSED'):
        for path in sorted(data_dir.glob(f'{source}/P*/*.record_map')):
            info = json.loads(path.read_text()); streams = []
            for group in info.get('stream_map', {}).values():
                for name, spec in group.items():
                    corr = spec.get('correction', {})
                    if name.lower() in ('bdf annotations', 'edf annotations'):
                        continue
                    streams.append({'name': name, 'record_type': corr.get('RecordType'),
                                    'onset_seconds': corr.get('OnsetSeconds'),
                                    'sampling_frequency_declared': corr.get('SamplingFrequency')})
            present = path.with_suffix('.bdf').is_file()
            task = path.name.split('_task-')[-1].split('_')[0]
            counts[f'{source}/{task}/bdf_present'] += int(present)
            subjects.add(path.parent.name)
            recordings.append({'map': str(path.relative_to(data_dir)), 'bdf_present': present,
                               'streams': streams, 'scope': 'sidecar_inventory_not_alignment_validation'})
    return {'status': 'PARTIAL_CORPUS_PHYSICAL_CONCEPTS_STAGE', 'available_recordings': recordings,
            'recording_counts': dict(counts), 'participants_on_disk': sorted(subjects),
            'used_participants': sorted({r['participant'] for r in rows}), 'used_trials': len(rows),
            'class_counts': dict(Counter(r['label'] for r in rows)), 'cache_audit': audit,
            'used': ['EEG raw/clean/spatial', 'ECG', 'GSR', 'respiration', 'available preceding-rest contrasts'],
            'not_implemented_in_this_stage': ['ocular alignment and features', 'unlabelled continuous pretraining',
                                            'artefact-task supervision', 'multitask neural encoders', 'paired source-view pretraining'],
            'identity_limit': 'splits use participant IDs; cross-cohort person equivalence unavailable',
            'all_available_cache_rows_used_for_final_fit': True,
            'all_raw_corpus_used': False}


def nf_evaluate(rows: list[dict], out_dir: Path, joint: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.array([EMOTIONS.index(r['label']) for r in rows])
    models = ('ridge', 'full', 'without_exceptions', 'rules_only')
    pred = {name: np.full(len(rows), -1, int) for name in models}
    equal = {name: np.full(len(rows), -1, int) for name in models if name != 'ridge'}
    folds, fold_ids, confidence = [], np.full(len(rows), -1, int), np.zeros(len(rows))
    with (out_dir / 'reasoning.jsonl').open('w') as reasoning:
        for fold, (tr, te) in enumerate(e12_splits(rows, joint=joint)):
            train, test = [[rows[i] for i in idx] for idx in (tr, te)]
            start = time.monotonic()
            result = nf_fit_fold(train, test, traces=True)
            fit, ridge, outputs = result['learned'], result['ridge'], result['predictions']
            probability = outputs['ridge_probability']; pred['ridge'][te] = probability.argmax(1)
            confidence[te] = probability.max(1); fold_ids[te] = fold
            fold_dir = out_dir / 'checkpoints' / f'fold_{fold}'
            nf_save(fold_dir, outputs['graphs']['full'], fit['catalog'], fit['provenance'],
                    {'kind': 'fixed_physical_features_with_separate_ridge', 'ridge': ridge, 'recipe': fit['recipe']})
            for name, values in outputs['decisions'].items():
                pred[name][te] = [EMOTIONS.index(v) if v in EMOTIONS else -1 for v in values]
                k = int((pred[name][te] >= 0).sum())
                chosen = np.argsort(-probability.max(1), kind='stable')[:k]
                equal[name][te[chosen]] = pred['ridge'][te[chosen]]
            for index, trace in zip(te, outputs['traces']):
                reasoning.write(json.dumps({'trial_id': nf_trial_id(rows[index]), 'fold': fold,
                                            'graph_path': str(fold_dir.relative_to(out_dir) / 'expertise_graph.json'),
                                            **trace}, separators=(',', ':')) + '\n')
            info = {'fold': fold, 'train_subjects': sorted({r['participant'] for r in train}),
                    'test_subjects': sorted({r['participant'] for r in test}),
                    'train_videos': sorted({r['video'] for r in train}),
                    'test_videos': sorted({r['video'] for r in test}),
                    'train_trials': len(tr), 'test_trials': len(te),
                    'rules': len(fit['theory']['rules']), 'exceptions': len(fit['theory']['exceptions']),
                    'preferences': len(fit['theory']['preferences']), 'seconds': time.monotonic() - start}
            folds.append(info)
            print(f'[NOESIS] {"subjects+videos" if joint else "subjects"} fold {fold + 1}: '
                  f'{len(tr)} train / {len(te)} test, {info["rules"]} règles, {info["seconds"]:.1f}s', flush=True)
    if np.any(fold_ids < 0):
        raise RuntimeError('Évaluation incomplète')
    metrics = {name: nf_metrics(y, p) for name, p in pred.items()}
    for name, p in equal.items():
        metrics[name]['ridge_at_equal_coverage_per_fold'] = nf_metrics(y, p)
    # Bootstrap apparié des IDs, non des fenêtres. Exploratatoire après développement.
    people = sorted({r['participant'] for r in rows})
    indices = [np.array([i for i, r in enumerate(rows) if r['participant'] == p]) for p in people]
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(1000):
        ix = np.concatenate([indices[j] for j in rng.integers(0, len(indices), len(indices))])
        deltas.append(nf_metrics(y[ix], pred['full'][ix])['macro_f1_12'] - nf_metrics(y[ix], pred['ridge'][ix])['macro_f1_12'])
    table = []
    for i, row in enumerate(rows):
        table.append({'trial_id': nf_trial_id(row), 'participant': row['participant'], 'fold': int(fold_ids[i]),
                      'label': row['label'], 'ridge_confidence': float(confidence[i]),
                      **{name: EMOTIONS[p[i]] if p[i] >= 0 else 'ABSTAIN' for name, p in pred.items()}})
    pd.DataFrame(table).to_csv(out_dir / 'predictions.tsv', sep='\t', index=False)
    report = {'status': 'EXPLORATORY_OUTER_HELD_OUT_IDS', 'protocol': 'subjects_and_videos' if joint else 'subjects',
              'metrics': metrics, 'folds': folds, 'class_order': list(EMOTIONS),
              'primary': {'metric': 'macro_f1_12_all_trials_abstentions_are_misses',
                          'delta_full_minus_ridge': metrics['full']['macro_f1_12'] - metrics['ridge']['macro_f1_12'],
                          'paired_subject_bootstrap_95ci': np.quantile(deltas, [.025, .975]).tolist(), 'replicates': 1000},
              'permutations': 'NOT_RUN', 'independent_confirmation': 'NOT_RUN',
              'neural_baseline': 'NOT_IMPLEMENTED', 'quality_signal_corruptions': 'NOT_RUN'}
    (out_dir / 'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def nf_visualize(out_dir: Path, graph: dict, catalog: dict) -> None:
    """GraphML d'incidence et lecteur HTML autonome, sans CDN ni serveur."""
    import xml.etree.ElementTree as ET
    ns = 'http://graphml.graphdrawing.org/xmlns'
    ET.register_namespace('', ns)
    root = ET.Element(f'{{{ns}}}graphml')
    ET.SubElement(root, f'{{{ns}}}key', {'id': 'kind', 'for': 'node', 'attr.name': 'kind', 'attr.type': 'string'})
    gg = ET.SubElement(root, f'{{{ns}}}graph', {'id': 'NOESIS_incidence_not_Dung_flattening', 'edgedefault': 'directed'})
    for n in graph['nodes']:
        node = ET.SubElement(gg, f'{{{ns}}}node', {'id': n['id']})
        ET.SubElement(node, f'{{{ns}}}data', {'key': 'kind'}).text = n['kind']
    for j, r in enumerate(graph['relations']):
        ET.SubElement(gg, f'{{{ns}}}edge', {'id': f'e{2*j}', 'source': r['source'], 'target': r['id']})
        ET.SubElement(gg, f'{{{ns}}}edge', {'id': f'e{2*j+1}', 'source': r['id'], 'target': r['target']})
    ET.ElementTree(root).write(out_dir / 'graph.graphml', encoding='utf-8', xml_declaration=True)
    data = json.dumps({'graph': graph, 'catalog': catalog}, ensure_ascii=False).replace('<', '\\u003c')
    html = '''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>NOESIS — expertise apprise</title><style>
body{font:16px system-ui;margin:0;background:#101827;color:#e5edf7}main{max-width:1300px;margin:auto;padding:24px}
h1{font-size:26px}p{line-height:1.5;color:#bacbde}input,select,button{font:inherit;padding:9px;border-radius:5px;margin:4px;background:#23364f;color:white;border:1px solid #50647f}
section{display:grid;grid-template-columns:2fr 1fr;gap:20px}canvas{background:#17243a;width:100%;height:600px;border-radius:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;max-height:600px;overflow:auto}li{margin:8px}a{color:#8ce7dc}@media(max-width:800px){section{display:block}}
</style><main><h1>NOESIS — graphe global appris</h1>
<p>Chaque relation est un nœud réifié. Le graphe rassemble les règles retenues ; ses états de support et de défaite sont calculés pour chaque nouvel essai. Les associations observées ne sont pas des lois physiologiques.</p>
<p id="summary"></p><label>Classe <select id="class"></select></label><label>Rechercher <input id="search" placeholder="règle, capteur, identifiant"></label><button id="reset">Vue des 12 classes</button>
<label><input type="checkbox" id="conflicts">Afficher les conflits interclasses</label>
<p id="count"></p><section><canvas id="canvas" width="1000" height="700" aria-label="Graphe des arguments et attaques"></canvas><div><h2>Détails</h2><pre id="details">Sélectionner une classe ou un nœud.</pre></div></section>
<h2>Règles retenues</h2><ul id="rules"></ul><p>Le JSON et le GraphML contiennent tous les nœuds, y compris ceux masqués dans cette vue. Le GraphML représente l'incidence source → relation → cible ; ce n'est pas une réduction à des attaques de premier ordre.</p></main>
<script id="data" type="application/json">__DATA__</script><script>
const {graph:g,catalog:c}=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
const nodes=new Map(g.nodes.map(n=>[n.id,n])), links=g.relations.flatMap(r=>[[r.source,r.id],[r.id,r.target]]);
let view=[],points=[]; const canvas=$('canvas'), ctx=canvas.getContext('2d');
$('summary').textContent=`${g.nodes.length} nœuds, ${g.relations.length} relations, ${g.theory.rules.length} règles, ${g.theory.exceptions.length} exceptions, ${g.theory.preferences.length} préférences.`;
for(const emotion of g.class_order){const o=document.createElement('option');o.textContent=emotion;o.value=emotion;$('class').append(o)}
const describe=id=>{const rule=[...g.theory.rules,...g.theory.exceptions,...g.theory.preferences].find(r=>'arg:'+r.id===id);return {node:nodes.get(id),observation:c.predicates[id],rule:rule?{...rule,definitions:rule.conditions.map(p=>c.predicates[p])}:undefined,incoming:g.relations.filter(r=>r.target===id),outgoing:g.relations.filter(r=>r.source===id)}};
function draw(ids){view=[...ids].map(id=>nodes.get(id)).filter(Boolean);const total=view.length;view=view.slice(0,200);$('count').textContent=`${view.length} nœuds affichés (${total} dans la sélection ; ${g.nodes.length} dans le graphe complet).`;
ctx.clearRect(0,0,1000,700);points=view.map((n,i)=>({...n,x:500+400*Math.cos(i*2*Math.PI/view.length),y:350+280*Math.sin(i*2*Math.PI/view.length)}));const pos=new Map(points.map(n=>[n.id,n]));
ctx.strokeStyle='#526982';for(const [a,b] of links){if(pos.has(a)&&pos.has(b)){const p=pos.get(a),q=pos.get(b),angle=Math.atan2(q.y-p.y,q.x-p.x);ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.lineTo(q.x-7*Math.cos(angle-.4),q.y-7*Math.sin(angle-.4));ctx.moveTo(q.x,q.y);ctx.lineTo(q.x-7*Math.cos(angle+.4),q.y-7*Math.sin(angle+.4));ctx.stroke();}}
for(const n of points){ctx.fillStyle=n.kind==='relation'?'#e5a85f':n.kind==='candidate'?'#6fe2cb':n.kind==='observation'?'#bfa0ef':'#70b6ef';ctx.beginPath();ctx.arc(n.x,n.y,n.kind==='relation'?3:7,0,2*Math.PI);ctx.fill();if(view.length<55){ctx.font='11px system-ui';const label=c.predicates[n.id]?.field||g.argument_conclusions[n.id]||n.id;ctx.fillText(label.slice(0,32),n.x+9,n.y+3)}}}
function focus(emotion){const own=new Set(g.theory.rules.filter(r=>r.conclusion===emotion).map(r=>'arg:'+r.id)),ids=new Set(['candidate:'+emotion,'unsupported:'+emotion,...own]);const allowed=g.relations.filter(r=>!r.id.startsWith('conflict:')||($('conflicts').checked&&(own.has(r.source)||own.has(r.target))));let changed=true;while(changed){const targets=new Set(ids);changed=false;for(const r of allowed)if(targets.has(r.target)){for(const id of [r.id,r.source])if(!ids.has(id)){ids.add(id);changed=true}}}draw(ids);$('details').textContent=JSON.stringify({class:emotion,rules:g.theory.rules.filter(r=>r.conclusion===emotion).map(r=>({...r,definitions:r.conditions.map(p=>c.predicates[p])}))},null,2)}
function list(){const query=$('search').value.toLowerCase();$('rules').replaceChildren();for(const r of g.theory.rules){const desc=r.conditions.map(p=>{const v=c.predicates[p];return `${v.field} ${v.op} ${v.value.toPrecision(5)}`}).join(' ET ');if(!(`${r.id} ${r.conclusion} ${desc}`.toLowerCase().includes(query)))continue;const li=document.createElement('li'),b=document.createElement('button');b.textContent=`${r.conclusion} : ${desc}`;b.onclick=()=>{focus(r.conclusion);$('details').textContent=JSON.stringify(describe('arg:'+r.id),null,2)};li.append(b);$('rules').append(li)}}
canvas.onclick=e=>{const box=canvas.getBoundingClientRect(),x=(e.clientX-box.left)*1000/box.width,y=(e.clientY-box.top)*700/box.height;const n=points.find(n=>(n.x-x)**2+(n.y-y)**2<200);if(n)$('details').textContent=JSON.stringify(describe(n.id),null,2)};
$('class').onchange=()=>focus($('class').value);$('conflicts').onchange=()=>focus($('class').value);$('search').oninput=list;$('reset').onclick=()=>draw(new Set(g.class_order.map(c=>'candidate:'+c)));list();focus(g.class_order[0]);
</script></html>'''.replace('__DATA__', data)
    (out_dir / 'graph_view.html').write_text(html)


def noesis_full_process(data_dir: Path, out_dir: Path, feature_path: Path | None = None) -> None:
    """Première réalisation : structure physique. Les étapes neuronales restent distinctes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_path = feature_path or (Path(os.environ['HABS_NOESIS_FEATURES']) if os.getenv('HABS_NOESIS_FEATURES') else None)
    if feature_path is None:
        feature_path = nf_extract_features(data_dir, out_dir / 'extraction')
    rows, audit = nf_read_features(feature_path, data_dir)
    inventory = nf_inventory(data_dir, rows, audit)
    (out_dir / 'training_coverage.json').write_text(json.dumps(inventory, indent=2, allow_nan=False))
    manifest = {'status': 'RUNNING', 'profile': 'NOESIS_FULL_PHYSICAL_STAGE_1_2',
                'recipe': NF_RECIPE, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'feature_sha256': audit['features_sha256'], 'label_sha256': audit['labels_sha256'],
                'data': str(data_dir.resolve()), 'rows': len(rows), 'classes': list(EMOTIONS),
                'primary_protocol': 'held_out_participant_ID', 'secondary_protocol': 'held_out_ID_and_video',
                'versions': {'numpy': np.__version__, 'pandas': pd.__version__},
                'scope': 'all eligible cached trials; not all raw modalities or unlabelled time'}
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    evaluations = {name: nf_evaluate(rows, out_dir / name, joint) for name, joint in
                   [('subjects', False), ('subjects_and_videos', True)]}
    learned = nf_learn(rows); ridge = nf_ridge_fit(rows)
    graph = nf_compile(learned['theory'], learned['catalog'])
    nf_save(out_dir, graph, learned['catalog'], learned['provenance'],
            {'kind': 'fixed_physical_features_with_separate_ridge', 'ridge': ridge,
             'recipe': learned['recipe'], 'neural_encoder_status': 'NOT_IMPLEMENTED_IN_STAGE_1_2'})
    (out_dir / 'graph_coverage.json').write_text(json.dumps(learned['coverage'], indent=2))
    (out_dir / 'evaluation.json').write_text(json.dumps(evaluations, indent=2, allow_nan=False))
    nf_visualize(out_dir, graph, learned['catalog'])
    # Cette trace du train prouve le trajet d'inférence seulement, pas sa performance.
    example_facts = {f: float(rows[0][f]) for f in learned['catalog']['features']
                     if f in rows[0] and np.isfinite(rows[0][f])}
    (out_dir / 'example_facts.json').write_text(json.dumps(example_facts, indent=2))
    (out_dir / 'example_trace.json').write_text(json.dumps(nf_infer(graph, learned['catalog'], example_facts), indent=2))
    manifest.update(status='COMPLETE_PHYSICAL_STAGE_1_2', graph_verified=nf_verify(graph, learned['catalog']))
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    primary = evaluations['subjects']; m = primary['metrics']
    report = ['# NOESIS : première expertise apprise', '',
              f'{len(rows)} essais, {len(inventory["used_participants"])} IDs ; graphe final réajusté sur tous ces essais.',
              f'{len(graph["nodes"])} nœuds, {len(graph["relations"])} relations réifiées, '
              f'{len(learned["theory"]["rules"])} règles, {len(learned["theory"]["exceptions"])} exceptions, '
              f'{len(learned["theory"]["preferences"])} préférences.', '',
              'Le noyau reprend U1 et la complétion close de NOESIS v6 (§3–5). '
              'L’induction de structure est une extension expérimentale ; le papier ne la valide pas.', '',
              '| Modèle hors sujet | Macro-F1 / 12 | Couverture | Précision si décision |',
              '|---|---:|---:|---:|']
    for name, scores in m.items():
        precision = scores['selective_accuracy']
        report.append(f'| {name} | {scores["macro_f1_12"]:.4f} | {scores["coverage"]:.3f} | '
                      + (f'{precision:.3f}' if precision is not None else 'aucune décision') + ' |')
    report.extend(['', f'Différence graphe − ridge : {primary["primary"]["delta_full_minus_ridge"]:.4f} ; '
                   f'IC bootstrap IDs : {primary["primary"]["paired_subject_bootstrap_95ci"]}.',
                   'Comparateurs ridge à couverture égale et rappels par classe : evaluation.json.', '',
                   'Classes sans règle retenue : ' + ', '.join(learned['coverage']['classes_without_rules']) + '.', '',
                   '## Utilisation', '', '```bash',
                   f'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python process.py --noesis-full --data {data_dir} --out {out_dir} --noesis-features {feature_path}',
                   f'.venv/bin/python process.py --noesis-infer {out_dir} --facts {out_dir}/example_facts.json --out {out_dir}/inference', '```', '',
                   'Ouvrir graph_view.html pour explorer les règles. JSON = graphe complet ; GraphML = incidence réifiée. '
                   'Les bundles de chaque pli et reasoning.jsonl permettent de rejouer chaque décision hors pli.', '',
                   '## Périmètre réel', '',
                   'Cette réalisation couvre le compilateur, l’induction de règles physiques, des exceptions récursives '
                   'et des préférences par paire (baseline Bradley–Terry), la provenance, l’inférence et la validation par groupes. '
                   'Elle ne réalise pas encore les encodeurs neuronaux, le préentraînement sur les portions non annotées, '
                   'l’alignement oculaire ni l’usage complet de la tâche artefact. Le corpus absent n’a pas été utilisé.', '',
                   'Fenêtres du cache Emotion12 : exclusions amont (dont flagged_outliers), fenêtres de 10 s, '
                   'une vue source. Toutes les données brutes ne sont pas couvertes. Voir training_coverage.json.',
                   f'Intégrité des sources et de l’extracteur : {audit["raw_source_integrity"]}. '
                   'SHA256_VERIFIED signifie BDF/sidecars/code et configuration vérifiés ; UNVERIFIED_LEGACY_SNAPSHOT '
                   'signifie ancien cache dont seuls les octets TSV et les labels sont vérifiables.', '',
                   'Les statistiques de sélection interne ne sont pas une confirmation indépendante. '
                   'Les scores externes sont exploratoires, par ID (identité inter-cohortes inconnue). '
                   'Permutations, confirmation indépendante et pannes contrôlées : non exécutées. '
                   'La présence de 12 candidats n’établit pas la reconnaissance fiable des 12 émotions.'])
    (out_dir / 'README.md').write_text('\n'.join(report) + '\n')
    print(f'[NOESIS] Graphe global et évaluation écrits dans {out_dir}.', flush=True)


def noesis_full_self_test() -> None:
    """Contrats de l'expertise globale, indépendants des performances humaines."""
    assert callable(globals().get('nf_compile')), 'Compilateur global NOESIS absent'
    import tempfile
    import subprocess
    import sys
    cat = {'schema_version': 1, 'features': ['ecg__x', 'gsr__x', 'quality__raw'],
           'predicates': {k: {'field': f, 'op': 'gt', 'value': t}
                          for k, f, t in [('p', 'ecg__x', 0), ('q', 'gsr__x', 0),
                                          ('bad', 'quality__raw', 1),
                                          ('repair', 'quality__raw', 2),
                                          ('challenge', 'quality__raw', 3)]}}
    theory = {'rules': [{'id': 'a', 'conclusion': 'fear', 'conditions': ['p', 'q']},
                        {'id': 'b', 'conclusion': 'curiosity', 'conditions': ['p']}],
              'preferences': [{'id': 'prefer', 'winner': 'a', 'loser': 'b', 'conditions': ['q']}],
              'exceptions': [{'id': 'bad', 'target_kind': 'rule', 'target': 'a', 'conditions': ['bad']},
                             {'id': 'repair', 'target_kind': 'exception', 'target': 'bad', 'conditions': ['repair']},
                             {'id': 'challenge', 'target_kind': 'exception', 'target': 'repair', 'conditions': ['challenge']}]}
    graph = nf_compile(theory, cat)
    for x, g, quality, expected in [(1, 1, 0, 'fear'), (1, 1, 2, 'curiosity'),
                                    (1, 1, 3, 'fear'), (1, 1, 4, 'curiosity'),
                                    (1, float('nan'), 0, 'curiosity'),
                                    (float('nan'), 1, 0, 'ABSTAIN')]:
        trace = nf_infer(graph, cat, {'ecg__x': x, 'gsr__x': g, 'quality__raw': quality})
        assert trace['decision'] == expected, (x, g, quality, trace['decision'])
        assert trace['fixed_point_reached'] and not any(s == [1, 1] for s in trace['states'].values())
    plain = nf_compile(dict(theory, preferences=[], exceptions=[]), cat)
    trace = nf_infer(plain, cat, {'ecg__x': 1, 'gsr__x': 1})
    assert trace['decision'] == 'ABSTAIN' and trace['reason'] == 'unresolved_conflict'
    assert len(graph['candidates']) == 12
    # Pas d'interprétation de NaN en « <= seuil » et pas de BOTH par initialisation.
    assert not nf_asserted(cat, {'ecg__x': float('nan'), 'gsr__x': float('nan')})
    invalid = json.loads(json.dumps(graph))
    invalid['relations'][0]['source'] = invalid['relations'][0]['id']
    try:
        nf_verify(invalid, cat)
        raise AssertionError('source relation acceptée')
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        nf_save(root, graph, cat, {'rules': []}, {'kind': 'fixed_signal_features_v1'})
        loaded = nf_load(root)
        facts = {'ecg__x': 1., 'gsr__x': 1., 'quality__raw': 2.}
        expected = nf_infer(loaded['graph'], loaded['catalog'], facts)
        code = ('import json,sys; from pathlib import Path; import process as p; '
                'b=p.nf_load(Path(sys.argv[1])); '
                'print(json.dumps(p.nf_infer(b["graph"],b["catalog"],json.loads(sys.argv[2]))))')
        actual = json.loads(subprocess.check_output([sys.executable, '-c', code, tmp, json.dumps(facts)], text=True))
        assert actual == expected
        broken = json.loads((root / 'concept_catalog.json').read_text())
        broken['predicates']['p']['value'] = 100
        (root / 'concept_catalog.json').write_text(json.dumps(broken))
        try:
            nf_load(root)
            raise AssertionError('bundle corrompu accepté')
        except ValueError:
            pass
    print('NOESIS FULL SELF-TEST OK : conjonctions, inconnues, récursion, export et intégrité.')


def noesis_learning_self_test() -> None:
    assert callable(globals().get('nf_learn')), 'Induction globale absente'
    toy = []
    # Signal à deux classes + un contre-exemple par sujet ; noms de features réels.
    for s in range(12):
        for j in range(24):
            high = j >= 12
            toy.append({'participant': f'S{s:02}', 'recording': f'S{s:02}_day-1',
                        'day': '1', 'marker': j, 'video': f'v{j}',
                        'label': 'fear' if high != (j == 23) else 'curiosity',
                        'ecg__w2_ecg_bpm': 100. if high else 60.,
                        'quality__ecg': 1., 'rating_valence': float(high),
                        'final_emotion_label': int(high), 'raw__rating_arousal': int(high)})
    learned = nf_learn(toy, {'rules_per_class': 2, 'beam': 3, 'max_conditions': 2})
    assert 'preference_candidate_pools' in learned['provenance'], 'Candidats de préférence indépendants non enregistrés'
    groups = np.array_split(np.random.default_rng(SEED).permutation(sorted({r['participant'] for r in toy})), 3)
    held = set(groups[2])
    flipped = [dict(r, label='joy') if r['participant'] in held else dict(r) for r in toy]
    changed = nf_learn(flipped, {'rules_per_class': 2, 'beam': 3, 'max_conditions': 2})
    before_pool = learned['provenance']['preference_candidate_pools'][0]
    after_pool = changed['provenance']['preference_candidate_pools'][0]
    assert before_pool['rule_ids'] == after_pool['rule_ids'] and before_pool['rule_ids']
    cat, theory = learned['catalog'], learned['theory']
    assert theory['rules'] and not {'rating_valence', 'final_emotion_label', 'raw__rating_arousal'} & set(cat['features'])
    g = nf_compile(theory, cat)
    assert nf_infer(g, cat, {'ecg__w2_ecg_bpm': 100.})['decision'] == 'fear'
    assert nf_infer(g, cat, {'ecg__w2_ecg_bpm': 60.})['decision'] == 'curiosity'
    assert set(learned['coverage']['used_trial_ids']) == {nf_trial_id(r) for r in toy}
    records = learned['provenance']['rules']
    assert any(r['validation']['counterexamples'] for r in records)
    for r in records:
        assert not set(r['discovery_subjects']) & set(r['validation_subjects'])
        assert not set(r['preference_subjects']) & (set(r['discovery_subjects']) | set(r['validation_subjects']))
        assert r['validation']['supporting_trials']
    # Tous les deux faux : aucune cible de préférence n'est inventée.
    a = {'id': 'a', 'conclusion': 'fear', 'conditions': []}
    b = {'id': 'b', 'conclusion': 'anger', 'conditions': []}
    pair = nf_pair_evidence([a, b], [{'label': 'joy', 'participant': 's', 'recording': 's', 'marker': 1, 'video': 'v'}], {'predicates': {}})
    assert pair == []
    rejected = toy + [dict(toy[0], participant='TESTSUBJECT')]
    try:
        nf_learn(rejected)
        raise AssertionError('TESTSUBJECT utilisé')
    except ValueError:
        pass
    print('NOESIS LEARNING SELF-TEST OK : signal, provenance, groupes, annotations et préférences.')


def noesis_pipeline_self_test() -> None:
    assert callable(globals().get('nf_metrics')), 'Évaluation avec abstention absente'
    result = nf_metrics(np.array([0, 0, 1, 1]), np.array([0, -1, 1, -1]))
    assert result['coverage'] == .5 and result['selective_accuracy'] == 1.
    assert np.isclose(result['macro_f1_12'], (2 / 3 + 2 / 3) / 12)
    assert result['confusion_with_abstention'][0][-1] == 1
    empty = nf_metrics(np.array([0, 1]), np.array([-1, -1]))
    assert empty['macro_f1_12'] == 0 and empty['selective_accuracy'] is None
    toy = []
    for s in range(9):
        for j in range(16):
            toy.append({'participant': f'S{s}', 'day': '1', 'recording': f'S{s}_day-1',
                        'marker': j, 'video': f'v{j}', 'label': 'fear' if j >= 8 else 'joy',
                        'ecg__w2_ecg_bpm': 100. if j >= 8 else 60.})
    first = e12_splits(toy)[0]
    train, test = [[toy[i] for i in idx] for idx in first]
    config = {'beam': 2, 'rules_per_class': 1, 'max_conditions': 1,
              'min_subjects': 1, 'min_support': 4}
    fitted = nf_fit_fold(train, test, config)
    changed = [dict(r, label='anger', video='forbidden_metadata') for r in test]
    again = nf_predict_fold(fitted['learned'], fitted['ridge'], changed)
    assert again['decisions'] == fitted['predictions']['decisions']
    assert np.allclose(again['ridge_probability'], fitted['predictions']['ridge_probability'])
    assert all(p in ('fear', 'joy') for p in fitted['predictions']['decisions']['full'])
    # La sérialisation du comparateur conserve sa normalisation et ses poids.
    model = json.loads(json.dumps(fitted['ridge'], allow_nan=False))
    assert np.allclose(nf_ridge_predict(model, test), fitted['predictions']['ridge_probability'])
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); path = root / 'features.tsv'
        pd.DataFrame(toy).to_csv(path, sep='\t', index=False)
        (root / 'labels_train.csv').write_text('participant_id,day,video,start_marker,final_emotion_label\n'
                                               + '\n'.join(f"{r['participant']},1,{r['video']},{r['marker']},{r['label']}" for r in toy))
        manifest = {'extraction_version': 1, 'features_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'labels_sha256': hashlib.sha256((root / 'labels_train.csv').read_bytes()).hexdigest()}
        (root / 'extraction.json').write_text(json.dumps(manifest))
        read, audit = nf_read_features(path, root)
        assert len(read) == len(toy) and audit['feature_hash_verified']
        assert audit.get('raw_source_integrity') == 'UNVERIFIED_LEGACY_SNAPSHOT'
        assert callable(globals().get('nf_source_manifest')), 'Provenance source vérifiable absente'
        rawdir = root / 'CURATED' / 'P001'; rawdir.mkdir(parents=True)
        source = rawdir / 'P001_day-1_task-emotion-video_multimodal.bdf'
        source.write_bytes(b'raw-signal-snapshot')
        manifest['raw_source_manifest'] = nf_source_manifest(root, 'CURATED')
        manifest['extractor_sha256'] = nf_extractor_hash()
        (root / 'extraction.json').write_text(json.dumps(manifest))
        _, verified = nf_read_features(path, root)
        assert verified['raw_source_integrity'] == 'SHA256_VERIFIED'
        source.write_bytes(b'raw-signal-modified')
        try:
            nf_read_features(path, root)
            raise AssertionError('brut modifié accepté')
        except ValueError:
            pass
        source.write_bytes(b'raw-signal-snapshot')
        path.write_text(path.read_text() + '\n')
        try:
            nf_read_features(path, root)
            raise AssertionError('cache périmé accepté')
        except ValueError:
            pass
    print('NOESIS PIPELINE SELF-TEST OK : abstention, labels test, modèle sérialisé, cache vérifié.')


def self_test() -> None:
    fs = 250.0
    times = np.arange(int(fs * 6)) / fs
    rng = np.random.default_rng(SEED)
    names = ["F3", "F4", "C3", "C4", "P3", "P4", "T7", "T8"]
    eeg = np.asarray([25*np.sin(2*np.pi*10*times + .1*i) +
                      rng.normal(0, .8, len(times)) for i in range(len(names))])
    features = eeg_features(eeg, names, fs)
    assert features["eeg_alpha_relative"] > features["eeg_beta_relative"]
    assert features["eeg_bad_channel_fraction"] == 0
    a = noesis_fixed_point({"decision"},
                           [("attack", "issue", "decision")], {"issue": True})
    assert a["fixed_point_reached"] and a["states"]["decision"] == "OUT"
    b = noesis_fixed_point({"decision"},
                           [("attack", "issue", "decision"),
                            ("meta", "exception", "attack")],
                           {"issue": True, "exception": True})
    assert b["fixed_point_reached"] and b["states"]["attack"] == "OUT"
    assert b["states"]["decision"] == "IN"
    fake = [{"participant": f"P{i//3:03d}"} for i in range(15)]
    tr, te = participant_split(fake)
    assert set(fake[i]["participant"] for i in tr).isdisjoint(
        fake[i]["participant"] for i in te)
    quality = reason_signal_quality(features)
    assert quality["logical_status"] == "IN", quality
    ok = reason_prediction(np.asarray([.75, .25]), ["joy", "sadness"], features, .6)
    assert ok["final_decision"] == "joy", ok
    poor = dict(features, eeg_bad_channel_fraction=.9)
    bad = reason_prediction(np.asarray([.75, .25]), ["joy", "sadness"], poor, .6)
    assert bad["final_decision"] == "ABSTAIN" and bad["why"] == "POOR_QUALITY", bad
    unsure = reason_prediction(np.asarray([.75, .25]), ["joy", "sadness"], features, .8)
    assert unsure["final_decision"] == "ABSTAIN" and unsure["why"] == "LOW_SCORE", unsure
    # Idées V30.2 : seuil appris en validation (couverture minimale respectée,
    # meilleure accuracy) et comparateur « plus confiant à couverture égale ».
    conf = np.asarray([.9, .8, .7, .6, .55, .52, .51, .5, .5, .5])
    right = np.asarray([1, 1, 1, 0, 1, 0, 0, 1, 0, 0], bool)
    gate = select_threshold(conf, right, min_coverage=.3)
    assert gate["threshold"] == .7 and gate["validation_accuracy"] == 1.0, gate
    assert select_threshold(conf, right, min_coverage=1.1)["threshold"] == 1.0
    assert confidence_at_coverage(conf, right, 3) == [True, True, True]
    assert confidence_at_coverage(conf, right, 0) == []
    # GSR brut en µV étiqueté "uS" (cas du sample/) : conductance plausible.
    gsr = physiological_features({"gsr": (np.full(500, -1.88e6), 1000.0, "uS")})
    assert 0 < gsr["gsr_median_us"] < 100, gsr
    # Colonnes exploratoires (H3) : asymétrie F4-F3 = moyenne des paires quand
    # seule F3/F4 existe ; θ/β = différence des log ; GSR constant -> phasique
    # nul ; RR alternés 0,8/1,0 s (14 et 13) -> RMSSD 0,2 s ; jamais des prédicteurs.
    assert np.isclose(features["eeg_alpha_asymmetry_pairs"], features["eeg_alpha_asymmetry"])
    assert np.isclose(features["eeg_theta_beta_frontal"],
                      features["eeg_theta_frontal"] - features["eeg_beta_frontal"])
    flat = physiological_features({"gsr": (np.full(3000, -1.88e6), 1000.0, "uS")})
    assert abs(flat["gsr_phasic_us_s"]) < 1e-9, flat
    beats = np.zeros(int(30 * fs))
    beats[np.cumsum([int(fs * (.8 if k % 2 else 1.0)) for k in range(28)])] = 1.0
    ecg = physiological_features({"ecg": (np.convolve(beats, np.hanning(9), "same"), fs, "uV")})
    assert abs(ecg["ecg_rmssd"] - .2) < .01 and abs(ecg["ecg_bpm"] - 75.0) < 1, ecg   # médiane RR = 0,8 s
    if not (EXTRA_PREDICTORS or PHYSIO_LATE):
        assert not set(EXPLORATORY_FEATURES) & set(ALL_FEATURES + RULE_FEATURES)
    # Lecture continue (H3c) : plus de marge vers HIGH -> score plus haut ;
    # aucune prémisse mesurée -> 0,5 (pas d'information).
    lo = soft_rule_score(EXPERT_AROUSAL, {"gsr_slope_us_s": .6})
    hi = soft_rule_score(EXPERT_AROUSAL, {"gsr_slope_us_s": 1.5})
    assert .5 < lo < hi < 1 and soft_rule_score(EXPERT_AROUSAL, {}) == .5
    # Tests repris de hackathon_agent_lab/tests/test_rule_learning.py, les
    # booléens codés 0/1 : l'exception spécifique (pas de pré-accord MAIS
    # urgence client) doit primer sur la règle générale (pas de pré-accord).
    toy = [{"pre": 0, "urg": 0, "y": "no"}] * 3 + [{"pre": 0, "urg": 1, "y": "yes"}] * 2 \
        + [{"pre": 1, "urg": 0, "y": "yes"}] * 2
    kb = learn_rules(toy, ["pre", "urg"], "y", list(range(2, 9)),
                     min_support=2, min_precision=.6)
    specific = [r for r in kb["rules"] if r["conclusion"] == "yes" and
                {(c["field"], c["op"]) for c in r["conditions"]} == {("pre", "lte"), ("urg", "gt")}]
    general = [r for r in kb["rules"] if r["conclusion"] == "no" and
               [(c["field"], c["op"]) for c in r["conditions"]] == [("pre", "lte")]]
    assert specific and general, kb["rules"]
    assert any(p["stronger"] == specific[0]["id"] and p["weaker"] == general[0]["id"]
               for p in kb["priorities"]), kb["priorities"]
    case = reason_with_rules(kb, {"pre": 0, "urg": 1})
    assert case["status"] == "SUPPORTED" and case["decision"] == "yes", case
    assert reason_with_rules(kb, {"pre": 0, "urg": 0})["decision"] == "no"
    # Classes indiscernibles : aucune conclusion acceptée -> UNDECIDED.
    tie = [{"x": 1, "y": "accept"}] * 2 + [{"x": 1, "y": "reject"}] * 2 + [{"x": 2, "y": "reject"}]
    kb_tie = learn_rules(tie, ["x"], "y", list(range(2, 7)), min_support=2, min_precision=.5)
    assert reason_with_rules(kb_tie, {"x": 1})["status"] == "UNDECIDED"
    # Normalisation : deux sujets décalés (+10 bpm) deviennent indiscernables.
    hr = [{"participant": p, "ecg_bpm": b + off} for p, off in (("A", 0), ("B", 10))
          for b in (60.0, 70.0, 80.0)]
    z = normalize_by_participant(hr)
    assert [round(r["ecg_bpm"], 6) for r in z[:3]] == [round(r["ecg_bpm"], 6) for r in z[3:]]
    assert abs(sum(r["ecg_bpm"] for r in z[:3])) < 1e-9 and np.isnan(z[0]["gsr_std_us"])
    # Stabilité inter-sujets (v27.1) : "x > 0 -> yes" ne vaut que pour le sujet
    # A ; la règle brute l'accepte, le filtre stable la rejette.
    two = ([{"participant": "A", "x": 1, "y": "yes"}] * 3 + [{"participant": "A", "x": 0, "y": "no"}] * 3
           + [{"participant": "B", "x": 0, "y": "yes"}] * 3 + [{"participant": "B", "x": 0, "y": "no"}] * 3)
    raw = learn_rules(two, ["x"], "y", list(range(2, 14)), min_support=3, min_precision=.6)
    stable = learn_rules(two, ["x"], "y", list(range(2, 14)), min_support=3, min_precision=.6,
                         subjects=[r["participant"] for r in two])
    assert any(r["conclusion"] == "yes" for r in raw["rules"]) and not stable["rules"], stable
    assert stable["dataset"]["stability_rejects"] >= 1
    # AUC de rangs, ex aequo pour moitié, et lecture empirique des règles.
    assert auc_score([1, 1, 0, 0], [.9, .8, .3, .1]) == 1.0
    assert auc_score([1, 0], [.5, .5]) == .5 and auc_score([1, 1], [.1, .2]) == .5
    fired = {"applicable_rules": [{"conclusion": "high", "state": "IN", "quality": {"weight": 1.0}},
                                  {"conclusion": "low", "state": "UNDEC", "quality": {"weight": 3.0}}]}
    assert rule_score(fired, .5) > .7 and abs(rule_score({"applicable_rules": []}, .3) - .3) < 1e-9
    # Normalisation robuste : un essai aberrant ne déplace ni médiane ni MAD.
    out = normalize_by_participant([{"participant": "A", "ecg_bpm": v}
                                    for v in (60.0, 62.0, 64.0, 66.0, 400.0)])
    assert abs(out[2]["ecg_bpm"]) < 1e-9 and abs(out[0]["ecg_bpm"] + 4 / (1.4826 * 2)) < 1e-9
    # Plis par participant : disjoints, chaque sujet testé exactement une fois.
    splits = participant_folds(fake, 4)
    tested = [fake[i]["participant"] for _, te in splits for i in te]
    assert sorted(tested) == sorted(r["participant"] for r in fake)
    assert all(set(fake[i]["participant"] for i in tr).isdisjoint(fake[i]["participant"] for i in te)
               for tr, te in splits)
    # Article §7.2 : gradient manuel à travers U2 = différences finies centrées.
    toy_rules = [{"id": f"r{i}", "conclusion": c, "conditions": [{"field": f"f{i}", "op": "gt", "value": 0.0}],
                  "quality": {"weight": 1.0}} for i, c in enumerate(["high", "low", "high", "low"])]
    toy_kb = {"rules": toy_rules, "priorities": []}
    pack = _pack([([0, 1], [0., 1.]), ([0, 3], [1., 0.]), ([1, 2, 3], [1., 0., 1.])],
                 [r["conclusion"] for r in toy_rules])
    th0, rho0 = np.asarray([.3, -.2, .1, -.15]), .4
    _, g_th, g_rho = _u2_loss_grad(th0, rho0, pack, 20, .5)
    num = [(_u2_loss_grad(th0 + e, rho0, pack, 20, .5, grad=False)[0]
            - _u2_loss_grad(th0 - e, rho0, pack, 20, .5, grad=False)[0]) / 2e-6
           for e in np.eye(4) * 1e-6]
    num_rho = (_u2_loss_grad(th0, rho0 + 1e-6, pack, 20, .5, grad=False)[0]
               - _u2_loss_grad(th0, rho0 - 1e-6, pack, 20, .5, grad=False)[0]) / 2e-6
    assert np.allclose(g_th, num, rtol=1e-5, atol=1e-9) and abs(g_rho - num_rho) < 1e-7, (g_th, num)
    # Ordre caché r1 > r2 > r0 > r3 : appris sur les seuls conflits par paires,
    # composé sans erreur sur des conflits à trois règles jamais vus.
    hidden = {"r1": 4, "r2": 3, "r0": 2, "r3": 1}
    def toy_row(active):
        winner = max(active, key=lambda i: hidden[f"r{i}"])
        return {**{f"f{i}": 1.0 if i in active else -1.0 for i in range(4)},
                "label": toy_rules[winner]["conclusion"]}
    learned = train_priorities(toy_kb, [toy_row(p) for p in [(0, 1), (0, 3), (1, 2), (2, 3)] for _ in range(3)])
    assert learned["train_exact_match"] == 1.0, learned
    for active in [(0, 1, 2), (0, 2, 3), (1, 2, 3)]:
        assert decide_with_priorities(toy_kb, learned, toy_row(active))["u2"]["decision"] == toy_row(active)["label"]
    # Arguments épistémiques : la croyance « contaminé » sape la règle EEG
    # (OUT) mais pas la règle physiologique, qui décide alors seule.
    epi_kb = {"rules": [{"id": "eeg", "conclusion": "high", "quality": {},
                         "conditions": [{"field": "eeg_delta_frontal", "op": "gt", "value": 0.0}]},
                        {"id": "ecg", "conclusion": "low", "quality": {},
                         "conditions": [{"field": "ecg_bpm", "op": "gt", "value": 0.0}]}], "priorities": []}
    case = {"eeg_delta_frontal": 1.0, "ecg_bpm": 1.0}
    assert reason_with_rules(epi_kb, case)["status"] == "UNDECIDED"
    sapped = reason_with_rules(epi_kb, case, "head")
    assert sapped["decision"] == "low" and sapped["undermined_rules"] == ["eeg"], sapped
    assert [artefact_category(t) for t in ("repos calme yeux fermes", "cligner des yeux",
            "sans bouger la tete, deplacer les yeux de haut en bas", "tourner la tete de gauche a droite.",
            "serrer la machoire", "deglutir a repetition")] == ["rest", "ocular", "ocular", "head",
                                                               "muscle", "muscle"]
    # Multimodal : quorum de capteurs fiables, abstention sans quorum, sape d'un
    # capteur plat (GSR débranché) qui ne compte plus dans le quorum.
    good = {"eeg_bad_channel_fraction": 0.0, "eeg_flat_channel_fraction": 0.0, "ecg_bpm": 70.0,
            "gsr_std_us": .03, "gsr_median_us": 2.0, "resp_std": 900.0}
    assert all(sensor_reliability(good, None).values())
    assert not sensor_reliability(dict(good, gsr_std_us=0.0), None)["gsr"]
    assert not sensor_reliability(good, "head")["eeg"]
    vote = lambda e, c, g, r: {"eeg": (e, .6, .6), "ecg": (c, .6, .6), "gsr": (g, .6, .6), "resp": (r, .6, .6)}
    allok = {m: True for m in MODALITY_FEATURES}
    assert modal_quorum(vote("high", "high", "high", "low"), allok)["decision"] == "high"
    assert modal_quorum(vote("high", "high", "low", "low"), allok)["status"] == "UNDECIDED"
    no_gsr = dict(allok, gsr=False)
    q = modal_quorum(vote("high", "high", "low", "high"), no_gsr)
    assert q["decision"] == "high" and q["undermined_rules"] == ["gsr:low"], q
    # Pannes : un GSR débranché est détecté et seules les règles GSR sont sapées.
    dead = inject_failure(good, "gsr_disconnected")
    rel = sensor_reliability(dead, None)
    assert not rel["gsr"] and rel["ecg"] and rel["eeg"], rel
    assert rules_on_unreliable(EXPERT_AROUSAL, rel) == {"E_gsr_rise", "E_gsr_fall"}
    assert not sensor_reliability(inject_failure(good, "ecg_lost"), None)["ecg"]
    # Pannes trompeuses : court-circuit GSR détecté (hors plage), EEG remplacé
    # par une vraie fenêtre artefact (qualité comprise).
    short = inject_failure(good, "gsr_short", np.random.default_rng(0))
    assert not sensor_reliability(short, None)["gsr"] and abs(short["gsr_slope_us_s"]) == 1.0
    moved = inject_failure(good, "eeg_movement", np.random.default_rng(0),
                           [{"eeg_bad_channel_fraction": .5, "eeg_alpha_posterior": 9.0}])
    assert moved["eeg_alpha_posterior"] == 9.0 and not sensor_reliability(moved, None)["eeg"]
    # Routage NOESIS : pour les 16 configurations, le point fixe accepte
    # exactement l'ensemble des capteurs fiables (aucun -> abstention).
    for flags in itertools.product((True, False), repeat=len(MODALITY_FEATURES)):
        rel = dict(zip(MODALITY_FEATURES, flags))
        assert trusted_modalities(rel) == tuple(m for m in MODALITY_FEATURES if rel[m]), rel
    # v2 : la qualité n'est jamais un prédicteur ni z-scorée (seuils physiques).
    if not QUALITY_AS_PREDICTORS:
        assert not set(QUALITY_FEATURES) & set(ALL_FEATURES + RULE_FEATURES)
        assert not any(set(QUALITY_FEATURES) & set(c) for c in MODEL_SETS.values())
        z = normalize_by_participant([dict(good, participant="Q", eeg_bad_channel_fraction=v)
                                      for v in (.1, .2, .4)])
        assert [r["eeg_bad_channel_fraction"] for r in z] == [.1, .2, .4]
    # Accélérations : énumération vectorisée des conjonctions = boucle d'origine
    # (mêmes conjonctions, même ordre) ; ridge en deux temps = ridge direct.
    g = np.random.default_rng(3)
    tab = np.round(g.normal(size=(60, 4)), 1)
    tab[g.random(tab.shape) < .1] = np.nan
    yy = g.integers(0, 3, 60)
    preds = candidate_predicates(tab, list("abcd"))
    with np.errstate(invalid="ignore"):
        mk = [tab[:, "abcd".index(f)] <= t if op == "lte" else tab[:, "abcd".index(f)] > t
              for f, op, t in preds]
    brute = []
    for size in (1, 2):
        for combo in itertools.combinations(range(len(preds)), size):
            if len({preds[i][0] for i in combo}) == size:
                hit = np.logical_and.reduce([mk[i] for i in combo])
                if hit.sum() >= 3 and (np.bincount(yy[hit], minlength=3) / hit.sum() >= .5).any():
                    brute.append(combo)
    assert [c for c, *_ in _passing_combos(preds, mk, yy, 3, 3, .5)] == brute
    xa, xb = tab[:40], tab[40:]
    direct = ridge_arrays(xa, [str(v) for v in yy[:40]], xb, 8.0)[0]
    za, zb = ridge_prepare(xa, xb)
    split = ridge_solve(za[:, [0, 2, 4]].T @ ridge_targets([str(v) for v in yy[:40]], ["0", "1", "2"]),
                        ridge_gram(za[:, [0, 2, 4]], 8.0), zb[:, [0, 2, 4]])
    assert np.allclose(ridge_arrays(xa[:, [1, 3]], [str(v) for v in yy[:40]], xb[:, [1, 3]], 8.0)[0],
                       split, atol=1e-12) and direct.shape == (20, 3)
    print("SELF-TEST OK : EEG spectral, NOESIS point fixe/méta-attaque, "
          "hold-out participant, refus qualité, unité GSR, règles + exceptions, "
          "normalisation robuste, stabilité inter-sujets, AUC et lecture v27, plis, "
          "gradient U2 = différences finies, priorités composées, sape épistémique, "
          "quorum de capteurs, pannes de capteurs, accélérations exactes (conjonctions, ridge en deux temps), pannes trompeuses, routage NOESIS des capteurs, qualité hors prédicteurs (v2), colonnes exploratoires H3.")


# Rôle : autoriser le test Python direct sans contourner l'interface HABS.
# Méthode : --self-test n'ouvre aucun BDF; sinon on appelle la même fonction
# process(data_dir, out_dir) que habs run. Aucun fichier supplémentaire.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HABS Neuro-AI mono-fichier")
    parser.add_argument("--self-test", action="store_true",
                        help="Tests numériques sans données HABS")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--emotion12', action='store_true', help='Expérience exploratoire indépendante sur les 12 émotions')
    modes.add_argument('--noesis-full', action='store_true', help='Apprendre et exporter le graphe global, étape concepts physiques')
    modes.add_argument('--noesis-infer', type=Path, help='Recharger un bundle NOESIS et inférer depuis des faits JSON')
    parser.add_argument('--noesis-features', type=Path, help='Cache Emotion12 vérifié avec son extraction.json')
    parser.add_argument('--facts', type=Path, help='Observations JSON pour --noesis-infer')
    parser.add_argument("--data", type=Path, default=Path("sample"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
        emotion12_self_test()
        noesis_full_self_test()
        noesis_learning_self_test()
        noesis_pipeline_self_test()
    else:
        if arguments.noesis_infer:
            if arguments.facts is None:
                parser.error('--noesis-infer exige --facts')
            bundle = nf_load(arguments.noesis_infer)
            decision = nf_infer(bundle['graph'], bundle['catalog'], json.loads(arguments.facts.read_text()))
            arguments.out.mkdir(parents=True, exist_ok=True)
            (arguments.out / 'decision.json').write_text(json.dumps(decision, indent=2))
            print(decision['decision'], decision['reason'])
        elif arguments.noesis_full:
            noesis_full_process(arguments.data, arguments.out, arguments.noesis_features)
        elif arguments.emotion12:
            emotion12_process(arguments.data, arguments.out)
        else:
            process(arguments.data, arguments.out)
