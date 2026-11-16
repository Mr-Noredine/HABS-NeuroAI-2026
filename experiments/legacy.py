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

from habs.reasoning import closed_completion, nf_asserted, nf_compile, nf_hash, nf_infer, nf_load, nf_save, nf_verify, noesis_fixed_point, solve_fixed_point
from habs.contexts import cf_learn_contexts, nf_evidence, nf_masks, nf_rule_mask

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, welch
from scipy.stats import norm, rankdata, wilcoxon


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
                # Table tension -> résistance (SenseBox ANT Neuro) : identique à
                # uV_to_uS() du bdf_loader.py officiel (version à jour du template
                # HABS), confirmé par les organisateurs le 2026-11-09.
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
            gaze = None
            if NEURAL:
                try:
                    gaze = gaze_layout(bdf, reader, layout)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f"  [OCULOMÉTRIE ignorée] {bdf.name}: {exc}")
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
                    if NEURAL:      # étape N : signaux bruts de l'essai, retirés avant les tables
                        rows[-1]["_tensor"] = neural_tensors(
                            reader, layout, onset, float(event.get("duration_s") or 0), duration, gaze)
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


# Rôle : calculer le plus petit point fixe booléen NOESIS depuis (0, 0).
# Méthode : eff(r) = I(source) ET I(r) ; dis(r) = O(source) OU O(r) ;
# Acc(t) = ET des attaques neutralisées (vide = 1) ; Rej(t) = OU des attaques
# efficaces ; I' = I OU Acc, O' = O OU Rej. Borne : 2*|nœuds|+1 itérations.


# Rôle : appliquer le noyau à un graphe dont les faits sont des prémisses.
# Méthode : faits vrais = prémisses affirmées, faits faux = prémisses non
# affirmées, puis complétion close et point fixe. Les nœuds techniques
# completion:* sont retirés de la sortie pour garder une trace lisible.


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


# ---------------------------------------------------------------------------
# Étape N : réseau de neurones léger + couche NOESIS (plan N, 2026-11-09).
# ---------------------------------------------------------------------------
# Le réseau lit l'EEG brut (64 c.) et la physiologie (FC, GSR, respiration) de
# chaque essai ; NOESIS arbitre ses têtes, la théorie experte et le ridge :
# sape par la qualité capteur, priorités par force, décision / abstention /
# trace. Comparateurs de la littérature sur le MÊME protocole (mêmes plis,
# mêmes essais) : EEGNet (Lawhern 2018), ShallowConvNet (Schirrmeister 2017),
# entropie différentielle + ridge (Zheng & Lu 2015). Choix fixés AVANT tout
# résultat : alignement euclidien par sujet (He & Wu 2019, sans label, même
# statut transductif que le z-score par sujet de H4), perte de classement
# intra-sujet, recadrages de 4 s, ensemble de graines, arrêt précoce sur des
# sujets de validation internes. Torch n'est importé qu'ici, après les fork.
NEURAL = os.getenv("HABS_NEURAL", "1") == "1"
NEURAL_FS = 128                      # Hz après rééchantillonnage
NEURAL_SECONDS = 10                  # vidéo entière (10,0 s pour 1869/1869 essais)
NEURAL_CROP = 4 * NEURAL_FS          # recadrage d'entraînement (4 s)
PHYSIO_FS = 4                        # séries FC, GSR (µS), respiration à 4 Hz
NEURAL_SEEDS = max(1, int(os.getenv("HABS_NEURAL_SEEDS", "3")))
NEURAL_EPOCHS = max(1, int(os.getenv("HABS_NEURAL_EPOCHS", "40")))
NEURAL_PATIENCE = 6
NEURAL_BATCH = (16, 16)              # sujets x essais par lot (paires intra-sujet)
# Échéance absolue du réseau depuis START (job GPU ≤ 1 h) ; H4 garde au moins
# NEURAL_MIN_S de moins pour ses permutations (organisation, pas de résultat changé).
NEURAL_DEADLINE_S = float(os.getenv("HABS_NEURAL_DEADLINE_S", "3300"))
NEURAL_MIN_S = float(os.getenv("HABS_NEURAL_MIN_S", "1200"))
DE_BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
NEURAL_TARGETS = ("valence", "arousal")
# Ordre = priorité sous l'échéance : la méthode proposée d'abord, puis les
# comparateurs publiés, puis les ablations.
# v2 (après le job GPU de dev a610bf, 2026-11-09) : le réseau joint EEG+physio
# (alignement, classement) faisait moins bien qu'EEGNet seul et s'arrêtait dès
# la 1re époque -> perception MODULAIRE : EEGNet publié pour l'EEG, petit réseau
# physiologique séparé (FC, GSR, respiration, pupille) ; NOESIS les combine.
# FIGÉ pour la confirmation (N6, après le job dev 4c1ce2) : la pupille, même
# réalignée et normalisée par vidéo, dégradait le réseau physio en dev (arousal
# 0,467 contre 0,541 sans) -> retirée du modèle principal, gardée en ablation.
NEURAL_SPECS = {
    "eegnet": {"arch": "eegnet", "rank": False, "align": False, "pupil": False},
    "physio_net": {"arch": "physio", "rank": False, "align": False, "pupil": False},
    "shallow": {"arch": "shallow", "rank": False, "align": False, "pupil": False},
    "abl_physio_pupil": {"arch": "physio", "rank": False, "align": False, "pupil": True},
    "abl_eegnet_align_rank": {"arch": "eegnet", "rank": True, "align": True, "pupil": False},
}
# Comparateur riemannien (Barachant 2013 ; recentrage par sujet, Zanini 2018) :
# covariances par bande sur 32 électrodes du 10-20 (Cz = référence -> FCz).
RIEMANN_CHANNELS = ("Fp1", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FCz",
                    "FC2", "FC6", "T7", "C3", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "P7", "P3",
                    "Pz", "P4", "P8", "PO3", "PO4", "POz", "O1", "O2")
RIEMANN_BANDS = ((4, 8), (8, 13), (13, 30), (30, 45))
# HABS_NEURAL_MODELS=a,b : sous-ensemble (tests locaux) ; défaut = tous.
_only = [m.strip() for m in os.getenv("HABS_NEURAL_MODELS", "").split(",") if m.strip()]
if _only:
    NEURAL_SPECS = {k: v for k, v in NEURAL_SPECS.items() if k in _only}
# Arguments arbitrés par NOESIS et capteurs dont ils dépendent (sape).
NOESIS_ARGS = {"eegnet": ("eeg",), "physio_net": ("physio",), "ridge": ("eeg",), "expert": ("gsr",)}
# Étape U, produit unifié (EXPLORATOIRE, après la confirmation) : la même couche NOESIS
# écoute TOUS les arguments disponibles au lieu de 3 ou 4, dont NOESIS-Net (graphe
# entraînable, règles de l'agent en prémisses). NOESIS-Net traite la qualité du signal
# par ses propres méta-attaques : aucun capteur ne le sape de l'extérieur. La couche
# confirmée (noesis_hybrid, stack, mean) reste calculée à l'identique à côté.
NOESIS_ARGS.update({"shallow": ("eeg",), "de_ridge": ("eeg",), "riemann_ridge": ("eeg",), "noesis_net": ()})
UNIFIED = os.getenv("HABS_UNIFIED", "1") == "1"
FULL_ARGS = ("eegnet", "physio_net", "shallow", "ridge", "de_ridge", "riemann_ridge", "noesis_net", "expert")


def gsr_microsiemens(values: np.ndarray, unit: str) -> np.ndarray | None:
    unit = str(unit).strip().lower()
    if unit in ("us", "µs", "μs") and np.median(np.abs(values)) > 1000:
        unit = "uv"                  # même correction que physiological_features
    if unit in ("uv", "µv", "μv"):
        return 1000 / np.interp(values / 1e6, [-2.14, -1.99755, -1.59528, .0167, 1.70074, 2.00199],
                                [1000, 500, 250, 125, 50, 25])
    return values if unit in ("us", "µs", "μs") else None


# Fréquence cardiaque instantanée (bpm) à chaque échantillon : pics R sur
# l'ECG filtré 5-20 Hz (redressé : polarité inconnue), intervalles 35-200 bpm.
def heart_rate_series(values: np.ndarray, fs: float) -> np.ndarray | None:
    x = np.abs(sosfiltfilt(butter(3, (5, 20), btype="band", fs=fs, output="sos"), values))
    peaks, _ = find_peaks(x, distance=max(1, int(.33 * fs)), height=.4 * np.percentile(x, 99))
    if len(peaks) < 3:
        return None
    rate = 60 * fs / np.diff(peaks)
    ok = (rate > 35) & (rate < 200)
    if ok.sum() < 2:
        return None
    return np.interp(np.arange(len(values)), peaks[1:][ok], rate[ok])


def physio_series(raw: dict) -> np.ndarray:
    n = PHYSIO_FS * NEURAL_SECONDS
    out = np.full((3, n), np.nan, np.float32)
    for k, sensor in enumerate(("ecg", "gsr", "resp")):
        if raw.get(sensor) is None:
            continue
        values, fs, unit = raw[sensor]
        values = np.asarray(values, float)
        if not np.isfinite(values).all() or len(values) < 3 * fs:
            continue
        series = (heart_rate_series(values, fs) if sensor == "ecg" else
                  gsr_microsiemens(values, unit) if sensor == "gsr" else values)
        if series is None:
            continue
        step = max(1, int(round(fs / PHYSIO_FS)))
        m = min(n, len(series) // step)
        out[k, :m] = series[:m * step].reshape(m, step).mean(axis=1)
    return out


# Oculométrie (Pupil Labs) : la fréquence EFFECTIVE (139-196 Hz selon la session)
# diffère des 200 Hz de l'en-tête BDF. Réalignement repris de
# starting_notebooks/bdf_loader.py : les échantillons stockés (après le
# remplissage initial) s'étalent linéairement de OnsetSeconds à la fin.
def gaze_layout(bdf: Path, reader, layout: dict) -> dict | None:
    info = json.loads(bdf.with_suffix(".record_map").read_text(encoding="utf-8"))
    for stream in info.get("stream_map", {}).values():
        for spec in stream.values():
            corr = spec.get("correction", {}) if isinstance(spec, dict) else {}
            if str(corr.get("RecordType", "")).lower() != "oculometry":
                continue
            idx = (list(range(int(spec["channel_ranges"][0]), int(spec["channel_ranges"][1]) + 1))
                   if "channel_ranges" in spec else [int(i) for i in spec.get("channel_indices", [])])
            names = [str(c.get("name", "")).lower() for c in corr.get("Channels", [])]
            pupils = [i for i, n in zip(idx, names) if n.startswith("pupildiameter")]
            rate = float(corr.get("EffectiveSamplingFrequency") or corr.get("SamplingFrequency") or 0)
            onset = float(corr.get("OnsetSeconds") or 0.0)
            master = layout["eeg"][0]
            sfreq, n_master = master[2], int(reader.getNSamples()[master[0]])
            native = round(n_master * rate / sfreq)
            filler, onset_idx = round(onset * rate), round(onset * sfreq)
            if not pupils or not 0 < rate < sfreq or not filler < native - 1:
                return None
            return {"pupils": pupils, "sfreq": sfreq, "n_master": n_master, "native": native,
                    "filler": filler, "onset_idx": onset_idx,
                    "stored": int(min(reader.getNSamples()[i] for i in pupils))}
    return None


# Diamètre pupillaire moyen (gauche/droite) à 4 Hz ; clignements (<= 0) retirés
# puis interpolés ; None si moins de la moitié des intervalles sont valides.
def pupil_series(reader, g: dict, start_s: float, seconds: float) -> np.ndarray | None:
    n = PHYSIO_FS * NEURAL_SECONDS
    scale = (g["native"] - g["filler"] - 1) / (g["n_master"] - 1 - g["onset_idx"])
    j0 = max(g["filler"], int(np.floor(g["filler"] + (start_s * g["sfreq"] - g["onset_idx"]) * scale)))
    j1 = min(g["stored"], int(np.ceil(g["filler"] + ((start_s + seconds) * g["sfreq"] - g["onset_idx"]) * scale)) + 1)
    if j1 - j0 < 10:
        return None
    vals = np.vstack([reader.readSignal(i, j0, j1 - j0) for i in g["pupils"]]).astype(float)
    vals[~(vals > 0)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmean(vals, axis=0)
    t = (g["onset_idx"] + (np.arange(j0, j1) - g["filler"]) / scale) / g["sfreq"] - start_s
    b = np.floor(t * PHYSIO_FS).astype(int)
    ok = (b >= 0) & (b < n) & np.isfinite(d)
    out = np.full(n, np.nan)
    if ok.any():
        sums = np.bincount(b[ok], weights=d[ok], minlength=n)
        counts = np.bincount(b[ok], minlength=n)
        out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    good = np.isfinite(out)
    if good.sum() < n / 2:
        return None
    return np.interp(np.arange(n), np.flatnonzero(good), out[good]).astype(np.float32)


# Signaux d'un essai pour le réseau : EEG 0,5-45 Hz rééchantillonné à 128 Hz
# sur toute la vidéo (float16), physiologie à 4 Hz. Aucun label lu.
def neural_tensors(reader, layout: dict, onset: float, event_duration: float,
                   recording_duration: float, gaze: dict | None = None) -> dict | None:
    seconds = min(float(NEURAL_SECONDS), event_duration, recording_duration - onset - .03)
    if seconds < 6:
        return None
    raw = read_window(reader, layout, onset, seconds)
    fs = raw["eeg_fs"]
    eeg = sosfiltfilt(butter(4, (.5, 45), btype="band", fs=fs, output="sos"), raw["eeg"], axis=1)
    eeg = resample_poly(eeg, NEURAL_FS, int(round(fs)), axis=1)
    out = np.zeros((eeg.shape[0], NEURAL_FS * NEURAL_SECONDS), np.float32)
    m = min(out.shape[1], eeg.shape[1])
    # ±5 mV : au-delà, artefact certain ; garde la plage float16 (65 504) sûre.
    out[:, :m] = np.clip(np.nan_to_num(eeg[:, :m], nan=0.0, posinf=0.0, neginf=0.0), -5000, 5000)
    pupil = pupil_series(reader, gaze, onset, seconds) if gaze else None
    physio = np.vstack([physio_series(raw), pupil[None] if pupil is not None else
                        np.full((1, PHYSIO_FS * NEURAL_SECONDS), np.nan, np.float32)])
    return {"names": tuple(raw["eeg_names"]), "eeg": out.astype(np.float16), "physio": physio}


def neural_arrays(tensors: list) -> tuple[list[int], list[str], np.ndarray, np.ndarray]:
    keep = [i for i, t in enumerate(tensors) if t is not None]
    names = Counter(tensors[i]["names"] for i in keep).most_common(1)[0][0]
    pos = {n: j for j, n in enumerate(names)}
    eeg = np.zeros((len(keep), len(names), NEURAL_FS * NEURAL_SECONDS), np.float16)
    for a, i in enumerate(keep):
        for j, n in enumerate(tensors[i]["names"]):
            if n in pos:                # canal absent : zéros (même ordre pour tous)
                eeg[a, pos[n]] = tensors[i]["eeg"][j]
    return keep, list(names), eeg, np.stack([tensors[i]["physio"] for i in keep])


# Alignement euclidien (He & Wu 2019) : X <- R^-1/2 X, R = covariance moyenne
# des essais DU SUJET. N'utilise aucun label ; régularisé (référence moyenne
# -> covariance de rang C-1).
def euclidean_align(eeg: np.ndarray, people: np.ndarray) -> np.ndarray:
    out = np.empty_like(eeg)
    for p in sorted(set(people)):
        ix = np.flatnonzero(people == p)
        xs = eeg[ix].astype(np.float32)
        xs -= xs.mean(axis=2, keepdims=True)
        cov = np.einsum("nct,ndt->cd", xs, xs) / (xs.shape[0] * xs.shape[2])
        cov += np.eye(len(cov)) * (1e-3 * np.trace(cov) / len(cov) + 1e-9)
        w, v = np.linalg.eigh(cov)
        a = np.einsum("cd,ndt->nct", (v / np.sqrt(w)) @ v.T, xs)
        # Artefacts extrêmes : écrêtés à 20 écarts-types blanchis (plage float16 sûre).
        out[ix] = np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), -20, 20).astype(np.float16)
    return out


def subject_zscore(x: np.ndarray, people: np.ndarray, axes: tuple) -> np.ndarray:
    out = np.zeros(x.shape, np.float32)
    for p in sorted(set(people)):
        ix = np.flatnonzero(people == p)
        xs = x[ix].astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(xs, axis=axes, keepdims=True)
            sd = np.nanstd(xs, axis=axes, keepdims=True)
        z = (xs - mu) / np.where(sd > 1e-6, sd, np.nan)
        out[ix] = np.clip(np.nan_to_num(z, nan=0.0), -5, 5)
    return out


# Entropie différentielle par bande et par canal : 0,5·log(2πe·σ²), σ² = puissance
# de la bande (Parseval sur la FFT de l'essai, comme le calcul par STFT de SEED).
def de_features(eeg: np.ndarray) -> np.ndarray:
    freqs = np.fft.rfftfreq(eeg.shape[2], 1 / NEURAL_FS)
    out = np.zeros((len(eeg), eeg.shape[1] * len(DE_BANDS)), np.float32)
    for a in range(0, len(eeg), 512):
        x = eeg[a:a + 512].astype(np.float32)
        x -= x.mean(axis=2, keepdims=True)
        power = np.abs(np.fft.rfft(x, axis=2)) ** 2 * 2 / eeg.shape[2] ** 2
        var = np.concatenate([power[:, :, (freqs >= lo) & (freqs < hi)].sum(axis=2)
                              for lo, hi in DE_BANDS], axis=1)
        out[a:a + 512] = .5 * np.log(2 * np.pi * np.e * np.maximum(var, 1e-12))
    return out


# Espace tangent riemannien : covariance de bande (filtre FFT) régularisée,
# recentrée par la covariance moyenne DU SUJET (sans label), log matriciel,
# triangle supérieur (hors diagonale x √2).
def riemann_features(eeg: np.ndarray, names: list[str], people: np.ndarray) -> np.ndarray:
    chans = [names.index(c) for c in RIEMANN_CHANNELS if c in names]
    if len(chans) < 8:                  # montage inconnu : 32 premiers canaux
        chans = list(range(min(32, len(names))))
    c, t = len(chans), eeg.shape[2]
    iu = np.triu_indices(c)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2)).astype(np.float32)
    freqs = np.fft.rfftfreq(t, 1 / NEURAL_FS)
    out = np.zeros((len(eeg), len(RIEMANN_BANDS) * len(iu[0])), np.float32)
    for b, (lo, hi) in enumerate(RIEMANN_BANDS):
        covs = np.zeros((len(eeg), c, c), np.float32)
        for a in range(0, len(eeg), 256):
            spec = np.fft.rfft(eeg[a:a + 256][:, chans].astype(np.float32), axis=2)
            spec[:, :, (freqs < lo) | (freqs >= hi)] = 0
            x = np.fft.irfft(spec, n=t, axis=2)
            covs[a:a + 256] = np.einsum("nct,ndt->ncd", x, x) / t
        tr = np.trace(covs, axis1=1, axis2=2)[:, None, None]
        covs += np.eye(c, dtype=np.float32) * (1e-3 * tr / c + 1e-9)
        for p in sorted(set(people)):
            ix = np.flatnonzero(people == p)
            w, v = np.linalg.eigh(covs[ix].mean(axis=0).astype(np.float64))
            r = (v / np.sqrt(np.maximum(w, 1e-12))) @ v.T
            w2, v2 = np.linalg.eigh(r @ covs[ix].astype(np.float64) @ r)
            logm = (v2 * np.log(np.maximum(w2, 1e-12))[:, None, :]) @ np.transpose(v2, (0, 2, 1))
            out[ix, b * len(iu[0]):(b + 1) * len(iu[0])] = logm[:, iu[0], iu[1]] * coef
    return out


# Pupille (canal 3) : la luminosité de chaque vidéo pilote le diamètre ; on
# retire la réponse moyenne de la vidéo, estimée sur les SEULS sujets
# d'apprentissage du pli (aucun label lu). Sans pupille : canal mis à zéro.
def fold_physio(phys: np.ndarray, videos: np.ndarray, fit: np.ndarray, use_pupil: bool) -> np.ndarray:
    out = phys.copy()
    if not use_pupil:
        out[:, 3] = 0.0
        return out
    has = np.abs(phys[:, 3]).sum(axis=1) > 0
    for v in set(videos[fit]):
        sel = fit[(videos[fit] == v) & has[fit]]
        if len(sel):
            out[(videos == v) & has, 3] -= phys[sel, 3].mean(axis=0)
    return out


def _torch_models():
    import torch
    from torch import nn

    class EEGNetBranch(nn.Module):           # EEGNet-8,2 (Lawhern et al. 2018)
        def __init__(self, chans, f1=8, d=2, f2=16, drop=.5):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, f1, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(f1),
                nn.Conv2d(f1, f1 * d, (chans, 1), groups=f1, bias=False), nn.BatchNorm2d(f1 * d),
                nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop),
                nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False),
                nn.Conv2d(f1 * d, f2, 1, bias=False), nn.BatchNorm2d(f2), nn.ELU(),
                nn.AvgPool2d((1, 8)), nn.Dropout(drop), nn.Flatten())

        def forward(self, x):
            return self.net(x.unsqueeze(1))

    class ShallowBranch(nn.Module):          # ShallowConvNet (Schirrmeister et al. 2017)
        def __init__(self, chans, drop=.5):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(1, 40, (1, 25)),
                                      nn.Conv2d(40, 40, (chans, 1), bias=False), nn.BatchNorm2d(40))
            self.pool, self.drop = nn.AvgPool2d((1, 75), stride=(1, 15)), nn.Dropout(drop)

        def forward(self, x):
            h = self.pool(self.conv(x.unsqueeze(1)) ** 2)
            return self.drop(torch.log(torch.clamp(h, min=1e-6)).flatten(1))

    class PhysioBranch(nn.Module):
        def __init__(self, drop=.5):
            super().__init__()
            self.net = nn.Sequential(nn.Conv1d(4, 8, 5, padding=2), nn.BatchNorm1d(8), nn.ELU(),
                                     nn.Conv1d(8, 8, 5, padding=2), nn.ELU(),
                                     nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Dropout(drop))

        def forward(self, x):
            return self.net(x)

    class Net(nn.Module):              # une branche (EEG ou physio), têtes valence + arousal
        def __init__(self, arch, chans):
            super().__init__()
            self.arch = arch
            if arch == "physio":
                self.branch, d = PhysioBranch(), 32
            else:
                self.branch = ShallowBranch(chans) if arch == "shallow" else EEGNetBranch(chans)
                with torch.no_grad():
                    d = self.branch.eval()(torch.zeros(2, chans, NEURAL_CROP)).shape[1]
            self.head = nn.Linear(d, 2)

        def forward(self, xe, xp):
            return {"score": self.head(self.branch(xp if self.arch == "physio" else xe))}
    return torch, Net


# AUC moyenne par sujet (même définition que subject_metrics), NaN ignorés.
def mean_subject_auc(score: np.ndarray, y: np.ndarray, people: np.ndarray) -> float:
    vals = []
    for p in sorted(set(people)):
        ix = (people == p) & np.isfinite(y) & np.isfinite(score)
        if ix.any() and 0 < y[ix].sum() < ix.sum():
            vals.append(auc_score(y[ix] == 1, score[ix]))
    return float(np.mean(vals)) if vals else float("nan")


def _predict(model, torch, xe, xp, device, starts) -> dict:
    model.eval()
    out = {}
    with torch.no_grad():
        for a in range(0, len(xe), 512):
            be = torch.as_tensor(xe[a:a + 512]).to(device).float()
            bp = torch.as_tensor(xp[a:a + 512]).to(device).float()
            acc = None
            for s in starts:
                o = model(be[:, :, s:s + NEURAL_CROP], bp)
                acc = o if acc is None else {k: acc[k] + o[k] for k in o}
            for k, v in acc.items():
                out.setdefault(k, []).append((v / len(starts)).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


# Un réseau, une graine : entraînement sur `tr`, arrêt précoce sur `va`
# (AUC sujet moyenne des deux cibles, tête jointe). Lots de 16 sujets x 16
# essais : la perte de classement compare des essais HIGH / LOW d'un même sujet.
def train_network(spec: dict, xe: np.ndarray, xp: np.ndarray, y: np.ndarray, people: np.ndarray,
                  tr: np.ndarray, va: np.ndarray, seed: int, device: str, deadline: float):
    torch, Net = _torch_models()
    F = torch.nn.functional
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(spec["arch"], xe.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    xe_t = torch.as_tensor(xe[tr]).to(device)
    xp_t = torch.as_tensor(xp[tr]).to(device)
    y_t = torch.as_tensor(y[tr]).to(device)
    codes = {p: k for k, p in enumerate(sorted(set(people[tr])))}
    subj = np.asarray([codes[p] for p in people[tr]])
    groups = [np.flatnonzero(subj == k) for k in range(len(codes))]
    n_sub, n_trial = NEURAL_BATCH
    steps = max(20, len(tr) // (n_sub * n_trial))     # ≥ 20 lots par époque (petits jeux)
    val_starts = [0, (NEURAL_SECONDS * NEURAL_FS - NEURAL_CROP) // 2, NEURAL_SECONDS * NEURAL_FS - NEURAL_CROP]
    best, best_state, wait, history = -np.inf, None, 0, []
    for epoch in range(NEURAL_EPOCHS):
        model.train()
        for _ in range(steps):
            chosen = rng.choice(len(groups), size=min(n_sub, len(groups)), replace=False)
            idx = np.concatenate([rng.choice(groups[g], n_trial, replace=len(groups[g]) < n_trial)
                                  for g in chosen])
            start = rng.integers(0, xe.shape[2] - NEURAL_CROP + 1, len(idx))
            ix_t = torch.as_tensor(idx, device=device)
            win = torch.as_tensor(start[:, None] + np.arange(NEURAL_CROP), device=device)
            be = torch.gather(xe_t[ix_t], 2, win[:, None, :].expand(-1, xe.shape[1], -1)).float()
            out = model(be, xp_t[ix_t].float())
            yb, sb = y_t[ix_t], torch.as_tensor(subj[idx], device=device)
            loss = 0.0
            for k in range(2):
                ok = torch.isfinite(yb[:, k])
                if not ok.any():
                    continue
                loss = loss + F.binary_cross_entropy_with_logits(out["score"][ok, k], yb[ok, k])
                if spec["rank"]:
                    s = out["score"][:, k]
                    pair = ((sb[:, None] == sb[None, :]) & ok[:, None] & ok[None, :]
                            & (yb[:, None, k] == 1) & (yb[None, :, k] == 0))
                    if pair.any():
                        loss = loss + F.softplus(-(s[:, None] - s[None, :])[pair]).mean()
            if not torch.is_tensor(loss) or not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        pred = _predict(model, torch, xe[va], xp[va], device, val_starts)["score"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            score = float(np.nan_to_num(np.nanmean(
                [mean_subject_auc(pred[:, k], y[va, k], people[va]) for k in range(2)]), nan=-1.0))
        history.append(round(float(score), 4))
        if score > best:
            best, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= NEURAL_PATIENCE or time.monotonic() > deadline:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"epochs": len(history), "best_val_auc": round(float(best), 4), "val_history": history}


def _subject_probit(score: np.ndarray, people: np.ndarray) -> np.ndarray:
    out = np.full(len(score), np.nan)
    for p in sorted(set(people)):
        ix = np.flatnonzero((people == p) & np.isfinite(score))
        if len(ix):
            out[ix] = norm.ppf((rankdata(score[ix]) - .5) / len(ix))
    return np.nan_to_num(out, nan=0.0)


# Poids des arguments : régression logistique L2 (Newton) sur un groupe de
# sujets qui n'a servi ni à entraîner ni à arrêter les réseaux ; poids < 0
# ramenés à 0 (un argument ne peut pas plaider le contraire de sa conclusion).
def argument_weights(z: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    ok = np.isfinite(y)
    x, t = np.column_stack([np.ones(ok.sum()), z[ok]]), y[ok]
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        reg = lam * np.r_[0, w[1:]]
        h = x.T @ (x * (p * (1 - p))[:, None]) + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(h + 1e-9 * np.eye(len(w)), x.T @ (p - t) + reg)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    w = np.clip(w[1:], 0, None)
    return w if w.sum() > 0 else np.ones_like(w)


# Couche NOESIS : un argument par source (conclusion = signe de son score
# intra-sujet), sapé si son capteur n'est pas fiable pour l'essai, actif si sa
# force w·|z| dépasse le seuil appris (médiane du groupe de combinaison) ; la
# plus forte l'emporte sur les plus faibles de conclusion opposée (priorités).
# Lecture continue = somme des arguments non sapés.
def noesis_arbitrate(z: np.ndarray, w: np.ndarray, names: list[str], reliable: list[dict],
                     tau: float) -> tuple[np.ndarray, list[dict]]:
    scores, traces = np.zeros(len(z)), []
    for i in range(len(z)):
        sapped = {n for n in names if not all(reliable[i].get(s, True) for s in NOESIS_ARGS[n])}
        strength = {n: float(w[k] * abs(z[i, k])) for k, n in enumerate(names) if w[k] > 0}
        scores[i] = sum(w[k] * z[i, k] for k, n in enumerate(names) if n not in sapped)
        active = [n for n in strength if strength[n] >= tau]
        concl = {n: "high" if z[i, names.index(n)] > 0 else "low" for n in active}
        kb = {"rules": [{"id": n, "conclusion": concl[n], "conditions": [], "quality": {}} for n in active],
              "priorities": [{"id": f"P_{a}_OVER_{b}", "stronger": a, "weaker": b, "conditions": []}
                             for a in active for b in active
                             if concl[a] != concl[b] and strength[a] > strength[b]]}
        ruled = reason_with_rules(kb, {}, sapped=sapped & set(active)) if active else {
            "decision": "ABSTAIN", "status": "UNDECIDED", "applicable_rules": []}
        traces.append({"decision": ruled["decision"], "status": ruled["status"],
                       "sapped": sorted(sapped),
                       "arguments": [{"id": t["rule_id"], "conclusion": t["conclusion"], "state": t["state"],
                                      "strength": round(strength[t["rule_id"]], 3)}
                                     for t in ruled["applicable_rules"]]})
    return scores, traces


# Découpe d'un pli : dans les sujets d'entraînement, 15 % pour l'arrêt précoce, 15 % pour
# les poids NOESIS, le reste pour l'apprentissage. Déterministe (graine, numéro du pli).
def neural_split(people: np.ndarray, tr: np.ndarray, te: np.ndarray, f: int) -> dict:
    tr_people = np.random.default_rng(SEED + 100 + f).permutation(sorted(set(people[tr])))
    n = max(2, int(round(.15 * len(tr_people))))
    es_p, comb_p = set(tr_people[:n]), set(tr_people[n:2 * n])
    return {"fit": np.asarray([i for i in tr if people[i] not in es_p | comb_p]),
            "es": np.asarray([i for i in tr if people[i] in es_p]),
            "comb": np.asarray([i for i in tr if people[i] in comb_p]), "test": te}


# Couche NOESIS sur une liste d'arguments, pour une cible : dans chaque pli, poids appris
# sur le groupe de combinaison, arbitrage sur le test. Rend aussi les deux comparateurs
# (stacking, moyenne), les poids par pli et la trace de chaque essai de test.
def noesis_layer(src: dict, names: list[str], splits: list[dict], people: np.ndarray, yk: np.ndarray,
                 reliable: list[dict]) -> dict:
    out = {m: np.full(len(people), np.nan) for m in ("noesis", "stack", "mean")}
    weights, traces = [], []
    for f, s in enumerate(splits):
        zc = np.column_stack([_subject_probit(src[n][s["comb"]], people[s["comb"]]) for n in names])
        zt = np.column_stack([_subject_probit(src[n][s["test"]], people[s["test"]]) for n in names])
        w = argument_weights(zc, yk[s["comb"]])
        weights.append(dict(zip(names, np.round(w, 4).tolist())))
        tau = float(np.median(np.abs(zc) * w)) if np.any(w > 0) else 0.0
        sc, tr_ = noesis_arbitrate(zt, w, names, [reliable[i] for i in s["test"]], tau)
        out["noesis"][s["test"]] = sc
        out["stack"][s["test"]] = zt @ w
        out["mean"][s["test"]] = zt.mean(axis=1)
        traces += [(f, i, tr_i) for i, tr_i in zip(s["test"], tr_)]
    return {**out, "weights": weights, "traces": traces}


def _ridge_high(xtr, ytr, xte, alpha) -> np.ndarray:
    scores, labels = ridge_arrays(xtr, ["high" if v == 1 else "low" for v in ytr], xte, alpha)
    return scores[:, labels.index("high")] if "high" in labels else np.full(len(xte), .5)


def _ridge_selected(x, y, tr, va, te, people, grid) -> tuple[np.ndarray, float]:
    ok_tr = tr[np.isfinite(y[tr])]
    best = max(grid, key=lambda a: np.nan_to_num(mean_subject_auc(
        _ridge_high(x[ok_tr], y[ok_tr], x[va], a), y[va], people[va]), nan=-1))
    return _ridge_high(x[ok_tr], y[ok_tr], x[np.r_[va, te]], best), best


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _neural_stats(per: dict, reference: dict | None) -> dict:
    p = sorted(per)
    a = np.asarray([per[k] for k in p])
    out = {"mean_subject_auc": round(float(np.mean(a)), 4), "subjects": len(p),
           "ci95": bootstrap_ci(a)}
    if len(a) >= 5:
        out["wilcoxon_p_vs_chance"] = float(wilcoxon(a - .5, alternative="greater").pvalue)
    if reference:
        common = sorted(set(per) & set(reference))
        d = np.asarray([per[k] - reference[k] for k in common])
        out["minus_reference"] = {"mean": round(float(d.mean()), 4), "ci95": bootstrap_ci(d),
                                  "subjects": len(common)}
    return out


# Rôle : étape N complète. Mêmes plis que H4 (participant_folds, graine 2026) ;
# dans chaque pli, les sujets d'entraînement sont répartis en 70 % apprentissage,
# 15 % arrêt précoce (et choix de l'alpha des ridge), 15 % poids des arguments
# NOESIS. Le test n'est lu qu'une fois, après tout choix.
def neural_experiment(rated: list[dict], tensors: list, ndir: Path, deadline: float,
                      h4_scores: dict | None = None) -> dict:
    t0 = time.monotonic()
    ndir.mkdir(parents=True, exist_ok=True)
    try:
        torch, _ = _torch_models()
    except ImportError as exc:
        return {"status": "TORCH_UNAVAILABLE", "reason": str(exc)}
    keep, chans, eeg, physio = neural_arrays(tensors)
    rows = [rated[i] for i in keep]
    people = np.asarray([r["participant"] for r in rows])
    if len(set(people)) < 8:
        return {"status": "TOO_FEW_PARTICIPANTS", "participants": len(set(people))}
    y = np.full((len(rows), 2), np.nan, np.float32)
    for j, r in enumerate(rows):
        for k, t in enumerate(NEURAL_TARGETS):
            v = pd.to_numeric(r.get(f"rating_{t}"), errors="coerce")
            if not pd.isna(v) and v != VALENCE_MIDPOINT:
                y[j, k] = float(v > VALENCE_MIDPOINT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"[NEURAL] {len(rows)} essais, {len(set(people))} participants, {len(chans)} canaux, "
          f"device={device}", flush=True)
    inputs = {False: subject_zscore(eeg, people, (0, 2)).astype(np.float16),
              True: euclidean_align(eeg, people)}
    phys = subject_zscore(physio, people, (0, 2))
    videos = np.asarray([str(r.get("video")) for r in rows])
    de = de_features(eeg)
    de_z = np.zeros_like(de)
    for p in sorted(set(people)):
        ix = people == p
        med = np.median(de[ix], axis=0)
        mad = 1.4826 * np.median(np.abs(de[ix] - med), axis=0)
        de_z[ix] = (de[ix] - med) / np.where(mad > 1e-9, mad, 1.0)
    riem = riemann_features(eeg, chans, people)
    # Caractéristiques H4 normalisées comme dans H4 (essais notés de la cible).
    feats, expert = {}, {}
    for k, t in enumerate(NEURAL_TARGETS):
        ok = np.flatnonzero(np.isfinite(y[:, k]))
        scaled = normalize_by_participant([rows[i] for i in ok]) if NORMALIZE == "participant" else [rows[i] for i in ok]
        x = np.full((len(rows), len(MODEL_SETS["multi"])), np.nan)
        x[ok] = feature_matrix(scaled, MODEL_SETS["multi"])
        feats[t] = x
        if t in EXPERT_THEORIES:
            e = np.full(len(rows), np.nan)
            e[ok] = [soft_rule_score(EXPERT_THEORIES[t], r) for r in scaled]
            expert[t] = e
    reliable = [sensor_reliability(r, None) for r in rows]
    for rel in reliable:
        rel["physio"] = rel["ecg"] or rel["gsr"] or rel["resp"]
    folds = participant_folds(rows)
    scores = {m: np.full((len(rows), 2), np.nan)
              for m in ("de_ridge", "riemann_ridge", "ridge", "expert", *NEURAL_SPECS)}
    splits, train_log, status = [], {}, {}
    for f, (tr, te) in enumerate(folds):
        splits.append(neural_split(people, tr, te, f))
        fit, es, comb = (splits[-1][x] for x in ("fit", "es", "comb"))
        for k, t in enumerate(NEURAL_TARGETS):
            pr, a = _ridge_selected(de_z, y[:, k], fit, es, np.r_[comb, te], people, (1, 10, 100, 1000))
            scores["de_ridge"][np.r_[es, comb, te], k] = pr
            pr, _ = _ridge_selected(riem, y[:, k], fit, es, np.r_[comb, te], people, (10, 100, 1000, 10000))
            scores["riemann_ridge"][np.r_[es, comb, te], k] = pr
            pr, a2 = _ridge_selected(feats[t], y[:, k], fit, es, np.r_[comb, te], people, (1, 8, 64, 512))
            scores["ridge"][np.r_[es, comb, te], k] = pr
            if t in expert:
                scores["expert"][:, k] = expert[t]
    nn_info = None
    if UNIFIED:
        # Argument NOESIS-Net : mêmes découpes que les réseaux, entraîné sur CPU avant eux.
        try:
            scores["noesis_net"], nn_info = noesisnet_argument(rows, splits,
                                                               min(deadline, time.monotonic() + NN_BUDGET_S))
        except (ValueError, RuntimeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
            nn_info = {"status": "FAILED", "reason": repr(exc)}
            print(f"[UNIFIE] argument NOESIS-Net en échec : {exc!r}", flush=True)
        status["noesis_net"] = nn_info["status"]
        nn_traces = nn_info.pop("traces", [])
        if nn_traces:      # une ligne par essai de test et par cible, réseau de la première graine
            with (ndir / "reasoning_noesis_net.jsonl").open("w", encoding="utf-8") as fh:
                for x in nn_traces:
                    fh.write(json.dumps(_json_safe(x), ensure_ascii=False) + "\n")
    for name, spec in NEURAL_SPECS.items():
        if time.monotonic() > deadline:
            status[name] = "SKIPPED_DEADLINE"
            continue
        status[name] = "COMPLETE"
        for f, s in enumerate(splits):
            pred_te = []
            phys_f = fold_physio(phys, videos, s["fit"], spec.get("pupil", False))
            for seed in range(NEURAL_SEEDS):
                model, log = train_network(spec, inputs[spec["align"]], phys_f, y, people, s["fit"], s["es"],
                                           SEED + 1000 * f + seed, device, deadline)
                train_log.setdefault(name, []).append({"fold": f, "seed": seed, **log})
                starts = list(range(0, NEURAL_SECONDS * NEURAL_FS - NEURAL_CROP + 1, NEURAL_FS))
                both = _predict(model, torch, inputs[spec["align"]][np.r_[s["comb"], s["test"]]],
                                phys_f[np.r_[s["comb"], s["test"]]], device, starts)
                pred_te.append(both)
                if time.monotonic() > deadline:
                    break
            scores[name][np.r_[s["comb"], s["test"]]] = np.mean([p["score"] for p in pred_te], axis=0)
            print(f"[NEURAL] {name} pli {f + 1}/{len(splits)} ({time.monotonic() - t0:.0f} s)", flush=True)
            if time.monotonic() > deadline and f < len(splits) - 1:
                status[name] = "INCOMPLETE_DEADLINE"
                break
    # Couche NOESIS (et comparateurs : moyenne, stacking) sur les arguments.
    hybrid = {m: np.full((len(rows), 2), np.nan) for m in ("noesis_hybrid", "stack", "mean")}
    traces, weights = [], {}
    full_traces, full_weights, full_names = [], {}, {}
    test_all = np.concatenate([s["test"] for s in splits])

    def trace_rows(t, k, layer):
        return [{"target": t, "fold": f, "participant": people[i], "recording": rows[i]["recording"],
                 "marker": rows[i]["marker"],
                 "label": None if not np.isfinite(y[i, k]) else ("high" if y[i, k] else "low"), **tr_i}
                for f, i, tr_i in layer["traces"]]

    if status.get("eegnet") == "COMPLETE" and status.get("physio_net") == "COMPLETE":
        for k, t in enumerate(NEURAL_TARGETS):
            names = ["eegnet", "physio_net", "ridge"] + (["expert"] if t in expert else [])
            layer = noesis_layer({n: scores[n][:, k] for n in names}, names, splits, people, y[:, k], reliable)
            weights[t] = layer["weights"]
            for m, key in (("noesis_hybrid", "noesis"), ("stack", "stack"), ("mean", "mean")):
                hybrid[m][:, k] = layer[key]
            traces += trace_rows(t, k, layer)
        if UNIFIED:
            # Produit unifié : tous les arguments complets, même couche, mêmes découpes.
            hybrid.update({m: np.full((len(rows), 2), np.nan) for m in ("noesis_full", "stack_full", "mean_full")})
            for k, t in enumerate(NEURAL_TARGETS):
                names = [n for n in FULL_ARGS if n in scores and (n != "expert" or t in expert)
                         and status.get(n, "COMPLETE") == "COMPLETE" and np.isfinite(scores[n][test_all, k]).any()]
                full_names[t] = names
                layer = noesis_layer({n: scores[n][:, k] for n in names}, names, splits, people, y[:, k], reliable)
                full_weights[t] = layer["weights"]
                for m, key in (("noesis_full", "noesis"), ("stack_full", "stack"), ("mean_full", "mean")):
                    hybrid[m][:, k] = layer[key]
                full_traces += trace_rows(t, k, layer)
    # Métriques par sujet sur le test (chaque sujet est testé une seule fois).
    test_ix = np.concatenate([s["test"] for s in splits])
    all_scores = {**scores, **hybrid}
    per_subject, results = {}, {}
    for k, t in enumerate(NEURAL_TARGETS):
        per_subject[t] = {}
        for m, sc in all_scores.items():
            if m == "expert" and t not in expert:
                continue
            if not np.isfinite(sc[test_ix, k]).any():
                continue
            per = {}
            for p in sorted(set(people[test_ix])):
                ix = test_ix[(people[test_ix] == p) & np.isfinite(y[test_ix, k]) & np.isfinite(sc[test_ix, k])]
                if len(ix) and 0 < y[ix, k].sum() < len(ix):
                    per[p] = auc_score(y[ix, k] == 1, sc[ix, k])
            per_subject[t][m] = per
        ref = per_subject[t].get("expert") if t == "arousal" else None
        if t == "valence" and h4_scores and h4_scores.get(t):
            ref = h4_scores[t]
        elif t == "valence":
            ref = per_subject[t].get("ridge")
        results[t] = {m: _neural_stats(per, ref) for m, per in per_subject[t].items() if per}
        # Décisions NOESIS : précision et couverture, comparées au stacking le plus
        # confiant à couverture égale (leçon 18). Même calcul pour la couche unifiée.
        for key, trs, stack in (("noesis_decisions", traces, "stack"),
                                ("noesis_full_decisions", full_traces, "stack_full")):
            tt = [x for x in trs if x["target"] == t and x["label"] is not None]
            dec = [x for x in tt if x["decision"] != "ABSTAIN"]
            if tt:
                lab = {(x["participant"], x["recording"], x["marker"]): x for x in tt}
                idx = [i for i in test_ix if (people[i], rows[i]["recording"], rows[i]["marker"]) in lab]
                conf = np.abs(hybrid[stack][idx, k])
                correct = (hybrid[stack][idx, k] > 0) == (y[idx, k] == 1)
                top = np.argsort(-conf)[:len(dec)]
                results[t][key] = {
                    "coverage": round(len(dec) / len(tt), 4),
                    "accuracy_decided": round(float(np.mean([x["decision"] == x["label"] for x in dec])), 4) if dec else None,
                    "stack_confident_same_coverage": round(float(np.mean(correct[top])), 4) if len(top) else None}
        if per_subject[t].get("noesis_full") and per_subject[t].get("noesis_hybrid"):
            results[t]["unified_minus_confirmed"] = {
                m: _neural_stats(per_subject[t][m], per_subject[t]["noesis_hybrid"]).get("minus_reference")
                for m in ("noesis_full", "stack_full", "mean_full") if per_subject[t].get(m)}
    # Critères (à figer en N6) : N-A arousal vs théorie experte, N-B valence vs ridge multi.
    verdict = {}
    for crit, t in (("N-A", "arousal"), ("N-B", "valence")):
        r = results.get(t, {}).get("noesis_hybrid", {}).get("minus_reference")
        verdict[crit] = None if not r else {"target": t, "delta": r["mean"], "ci95": r["ci95"],
                                            "met": bool(r["ci95"] and r["ci95"][0] > 0)}
    pd.DataFrame({"participant": people, "recording": [r["recording"] for r in rows],
                  "marker": [r["marker"] for r in rows],
                  "fold": np.select([np.isin(np.arange(len(rows)), s["test"]) for s in splits],
                                    list(range(len(splits))), -1),
                  **{f"y_{t}": y[:, k] for k, t in enumerate(NEURAL_TARGETS)},
                  **{f"{m}_{t}": sc[:, k] for m, sc in all_scores.items()
                     for k, t in enumerate(NEURAL_TARGETS)}}).to_csv(ndir / "predictions.tsv", sep="\t", index=False)
    with (ndir / "reasoning.jsonl").open("w", encoding="utf-8") as fh:
        for x in traces:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    if full_traces:
        with (ndir / "reasoning_unified.jsonl").open("w", encoding="utf-8") as fh:
            for x in full_traces:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    report = {"status": "EXPLORATORY" if SUBSET == "dev" else "CONFIRMATION",
              "trials": len(rows), "participants": len(set(people)), "channels": len(chans),
              "device": device, "seeds": NEURAL_SEEDS, "max_epochs": NEURAL_EPOCHS,
              "models_status": status, "results": results, "criteria": verdict,
              "argument_weights": weights, "training": train_log,
              "unified": None if not UNIFIED else {
                  "status": "EXPLORATORY", "arguments": full_names, "argument_weights": full_weights,
                  "noesis_net": nn_info,
                  "caveat": ("exploratoire : conçu après lecture du jeu de confirmation ; les règles de l'agent "
                             "viennent de ses participants ; seuls noesis_hybrid / stack / mean relèvent du "
                             "protocole pré-enregistré")},
              "seconds": round(time.monotonic() - t0, 1),
              "protocol": ("4 plis par participant (graine 2026, comme H4) ; dans le train : 70 % "
                           "apprentissage, 15 % arrêt précoce et alpha, 15 % poids NOESIS ; AUC par "
                           "sujet ; IC 95 % bootstrap sur sujets ; Wilcoxon contre 0,5")}
    report = _json_safe(report)
    (ndir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding="utf-8")
    for t in NEURAL_TARGETS:
        line = {m: v["mean_subject_auc"] for m, v in results.get(t, {}).items() if "mean_subject_auc" in v}
        print(f"[NEURAL {t}] AUC sujet : {line}", flush=True)
    print(f"[NEURAL] critères : {verdict}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Étape R : NOESIS-Net, réseau à équilibre argumentatif, sur les variables.
# ---------------------------------------------------------------------------
# Port fidèle de article/noesis_net.py (N. Mohammedi ; opérateur CDLFP de
# NOESIS v7, Déf. 6.2) : graphe réifié, état (I, O) par nœud, poids w_r appris
# sur chaque relation, y compris celles qui attaquent une relation.
#     e_r = w_r·I_s·I_r ; d_r = 1 − w_r·(1 − O_s)(1 − O_r)
#     A_v = Π d_r (acceptation) ; R_v = 1 − Π (1 − e_r) (rejet)
# Passe avant : itération de Kleene depuis le bas, prémisses fixées par un
# encodeur appris ; passe arrière : rétropropagation exacte dans l'itération
# déroulée. --self-test vérifie l'égalité avec le fichier d'origine.
# Topologies comparées sur les mêmes plis : « generique » (gabarit de
# l'article), « capteurs » (prémisses par capteur ; les prémisses de QUALITÉ
# n'agissent que par méta-attaque : Artefact EEG ⊣ (EEG → classe)), « mixte »
# (+ prémisses lisant tous les capteurs), « regles » (mixte + une prémisse par
# règle répliquée de l'agent de découverte, reliée à la classe qu'elle attaque).
NOESISNET = os.getenv("HABS_NOESISNET", "0") == "1"
NN_BUDGET_S = float(os.getenv("HABS_NOESISNET_BUDGET_S", "600"))
NN_EPOCHS = max(1, int(os.getenv("HABS_NOESISNET_EPOCHS", "25")))
NN_SEEDS = max(1, int(os.getenv("HABS_NOESISNET_SEEDS", "2")))
NN_MODELS = [m for m in os.getenv("HABS_NOESISNET_MODELS", "generique,capteurs,mixte,regles").split(",") if m]
NN_FEATURES = [f for f in TABLE_FEATURES if f not in QUALITY_FEATURES]
NN_GROUPS = {"eeg": 6, "gsr": 3, "ecg": 2, "resp": 2}
NN_MIXED = 4
# Règles répliquées de l'agent de découverte (LLM propose, statistique décide ;
# découverte sur 140 participants de confirmation, réplication sur 141 autres,
# même sens chez les 23 de développement). Règles jugées « artefact probable »
# (gamma, delta frontal) écartées. (terme, sens, seuil en écarts robustes),
# terme = variable ou "A - B". ATTENTION : ces règles viennent des participants
# de confirmation -> la validation croisée du modèle « regles » y est optimiste ;
# son test honnête est le test externe sur les participants de développement.
NN_AGENT_RULES = {"arousal": [
    ([("gsr_phasic_us_s_late", "haut")], 1.0, "high"),
    ([("eeg_alpha_posterior", "haut")], .25, "low"),
    ([("eeg_alpha_posterior", "bas")], .25, "high"),
    ([("gsr_std_us", "haut")], 1.0, "high"),
    ([("gsr_phasic_us_s", "haut")], 1.0, "high"),
    ([("gsr_phasic_us_s_late - gsr_phasic_us_s", "haut")], .5, "high"),
    ([("eeg_alpha_frontal - eeg_alpha_posterior", "haut")], .25, "high"),
    ([("eeg_alpha_frontal - eeg_alpha_posterior", "haut"), ("gsr_phasic_us_s_late", "haut")], .5, "high"),
    ([("eeg_theta_frontal", "haut"), ("eeg_alpha_posterior", "bas")], .25, "high"),
    ([("eeg_beta_frontal", "haut"), ("eeg_alpha_posterior", "bas")], 1.0, "high"),
    ([("gsr_slope_us_s_late", "haut"), ("gsr_phasic_us_s_late", "haut")], 1.0, "high")],
    "valence": []}
NN_EPS = 1e-12


def nn_sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


class NNTopology:
    """Graphe réifié. Nœuds : [prémisses | cachés | classes | relations]."""

    def __init__(self, P, H, C, src, tgt, order):
        self.P, self.H, self.C = P, H, C
        self.src = np.asarray(src, dtype=np.int64)
        self.tgt = np.asarray(tgt, dtype=np.int64)
        self.order = np.asarray(order, dtype=np.int64)
        self.E = len(self.src)
        self.base = P + H + C
        self.N = self.base + self.E
        self.node = self.base + np.arange(self.E)
        assert (self.tgt >= P).all(), "une prémisse fixée ne peut pas être cible"
        self.free = np.ones(self.N)
        self.free[:P] = 0.0
        k = np.arange(self.E)
        one = np.ones(self.E)
        shape = (self.N, self.E)
        self.Tm = sparse.csr_matrix((one, (self.tgt, k)), shape=shape)
        self.Sm = sparse.csr_matrix((one, (self.src, k)), shape=shape)
        self.Rm = sparse.csr_matrix((one, (self.node, k)), shape=shape)
        self.fan_in = np.maximum(np.bincount(self.tgt, minlength=self.N), 1)
        self.cls = np.arange(P + H, P + H + C)


def nn_build_topology(P, H, C, recurrent=True, skip=True, meta_per_rel=1, max_order=2, meta_frac=1.0, seed=0):
    """Gabarit générique de l'article : attaques denses d'ordre 1, méta-attaques tirées au hasard."""
    rng = np.random.default_rng(seed)
    prem, hid, cls = np.arange(P), np.arange(P, P + H), np.arange(P + H, P + H + C)
    src, tgt, order = [], [], []

    def add(s, t, o):
        src.append(int(s)); tgt.append(int(t)); order.append(o)
        return len(src) - 1
    first = []
    for p in prem:
        for h in hid:
            first.append(add(p, h, 1))
    if recurrent:
        for a in hid:
            for b in hid:
                if a != b:
                    first.append(add(a, b, 1))
    for h in hid:
        for c in cls:
            first.append(add(h, c, 1))
    if skip:
        for p in prem:
            for c in cls:
                first.append(add(p, c, 1))
    base = P + H + C
    pool = np.concatenate([prem, hid])
    prev = first
    for o in range(2, max_order + 1):
        new = []
        for k in prev:
            if rng.random() > meta_frac:
                continue
            for _ in range(meta_per_rel):
                s = rng.choice(pool)
                new.append(add(s, base + k, o))
        prev = new
    return NNTopology(P, H, C, src, tgt, order)


class NoesisNet:
    def __init__(self, d_in, topo, lam=1.0, K=40, tol=1e-7, seed=0, w_init=1.5, meta_init=0.08):
        self.t = topo
        self.d = d_in
        self.lam, self.K, self.tol = lam, K, tol
        rng = np.random.default_rng(seed)
        P = topo.P
        self.Wenc = rng.normal(0, 1.0 / np.sqrt(d_in), size=(d_in, P * 3))
        self.benc = np.zeros(P * 3)
        w0 = np.minimum(0.5, w_init / topo.fan_in[topo.tgt])
        w0 = np.where(topo.order > 1, meta_init, w0)
        self.omega = np.log(w0 / (1 - w0)) + rng.normal(0, 0.3, size=topo.E)

    def params(self):
        return {"Wenc": self.Wenc, "benc": self.benc, "omega": self.omega}

    @property
    def w(self):
        return nn_sigmoid(self.omega)

    def encode(self, X):                       # données -> prémisses cohérentes (I + O <= 1)
        z = (X @ self.Wenc + self.benc).reshape(len(X), self.t.P, 3)
        z = z - z.max(axis=2, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=2, keepdims=True)
        return p                               # p[..., 0] = I, p[..., 1] = O, p[..., 2] = indécis

    def _aggregates(self, I, O, w):
        t = self.t
        Is, Ir = I[:, t.src], I[:, t.node]
        Os, Or = O[:, t.src], O[:, t.node]
        e = w * Is * Ir
        n = w * (1 - Os) * (1 - Or)
        ome = np.maximum(1 - e, NN_EPS)
        omn = np.maximum(1 - n, NN_EPS)
        A = np.exp((t.Tm @ np.log(omn).T).T)
        R = 1 - np.exp((t.Tm @ np.log(ome).T).T)
        return Is, Ir, Os, Or, ome, omn, A, R

    def _step(self, I, O, w):
        *_, A, R = self._aggregates(I, O, w)
        m, lam = self.t.free, self.lam
        return (I + lam * m * (A - I), O + lam * m * (R - O))

    def forward(self, X, store=False):
        w = self.w
        p = self.encode(X)
        I = np.zeros((p.shape[0], self.t.N)); O = np.zeros((p.shape[0], self.t.N))
        I[:, :self.t.P] = p[:, :, 0]
        O[:, :self.t.P] = p[:, :, 1]
        traj = [(I, O)]
        for _ in range(self.K):
            I2, O2 = self._step(I, O, w)
            delta = max(np.abs(I2 - I).max(), np.abs(O2 - O).max())
            I, O = I2, O2
            if store:
                traj.append((I, O))
            if delta < self.tol:
                break
        return I, O, p, traj

    def scores(self, X, alpha=1.0):
        I, O, *_ = self.forward(X)
        c = self.t.cls
        return I[:, c] * (1 - O[:, c]) ** alpha

    def loss_and_grad(self, X, Y):
        """Y : one-hot (B, C). Cible : classe vraie IN (1,0), autres OUT (0,1). Rétropropagation déroulée."""
        t, lam, m = self.t, self.lam, self.t.free
        w = self.w
        B = len(X)
        I, O, p, traj = self.forward(X, store=True)
        c = t.cls
        Ic = np.clip(I[:, c], 1e-7, 1 - 1e-7)
        Oc = np.clip(O[:, c], 1e-7, 1 - 1e-7)
        loss = -(Y * np.log(Ic) + (1 - Y) * np.log(1 - Ic) + (1 - Y) * np.log(Oc) + Y * np.log(1 - Oc)).sum() / B
        gI = np.zeros_like(I); gO = np.zeros_like(O)
        gI[:, c] = (-(Y / Ic) + (1 - Y) / (1 - Ic)) / B
        gO[:, c] = (-((1 - Y) / Oc) + Y / (1 - Oc)) / B
        gw = np.zeros(t.E)
        for Ik, Ok in reversed(traj[:-1]):
            Is, Ir, Os, Or, ome, omn, A, R = self._aggregates(Ik, Ok, w)
            gA = lam * m * gI
            gR = lam * m * gO
            gl_d = (gA * A)[:, t.tgt]
            gl_e = (-gR * (1 - R))[:, t.tgt]
            g_n = -gl_d / omn
            g_e = -gl_e / ome
            gw += (g_e * Is * Ir + g_n * (1 - Os) * (1 - Or)).sum(axis=0)
            gIs, gIr = g_e * w * Ir, g_e * w * Is
            gOs, gOr = -g_n * w * (1 - Or), -g_n * w * (1 - Os)
            keep = 1 - lam * m
            gI = gI * keep + (t.Sm @ gIs.T).T + (t.Rm @ gIr.T).T
            gO = gO * keep + (t.Sm @ gOs.T).T + (t.Rm @ gOr.T).T
        g = np.zeros_like(p)
        g[:, :, 0] = gI[:, :t.P]
        g[:, :, 1] = gO[:, :t.P]
        gz = p * (g - (p * g).sum(axis=2, keepdims=True))
        gz = gz.reshape(B, -1)
        return loss, {"Wenc": X.T @ gz, "benc": gz.sum(axis=0), "omega": gw * w * (1 - w)}

    def spectral_radius(self, iters=100):
        """ρ(M(w)) : certificat de contraction de NOESIS v7 (Thm 8.4, ρ < 1)."""
        t, w, N = self.t, self.w, self.t.N
        rows = np.concatenate([t.tgt, t.tgt, N + t.tgt, N + t.tgt])
        cols = np.concatenate([N + t.src, N + t.node, t.src, t.node])
        M = sparse.csr_matrix((np.concatenate([w, w, w, w]), (rows, cols)), shape=(2 * N, 2 * N))
        v = np.ones(2 * N) / np.sqrt(2 * N)
        for _ in range(iters):
            v = M @ v + v
            v /= np.linalg.norm(v)
        return float(v @ (M @ v))


class NNAdam:
    def __init__(self, params, lr=0.02, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.k = lr, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.k += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.k)
            vh = self.v[k] / (1 - self.b2 ** self.k)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def nn_sensor(f: str) -> str:
    return f.split(" - ")[0].strip().split("_")[0]


# Topologie structurée. Prémisses : [capteurs | mixtes | règles | qualité EEG (2) | qualité GSR (1)].
# Classes : 0 = HAUT, 1 = BAS. Une prémisse de qualité n'a aucune attaque d'ordre 1 : elle ne peut que
# méta-attaquer les relations dont la source lit son capteur. Une prémisse de règle n'attaque que la
# classe opposée à sa conclusion. Le masque fixe ce que chaque prémisse a le droit de lire.
def nn_structured(mixed: int, rules: list, H: int = 4):
    feats, nq = NN_FEATURES, len(QUALITY_FEATURES) + 2
    sens = np.asarray([nn_sensor(f) for f in feats])
    reads, kind = [], []
    for g, n in NN_GROUPS.items():
        reads += [{g}] * n; kind += ["capteur"] * n
    reads += [set(NN_GROUPS)] * mixed; kind += ["mixte"] * mixed
    for terms, _, _ in rules:
        reads.append({nn_sensor(x) for f, _ in terms for x in f.split(" - ")}); kind.append("regle")
    n_sig = len(reads)
    q_eeg, q_gsr = [n_sig, n_sig + 1], [n_sig + 2]
    Pn = n_sig + 3
    hid, cls = np.arange(Pn, Pn + H), np.arange(Pn + H, Pn + H + 2)
    base = Pn + H + 2
    src, tgt, order, rule_rel = [], [], [], []
    for s in range(n_sig):
        if kind[s] != "regle":
            for h in hid:
                src.append(s); tgt.append(h); order.append(1)
    for a in hid:
        for b in hid:
            if a != b:
                src.append(a); tgt.append(b); order.append(1)
    for h in hid:
        for c in cls:
            src.append(h); tgt.append(c); order.append(1)
    r = 0
    for s in range(n_sig):
        if kind[s] == "regle":
            rule_rel.append(len(src))
            src.append(s); tgt.append(cls[1] if rules[r][2] == "high" else cls[0]); order.append(1)
            r += 1
        else:
            for c in cls:
                src.append(s); tgt.append(c); order.append(1)
    for k in range(len(src)):                       # méta-attaques de fiabilité
        if src[k] < n_sig:
            if "eeg" in reads[src[k]]:
                for q in q_eeg:
                    src.append(q); tgt.append(base + k); order.append(2)
            if "gsr" in reads[src[k]]:
                for q in q_gsr:
                    src.append(q); tgt.append(base + k); order.append(2)
    topo = NNTopology(Pn, H, 2, src, tgt, order)
    mask = np.zeros((len(feats) + nq, Pn, 3))
    r = 0
    for s in range(n_sig):
        if kind[s] == "regle":
            cols = [feats.index(x.strip()) for f, _ in rules[r][0] for x in f.split(" - ")]
            r += 1
        else:
            cols = np.flatnonzero(np.isin(sens, list(reads[s])))
        mask[cols, s] = 1
    mask[len(feats) + np.arange(len(QUALITY_FEATURES))[:, None], q_eeg] = 1
    mask[len(feats) + len(QUALITY_FEATURES) + np.arange(2)[:, None], q_gsr] = 1
    return topo, mask.reshape(len(feats) + nq, -1), {"rule_premises": [s for s in range(n_sig) if kind[s] == "regle"],
                                                    "rule_rel": rule_rel, "q_eeg": q_eeg, "q_gsr": q_gsr}


# Une règle devient une prémisse : I ≈ σ(2k·marge), marge = moyenne des distances signées au seuil
# (« A - B » : différence des deux variables). La relation règle -> classe attaquée part de w = 0,3.
def nn_init_rules(net, rules: list, info: dict, k: float = 2.0) -> None:
    feats = NN_FEATURES
    W = net.Wenc.reshape(net.d, net.t.P, 3)
    b = net.benc.reshape(net.t.P, 3)
    for (terms, s, _), p, rel in zip(rules, info["rule_premises"], info["rule_rel"]):
        W[:, p, :] = 0.0
        b[p, :] = 0.0
        for f, si in terms:
            sign = 1.0 if si == "haut" else -1.0
            parts = [x.strip() for x in f.split(" - ")]
            for x, c in zip(parts, (1.0, -1.0)):
                W[feats.index(x), p, 0] += k * sign * c / len(terms)
                W[feats.index(x), p, 1] -= k * sign * c / len(terms)
        b[p, 0], b[p, 1] = -k * s, k * s
        net.omega[rel] = np.log(.3 / .7)


_NN_STATE: dict = {}


def nn_subject_auc(score, y, people, idx) -> tuple[float, dict]:
    per = {}
    for p in np.unique(people[idx]):
        m = idx[people[idx] == p]
        m = m[np.isfinite(y[m]) & np.isfinite(score[m])]
        if len(m) and 0 < y[m].sum() < len(m):
            per[p] = auc_score(y[m] == 1, score[m])
    return (float(np.mean(list(per.values()))) if per else .5), per


# Une tâche = (cible, découpe, modèle, graine) : entraîne un réseau, renvoie ses scores de test.
def _nn_task(task: tuple) -> dict | None:
    target, split, model, seed = task
    S = _NN_STATE
    if time.monotonic() > S["deadline"]:
        return None
    y, people = S["y"][target], S["people"]
    tr, va, te = S["splits"][split][target]
    mu, sd = np.nanmean(S["Q"][tr], axis=0), np.nanstd(S["Q"][tr], axis=0)
    Xq = np.clip(np.nan_to_num((S["Q"] - mu) / np.where(sd > 1e-9, sd, 1.0)), -5, 5)
    rules, info, mask = [], {}, None
    if model == "generique":
        X = S["X"]
        topo = nn_build_topology(P=12, H=4, C=2, seed=seed)
    else:
        X = np.column_stack([S["X"], Xq])
        rules = NN_AGENT_RULES.get(target, []) if model == "regles" else []
        topo, mask, info = nn_structured(0 if model == "capteurs" else NN_MIXED, rules)
    net = NoesisNet(X.shape[1], topo, K=25, seed=seed)
    if mask is not None:
        net.Wenc *= mask
    if rules:
        nn_init_rules(net, rules, info)
    opt = NNAdam(net.params(), lr=0.02)
    rng = np.random.default_rng(seed)
    Y2 = np.column_stack([y, 1 - y])
    best, state, wait, hist = -1.0, None, 0, []
    for _ in range(NN_EPOCHS):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            _, g = net.loss_and_grad(X[b], Y2[b])
            if mask is not None:
                g["Wenc"] *= mask
            opt.step(net.params(), g)
        s = net.scores(X[va])
        a, _ = nn_subject_auc(np.r_[s[:, 0] - s[:, 1]], y[va], people[va], np.arange(len(va)))
        hist.append(round(a, 4))
        if a > best:
            best, wait = a, 0
            state = {k: v.copy() for k, v in net.params().items()}
        else:
            wait += 1
        if wait >= 5 or time.monotonic() > S["deadline"]:
            break
    for k, v in state.items():
        net.params()[k][...] = v
    s = net.scores(X[te])
    out = {"task": task, "score": s[:, 0] - s[:, 1], "epochs": len(hist), "val_auc": round(best, 4)}
    if seed % 1000 == 0 and model != "generique":      # ce que le réseau a appris (première graine)
        w, meta = net.w, topo.order == 2
        st = {"relations": int(topo.E), "actives_w>0.5": int((w > .5).sum()),
              "rayon_spectral": round(net.spectral_radius(), 3),
              "meta_qualite_eeg_max": round(float(w[meta & np.isin(topo.src, info["q_eeg"])].max()), 3),
              "meta_qualite_gsr_max": round(float(w[meta & np.isin(topo.src, info["q_gsr"])].max()), 3)}
        if rules:
            st["poids_des_regles"] = [
                {"regle": " ET ".join(f"{f} {si}" for f, si in t_) + f" -> {target} {c_}", "seuil": s_,
                 "w_initial": .3, "w_appris": round(float(w[r]), 3)}
                for (t_, s_, c_), r in zip(rules, info["rule_rel"])]
        out["structure"] = st
        if S.get("trace"):
            out["trace"] = nn_explain(net, X, te, topo, info, rules)
    return out


# Explication par essai d'un NOESIS-Net structuré (fidèle : tout vient du réseau lui-même).
#   - score : I(haut)·(1 − O(haut)) − I(bas)·(1 − O(bas)) au point fixe ;
#   - capteurs : score − score recalculé quand les variables du capteur sont mises à la valeur
#     habituelle de la personne (z = 0) : ce que ce capteur a apporté à CET essai ;
#   - règles : degré d'acceptation de la prémisse de chaque règle de l'agent ;
#   - prémisses de qualité (EEG, GSR) : leur degré d'acceptation ; elles n'agissent que par
#     méta-attaque sur les relations de leur capteur. Leur encodeur est appris sans contrainte
#     de monotonie : une valeur haute ne veut PAS forcément dire « signal dégradé ».
def nn_explain(net, X: np.ndarray, te: np.ndarray, topo, info: dict, rules: list) -> dict:
    def score(x):
        sc = net.scores(x)
        return sc[:, 0] - sc[:, 1]
    xt = X[te]
    base = score(xt)
    sens = np.asarray([nn_sensor(f) for f in NN_FEATURES])
    contrib = {}
    for g in NN_GROUPS:
        x2 = xt.copy()
        x2[:, np.flatnonzero(sens == g)] = 0.0
        contrib[g] = np.round(base - score(x2), 4)
    prem = net.encode(xt)[:, :, 0]
    return {"score": np.round(base, 4), "sensors": contrib,
            "rules": np.round(prem[:, info["rule_premises"]], 3) if rules else None,
            "rule_weights": [round(float(net.w[r]), 3) for r in info["rule_rel"]] if rules else [],
            "q_eeg": np.round(prem[:, info["q_eeg"]].max(axis=1), 3),
            "q_gsr": np.round(prem[:, info["q_gsr"]].max(axis=1), 3)}


# Entrées de NOESIS-Net pour une liste d'essais : variables en z robuste par personne (sans label),
# variables de qualité brutes (standardisées plus tard sur l'entraînement), cibles binaires.
def nn_inputs(rows: list[dict], people: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    table = pd.DataFrame(rows)
    num = lambda cols: table.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").to_numpy(float)
    raw = num(NN_FEATURES)
    X = np.zeros_like(raw)
    for p in np.unique(people):
        ix = people == p
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(raw[ix], axis=0)
            mad = 1.4826 * np.nanmedian(np.abs(raw[ix] - med), axis=0)
        X[ix] = (raw[ix] - med) / np.where(mad > 1e-12, mad, np.nan)
    X = np.clip(np.nan_to_num(X), -5, 5)
    gsd = num(["gsr_std_us"])[:, 0]
    Q = np.column_stack([num(QUALITY_FEATURES), (~(gsd >= 1e-3)).astype(float),
                         np.log10(np.clip(np.nan_to_num(gsd, nan=1e-6), 1e-6, None))])
    y = {}
    for t in ("valence", "arousal"):
        v = num([f"rating_{t}"])[:, 0]
        y[t] = np.where(v > VALENCE_MIDPOINT, 1.0, np.where(v < VALENCE_MIDPOINT, 0.0, np.nan))
    return X, Q, y


# Rôle : NOESIS-Net comme ARGUMENT du produit unifié. Pour chaque découpe de l'étape neuronale,
# un réseau « regles » (structure mixte + règles de l'agent quand la cible en a) est entraîné sur
# « fit », arrêté sur « es », et donne ses scores sur « comb » et « test », comme les autres arguments.
def noesisnet_argument(rows: list[dict], splits: list[dict], deadline: float) -> tuple[np.ndarray, dict]:
    t0 = time.monotonic()
    people = np.asarray([str(r["participant"]) for r in rows])
    X, Q, y = nn_inputs(rows, people)
    lab = lambda idx, t: np.asarray([i for i in idx if np.isfinite(y[t][i])], dtype=int)
    cuts = {f"u{f}": {t: (lab(s["fit"], t), lab(s["es"], t), np.r_[s["comb"], s["test"]].astype(int)) for t in y}
            for f, s in enumerate(splits)}
    _NN_STATE.update({"X": X, "Q": Q, "y": y, "people": people, "splits": cuts, "deadline": deadline,
                      "trace": True})
    tasks = [(t, name, "regles", 1000 * f + g) for g in range(NN_SEEDS) for t in NEURAL_TARGETS
             for f, name in enumerate(cuts)]
    workers = permutation_workers()
    print(f"[UNIFIE] argument NOESIS-Net : {len(tasks)} entraînements, {min(workers, len(tasks))} processus", flush=True)
    done = [d for d in parallel_map(_nn_task, tasks, workers) if d is not None]
    score, structure, traces = np.full((len(rows), 2), np.nan), {}, []
    for k, t in enumerate(NEURAL_TARGETS):
        names = [" ET ".join(f"{f} {si}" for f, si in terms) + f" -> {t} {c}" for terms, _, c in NN_AGENT_RULES.get(t, [])]
        for f, name in enumerate(cuts):         # dans l'ordre des plis, comme les réseaux torch
            ds = [d for d in done if d["task"][0] == t and d["task"][1] == name]
            if ds:
                score[cuts[name][t][2], k] = np.mean([d["score"] for d in ds], axis=0)
            for d in ds:
                if "structure" in d:
                    structure.setdefault(t, {})[name] = {**d["structure"], "epochs": d["epochs"], "val_auc": d["val_auc"]}
                tr = d.get("trace")
                if tr is None:
                    continue
                te, first = cuts[name][t][2], len(splits[f]["comb"])   # trace des seuls essais de TEST du pli
                for j in range(first, len(te)):
                    i = int(te[j])
                    fired = [] if tr["rules"] is None else [
                        {"id": names[r], "activation": float(a), "weight": tr["rule_weights"][r]}
                        for r, a in enumerate(tr["rules"][j]) if a > .5]
                    traces.append({
                        "target": t, "fold": f, "participant": people[i], "recording": rows[i].get("recording"),
                        "marker": rows[i].get("marker"),
                        "label": None if not np.isfinite(y[t][i]) else ("high" if y[t][i] else "low"),
                        "decision": "high" if tr["score"][j] > 0 else "low", "score": float(tr["score"][j]),
                        "sensors": {g: float(v[j]) for g, v in tr["sensors"].items()},
                        "rules_fired": fired,
                        "quality_premises": {"eeg": float(tr["q_eeg"][j]), "gsr": float(tr["q_gsr"][j])}})
    info = {"status": "COMPLETE" if len(done) == len(tasks) else "INCOMPLETE_DEADLINE",
            "trainings_done": len(done), "trainings_planned": len(tasks), "seeds": NN_SEEDS,
            "rules": {t: len(NN_AGENT_RULES.get(t, [])) for t in NEURAL_TARGETS}, "structure": structure,
            "seconds": round(time.monotonic() - t0, 1), "traces": traces}
    print(f"[UNIFIE] argument NOESIS-Net : {info['status']}, {info['seconds']} s", flush=True)
    return score, info


# Rôle : étape R complète. (1) Validation croisée à 4 plis par participant sur `rated` (mêmes plis que H4) ;
# (2) test EXTERNE : entraînement sur tous les participants de `rated`, test sur `rated_dev`, jamais vus.
# Dans chaque découpe, 15 % des sujets d'entraînement servent à l'arrêt précoce. Entrées : variables en z
# robuste par personne (sans label) ; qualité standardisée sur l'entraînement, lue par les seules prémisses
# de qualité. Comparateur : ridge sur les mêmes variables.
def noesisnet_experiment(rated: list[dict], rated_dev: list[dict], ndir: Path, deadline: float) -> dict:
    t0 = time.monotonic()
    ndir.mkdir(parents=True, exist_ok=True)
    rows = list(rated) + list(rated_dev)
    n_conf = len(rated)
    people = np.asarray([str(r["participant"]) for r in rows])
    if len(set(people[:n_conf])) < 8:
        return {"status": "TOO_FEW_PARTICIPANTS"}
    X, Q, y = nn_inputs(rows, people)
    conf = np.arange(n_conf)
    folds = participant_folds(rows[:n_conf])
    cuts = [(f"pli{k}", tr, te) for k, (tr, te) in enumerate(folds)]
    if rated_dev:
        cuts.append(("externe", conf, np.arange(n_conf, len(rows))))
    splits = {}
    for name, tr, te in cuts:
        trp = np.random.default_rng(SEED + 300 + len(splits)).permutation(sorted(set(people[tr])))
        vap = set(trp[: max(2, int(round(.15 * len(trp))))])
        splits[name] = {t: (np.asarray([i for i in tr if people[i] not in vap and np.isfinite(y[t][i])]),
                            np.asarray([i for i in tr if people[i] in vap and np.isfinite(y[t][i])]),
                            np.asarray([i for i in te if np.isfinite(y[t][i])])) for t in y}
    _NN_STATE.update({"X": X, "Q": Q, "y": y, "people": people, "splits": splits, "deadline": deadline,
                      "trace": False})
    tasks = [(t, name, m, 1000 * k + g) for g in range(NN_SEEDS) for m in NN_MODELS for t in y
             for k, name in enumerate(splits) if not (m == "regles" and not NN_AGENT_RULES.get(t))]
    workers = permutation_workers()
    print(f"[NOESIS-NET] {n_conf} essais ({len(set(people[:n_conf]))} participants) + {len(rows) - n_conf} essais externes "
          f"({len(set(people[n_conf:]))} participants), {len(NN_FEATURES)} variables, {len(tasks)} entraînements, "
          f"{min(workers, len(tasks))} processus", flush=True)
    done = [d for d in parallel_map(_nn_task, tasks, workers) if d is not None]
    scores = {t: {m: np.full(len(rows), np.nan) for m in ["ridge", *NN_MODELS]} for t in y}
    counts = {t: {m: np.zeros(len(rows)) for m in NN_MODELS} for t in y}
    structure = {}
    for d in done:
        t, name, m, seed = d["task"]
        te = splits[name][t][2]
        scores[t][m][te] = np.nan_to_num(scores[t][m][te]) + d["score"]
        counts[t][m][te] += 1
        if "structure" in d:
            structure.setdefault(t, {}).setdefault(m, {})[name] = {**d["structure"], "epochs": d["epochs"], "val_auc": d["val_auc"]}
    results = {}
    for t in y:
        for m in NN_MODELS:
            ok = counts[t][m] > 0
            scores[t][m][ok] /= counts[t][m][ok]
        for name in splits:
            tr, va, te = splits[name][t]
            fit = np.r_[tr, va]
            s, labs = ridge_arrays(X[fit], ["high" if v else "low" for v in y[t][fit]], X[te], 64.0)
            scores[t]["ridge"][te] = s[:, labs.index("high")]
        results[t] = {}
        for zone, idx in (("validation_croisee", conf), ("test_externe", np.arange(n_conf, len(rows)))):
            if not len(idx):
                continue
            per = {m: nn_subject_auc(sc, y[t], people, idx)[1] for m, sc in scores[t].items()}
            res = {}
            for m, pm in per.items():
                if not pm:
                    continue
                v = np.asarray(list(pm.values()))
                res[m] = {"auc": round(float(v.mean()), 4), "ic95": bootstrap_ci(v), "subjects": len(v),
                          "entrainements": int(sum(d["task"][0] == t and d["task"][2] == m for d in done)) if m != "ridge" else None}
                common = sorted(set(pm) & set(per["ridge"]))
                if m != "ridge" and common:
                    dd = np.asarray([pm[p] - per["ridge"][p] for p in common])
                    res[m]["moins_ridge"] = {"moyenne": round(float(dd.mean()), 4), "ic95": bootstrap_ci(dd)}
            results[t][zone] = res
            print(f"[NOESIS-NET {t}] {zone} : " + ", ".join(f"{m} {v['auc']:.3f}" for m, v in res.items()), flush=True)
    pd.DataFrame({"participant": people, "recording": [r.get("recording") for r in rows],
                  "marker": [r.get("marker") for r in rows], "zone": np.where(np.arange(len(rows)) < n_conf, "confirmation", "dev"),
                  **{f"y_{t}": y[t] for t in y},
                  **{f"{m}_{t}": sc for t in y for m, sc in scores[t].items()}}).to_csv(ndir / "predictions.tsv", sep="\t", index=False)
    report = _json_safe({
        "status": "EXPLORATORY", "trials": n_conf, "participants": len(set(people[:n_conf])),
        "external_trials": len(rows) - n_conf, "external_participants": len(set(people[n_conf:])),
        "features": len(NN_FEATURES), "models": NN_MODELS, "seeds": NN_SEEDS, "max_epochs": NN_EPOCHS,
        "trainings_done": len(done), "trainings_planned": len(tasks), "results": results, "structure": structure,
        "seconds": round(time.monotonic() - t0, 1),
        "caveat": ("exploratoire : le jeu de confirmation a déjà servi ; les règles de l'agent viennent de ses "
                   "participants, donc la validation croisée du modèle « regles » est optimiste (test externe = honnête)")})
    (ndir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


# Auto-test de l'étape R : le port est identique à article/noesis_net.py (si présent), la topologie
# structurée respecte ses contraintes, une règle initialisée se lit correctement, le réseau apprend.
def reference_source() -> Path:
    return Path(__file__).resolve().parent.parent / "article" / "noesis_net.py"


def noesisnet_self_test() -> None:
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(40, len(NN_FEATURES)))
    Y = np.eye(2)[rng.integers(0, 2, 40)]
    original = reference_source()
    if original.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("noesis_net_original", original)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        a = NoesisNet(X.shape[1], nn_build_topology(6, 3, 2, seed=3), K=25, seed=5)
        b = ref.NoesisNet(X.shape[1], ref.build_topology(6, 3, 2, seed=3), K=25, seed=5)
        la, ga = a.loss_and_grad(X, Y)
        lb, gb = b.loss_and_grad(X, Y)
        assert la == lb and all(np.array_equal(ga[k], gb[k]) for k in ga), "port NOESIS-Net différent de l'original"
    rules = NN_AGENT_RULES["arousal"]
    topo, mask, info = nn_structured(NN_MIXED, rules)
    q = set(info["q_eeg"] + info["q_gsr"])
    assert all(o == 2 for s, o in zip(topo.src, topo.order) if s in q), "la qualité ne doit agir que par méta-attaque"
    Xs = np.column_stack([np.zeros((2, len(NN_FEATURES))), np.zeros((2, len(QUALITY_FEATURES) + 2))])
    Xs[0, NN_FEATURES.index("gsr_phasic_us_s_late")] = 3.0           # règle 0 vraie pour l'essai 0 seulement
    net = NoesisNet(Xs.shape[1], topo, K=25, seed=1)
    net.Wenc *= mask
    nn_init_rules(net, rules, info)
    p = net.encode(Xs)[:, info["rule_premises"][0], 0]
    assert p[0] > .9 and p[1] < .1, "prémisse de règle mal initialisée"
    Xl = rng.normal(size=(600, 6))
    yl = (Xl[:, 0] - Xl[:, 1] > 0).astype(float)
    net = NoesisNet(6, nn_build_topology(6, 3, 2, seed=1), K=25, seed=1)
    opt = NNAdam(net.params(), lr=0.02)
    for _ in range(15):
        for i in range(0, 400, 64):
            _, g = net.loss_and_grad(Xl[i:i + 64], np.column_stack([yl, 1 - yl])[i:i + 64])
            opt.step(net.params(), g)
    s = net.scores(Xl[400:])
    auc = auc_score(yl[400:] == 1, s[:, 0] - s[:, 1])
    assert auc > .9 and net.spectral_radius() < 1, f"NOESIS-Net synthétique : AUC {auc}"
    print(f"NOESIS-NET SELF-TEST OK : port {'identique à article/noesis_net.py' if original.is_file() else 'non comparé (original absent)'}, "
          f"qualité en méta-attaque seule, règle initialisée, apprentissage (AUC {auc:.3f}).")


# Auto-test de l'étape N sur données synthétiques (CPU, quelques secondes) :
# alignement euclidien, z-score par sujet, poids des arguments, sape NOESIS,
# puis la chaîne complète doit apprendre un signal alpha lié au label malgré
# des gains et mélanges de canaux propres à chaque sujet.
def neural_self_test() -> None:
    global NEURAL_EPOCHS, NEURAL_SEEDS, NEURAL_SPECS
    try:
        import torch  # noqa: F401
    except ImportError:
        print("NEURAL SELF-TEST : torch absent, ignoré.")
        return
    rng = np.random.default_rng(SEED)
    n_sub, n_tr, chans, t = 10, 40, 8, NEURAL_FS * NEURAL_SECONDS
    time_axis = np.arange(t) / NEURAL_FS
    rated, tensors, people = [], [], []
    for s in range(n_sub):
        mix = np.eye(chans) + .3 * rng.normal(size=(chans, chans))
        gain = rng.uniform(.5, 3)
        for k in range(n_tr):
            high = k % 2
            x = rng.normal(0, 1, (chans, t))
            x[:2] += (2.5 if high else .5) * np.sin(2 * np.pi * 10 * time_axis + rng.uniform(0, 6.28))
            rated.append({"participant": f"S{s:02d}", "recording": f"S{s:02d}_day-1", "marker": k,
                          "rating_valence": 8.0 if high else 2.0, "rating_arousal": 7.0 if high else 3.0,
                          "video": f"v{k % 10}.mp4",
                          "eeg_bad_channel_fraction": 0.0, "eeg_flat_channel_fraction": 0.0, "ecg_bpm": 70.0,
                          "gsr_std_us": .1, "gsr_median_us": 5.0, "resp_std": 1.0})
            tensors.append({"names": tuple(f"C{c}" for c in range(chans)),
                            "eeg": (gain * mix @ x).astype(np.float16),
                            "physio": rng.normal(0, 1, (4, PHYSIO_FS * NEURAL_SECONDS)).astype(np.float32)})
            people.append(f"S{s:02d}")
    people = np.asarray(people)
    _, _, eeg, _ = neural_arrays(tensors)
    aligned = euclidean_align(eeg, people).astype(np.float32)
    ix = people == "S00"
    cov = np.einsum("nct,ndt->cd", aligned[ix], aligned[ix]) / (ix.sum() * t)
    assert np.allclose(cov, np.eye(chans), atol=.05), "alignement euclidien"
    z = subject_zscore(eeg, people, (0, 2))
    assert abs(float(z[ix].mean())) < 1e-3, "z-score par sujet"
    w = argument_weights(np.column_stack([np.r_[np.ones(20), -np.ones(20)], rng.normal(size=40)]),
                         np.r_[np.ones(20), np.zeros(20)])
    assert w[0] > w[1] >= 0, "poids des arguments"
    sc, tr = noesis_arbitrate(np.asarray([[2.0, -1.0]]), np.asarray([1.0, 1.0]), ["eegnet", "physio_net"],
                              [{"eeg": True, "physio": False}], .1)
    assert tr[0]["decision"] == "high" and tr[0]["sapped"] == ["physio_net"] and sc[0] == 2.0, "sape NOESIS"
    sc, tr = noesis_arbitrate(np.asarray([[2.0, -1.0]]), np.asarray([1.0, 1.0]), ["eegnet", "physio_net"],
                              [{"eeg": True, "physio": True}], .1)
    assert tr[0]["decision"] == "high" and sc[0] == 1.0, "priorité par force"
    saved = NEURAL_EPOCHS, NEURAL_SEEDS, NEURAL_SPECS
    NEURAL_EPOCHS, NEURAL_SEEDS = 8, 1
    NEURAL_SPECS = {k: saved[2][k] for k in ("eegnet", "physio_net")}
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            rep = neural_experiment(rated, tensors, Path(tmp), time.monotonic() + 600)
    finally:
        NEURAL_EPOCHS, NEURAL_SEEDS, NEURAL_SPECS = saved
    auc = rep["results"]["valence"]["eegnet"]["mean_subject_auc"]
    assert auc > .7, f"réseau synthétique : AUC {auc}"
    hyb = rep["results"]["arousal"]["noesis_hybrid"]["mean_subject_auc"]
    assert hyb > .7 and rep["results"]["arousal"]["noesis_decisions"]["coverage"] > 0, "couche NOESIS"
    print(f"NEURAL SELF-TEST OK : alignement, z-score, poids, sape, chaîne complète (AUC synthétique {auc}).")


# Rôle : point d'entrée de la plateforme. Une seule extraction des essais notés
# (deux notes par essai) et de la tâche artefact, puis une analyse complète par
# cible de TARGETS (valence, puis arousal), le budget de temps étant partagé.
def process(data_dir: Path, out_dir: Path) -> None:
    global TARGET, BINARY, PERM_DEADLINE, SUBSET, NEURAL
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
    # Étape N : signaux bruts mis à part (jamais dans les tables ni dans H4).
    tensors = [r.pop("_tensor", None) for r in rated]
    neural_on = NEURAL and any(t is not None for t in tensors)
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
        # Avec l'étape N, H4 réserve NEURAL_MIN_S au réseau (échéance seulement).
        budget = min(TIME_BUDGET_S, NEURAL_DEADLINE_S - NEURAL_MIN_S) if neural_on else TIME_BUDGET_S
        PERM_DEADLINE = now + max(0.0, START + budget - now) / (len(TARGETS) - i)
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
    if NOESISNET and len({r["participant"] for r in rated}) >= 8:
        # Étape R (NOESIS-Net, numpy, processus fork : AVANT tout import de torch). Quand le job lit la
        # confirmation, les participants de développement sont extraits à part pour le test externe.
        rated_dev = []
        if SUBSET == "confirmation":
            saved = SUBSET, NEURAL
            SUBSET, NEURAL = "dev", False
            try:
                rated_dev = collect_labeled(data_dir, labels)
            except (OSError, ValueError) as exc:
                print(f"[NOESIS-NET] participants de développement non lus : {exc!r}", flush=True)
            finally:
                SUBSET, NEURAL = saved
            lap("extraction_dev")
        try:
            report["noesis_net"] = noesisnet_experiment(rated, rated_dev, out_dir / "noesis_net",
                                                        time.monotonic() + NN_BUDGET_S)
        except (ValueError, RuntimeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
            report["noesis_net"] = {"status": "FAILED", "reason": repr(exc)}
            print(f"[NOESIS-NET] échec : {exc!r}", flush=True)
        lap("noesis_net")
    if neural_on:
        # Référence N-B : AUC par sujet du ridge multi officiel de H4 (mêmes plis).
        h4 = {t: {p: v["auc"] for p, v in e.get("per_subject", {}).get("multi", {}).items()}
              for t, e in evaluations.items()}
        try:
            report["neural"] = neural_experiment(rated, tensors, out_dir / "neural",
                                                 START + NEURAL_DEADLINE_S, h4)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            report["neural"] = {"status": "FAILED", "reason": repr(exc)}
            print(f"[NEURAL] échec : {exc!r}", flush=True)
        lap("neural")
    del tensors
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


# Graphe Emotion12 restauré du commit 5492982 pour le profil de conflits.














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
    allow |= {'cached__' + f for f in CACHED_SIGNAL_FEATURES}
    allow |= {'quality__' + f for f in QUALITY_FEATURES}
    allow |= {f'clean__w{w}_{f}' for w in range(3) for f in eeg}
    allow |= {f'ecg__w{w}_{f}' for w in range(3) for f in ('ecg_bpm', 'ecg_rr_variability')}
    allow |= {f'gsr__w{w}_{f}' for w in range(3) for f in ('level', 'slope', 'spread')}
    allow |= {f'resp__w{w}_{f}' for w in range(3) for f in ('level', 'spread')}
    allow |= {f'quality__{m}' for m in ('raw', 'clean', 'spatial', 'ecg', 'gsr', 'resp')}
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
            'extractor': ('habs_cached_table_physical_v1' if any(f.startswith('cached__') for f in features)
                          else 'e12_signal_features_v1'), 'identity': 'physical_features_no_latent_index',
            'missing_policy': 'neither_gt_nor_lte_asserted',
            'threshold_scope': 'discovery_subjects_only'}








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
               'extractor': ('habs_cached_table_physical_v1' if any(f.startswith('cached__') for f in features)
                          else 'e12_signal_features_v1'), 'identity': 'physical_features_no_latent_index',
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



# ---------------------------------------------------------------------------
# Apprentissage contextuel des conflits Emotion12, profil exploratoire opt-in.
# ---------------------------------------------------------------------------
CF_RECIPE = {'min_support': 8, 'min_positive': 3, 'min_subjects': 2,
             'min_precision': .70, 'min_gain': .05, 'min_subject_fraction': .60,
             'exception_depth': 3, 'max_preferences': 64}





def cf_read_cache(feature_path, data_dir):
    """Lire l'instantané signé et vérifier chaque annotation sans ouvrir les BDF."""
    feature_path, data_dir = Path(feature_path), Path(data_dir)
    audit = json.loads((feature_path.parent / 'extraction.json').read_text())
    label_path = next((data_dir / n for n in ('labels_train.csv', 'labels.csv') if (data_dir / n).is_file()), None)
    if label_path is None:
        raise ValueError('Annotations HABS absentes')
    def digest(path):
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()
    if digest(feature_path) != audit.get('features_sha256') or digest(label_path) != audit.get('labels_sha256'):
        raise ValueError('SHA256 du cache ou des annotations incompatible')
    frame = pd.read_csv(feature_path, sep='\t', dtype={'participant': str, 'day': str})
    rows = frame.to_dict('records')
    labels = pd.read_csv(label_path, low_memory=False)
    expected, duplicates = {}, set()
    for row in labels.to_dict('records'):
        label = str(row.get('final_emotion_label', '')).strip().lower()
        if label not in EMOTIONS or pd.isna(row.get('start_marker')):
            continue
        key = (str(row['participant_id']).strip(), normal_day(row['day']), int(float(row['start_marker'])),
               str(row['video']).strip().lower().split('/')[-1])
        if key in expected:
            duplicates.add(key)
        expected[key] = label
    seen = set()
    for row in rows:
        row['day'] = normal_day(row['day']); row['video'] = str(row['video']).strip().lower().split('/')[-1]
        marker = float(row['marker'])
        if not np.isfinite(marker) or marker != int(marker):
            raise ValueError('Marqueur non entier')
        row['marker'] = int(marker)
        key = (row['participant'], row['day'], row['marker'], row['video'])
        if key in duplicates or key in seen or expected.get(key) != row['label'] or row['label'] not in EMOTIONS:
            raise ValueError('Essai dupliqué ou annotation incompatible')
        seen.add(key)
    return rows, {'features_sha256': audit['features_sha256'], 'labels_sha256': audit['labels_sha256'],
                  'rows': len(rows), 'raw_source_integrity': 'HISTORICAL_HASHES_NOT_RECHECKED_IN_THIS_EXPERIMENT'}


def cf_ridge_probability(model, rows):
    if model.get('class_order') != list(EMOTIONS):
        raise ValueError('Modèle ridge : ordre des émotions incompatible')
    x = feature_matrix(rows, model['features'])
    x = np.where(np.isfinite(x), x, np.asarray(model['median']))
    z = np.column_stack([np.ones(len(x)), np.clip((x - model['mean']) / model['sd'], -5, 5)])
    logits = (z @ np.asarray(model['beta'])) / model['temperature']
    logits[:, np.asarray(model['counts']) == 0] = -np.inf
    logits -= logits.max(1, keepdims=True)
    prob = np.exp(logits)
    return prob / prob.sum(1, keepdims=True)


def cf_evaluate(feature_path, graph_root, data_dir, out_dir):
    """Évaluation exploratoire : plis extérieurs figés, aucun label test au fit."""
    rows, integrity = cf_read_cache(feature_path, data_dir)
    graph_root, out_dir = Path(graph_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(graph_root / 'subjects' / 'predictions.tsv', sep='\t')
    if saved['trial_id'].duplicated().any():
        raise ValueError('Identifiants dupliqués dans les plis de référence')
    fold_map = dict(zip(saved['trial_id'], saved['fold']))
    if {nf_trial_id(r) for r in rows} != set(fold_map):
        raise ValueError('Le cache ne correspond pas aux plis extérieurs sauvegardés')
    cf_validate_reference(graph_root, saved.to_dict('records'))
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    recipe = dict(CF_RECIPE)
    manifest = {'status': 'RUNNING', 'integrity': integrity, 'source_sha256': source_hash,
                'recipe': recipe, 'protocol': 'fixed_outer_subject_folds_inner_discovery_validation',
                'primary': 'macro_f1_12_all_trials', 'secondary': ['UNDEC', 'coverage', 'new_decisions_correct_wrong'],
                'claim': 'EXPLORATORY_NOT_INDEPENDENT_CONFIRMATION',
                'base_fit': 'two_thirds_of_outer_training_subjects',
                'context_validation': 'remaining_third_never_seen_by_base_rule_induction',
                'historical_ridge': 'saved_model_fitted_on_all_outer_train_subjects',
                'graph_root': str(graph_root.resolve()), 'rows': len(rows)}
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    exported, reports, predictions = [], [], {'base': [], 'exceptions': [], 'contextual': [], 'ridge': []}
    target = []
    for fold in sorted(set(fold_map.values())):
        train = [r for r in rows if fold_map[nf_trial_id(r)] != fold]
        test = [r for r in rows if fold_map[nf_trial_id(r)] == fold]
        outer_train = {r['participant'] for r in train}; outer_test = {r['participant'] for r in test}
        if outer_train & outer_test:
            raise ValueError('Fuite de participant dans les plis extérieurs')
        shuffled = np.random.default_rng(SEED + int(fold)).permutation(sorted(outer_train))
        validation_ids = set(shuffled[:max(2, int(round(len(shuffled) / 3)))])
        discovery = [r for r in train if r['participant'] not in validation_ids]
        validation = [r for r in train if r['participant'] in validation_ids]
        start = time.monotonic()
        base = nf_learn(discovery)
        # Les seuils de contexte sont tous appris sur discovery. Les graphes
        # n'ont besoin de conserver que les prédicats utilisés après le fit.
        catalog = nf_catalog(discovery, nf_features(discovery))
        catalog['predicates'].update(base['catalog']['predicates'])
        extensions = cf_learn_contexts(base['theory'], catalog, discovery, validation)
        only_exceptions = dict(extensions['theory'], preferences=base['theory']['preferences'])
        variants = {'base': base['theory'], 'exceptions': only_exceptions, 'contextual': extensions['theory']}
        used = {p for theory in variants.values() for name in ('rules', 'exceptions', 'preferences')
                for r in theory.get(name, []) for p in r['conditions']}
        catalog['predicates'] = {p: catalog['predicates'][p] for p in sorted(used)}
        fold_dir = out_dir / 'checkpoints' / f'fold_{int(fold)}'
        nf_save(fold_dir, nf_compile(extensions['theory'], catalog), catalog,
                {'base': base['provenance'], 'contexts': extensions['provenance'],
                 'rejected_contexts': extensions['rejected'], 'candidates': extensions['candidates']},
                {'kind': 'physical_concepts_contextual_conflict_resolution', 'recipe': recipe})
        results = {}
        for name, theory in variants.items():
            graph = nf_compile(theory, catalog)
            results[name] = [nf_infer(graph, catalog, r, detail=False) for r in test]
            predictions[name].extend(EMOTIONS.index(r['decision']) if r['decision'] in EMOTIONS else -1 for r in results[name])
        ridge_model = nf_load(graph_root / 'subjects' / 'checkpoints' / f'fold_{int(fold)}')['perception']['ridge']
        prob = cf_ridge_probability(ridge_model, test)
        predictions['ridge'].extend(prob.argmax(1).tolist())
        target.extend(EMOTIONS.index(r['label']) for r in test)
        for j, row in enumerate(test):
            exported.append({'trial_id': nf_trial_id(row), 'participant': row['participant'], 'fold': int(fold),
                             'label': row['label'], 'ridge': EMOTIONS[prob[j].argmax()],
                             'ridge_confidence': float(prob[j].max()),
                             **{name: result[j]['decision'] for name, result in results.items()},
                             **{name + '_reason': result[j]['reason'] for name, result in results.items()}})
        info = {'fold': int(fold), 'discovery_subjects': sorted(outer_train - validation_ids),
                'validation_subjects': sorted(validation_ids), 'test_subjects': sorted(outer_test),
                'rules': len(base['theory']['rules']), 'base_exceptions': len(base['theory']['exceptions']),
                'base_preferences': len(base['theory']['preferences']),
                'new_exceptions': len(extensions['theory']['exceptions']) - len(base['theory']['exceptions']),
                'new_preferences': len(extensions['theory']['preferences']) - len(base['theory']['preferences']),
                'reasons': {name: dict(Counter(r['reason'] for r in result)) for name, result in results.items()},
                'seconds': time.monotonic() - start}
        reports.append(info)
        pd.DataFrame(exported).to_csv(out_dir / 'predictions_partial.tsv', sep='\t', index=False)
        (fold_dir / 'fold_report.json').write_text(json.dumps(info, indent=2))
        print(f'[CONFLICTS] pli {fold}: {info["rules"]} règles, +{info["new_exceptions"]} exceptions, '
              f'+{info["new_preferences"]} priorités ; {info["reasons"]}; {info["seconds"]:.1f}s', flush=True)
    y = np.asarray(target)
    pred = {name: np.asarray(value) for name, value in predictions.items()}
    metrics = {name: nf_metrics(y, value) for name, value in pred.items()}
    for name in ('base', 'exceptions', 'contextual'):
        matched = np.full(len(y), -1, int)
        for fold in set(r['fold'] for r in exported):
            ix = np.array([i for i, r in enumerate(exported) if r['fold'] == fold])
            count = int((pred[name][ix] >= 0).sum())
            rank = sorted(ix, key=lambda i: -exported[i]['ridge_confidence'])[:count]
            matched[rank] = pred['ridge'][rank]
        metrics[name]['ridge_at_equal_coverage'] = nf_metrics(y, matched)
    new = (pred['base'] < 0) & (pred['contextual'] >= 0)
    lost = (pred['base'] >= 0) & (pred['contextual'] < 0)
    report = {'status': 'COMPLETE_EXPLORATORY', 'metrics': metrics, 'folds': reports,
              'new_decisions': {'count': int(new.sum()), 'correct': int((pred['contextual'][new] == y[new]).sum()),
                                'wrong': int((pred['contextual'][new] != y[new]).sum()), 'lost_decisions': int(lost.sum())},
              'undecided': {name: sum(r[name + '_reason'] == 'unresolved_conflict' for r in exported)
                            for name in ('base', 'exceptions', 'contextual')},
              'independent_confirmation': 'NOT_RUN', 'claim': 'NO_SUPERIORITY_WITHOUT_ACCURACY_GAIN'}
    report['uncertainty'] = cf_uncertainty(exported)
    report['objective_met'] = bool(report['undecided']['contextual'] == 0 and
                                   metrics['contextual']['macro_f1_12'] > metrics['base']['macro_f1_12'])
    (out_dir / 'evaluation.json').write_text(json.dumps(report, indent=2))
    pd.DataFrame(exported).to_csv(out_dir / 'predictions.tsv', sep='\t', index=False)
    manifest['status'] = 'COMPLETE'
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('[CONFLICTS] Terminé :', out_dir / 'evaluation.json', flush=True)
    return report



def cf_uncertainty(records, replicates=1000, baselines=('base', 'ridge')):
    """Bootstrap apparié par participant, jamais par fenêtre EEG indépendante."""
    if not records or replicates < 1:
        raise ValueError('Observations et nombre positif de réplications requis')
    people = sorted({r['participant'] for r in records})
    indices = [np.array([i for i, r in enumerate(records) if r['participant'] == person]) for person in people]
    y = np.array([EMOTIONS.index(r['label']) for r in records])
    pred = {name: np.array([EMOTIONS.index(r[name]) if r[name] in EMOTIONS else -1 for r in records])
            for name in dict.fromkeys(('contextual', *baselines))}
    def metrics(ix):
        return {name: nf_metrics(y[ix], value[ix]) for name, value in pred.items()}
    whole = metrics(np.arange(len(records)))
    deltas = {name: [] for name in baselines}
    rng = np.random.default_rng(SEED)
    for _ in range(replicates):
        ix = np.concatenate([indices[j] for j in rng.integers(0, len(people), len(people))])
        m = metrics(ix)
        for name in deltas:
            deltas[name].append([m['contextual']['macro_f1_12'] - m[name]['macro_f1_12'],
                                 m['contextual']['coverage'] - m[name]['coverage']])
    comparisons = {}
    for name, values in deltas.items():
        ci = np.quantile(values, [.025, .975], axis=0)
        comparisons['contextual_minus_' + name] = {
            'macro_f1_delta': whole['contextual']['macro_f1_12'] - whole[name]['macro_f1_12'],
            'macro_f1_delta_ci95': ci[:, 0].tolist(),
            'coverage_delta': whole['contextual']['coverage'] - whole[name]['coverage'],
            'coverage_delta_ci95': ci[:, 1].tolist()}
    return {'resampling_unit': 'participant', 'participants': len(people), 'replicates': replicates,
            'seed': SEED, 'comparisons': comparisons, 'scope': 'EXPLORATORY_REUSE_OF_DEVELOPMENT_SUBJECTS'}



def cf_ranked_decide(theory, catalog, facts, probabilities, *, base_graph=None):
    """Ordonner les conflits avec une perception apprise, sans inventer d'observation.

    Les scores doivent provenir d'un modèle sans accès aux labels de ce sujet.
    Ce mode évalue une politique de décision ; sa preuve logique est relative à
    cet ordre statistique et n'établit pas une vérité émotionnelle indépendante.
    """
    prob = np.asarray(probabilities, float)
    if prob.shape != (12,) or not np.isfinite(prob).all() or (prob < 0).any() or not np.isclose(prob.sum(), 1.):
        raise ValueError('Douze probabilités finies positives de somme 1 requises')
    base = nf_infer(base_graph or nf_compile(theory, catalog), catalog, facts, detail=False)
    if base['reason'] not in ('unresolved_conflict', 'incompatible_conclusions'):
        return dict(base, policy='ORIGINAL_GRAPH_NO_REORDERING', instantiated_preferences=[])
    if any(x['target_kind'] == 'preference' for x in theory.get('exceptions', [])):
        raise ValueError('Ce mode ne remplace pas une préférence ciblée par une méta-exception')
    active = [r for r in theory['rules'] if nf_rule_mask(r, [facts], catalog)[0]]
    preferences = []
    for winner in active:
        for loser in active:
            wi, li = EMOTIONS.index(winner['conclusion']), EMOTIONS.index(loser['conclusion'])
            if wi != li and prob[wi] > prob[li]:
                preferences.append({'id': 'model_p_' + nf_hash([winner['id'], loser['id']])[:16],
                                    'conditions': [], 'winner': winner['id'], 'loser': loser['id']})
    # Préférences instanciées par essai : remplacer les préférences globales de
    # cette variante, conserver les règles et toutes leurs exceptions apprises.
    ordered = dict(theory, preferences=preferences)
    result = nf_infer(nf_compile(ordered, catalog), catalog, facts, detail=False)
    result.update(policy='MODEL_SCORE_ORDER_NOT_INDEPENDENT_PHYSIOLOGICAL_PROOF',
                  instantiated_preferences=preferences,
                  overridden_preferences=[x['id'] for x in theory.get('preferences', [])],
                  model_probabilities=dict(zip(EMOTIONS, prob.tolist())))
    return result


def cf_evaluate_ranked(feature_path, graph_root, conflicts_root, data_dir, out_dir):
    """Expérience séparée sur les mêmes prédictions hors sujet déjà sauvegardées."""
    rows, integrity = cf_read_cache(feature_path, data_dir)
    graph_root, conflicts_root, out_dir = map(Path, (graph_root, conflicts_root, out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(conflicts_root / 'predictions.tsv', sep='\t').to_dict('records')
    cf_validate_reference(graph_root, old)
    by_id = {nf_trial_id(r): r for r in rows}
    if len(old) != len(rows) or len({r['trial_id'] for r in old}) != len(old) or set(by_id) != {r['trial_id'] for r in old}:
        raise ValueError('Essais du profil contextuel et du cache incompatibles')
    audit = json.loads((conflicts_root / 'run_manifest.json').read_text())
    if audit['integrity']['features_sha256'] != integrity['features_sha256']:
        raise ValueError('Un autre cache a produit les graphes contextuels')
    records, counts = [], Counter()
    folds = json.loads((conflicts_root / 'evaluation.json').read_text())['folds']
    with (out_dir / 'reasoning.jsonl').open('w') as reasoning:
        for info in folds:
            fold = info['fold']
            test_records = [r for r in old if r['fold'] == fold]
            test = [by_id[r['trial_id']] for r in test_records]
            if not {r['participant'] for r in test} <= set(info['test_subjects']):
                raise ValueError('Participants test incompatibles avec la provenance du graphe')
            if {r['participant'] for r in test} & (set(info['discovery_subjects']) | set(info['validation_subjects'])):
                raise ValueError('Fuite de sujet avant ordonnancement')
            bundle = nf_load(conflicts_root / 'checkpoints' / f'fold_{fold}')
            graph, catalog = bundle['graph'], bundle['catalog']
            perception = nf_load(graph_root / 'subjects' / 'checkpoints' / f'fold_{fold}')['perception']['ridge']
            probability = cf_ridge_probability(perception, test)
            start = time.monotonic()
            for row, record, prob in zip(test, test_records, probability):
                result = cf_ranked_decide(graph['theory'], catalog, row, prob, base_graph=graph)
                counts[result['reason']] += 1
                reasoning.write(json.dumps({'trial_id': record['trial_id'], 'fold': fold,
                                            'baseline_contextual': record['contextual'], **result}) + '\n')
                records.append(dict(record, logical_contextual=record['contextual'], contextual=result['decision'],
                                    contextual_reason=result['reason'], policy=result['policy']))
            pd.DataFrame(records).to_csv(out_dir / 'predictions_partial.tsv', sep='\t', index=False)
            print(f'[ORDER] pli {fold}: {len(test)} essais, {time.monotonic()-start:.1f}s; {dict(counts)}', flush=True)
    y = np.array([EMOTIONS.index(r['label']) for r in records])
    metrics = {}
    for name in ('base', 'logical_contextual', 'contextual', 'ridge'):
        prediction = np.array([EMOTIONS.index(r[name]) if r[name] in EMOTIONS else -1 for r in records])
        metrics[name] = nf_metrics(y, prediction)
    previous = np.array([r['logical_contextual'] for r in records])
    new = np.array([r['contextual'] for r in records])
    labels = np.array([r['label'] for r in records])
    changed = (previous == 'ABSTAIN') & (new != 'ABSTAIN')
    report = {'status': 'COMPLETE_EXPLORATORY_POLICY_COMPARISON', 'metrics': metrics,
              'reason_counts': dict(counts), 'new_decisions': {'count': int(changed.sum()),
                'correct': int((new[changed] == labels[changed]).sum()), 'wrong': int((new[changed] != labels[changed]).sum())},
              'policy_warning': 'ORDRE_PROPOSE_PAR_LE_MODELE_APPRENDRE_NE_PROUVE_PAS_LEMOTION',
              'uncertainty': cf_uncertainty(records, baselines=('base', 'logical_contextual', 'ridge')),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'integrity': integrity, 'independent_confirmation': 'NOT_RUN'}
    pd.DataFrame(records).to_csv(out_dir / 'predictions.tsv', sep='\t', index=False)
    (out_dir / 'evaluation.json').write_text(json.dumps(report, indent=2))
    print('[ORDER] Résultat :', out_dir / 'evaluation.json', flush=True)
    return report



def cf_validate_reference(graph_root, records):
    """Lier le modèle de perception aux mêmes plis et participants extérieurs."""
    graph_root = Path(graph_root)
    reference = pd.read_csv(graph_root / 'subjects' / 'predictions.tsv', sep='\t').to_dict('records')
    def mapping(rows):
        keys = [r['trial_id'] for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError('Essais dupliqués dans les plis de référence')
        return {r['trial_id']: (r['participant'], r['fold']) for r in rows}
    if mapping(reference) != mapping(records):
        raise ValueError('Les plis du modèle ridge ne correspondent pas aux graphes contextuels')
    folds = json.loads((graph_root / 'subjects' / 'evaluation.json').read_text())['folds']
    by_fold = {f['fold']: f for f in folds}
    for fold in {r['fold'] for r in records}:
        people = {r['participant'] for r in records if r['fold'] == fold}
        if fold not in by_fold or people != set(by_fold[fold]['test_subjects']):
            raise ValueError('Participants test incompatibles avec les plis du modèle ridge')
        if people & set(by_fold[fold]['train_subjects']):
            raise ValueError('Fuite de sujet dans le modèle ridge de référence')
    return by_fold


# ---------------------------------------------------------------------------
# Rétropropagation des effets d'exception/priorité sur les graphes Emotion12.
# PyTorch est importé seulement dans le profil dédié, jamais au chargement.
# ---------------------------------------------------------------------------
def bp_observations(catalog, rows):
    """Perception figée : valeurs des prédicats physiques, NaN jamais affirmé."""
    _, masks = nf_masks(catalog, rows)
    return masks.T.astype(np.float64)


def bp_graph_model(graph, catalog, trainable_effects, *, steps=24, damping=.5, conflict_weight=.9):
    import torch
    nf_verify(graph, catalog)
    if graph['catalog_sha256'] != nf_hash(catalog):
        raise ValueError('Catalogue incompatible avec le graphe')
    if steps < 1 or not 0 < damping <= 1 or not 0 < conflict_weight <= 1:
        raise ValueError('Paramètres de relaxation invalides')
    effects = set('effect:' + r['id'] for kind in ('preferences', 'exceptions') for r in graph['theory'].get(kind, []))
    if len(set(trainable_effects)) != len(trainable_effects) or not set(trainable_effects) <= effects:
        raise ValueError('Seuls les effets des exceptions/priorités peuvent être appris')
    premises = sorted(catalog['predicates'])
    classes = [graph['candidates'][c] for c in EMOTIONS]
    relation_ids = [r['id'] for r in graph['relations']]
    reserved = set(premises + classes + relation_ids)
    hidden = sorted(n['id'] for n in graph['nodes'] if n['id'] not in reserved)
    node_ids = premises + hidden + classes + relation_ids
    index = {n: i for i, n in enumerate(node_ids)}
    config = {'version': 1, 'graph_sha256': nf_hash(graph), 'catalog_sha256': nf_hash(catalog),
              'steps': int(steps), 'damping': float(damping), 'conflict_weight': float(conflict_weight),
              'trainable_effects': list(trainable_effects), 'class_order': list(EMOTIONS),
              'semantics': 'FINITE_UNROLLED_CONTINUOUS_RELAXATION_NOT_BOOLEAN_CERTIFICATE'}

    class ExpertGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.node_ids, self.index, self.premises = node_ids, index, premises
            self.config = config
            self.steps, self.damping = steps, damping
            self.register_buffer('source', torch.tensor([index[r['source']] for r in graph['relations']], dtype=torch.long))
            self.register_buffer('target', torch.tensor([index[r['target']] for r in graph['relations']], dtype=torch.long))
            self.register_buffer('relation', torch.tensor([index[r['id']] for r in graph['relations']], dtype=torch.long))
            self.register_buffer('classes', torch.tensor([index[c] for c in classes], dtype=torch.long))
            self.register_buffer('train_index', torch.tensor([relation_ids.index(n) for n in trainable_effects], dtype=torch.long))
            self.register_buffer('fixed_weights', torch.tensor([
                conflict_weight if n.startswith('conflict:') else 1. for n in relation_ids], dtype=torch.float64))
            initial = np.array([.1 if n.startswith('effect:cf_') else .95 for n in trainable_effects])
            self.meta_logits = torch.nn.Parameter(torch.tensor(np.log(initial / (1 - initial)), dtype=torch.float64))

        def weights(self):
            return self.fixed_weights.scatter(0, self.train_index, torch.sigmoid(self.meta_logits))

        def states(self, observations):
            if observations.ndim != 2 or observations.shape[1] != len(premises):
                raise ValueError('Observations incompatibles avec les prémisses du graphe')
            if not torch.isfinite(observations).all() or ((observations < 0) | (observations > 1)).any():
                raise ValueError('Valeurs de prémisses hors de [0,1]')
            batch, N, Pn = len(observations), len(node_ids), len(premises)
            zeros = torch.zeros((batch, N - Pn), dtype=observations.dtype, device=observations.device)
            I = torch.cat((observations, zeros), 1)
            O = torch.cat((1 - observations, zeros), 1)
            w = self.weights()[None]
            target = self.target[None].expand(batch, -1)
            for _ in range(self.steps):
                effect = w * I[:, self.source] * I[:, self.relation]
                Os, Or = O[:, self.source], O[:, self.relation]
                disabled = (1 - w) + w * (Os + Or - Os * Or)
                ones = torch.ones_like(I)
                A = ones.scatter_reduce(1, target, disabled, reduce='prod', include_self=True)
                # 1-prod(1-e) perd les supports <epsilon machine. log1p/expm1
                # les préservent ; isoler e=1 évite les gradients NaN de log(0).
                saturated = effect >= 1
                safe_effect = torch.where(saturated, torch.zeros_like(effect), effect)
                log_survival = torch.zeros_like(I).scatter_add(1, target, torch.log1p(-safe_effect))
                certain = torch.zeros_like(I).scatter_add(1, target, saturated.to(I.dtype)) > 0
                R = torch.where(certain, ones, -torch.expm1(log_survival))
                I = torch.cat((observations, I[:, Pn:] + self.damping * (A[:, Pn:] - I[:, Pn:])), 1)
                O = torch.cat((1 - observations, O[:, Pn:] + self.damping * (R[:, Pn:] - O[:, Pn:])), 1)
            return I, O

        def forward(self, observations):
            I, O = self.states(observations)
            # Log-scores évitent de normaliser directement des produits minuscules.
            return torch.log(I[:, self.classes].clamp_min(1e-100)) + torch.log((1 - O[:, self.classes]).clamp_min(1e-100))

        def export(self):
            return dict(self.config, meta_logits=self.meta_logits.detach().cpu().tolist())

        def load_export(self, value):
            if any(value.get(k) != v for k, v in self.config.items()):
                raise ValueError('Poids incompatibles avec le graphe ou sa relaxation')
            values = np.asarray(value['meta_logits'], float)
            if values.shape != (len(trainable_effects),) or not np.isfinite(values).all():
                raise ValueError('Poids de méta-effets invalides')
            with torch.no_grad():
                self.meta_logits.copy_(torch.tensor(values, dtype=torch.float64))
    return ExpertGraph()


def bp_harden(graph, catalog, payload, threshold=.5):
    """Recompiler un graphe booléen distinct ; aucune fidélité supposée au réseau."""
    if payload.get('graph_sha256') != nf_hash(graph) or payload.get('catalog_sha256') != nf_hash(catalog):
        raise ValueError('Poids incompatibles avec le graphe/catalogue')
    if not 0 < threshold < 1:
        raise ValueError('Seuil de discrétisation hors de ]0,1[')
    effect_ids = payload['trainable_effects']; logits = np.asarray(payload['meta_logits'], float)
    allowed = {'effect:' + r['id'] for name in ('exceptions', 'preferences') for r in graph['theory'].get(name, [])}
    if len(set(effect_ids)) != len(effect_ids) or not set(effect_ids) <= allowed or logits.shape != (len(effect_ids),) or not np.isfinite(logits).all():
        raise ValueError('Effets appris invalides')
    disabled = {name.removeprefix('effect:') for name, w in zip(effect_ids, nn_sigmoid(logits)) if w < threshold}
    theory = dict(graph['theory'])
    theory['preferences'] = [r for r in theory.get('preferences', []) if r['id'] not in disabled]
    exceptions = [r for r in theory.get('exceptions', []) if r['id'] not in disabled]
    while True:
        targets = {'rule': {r['id'] for r in theory['rules']},
                   'preference': {r['id'] for r in theory['preferences']},
                   'exception': {r['id'] for r in exceptions}}
        kept = [r for r in exceptions if r['target'] in targets[r['target_kind']]]
        if len(kept) == len(exceptions):
            break
        exceptions = kept
    theory['exceptions'] = exceptions
    result = nf_compile(theory, catalog)
    result['hardening'] = {'threshold': threshold, 'source_graph_sha256': nf_hash(graph),
                           'agreement_with_continuous_model': 'MUST_BE_MEASURED'}
    return result



def bp_candidate_graph(bundle, discovery, max_exceptions=16, max_preferences=32):
    """Topologie fixée depuis les seuls scores discovery archivés, avant fit."""
    import copy
    theory = copy.deepcopy(bundle['graph']['theory'])
    for kind in ('exceptions', 'preferences'):
        theory[kind] = [r for r in theory.get(kind, []) if not r['id'].startswith('cf_')]
    features = sorted(set(nf_features(discovery)) | set(bundle['catalog']['features']))
    catalog = nf_catalog(discovery, features)
    catalog['predicates'].update(copy.deepcopy(bundle['catalog']['predicates']))
    source = bundle['provenance']['candidates']
    by_id = {r['id']: r for r in source}
    def score(r):
        return (r['discovery_precision'] - r['discovery_baseline']) * np.sqrt(r['discovery_support'])
    selected = {}
    for item in sorted((r for r in source if r['kind'] == 'exception'), key=lambda r: (-score(r), r['id'])):
        chain, cursor, visited = [], item, set()
        while cursor is not None and cursor['id'] not in selected:
            if cursor['id'] in visited:
                raise ValueError('Cycle dans les candidats d’exception')
            visited.add(cursor['id']); chain.append(cursor)
            cursor = by_id.get(cursor['target']) if cursor['target_kind'] == 'exception' else None
        if len(selected) + len(chain) <= max_exceptions:
            selected.update((r['id'], r) for r in reversed(chain))
    exceptions = [{k: r[k] for k in ('id', 'conditions', 'target_kind', 'target')} for r in selected.values()]
    preferences = [{k: r[k] for k in ('id', 'conditions', 'winner', 'loser')}
                   for r in sorted((r for r in source if r['kind'] == 'preference'),
                                   key=lambda r: (-score(r), r['id']))[:max_preferences]]
    full = dict(theory, exceptions=theory['exceptions'] + exceptions,
                preferences=theory['preferences'] + preferences)
    used = {p for kind in ('rules', 'exceptions', 'preferences') for r in full.get(kind, []) for p in r['conditions']}
    catalog['predicates'] = {k: catalog['predicates'][k] for k in sorted(used)}
    graph, base = nf_compile(full, catalog), nf_compile(theory, catalog)
    effects = sorted('effect:' + r['id'] for kind in ('exceptions', 'preferences') for r in full[kind])
    return {'graph': graph, 'base_graph': base, 'catalog': catalog, 'trainable_effects': effects,
            'selection': {'new_exception_ids': list(selected), 'new_preference_ids': [r['id'] for r in preferences],
                          'criterion': 'discovery_gain_times_sqrt_support_only',
                          'validation_used_for_topology': False}}


def bp_predict(model, observations, batch_size=32):
    import torch
    probabilities = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(observations), batch_size):
            x = torch.tensor(observations[start:start + batch_size], dtype=torch.float64)
            probabilities.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.empty((0, 12))


def bp_train(model, discovery_x, discovery_y, validation_x, validation_y, *, seed=SEED,
             epochs=12, budget_s=90., batch_size=16):
    import copy
    import torch
    start = time.monotonic()
    y = torch.tensor(discovery_y, dtype=torch.long)
    count = np.bincount(discovery_y, minlength=12)
    class_weights = 1 / np.maximum(count, 1)
    class_weights /= class_weights.mean()
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float64))
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    rng = np.random.default_rng(seed)
    def validation():
        prob = bp_predict(model, validation_x)
        nll = float(-np.log(np.maximum(prob[np.arange(len(validation_y)), validation_y], 1e-100)).mean())
        f1 = nf_metrics(np.asarray(validation_y), prob.argmax(1))['macro_f1_12']
        return (f1, -nll), {'validation_macro_f1': f1, 'validation_nll': nll}
    best, info = validation()
    state = copy.deepcopy(model.export())
    history = [dict(epoch=0, **info)]
    best_epoch, stalled, completed = 0, 0, 0
    budget_stop = False
    for epoch in range(1, epochs + 1):
        model.train()
        losses, norms = [], []
        for indices in np.array_split(rng.permutation(len(discovery_x)), max(1, int(np.ceil(len(discovery_x) / batch_size)))):
            if time.monotonic() - start > budget_s:
                budget_stop = True
                break
            x = torch.tensor(discovery_x[indices], dtype=torch.float64)
            opt.zero_grad()
            loss = criterion(model(x), y[indices]) + .001 * torch.sigmoid(model.meta_logits).mean()
            loss.backward()
            if not torch.isfinite(loss) or model.meta_logits.grad is None or not torch.isfinite(model.meta_logits.grad).all():
                raise RuntimeError('Perte ou gradient de méta-effet non fini')
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            losses.append(float(loss.detach())); norms.append(float(norm))
        if not losses:
            break
        key, info = validation()
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)),
                            max_gradient_norm=float(max(norms)), partial_epoch=budget_stop, **info))
        if key > best:
            best, state, best_epoch, stalled = key, copy.deepcopy(model.export()), epoch, 0
        else:
            stalled += 1
        completed = epoch
        print(f'[BACKPROP] époque {epoch}: train={np.mean(losses):.4f}, '
              f'val F1={info["validation_macro_f1"]:.4f}, meilleur={best_epoch}', flush=True)
        if stalled >= 3 or budget_stop:
            break
    model.load_export(state)
    return {'history': history, 'best_epoch': best_epoch, 'completed_epochs': completed,
            'budget_stop': budget_stop, 'seconds': time.monotonic() - start,
            'objective': 'class_balanced_cross_entropy_plus_0.001_mean_gate',
            'checkpoint_selection': 'validation_macro_F1_then_NLL_includes_epoch0',
            'class_counts': count.tolist()}


def bp_evaluate(feature_path, graph_root, conflicts_root, data_dir, out_dir, *, epochs=12, budget_s=90.):
    import torch
    if epochs < 1 or not np.isfinite(budget_s) or budget_s <= 0:
        raise ValueError('Nombre d’époques et budget d’entraînement positifs requis')
    torch.set_num_threads(4)
    rows, integrity = cf_read_cache(feature_path, data_dir)
    graph_root, conflicts_root, out_dir = map(Path, (graph_root, conflicts_root, out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(conflicts_root / 'predictions.tsv', sep='\t').to_dict('records')
    cf_validate_reference(graph_root, previous)
    by_id = {nf_trial_id(r): r for r in rows}
    if set(by_id) != {r['trial_id'] for r in previous} or len(previous) != len(rows):
        raise ValueError('Essais de référence incompatibles avec le cache')
    prior = json.loads((conflicts_root / 'run_manifest.json').read_text())
    if prior['integrity']['features_sha256'] != integrity['features_sha256']:
        raise ValueError('Cache différent de celui des graphes source')
    folds = json.loads((conflicts_root / 'evaluation.json').read_text())['folds']
    manifest = {'status': 'RUNNING', 'integrity': integrity, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'frozen': ['physical_predicates', 'base_rules', 'structural_relations'],
                'trained': 'only_exception_and_preference_effect_weights', 'epochs_max': epochs,
                'budget_seconds_per_fold': budget_s, 'torch': torch.__version__,
                'protocol': 'four_saved_outer_folds_with_disjoint_discovery_validation',
                'independent_confirmation': False, 'claim': 'EXPLORATORY_NO_PERFECTION_GUARANTEE'}
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    records, fold_reports, frozen_probabilities, learned_probabilities = [], [], [], []
    for info in folds:
        fold, start = info['fold'], time.monotonic()
        ds, vs, ts = (set(info[k]) for k in ('discovery_subjects', 'validation_subjects', 'test_subjects'))
        if ds & vs or ds & ts or vs & ts:
            raise ValueError('Sujets discovery/validation/test non disjoints')
        discovery = [r for r in rows if r['participant'] in ds]
        validation = [r for r in rows if r['participant'] in vs]
        reference = [r for r in previous if r['fold'] == fold]
        test = [by_id[r['trial_id']] for r in reference]
        if {r['participant'] for r in test} != ts:
            raise ValueError('Les participants du pli test ne correspondent pas au manifeste')
        bundle = nf_load(conflicts_root / 'checkpoints' / f'fold_{fold}')
        candidates = bp_candidate_graph(bundle, discovery)
        graph, cat, effects = (candidates[k] for k in ('graph', 'catalog', 'trainable_effects'))
        if not effects:
            raise ValueError('Aucun effet candidat à entraîner dans ce pli')
        model = bp_graph_model(graph, cat, effects)
        xd, xv, xt = (bp_observations(cat, group) for group in (discovery, validation, test))
        yd, yv = (np.array([EMOTIONS.index(r['label']) for r in group]) for group in (discovery, validation))
        print(f'[BACKPROP] pli {fold}: {len(graph["nodes"])} nœuds, {len(effects)} poids, '
              f'{len(discovery)} train/{len(validation)} validation/{len(test)} test', flush=True)
        initial = model.export()
        frozen = bp_predict(model, xt)
        fitted = bp_train(model, xd, yd, xv, yv, seed=SEED + fold, epochs=epochs, budget_s=budget_s)
        learned = bp_predict(model, xt)
        payload = model.export()
        frozen_probabilities.append(frozen)
        learned_probabilities.append(learned)
        hard = bp_harden(graph, cat, payload)
        hard_decisions = [nf_infer(hard, cat, r, detail=False)['decision'] for r in test]
        base_decisions = [nf_infer(candidates['base_graph'], cat, r, detail=False)['decision'] for r in test]
        learned_prediction = learned.argmax(1)
        fold_dir = out_dir / 'checkpoints' / f'fold_{fold}'
        nf_save(fold_dir, graph, cat,
                {'candidate_selection': candidates['selection'], 'discovery_subjects': sorted(ds),
                 'validation_subjects': sorted(vs), 'test_subjects': sorted(ts)},
                {'kind': 'FROZEN_PHYSICAL_CONCEPTS_CONTINUOUS_META_EFFECTS', 'model': payload})
        nf_save(fold_dir / 'hardened', hard, cat, {'hardening': hard['hardening']},
                {'kind': 'BOOLEAN_REPLAY_NOT_AUTOMATICALLY_EQUIVALENT_TO_CONTINUOUS_MODEL'})
        (fold_dir / 'initial_weights.json').write_text(json.dumps(initial, indent=2))
        (fold_dir / 'training.json').write_text(json.dumps(fitted, indent=2))
        for i, (row, old) in enumerate(zip(test, reference)):
            true_rule_available = any(r['conclusion'] == row['label'] and
                                      nf_rule_mask(r, [row], cat)[0] for r in graph['theory']['rules'])
            records.append({'trial_id': old['trial_id'], 'participant': row['participant'], 'fold': fold,
                            'label': row['label'], 'base': base_decisions[i], 'frozen': EMOTIONS[frozen[i].argmax()],
                            'backprop': EMOTIONS[learned_prediction[i]], 'hardened': hard_decisions[i],
                            'ridge': old['ridge'], 'backprop_confidence': float(learned[i].max()),
                            'frozen_confidence': float(frozen[i].max()),
                            'diagnostic_true_class_has_applicable_rule': bool(true_rule_available)})
        with torch.no_grad():
            probe = torch.tensor(xt[:8], dtype=torch.float64)
            I, O = model.states(probe)
            longer = bp_graph_model(graph, cat, effects, steps=model.steps + 1)
            shifted = dict(payload, steps=model.steps + 1)
            longer.load_export(shifted)
            I2, O2 = longer.states(probe)
            residual = max(float((I2 - I).abs().max()), float((O2 - O).abs().max()))
        report = {'fold': fold, **fitted, 'learnable_effects': len(effects),
                  'candidate_selection': candidates['selection'], 'iteration_residual_probe': residual,
                  'fixed_point_proved': False, 'seconds_total': time.monotonic() - start,
                  'discovery_subjects': sorted(ds), 'validation_subjects': sorted(vs), 'test_subjects': sorted(ts),
                  'gradient_nonzero_observed': any(e.get('max_gradient_norm', 0) > 0 for e in fitted['history']),
                  'hard_soft_agreement': float(np.mean([v == EMOTIONS[q] for v, q in zip(hard_decisions, learned_prediction)]))}
        fold_reports.append(report)
        (fold_dir / 'fold_report.json').write_text(json.dumps(report, indent=2))
        pd.DataFrame(records).to_csv(out_dir / 'predictions_partial.tsv', sep='\t', index=False)
        print(f'[BACKPROP] pli {fold} terminé, {report["seconds_total"]:.1f}s ; '
              f'checkpoint {fitted["best_epoch"]}, fidélité booléenne {report["hard_soft_agreement"]:.3f}', flush=True)
    y = np.array([EMOTIONS.index(r['label']) for r in records])
    metrics = {}
    for name in ('base', 'frozen', 'backprop', 'hardened', 'ridge'):
        pred = np.array([EMOTIONS.index(r[name]) if r[name] in EMOTIONS else -1 for r in records])
        metrics[name] = nf_metrics(y, pred)
    interval_records = [dict(r, contextual=r['backprop']) for r in records]
    uncertainty = cf_uncertainty(interval_records, baselines=('base', 'frozen', 'hardened', 'ridge'))
    frozen_probability = np.concatenate(frozen_probabilities)
    learned_probability = np.concatenate(learned_probabilities)
    probability_table = {'trial_id': [r['trial_id'] for r in records]}
    for name, values in (('frozen', frozen_probability), ('backprop', learned_probability)):
        for j, emotion in enumerate(EMOTIONS):
            probability_table[name + '__' + emotion] = values[:, j]
    pd.DataFrame(probability_table).to_csv(out_dir / 'probabilities.tsv', sep='\t', index=False)
    result = {'status': 'COMPLETE_EXPLORATORY', 'metrics': metrics, 'folds': fold_reports,
              'probabilistic_metrics': {'frozen': bp_probabilistic_metrics(frozen_probability, y),
                                        'backprop': bp_probabilistic_metrics(learned_probability, y)},
              'uncertainty': uncertainty, 'independent_confirmation': 'NOT_RUN',
              'true_class_rule_coverage_diagnostic': float(np.mean([
                  r['diagnostic_true_class_has_applicable_rule'] for r in records])),
              'hardening_warning': 'BOOLEAN_CERTIFICATES_DO_NOT_TRANSFER_TO_CONTINUOUS_MODEL',
              'interpretation': 'Accuracy and coverage reported separately; no perfect accuracy claim.'}
    (out_dir / 'evaluation.json').write_text(json.dumps(result, indent=2))
    pd.DataFrame(records).to_csv(out_dir / 'predictions.tsv', sep='\t', index=False)
    manifest['status'] = 'COMPLETE'
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('[BACKPROP] Résultat :', out_dir / 'evaluation.json', flush=True)
    return result



def bp_probabilistic_metrics(probability, target):
    probability, target = np.asarray(probability, float), np.asarray(target, int)
    if (probability.shape != (len(target), 12) or not len(target) or
            not np.isfinite(probability).all() or (probability < 0).any() or
            not np.allclose(probability.sum(1), 1.) or ((target < 0) | (target >= 12)).any()):
        raise ValueError('Probabilités/cibles Emotion12 invalides')
    confidence = probability.max(1)
    correct = probability.argmax(1) == target
    bin_ids = np.minimum((confidence * 10).astype(int), 9)
    bins, ece = [], 0.
    for b in range(10):
        mask = bin_ids == b
        if mask.any():
            acc, conf = float(correct[mask].mean()), float(confidence[mask].mean())
            ece += float(mask.mean()) * abs(acc - conf)
            bins.append({'bin': b, 'count': int(mask.sum()), 'accuracy': acc, 'confidence': conf})
    zero_guard = np.nextafter(0., 1.)
    return {'nll': float(-np.log(np.maximum(probability[np.arange(len(target)), target], zero_guard)).mean()),
            'nll_zero_probability_guard': float(zero_guard),
            'brier': float(((probability - np.eye(12)[target]) ** 2).sum(1).mean()),
            'ece_10_bins': ece, 'mean_max_probability': float(confidence.mean()),
            'calibration_bins': bins}


# ---------------------------------------------------------------------------
# Cohorte élargie : cache PREPROCESSED historique, identité des variables préservée.
# ---------------------------------------------------------------------------
CACHED_SIGNAL_FEATURES = tuple(dict.fromkeys(
    [f'eeg_{b}_{r}' for b in BANDS for r in REGIONS] +
    [f'eeg_{b}_relative' for b in BANDS] + ['eeg_alpha_asymmetry'] + PHYSIO_FEATURES +
    ['eeg_alpha_asymmetry_pairs', 'eeg_theta_beta_frontal', 'eeg_beta_alpha_posterior',
     'ecg_rmssd', 'gsr_phasic_us_s'] +
    [f + '_late' for f in PHYSIO_FEATURES + ['ecg_rmssd', 'gsr_phasic_us_s']]))


def cohort_merge_frames(frames, annotations):
    keys = ['participant', 'day', 'marker', 'video']
    source = pd.concat(frames, ignore_index=True)
    required = {'participant', 'recording', 'marker', 'video'}
    if not required <= set(source):
        raise ValueError('Métadonnées de source manquantes')
    source['participant'] = source.participant.astype(str).str.strip()
    source['day'] = source.recording.astype(str).str.extract(r'day[-_](\d+)')[0]
    if source.day.isna().any():
        raise ValueError('Jour absent du nom des enregistrements')
    source['day'] = source.day.map(normal_day)
    source['video'] = source.video.astype(str).str.strip().str.lower().str.split('/').str[-1]
    source['marker'] = pd.to_numeric(source.marker, errors='coerce')
    if not np.isfinite(source.marker).all() or not (source.marker == np.floor(source.marker)).all():
        raise ValueError('Marqueur absent ou non entier')
    source['marker'] = source.marker.astype(int)
    signals = [f for f in CACHED_SIGNAL_FEATURES if f in source]
    quality = [f for f in QUALITY_FEATURES if f in source]
    physical = signals + quality
    selected = source[keys + ['recording'] + physical].copy()
    before = len(selected)
    selected = selected.drop_duplicates()
    if selected.duplicated(keys, keep=False).any():
        raise ValueError('Essais source dupliqués avec des caractéristiques incompatibles')
    labels = annotations.copy()
    labels['label'] = labels.final_emotion_label.astype(str).str.strip().str.lower()
    labels = labels[labels.label.isin(EMOTIONS) & labels.start_marker.notna()].copy()
    labels['participant'] = labels.participant_id.astype(str).str.strip()
    labels['day'] = labels.day.map(normal_day)
    labels['video'] = labels.video.astype(str).str.strip().str.lower().str.split('/').str[-1]
    labels['marker'] = pd.to_numeric(labels.start_marker, errors='coerce')
    ambiguous = labels.duplicated(keys, keep=False)
    ambiguous_keys = labels.loc[ambiguous, keys].drop_duplicates()
    labels = labels.loc[~ambiguous, keys + ['label']]
    ambiguous_source = selected.merge(ambiguous_keys, on=keys, how='inner')
    merged = selected.merge(labels, on=keys, how='inner', validate='one_to_one')
    merged = merged.rename(columns={**{f: 'cached__' + f for f in signals},
                                     **{f: 'quality__' + f for f in quality}})
    if len(merged):
        merged = merged.sort_values(keys, kind='stable').reset_index(drop=True)
    return merged, {'source_rows': before, 'identical_duplicates_removed': before - len(selected),
                    'ambiguous_annotation_rows': len(ambiguous_source), 'matched_rows': len(merged),
                    'unmatched_rows': len(selected) - len(merged),
                    'signal_features': ['cached__' + f for f in signals],
                    'quality_features': ['quality__' + f for f in quality],
                    'label_source': 'final_emotion_label_exact_trial_join',
                    'old_binary_labels_and_ratings_not_predictors': True}


def cohort_subject_folds(rows):
    people = sorted({r['participant'] for r in rows})
    if len(people) < 12:
        raise ValueError('Au moins douze participants nécessaires aux quatre plis')
    shuffled = np.random.default_rng(SEED).permutation(people)
    result = []
    for fold, chunk in enumerate(np.array_split(shuffled, 4)):
        test = set(chunk); train = set(people) - test
        inner = np.random.default_rng(SEED + fold).permutation(sorted(train))
        validation = set(inner[:max(2, int(round(len(inner) / 3)))])
        result.append({'fold': fold, 'train_subjects': sorted(train), 'test_subjects': sorted(test),
                       'discovery_subjects': sorted(train - validation), 'validation_subjects': sorted(validation)})
    return result


def cohort_ridge_fit(rows, features, alpha=128.):
    x = feature_matrix(rows, features)
    target = np.array([EMOTIONS.index(r['label']) for r in rows])
    median = np.array([np.median(x[np.isfinite(x[:, j]), j]) if np.isfinite(x[:, j]).any() else 0.
                       for j in range(len(features))])
    x = np.where(np.isfinite(x), x, median)
    mean, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1.
    z = np.column_stack([np.ones(len(x)), np.clip((x - mean) / sd, -5, 5)])
    counts = np.bincount(target, minlength=12)
    weight = 1. / np.maximum(counts[target], 1); weight /= weight.mean()
    gram = z.T @ (z * weight[:, None]) + np.diag([0.] + [float(alpha)] * len(features))
    beta = np.linalg.solve(gram, z.T @ (np.eye(12)[target] * weight[:, None]))
    return {'kind': 'balanced_ridge_cached_physical_features', 'features': features,
            'median': median.tolist(), 'mean': mean.tolist(), 'sd': sd.tolist(), 'beta': beta.tolist(),
            'counts': counts.tolist(), 'class_order': list(EMOTIONS), 'temperature': 1., 'alpha': float(alpha),
            'normalization_scope': 'training_subjects_only'}


def cohort_prepare(data_dir, out_dir, audit_path=Path('out/habs_cohort_audit/summary.json')):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = json.loads(Path(audit_path).read_text())
    frames, sources = [], []
    for item in audit['sources']:
        path = Path(item['path'])
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        if before != item['sha256']:
            raise ValueError('Cache source modifié depuis son inventaire : ' + str(path))
        frame = pd.read_csv(path, sep='\t', low_memory=False)
        if hashlib.sha256(path.read_bytes()).hexdigest() != before:
            raise ValueError('Cache modifié pendant sa lecture')
        frames.append(frame); sources.append(dict(item))
    labels_path = next((data_dir / n for n in ('labels_train.csv', 'labels.csv') if (data_dir / n).is_file()), None)
    if labels_path is None:
        raise ValueError('Annotations HABS absentes')
    labels_hash = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    annotations = pd.read_csv(labels_path, low_memory=False)
    merged, join_audit = cohort_merge_frames(frames, annotations)
    if hashlib.sha256(labels_path.read_bytes()).hexdigest() != labels_hash:
        raise ValueError('Annotations modifiées pendant leur lecture')
    if (len(merged) != audit['matched_emotion12_trials'] or
            merged.participant.nunique() != audit['matched_emotion12_participant_ids']):
        raise ValueError('La cohorte harmonisée diffère de l’inventaire approuvé')
    extraction = out_dir / 'extraction'; extraction.mkdir(exist_ok=True)
    feature_path = extraction / 'features.tsv'
    merged.to_csv(feature_path, sep='\t', index=False)
    metadata = {'extraction_version': 1, 'extractor': 'habs_cached_table_physical_v1', 'sources': sources,
                'features_sha256': hashlib.sha256(feature_path.read_bytes()).hexdigest(),
                'labels_sha256': labels_hash, 'join_audit': join_audit,
                'raw_integrity': 'HISTORICAL_FEATURE_SNAPSHOTS_RAW_BDF_NOT_RECHECKED'}
    (extraction / 'extraction.json').write_text(json.dumps(metadata, indent=2))
    rows, integrity = cf_read_cache(feature_path, data_dir)
    folds = cohort_subject_folds(rows)
    (out_dir / 'cohort_manifest.json').write_text(json.dumps({'participants': int(merged.participant.nunique()),
        'rows': len(rows), 'sources': sources, 'join_audit': join_audit, 'folds': folds,
        'integrity': integrity, 'scope': 'EXPLORATORY_NOT_BLIND_CONFIRMATION'}, indent=2))
    print(f'[COHORT304] cache vérifié : {len(rows)} essais, {merged.participant.nunique()} participants, '
          f'{len(join_audit["signal_features"])} caractéristiques de signal', flush=True)
    reference_root = out_dir / 'reference'
    reference_dir = reference_root / 'subjects'; reference_dir.mkdir(parents=True, exist_ok=True)
    predictions, fold_reports = [], []
    features = join_audit['signal_features']
    for fold in folds:
        index = fold['fold']
        discovery = [r for r in rows if r['participant'] in set(fold['discovery_subjects'])]
        validation = [r for r in rows if r['participant'] in set(fold['validation_subjects'])]
        train = [r for r in rows if r['participant'] in set(fold['train_subjects'])]
        test = [r for r in rows if r['participant'] in set(fold['test_subjects'])]
        yv = np.array([EMOTIONS.index(r['label']) for r in validation])
        selected, best = None, -1.
        for alpha in (8., 32., 128., 512.):
            inner = cohort_ridge_fit(discovery, features, alpha)
            prob = cf_ridge_probability(inner, validation)
            score = nf_metrics(yv, prob.argmax(1))['macro_f1_12']
            if score > best:
                selected, best = alpha, score
        model = cohort_ridge_fit(train, features, selected)
        prob = cf_ridge_probability(model, test)
        # Bundle de référence : graphe vide explicitement marqué, modèle seul.
        cat = {'schema_version': 1, 'features': features, 'predicates': {}}
        graph = nf_compile({'status': 'REFERENCE_MODEL_ONLY_NO_RULES', 'rules': [], 'exceptions': [], 'preferences': []}, cat)
        nf_save(reference_dir / 'checkpoints' / f'fold_{index}', graph, cat,
                {'train_subjects': fold['train_subjects'], 'test_subjects': fold['test_subjects']},
                {'kind': 'cached_physical_baseline', 'ridge': model})
        for row, probability in zip(test, prob):
            predictions.append({'trial_id': nf_trial_id(row), 'participant': row['participant'], 'fold': index,
                                'label': row['label'], 'ridge': EMOTIONS[probability.argmax()],
                                'ridge_confidence': float(probability.max())})
        fold_reports.append(dict(fold, alpha=selected, validation_macro_f1=best))
        print(f'[COHORT304] référence pli {index} : {len(train)} essais train/{len(test)} test, alpha={selected}', flush=True)
    pd.DataFrame(predictions).to_csv(reference_dir / 'predictions.tsv', sep='\t', index=False)
    baseline = nf_metrics(np.array([EMOTIONS.index(r['label']) for r in predictions]),
                          np.array([EMOTIONS.index(r['ridge']) for r in predictions]))
    (reference_dir / 'evaluation.json').write_text(json.dumps({'folds': fold_reports,
        'metrics': {'ridge': baseline}, 'class_order': list(EMOTIONS), 'claim': 'EXPLORATORY'}, indent=2))
    cf_validate_reference(reference_root, predictions)
    return feature_path, reference_root


def cohort_run(data_dir, out_dir, *, epochs=12, budget_s=900.):
    if epochs < 1 or not np.isfinite(budget_s) or budget_s <= 0:
        raise ValueError('Nombre d’époques et budget cohorte positifs requis')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'pipeline_status.json').exists():
        raise ValueError('Dossier de lancement déjà utilisé ; choisir un nouveau --out pour préserver les résultats')
    status = {'status': 'RUNNING', 'stage': 'prepare', 'started': time.time(),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'epochs_max': epochs, 'backprop_seconds_per_fold': budget_s}
    def save(stage):
        status['stage'] = stage
        (out_dir / 'pipeline_status.json').write_text(json.dumps(status, indent=2))
    save('prepare')
    try:
        feature_path, reference = cohort_prepare(data_dir, out_dir)
        save('learn_rules_and_contexts')
        cf_evaluate(feature_path, reference, data_dir, out_dir / 'conflicts')
        save('backprop')
        bp_evaluate(feature_path, reference, out_dir / 'conflicts', data_dir, out_dir / 'backprop',
                    epochs=epochs, budget_s=budget_s)
        status.update(status='COMPLETE', finished=time.time())
        save('complete')
    except Exception as exc:
        status.update(status='FAILED', error_type=type(exc).__name__, error=str(exc))
        save(status['stage'])
        raise


# Rôle : autoriser le test Python direct sans contourner l'interface HABS.
# Méthode : --self-test n'ouvre aucun BDF; sinon on appelle la même fonction
# process(data_dir, out_dir) que habs run. Aucun fichier supplémentaire.
def main():
    parser = argparse.ArgumentParser(description="HABS Neuro-AI : protocoles historiques")
    parser.add_argument("--self-test", action="store_true",
                        help="Tests numériques sans données HABS")
    parser.add_argument("--cohort304", action="store_true", help="Préparer la cohorte élargie puis apprendre graphes et méta-effets")
    parser.add_argument("--cohort-backprop-budget", type=float, default=900., help="Budget d’entraînement par pli sur la cohorte élargie")
    parser.add_argument("--backprop-graph", action="store_true", help="Apprendre les méta-effets du graphe Emotion12 par rétropropagation")
    parser.add_argument("--backprop-epochs", type=int, default=12)
    parser.add_argument("--backprop-budget", type=float, default=90.)
    parser.add_argument("--rank-conflicts", action="store_true", help="Évaluer un ordre statistique des conflits, distinct des preuves physiologiques")
    parser.add_argument("--conflicts-root", type=Path, default=Path("out/noesis_conflicts_v2"))
    parser.add_argument("--resolve-conflicts", action="store_true", help="Apprendre exceptions et priorités contextuelles Emotion12")
    parser.add_argument("--features", type=Path, default=Path("out/noesis_full/extraction/features.tsv"))
    parser.add_argument("--graph-root", type=Path, default=Path("out/noesis_full"))
    parser.add_argument("--data", type=Path, default=Path("sample"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
        neural_self_test()
        noesisnet_self_test()
    elif arguments.cohort304:
        cohort_run(arguments.data, arguments.out, epochs=arguments.backprop_epochs, budget_s=arguments.cohort_backprop_budget)
    elif arguments.backprop_graph:
        bp_evaluate(arguments.features, arguments.graph_root, arguments.conflicts_root, arguments.data, arguments.out, epochs=arguments.backprop_epochs, budget_s=arguments.backprop_budget)
    elif arguments.rank_conflicts:
        cf_evaluate_ranked(arguments.features, arguments.graph_root, arguments.conflicts_root, arguments.data, arguments.out)
    elif arguments.resolve_conflicts:
        cf_evaluate(arguments.features, arguments.graph_root, arguments.data, arguments.out)
    else:
        process(arguments.data, arguments.out)


if __name__ == "__main__":
    main()
