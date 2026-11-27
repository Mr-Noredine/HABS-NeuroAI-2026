"""Protocole d'évaluation : participants ET thèmes vidéo jamais vus.

4 plis de participants × 4 groupes de thèmes = 16 cellules. Cellule (f, g) : le modèle apprend sur les
participants hors du pli f ET sur les thèmes hors du groupe g, puis note les participants du pli f sur les thèmes
du groupe g. Les notes des vidéos testées ne servent donc jamais, ni celles de la personne testée ni celles des
autres (leçon des fuites F2). 3 tirages de groupes de thèmes. Métrique : AUC moyenne par sujet (classement des
vidéos d'une même personne), IC 95 % bootstrap sur les sujets.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from noesis_trace.extraction import NN_FEATURES, SEED, auc_score, bootstrap_ci, participant_folds

TARGETS = ("valence", "arousal")
THEME_GROUPS, THEME_SPLITS = 4, 3
VALENCE_MIDPOINT = 5.0                       # note 5 = neutre, exclue de la cible binaire


def theme_of_video(video: str) -> str:
    """Thème = racine du nom de fichier (accident_2.mp4 → accident) ; video_theme vaut TESTSUBJECT sur des lignes."""
    return re.sub(r"_\d+\.mp4$", "", str(video))


def load_table(table: Path) -> pd.DataFrame:
    """rated_features.tsv → un essai par ligne : traces brutes, notes, cibles binaires, thème."""
    rows = pd.read_csv(table, sep="\t", low_memory=False).drop_duplicates(["participant", "recording", "video"])
    d = rows[["participant", "recording", "video"] + list(NN_FEATURES)].reset_index(drop=True).copy()
    d["participant"] = d.participant.astype(str)
    d["video"] = d.video.astype(str)
    d["theme"] = d.video.map(theme_of_video)
    for tg in TARGETS:
        r = pd.to_numeric(rows[f"rating_{tg}"], errors="coerce").to_numpy(float)
        d[f"rating_{tg}"] = r
        d[f"y_{tg}"] = np.where(np.isfinite(r) & (r != VALENCE_MIDPOINT), (r > VALENCE_MIDPOINT).astype(float), np.nan)
    return d


def participant_fold(d: pd.DataFrame) -> np.ndarray:
    f_ = np.full(len(d), -1)
    for f, (_, te) in enumerate(participant_folds(d[["participant"]].to_dict("records"))):
        f_[te] = f
    return f_


def theme_groups(themes: np.ndarray, split: int) -> np.ndarray:
    order = np.random.default_rng(SEED + split).permutation(sorted(set(themes)))
    group = {t: k % THEME_GROUPS for k, t in enumerate(order)}
    return np.asarray([group[t] for t in themes])


def cells(f_: np.ndarray, g_: np.ndarray):
    """(f, g, indices d'entraînement, indices de test) des 16 cellules."""
    for f in range(4):
        for g in range(THEME_GROUPS):
            yield f, g, np.flatnonzero((f_ != f) & (g_ != g)), np.flatnonzero((f_ == f) & (g_ == g))


def subject_aucs(score: np.ndarray, y: np.ndarray, people: np.ndarray, idx: np.ndarray) -> dict:
    out = {}
    for p in np.unique(people[idx]):
        ix = idx[people[idx] == p]
        ix = ix[np.isfinite(y[ix]) & np.isfinite(score[ix])]
        if 0 < y[ix].sum() < len(ix):
            out[str(p)] = float(auc_score(y[ix] == 1, score[ix]))
    return out


def summary(per: dict, ref: dict | None = None) -> dict:
    a = np.asarray(list(per.values()))
    out = {"auc": round(float(a.mean()), 4) if len(a) else None, "sujets": len(a),
           "ic95": bootstrap_ci(a) if len(a) > 1 else None}
    if ref:
        common = sorted(set(per) & set(ref))
        diff = np.asarray([per[k] - ref[k] for k in common])
        if len(diff) > 1:
            out["delta"] = {"moyenne": round(float(diff.mean()), 4), "ic95": bootstrap_ci(diff), "sujets": len(diff)}
    return out
