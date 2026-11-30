"""Traces physiologiques nommées, sans aucune note.

Pour chaque essai (un participant regarde une vidéo) et chacune des 47 mesures de extraction.NN_FEATURES :
- corps propre : z robuste de la mesure chez ce participant (médiane / MAD de tous ses essais) ;
- foule de la vidéo : moyenne de ce z chez les AUTRES spectateurs de la même vidéo ;
- foule du thème : idem sur toutes les vidéos du même thème (accident_1/2/3.mp4 → accident).
Soit 141 traces. Aucune ne lit une note : la foule est une moyenne de physiologie, pas d'avis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from noesis_trace.extraction import NN_FEATURES

SOURCES = {"soi": "corps propre", "foule": "foule de la vidéo", "theme": "foule du thème"}
POLES = {"valence": ("agréable", "désagréable"), "arousal": ("activation forte", "calme")}
_BANDS = {"delta": "delta", "theta": "thêta", "alpha": "alpha", "beta": "bêta", "gamma": "gamma"}
_REGIONS = {"frontal": "frontal", "central": "central", "posterior": "postérieur", "temporal": "temporal",
            "relative": "relatif"}
_PHYSIO = {"ecg_bpm": "fréquence cardiaque", "ecg_rr_variability": "variabilité RR", "ecg_rmssd": "RMSSD cardiaque",
           "gsr_median_us": "conductance cutanée (niveau)", "gsr_std_us": "conductance cutanée (variabilité)",
           "gsr_slope_us_s": "conductance cutanée (pente)", "gsr_phasic_us_s": "conductance cutanée phasique",
           "resp_std": "amplitude respiratoire", "resp_slow_power": "respiration lente",
           "eeg_alpha_asymmetry": "EEG asymétrie alpha frontale", "eeg_alpha_asymmetry_pairs": "EEG asymétrie alpha (paires)",
           "eeg_theta_beta_frontal": "EEG rapport thêta/bêta frontal",
           "eeg_beta_alpha_posterior": "EEG rapport bêta/alpha postérieur",
           # signaux gates de Youssef El Otmani (noesis_trace/signaux_gates.py)
           "gates_hr_delta": "fréquence cardiaque, vidéo moins avant", "gates_gsr_level_uS": "conductance avant la vidéo",
           "gates_gsr_peak_uS": "réponse cutanée (pic pendant la vidéo)", "gates_blink_count": "clignements",
           "gates_blink_burst": "rafale de clignements (≥ 3 en 3 s)"}


def robust_z(x: np.ndarray, people: np.ndarray) -> np.ndarray:
    """z robuste par personne (médiane/MAD de TOUS ses essais : sans label), écrêté à ±5."""
    x = np.asarray(x, float).copy()
    for p in np.unique(people):
        ix = people == p
        with np.errstate(all="ignore"):
            med = np.nanmedian(x[ix], 0)
            mad = 1.4826 * np.nanmedian(np.abs(x[ix] - med), 0)
            sd = np.where(mad > 1e-9, mad, np.nanstd(x[ix], 0) + 1e-9)
        x[ix] = (x[ix] - med) / sd
    return np.clip(np.nan_to_num(x), -5, 5)


def leave_self_out_mean(z: np.ndarray, group: np.ndarray, people: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne, pour chaque essai, des essais du même groupe appartenant à d'AUTRES personnes, et leur nombre."""
    g = pd.Series(group).astype(str)
    gp = g + "\x1f" + pd.Series(people).astype(str)
    zf = pd.DataFrame(z)
    tot, n = zf.groupby(g.values).transform("sum").to_numpy(), g.map(g.value_counts()).to_numpy()
    own, m = zf.groupby(gp.values).transform("sum").to_numpy(), gp.map(gp.value_counts()).to_numpy()
    cnt = (n - m).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (tot - own) / cnt[:, None]
    return np.nan_to_num(out), cnt


def perceive(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Table des 141 traces (soi__*, foule__*, theme__*) et taille de la foule de chaque vidéo."""
    people = d.participant.astype(str).to_numpy()
    z = robust_z(d[NN_FEATURES].to_numpy(float), people)
    fv, nv = leave_self_out_mean(z, d.video.astype(str).to_numpy(), people)
    ft, _ = leave_self_out_mean(z, d.theme.astype(str).to_numpy(), people)
    cols = {}
    for j, f in enumerate(NN_FEATURES):
        cols[f"soi__{f}"], cols[f"foule__{f}"], cols[f"theme__{f}"] = z[:, j], fv[:, j], ft[:, j]
    facts = pd.DataFrame(cols, index=d.index)
    names = list(facts.columns)
    facts["n_foule"] = nv
    return facts, names


def source(name: str) -> str:
    return name.split("__", 1)[0]


_EMG_SITE = {"Fp": "front", "AF": "front", "F7": "front latéral", "F8": "front latéral", "FT": "tempe", "T7": "tempe",
             "T8": "tempe", "F9": "joue", "F10": "joue", "T9": "joue", "T10": "joue", "TP": "derrière l'oreille",
             "P9": "nuque", "P10": "nuque"}
_EMG_WIN = {"d1": "0,5–3,5 s", "d2": "3,5–6,5 s", "d3": "6,5–9,5 s", "lvl": "niveau"}


def _emg_label(feat: str) -> str:
    """emg_Fp1_d1 → « EMG du visage Fp1 (front), 0,5–3,5 s » (noesis_trace/signaux_emg.py)."""
    _, ch, w = feat.split("_")
    site = _EMG_SITE.get(ch, _EMG_SITE.get(ch[:2], ""))
    return f"EMG du visage {ch}{f' ({site})' if site else ''}, {_EMG_WIN.get(w, w)}"


def describe(name: str) -> str:
    """Nom lisible d'une trace : « foule de la vidéo : conductance cutanée phasique (fin d'extrait) »."""
    src, feat = name.split("__", 1)
    if feat.startswith("emg_") and feat.count("_") == 2:
        return f"{SOURCES.get(src, src)} : {_emg_label(feat)}"
    late = feat.endswith("_late")
    base = feat[:-5] if late else feat
    if base in _PHYSIO:
        label = _PHYSIO[base]
    elif base.startswith("eeg_") and len(base.split("_")) == 3:
        _, band, region = base.split("_")
        label = f"EEG {_BANDS.get(band, band)} {_REGIONS.get(region, region)}"
    else:
        label = base
    return f"{SOURCES.get(src, src)} : {label}{' (fin d’extrait)' if late else ''}"
