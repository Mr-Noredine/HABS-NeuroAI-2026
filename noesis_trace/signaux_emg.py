"""EMG du visage (CURATED 70–240 Hz, noesis_trace/corps.py) intégré comme traces nommées de NOESIS-Trace.

Les BDF PREPROCESSED sont filtrés sous ~45 Hz : l'activité des muscles du visage n'y existe plus. corps.py la mesure
dans CURATED, par essai et sans aucune note, sur 20 électrodes proches des muscles du visage (corps.EMG_L / EMG_R) :
  emg_<voie>_d1..3   log puissance 70–240 Hz moins la ligne de base [t0−2, t0[, sur 0,5–3,5 s, 3,5–6,5 s, 6,5–9,5 s ;
  emg_<voie>_lvl     niveau absolu (moyenne des trois fenêtres).
Soit 80 traits ; chacun donne 3 traces, comme les 47 mesures : corps propre (z robuste), foule de la vidéo, foule du
thème (240 traces). Choisi avant le run officiel contre 18 traits de groupe (front / tempe), qui faisaient baisser
l'arousal (tasks/todo.md, 30/11).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from noesis_trace.traces import leave_self_out_mean, robust_z

VOIES = ("Fp1", "AF7", "AF3", "F7", "FT7", "T7", "F9", "T9", "TP7", "P9",      # = corps.EMG_L + corps.EMG_R
         "Fp2", "AF8", "AF4", "F8", "FT8", "T8", "F10", "T10", "TP8", "P10")
EMG = tuple(f"emg_{ch}_{w}" for ch in VOIES for w in ("d1", "d2", "d3", "lvl"))
KEYS = ["participant", "day", "marker", "video"]


def load_emg(corps_csv: Path, table: Path, cols: tuple[str, ...] = EMG) -> pd.DataFrame:
    """Traits EMG alignés ligne à ligne sur protocole.load_table(table) (mêmes doublons retirés, même ordre)."""
    keys = pd.read_csv(table, sep="\t", usecols=["participant", "recording", "marker", "video"], low_memory=False) \
        .drop_duplicates(["participant", "recording", "video"]).reset_index(drop=True)
    keys["participant"] = keys.participant.astype(str)
    keys["day"] = keys.recording.astype(str).str.extract(r"day-(\d+)")[0].astype(int)
    c = pd.read_csv(corps_csv, usecols=KEYS + list(cols), low_memory=False)
    c["participant"] = c.participant.astype(str)
    m = keys.merge(c.drop_duplicates(KEYS), on=KEYS, how="left")
    assert len(m) == len(keys)
    return m


def emg_traces(m: pd.DataFrame, people: np.ndarray, video: np.ndarray, theme: np.ndarray,
               cols: tuple[str, ...] = EMG) -> tuple[np.ndarray, list[str]]:
    """3 × len(cols) traces : soi__emg_*, foule__emg_*, theme__emg_* (moyennes laisse-soi-dehors, sans note)."""
    z = robust_z(m[list(cols)].to_numpy(float), people)
    fv, _ = leave_self_out_mean(z, video, people)
    ft, _ = leave_self_out_mean(z, theme, people)
    names = [f"{s}__{k}" for s in ("soi", "foule", "theme") for k in cols]
    return np.column_stack([z, fv, ft]), names
