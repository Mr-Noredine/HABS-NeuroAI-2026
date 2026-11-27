"""Signaux « gates » de Youssef El Otmani (gates/extract.py), intégrés comme traces nommées de NOESIS-Trace.

Par essai vidéo, sans aucune note :
  hr_delta      fréquence cardiaque moyenne pendant la vidéo moins celle de −6 à −4 s avant      (ECG PREPROCESSED)
  gsr_level_uS  niveau de conductance cutanée avant la vidéo ; gsr_peak_uS : pic pendant la vidéo moins ce niveau (GSR)
  blink_count   clignements dans la vidéo, détectés sur Fp1/Fp2 bruts ; blink_burst : au moins 3 clignements en 3 s (EEG CURATED)
Son contrôle qualité (gsr_valid) rend manquantes les mesures de conductance d'un essai au capteur saturé.
Chaque signal donne 3 traces, comme les 47 mesures : corps propre (z robuste), foule de la vidéo, foule du thème.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from noesis_trace.traces import leave_self_out_mean, robust_z

GATES = ("hr_delta", "gsr_level_uS", "gsr_peak_uS", "blink_count", "blink_burst")
KEYS = ["participant", "day", "marker", "video"]


def load_gates(gates_csv: Path, table: Path) -> pd.DataFrame:
    """Signaux gates alignés ligne à ligne sur protocole.load_table(table) (mêmes doublons retirés, même ordre)."""
    keys = pd.read_csv(table, sep="\t", usecols=["participant", "recording", "marker", "video"], low_memory=False) \
        .drop_duplicates(["participant", "recording", "video"]).reset_index(drop=True)
    keys["participant"] = keys.participant.astype(str)
    keys["day"] = keys.recording.astype(str).str.extract(r"day-(\d+)")[0].astype(int)
    g = pd.read_csv(gates_csv, low_memory=False).rename(columns={"pid": "participant"})
    g["participant"] = g.participant.astype(str)
    g = g.drop_duplicates(KEYS)
    m = keys.merge(g[KEYS + ["gsr_valid", *GATES]], on=KEYS, how="left")
    assert len(m) == len(keys)
    return m


def gates_traces(m: pd.DataFrame, people: np.ndarray, video: np.ndarray, theme: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """15 traces : soi__gates_*, foule__gates_*, theme__gates_* (moyennes laisse-soi-dehors, sans note)."""
    raw = m[list(GATES)].to_numpy(float)
    bad_gsr = m.gsr_valid.to_numpy(float) != 1
    raw[bad_gsr, 1:3] = np.nan
    z = robust_z(raw, people)
    fv, _ = leave_self_out_mean(z, video, people)
    ft, _ = leave_self_out_mean(z, theme, people)
    names = [f"{s}__gates_{k}" for s in ("soi", "foule", "theme") for k in GATES]
    return np.column_stack([z, fv, ft]), names
