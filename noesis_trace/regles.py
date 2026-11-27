"""Règles physiologiques et leur fiabilité, mesurée hors échantillon ; explication de chaque prédiction.

Règle de la trace j : « SI la trace j est haute ALORS pôle haut » (ou « pôle bas » si elle joue à l'inverse). Le sens est
appris dans chaque cellule sur son seul entraînement (signe de la corrélation trace-note), puis la règle seule classe
les essais de test (participants et thèmes jamais vus). Fiabilité rapportée :
- auc : AUC moyenne par sujet de la règle seule sur les tests, par tirage, avec IC 95 % ;
- stabilite : part des 48 cellules (16 × 3 tirages) où le sens appris est le sens majoritaire ;
- poids : part moyenne de |contribution| que le modèle complet accorde à la trace.
Critère « fiable » (fixé avant le run final) : stabilité ≥ 0,9 ET borne basse de l'IC de l'AUC > 0,5 sur chacun des
3 tirages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from noesis_trace.protocole import cells, subject_aucs, summary
from noesis_trace.traces import POLES, describe, source

STABILITE_MIN = 0.9


def rule_scores(x: np.ndarray, rating: np.ndarray, f_: np.ndarray, g_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score de chaque règle sur les essais de test (sens appris sur l'entraînement de la cellule), et sens par cellule."""
    out, signs = np.full(x.shape, np.nan), np.zeros((16, x.shape[1]))
    for f, g, tr, te in cells(f_, g_):
        tr = tr[np.isfinite(rating[tr])]
        xc, rc = x[tr] - x[tr].mean(0), rating[tr] - rating[tr].mean()
        s = np.sign(xc.T @ rc)
        out[te], signs[f * 4 + g] = x[te] * s, s
    return out, signs


def reliability(names: list[str], per_split: list[dict], weights: np.ndarray) -> pd.DataFrame:
    """per_split : pour chaque tirage, {"auc": [summary par trace], "signes": (16, k)}."""
    signs = np.vstack([p["signes"] for p in per_split])                    # (48, k)
    major = np.sign(signs.sum(0))
    stab = (signs == major).mean(0)
    rows = []
    for j, name in enumerate(names):
        aucs = [p["auc"][j] for p in per_split]
        lows = [a["ic95"][0] if a["ic95"] else np.nan for a in aucs]
        rows.append({"trace": name, "description": describe(name), "source": source(name),
                     "sens": "haut" if major[j] > 0 else "bas",
                     "auc_moyenne": round(float(np.mean([a["auc"] for a in aucs])), 4),
                     **{f"auc_tirage{s}": a["auc"] for s, a in enumerate(aucs)},
                     "ic95_bas_min": round(float(np.nanmin(lows)), 4),
                     "stabilite": round(float(stab[j]), 3), "poids": round(float(weights[j]), 4),
                     "fiable": bool(stab[j] >= STABILITE_MIN and np.nanmin(lows) > 0.5)})
    return pd.DataFrame(rows).sort_values("auc_moyenne", ascending=False).reset_index(drop=True)


def rule_text(row: pd.Series, target: str) -> str:
    haut, bas = POLES[target]
    return f"SI {row.description} est élevée ALORS {haut if row.sens == 'haut' else bas}"


def evaluate_rules(x: np.ndarray, rating: np.ndarray, y: np.ndarray, people: np.ndarray, f_: np.ndarray,
                   g_: np.ndarray) -> dict:
    sc, signs = rule_scores(x, rating, f_, g_)
    idx = np.flatnonzero(np.isfinite(sc[:, 0]) & np.isfinite(y))
    return {"auc": [summary(subject_aucs(sc[:, j], y, people, idx)) for j in range(x.shape[1])], "signes": signs}


def explain(contrib_i: np.ndarray, names: list[str], read_i: dict, target: str, n_foule: float, k: int = 3) -> dict:
    """Explication d'un essai : verdict, marge, et les k arguments les plus forts de chaque côté."""
    haut, bas = POLES[target]
    order = np.argsort(contrib_i)
    pro = [(names[j], float(contrib_i[j])) for j in order[::-1][:k] if contrib_i[j] > 0]
    con = [(names[j], float(contrib_i[j])) for j in order[:k] if contrib_i[j] < 0]
    verdict = haut if read_i["marge"] > 0 else bas
    fmt = lambda lst: " ; ".join(f"{describe(n)} ({v:+.3f})" for n, v in lst) or "aucun"
    return {"verdict": verdict, "marge": round(float(read_i["marge"]), 4), "i_haut": round(float(read_i["i_haut"]), 4),
            "i_bas": round(float(read_i["i_bas"]), 4), "spectateurs": int(n_foule),
            "pour_haut": [[n, round(v, 4)] for n, v in pro], "pour_bas": [[n, round(v, 4)] for n, v in con],
            "texte": f"{target} : {verdict} (marge {read_i['marge']:+.3f}, foule de {int(n_foule)} spectateurs). "
                     f"Pour « {haut} » : {fmt(pro)}. Pour « {bas} » : {fmt(con)}."}
