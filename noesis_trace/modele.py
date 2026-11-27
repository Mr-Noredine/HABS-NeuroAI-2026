"""Modèle traçable : une pondération apprise de traces physiologiques nommées, lue comme des arguments NOESIS.

Dans chaque cellule, une ridge relie les traces standardisées (sur l'entraînement de la cellule) à la note centrée-
réduite par personne. Pour un essai i, la trace j apporte la contribution c_ij = β_j z_ij : un argument POUR le pôle
haut si c_ij > 0, CONTRE sinon. Score = C+ − C− = Σ_j c_ij (la marge, limite de faible évidence de l'opérateur CDLFP
de NOESIS) ; la lecture bipolaire I_haut / I_bas en est la forme close. Une seule étape apprise : aucune couche de
combinaison, donc aucun chemin de fuite de second ordre.
α = 1e4 a été fixé sur les plis de développement 0-1 (job b06cda) et n'a pas été retouché depuis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from noesis_trace.protocole import cells

ALPHA = 1e4


def z_person(rating: np.ndarray, people: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Note centrée-réduite par personne, calculée sur les seules lignes d'entraînement fournies."""
    s = pd.Series(rating[rows])
    grp = s.groupby(people[rows])
    return ((s - grp.transform("mean")) / (grp.transform("std", ddof=0) + 1e-9)).to_numpy()


def fit(x: np.ndarray, t: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge sur traces standardisées : renvoie (β, moyennes, écarts-types) de l'entraînement."""
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    beta = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (t - t.mean()))
    return beta, mu, sd


def cross_fit(x: np.ndarray, rating: np.ndarray, people: np.ndarray, f_: np.ndarray, g_: np.ndarray,
              alpha: float = ALPHA) -> dict:
    """16 cellules : contributions (essais de test seulement), score, poids β de chaque cellule."""
    n, k = x.shape
    contrib, cell = np.full((n, k), np.nan), np.full(n, -1)
    betas = np.zeros((16, k))
    for f, g, tr, te in cells(f_, g_):
        tr = tr[np.isfinite(rating[tr])]
        beta, mu, sd = fit(x[tr], z_person(rating, people, tr), alpha)
        contrib[te] = (x[te] - mu) / sd * beta
        cell[te], betas[f * 4 + g] = f * 4 + g, beta
    return {"contrib": contrib, "score": contrib.sum(1), "cell": cell, "betas": betas}


def reading(contrib: np.ndarray, cell: np.ndarray) -> dict:
    """Lecture NOESIS bipolaire : C+ (pour le pôle haut), C− (pour le pôle bas), marge et forme close CDLFP
    I_haut = (1 − e^{−κC+}) e^{−κC−}, I_bas = (1 − e^{−κC−}) e^{−κC+}, κ = 1 / médiane(C+ + C−) de la cellule (sans note)."""
    c = np.nan_to_num(contrib)
    c_pos, c_neg = np.clip(c, 0, None).sum(1), np.clip(-c, 0, None).sum(1)
    kappa = np.ones(len(c))
    for k in np.unique(cell[cell >= 0]):
        ix = cell == k
        kappa[ix] = 1.0 / (np.median(c_pos[ix] + c_neg[ix]) + 1e-12)
    qp, qn = np.exp(-kappa * c_pos), np.exp(-kappa * c_neg)
    return {"c_pos": c_pos, "c_neg": c_neg, "marge": c_pos - c_neg, "i_haut": (1 - qp) * qn, "i_bas": (1 - qn) * qp}
