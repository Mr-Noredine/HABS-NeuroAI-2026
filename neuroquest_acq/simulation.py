"""NEUROQUEST × NOESIS-Trace : quelles vidéos enregistrer, et dans quel ordre, pour améliorer NOESIS le plus vite ?
(protocole : PROTOCOLE §22 du projet NEUROQUEST, résumé dans neuroquest_acq/README.md)

Simulation rétrospective, mode B : des personnes « arrivent » une à une, chacune regarde K vidéos choisies par une
stratégie parmi celles qu'elle a réellement vues ; NOESIS est réentraîné régulièrement et évalué, comme dans son
article, sur des personnes ET des thèmes jamais vus (4 plis × 4 groupes de thèmes, tirage 0).

Ce module travaille sur des tableaux déjà construits (traces x, notes, personnes, vidéos, thèmes, plis, groupes) :
la construction des 396 traces est celle de noesis_trace (neuroquest_acq/run.py).

La ridge de NOESIS (noesis_trace/modele.py, commit 968e184) :
    t = note centrée-réduite par personne sur ses lignes d'entraînement (ddof 0, + 1e-9)
    z = (x − moyenne) / (écart-type + 1e-9)   (statistiques des lignes d'entraînement, ddof 0)
    β = (zᵀz + α I)⁻¹ zᵀ(t − t̄),  α = 1e4 ;   score = Σ_j z_j β_j
Ici elle est réentraînée à partir de sommes suffisantes (n, Σx, Σxxᵀ, Σt, Σxt), ce qui donne exactement le même β.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ALPHA = 1e4                     # NOESIS : fixé sur ses plis de développement, jamais retouché
N_GROUPS = 4
STRATEGIES = ("hasard", "couverture", "polarisation", "désaccord", "information")


# ─── La ridge de NOESIS, version de référence et version incrémentale ──────────

def z_person(rating: np.ndarray, people: np.ndarray) -> np.ndarray:
    s = pd.Series(rating)
    grp = s.groupby(people)
    return ((s - grp.transform("mean")) / (grp.transform("std", ddof=0) + 1e-9)).to_numpy()


def reference_fit(x: np.ndarray, t: np.ndarray, alpha: float = ALPHA):
    """Copie conforme de noesis_trace.modele.fit (pour les tests d'exactitude)."""
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    beta = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (t - t.mean()))
    return beta, mu, sd


class Accumulator:
    """Sommes suffisantes des lignes d'entraînement d'UNE cellule ; fit() = reference_fit sur ces lignes."""

    def __init__(self, k: int):
        self.n, self.sx, self.sxx = 0, np.zeros(k), np.zeros((k, k))
        self.st, self.sxt = 0.0, np.zeros(k)

    def add(self, x: np.ndarray, t: np.ndarray) -> None:
        self.n += len(x)
        self.sx += x.sum(0)
        self.sxx += x.T @ x
        self.st += float(t.sum())
        self.sxt += x.T @ t

    def fit(self, alpha: float = ALPHA):
        n = self.n
        mu = self.sx / n
        cov = self.sxx / n - np.outer(mu, mu)                       # covariance (ddof 0)
        var = np.diag(cov)
        const = var <= 1e-12 * (1.0 + mu ** 2)                        # colonne constante : z ≡ 0 chez NOESIS
        sd = np.sqrt(np.clip(var, 0, None)) + 1e-9
        ztz = n * cov / np.outer(sd, sd)
        zt = (self.sxt - mu * self.st) / sd                           # Σ z (t − t̄) = Σ z t
        ztz[const, :], ztz[:, const], zt[const] = 0.0, 0.0, 0.0
        beta = np.linalg.solve(ztz + alpha * np.eye(len(mu)), zt)
        return beta, mu, sd


# ─── Les données de la simulation ───────────────────────────────────────

@dataclass
class Trials:
    x: np.ndarray            # (n, k) traces NOESIS
    rating: np.ndarray       # note de la cible étudiée
    y: np.ndarray            # cible binaire (note > 5 ; NaN si note = 5)
    people: np.ndarray
    video: np.ndarray
    theme: np.ndarray
    fold: np.ndarray         # pli de participants (0-3)
    group: np.ndarray        # groupe de thèmes (0-3), tirage 0

    def rows_of(self) -> dict:
        return {p: np.flatnonzero(self.people == p) for p in np.unique(self.people)}


def subject_auc_mean(score, y, people, idx) -> float:
    """AUC moyenne par sujet (Mann-Whitney), comme noesis_trace.protocole.subject_aucs."""
    aucs = []
    for p in np.unique(people[idx]):
        ix = idx[people[idx] == p]
        ix = ix[np.isfinite(y[ix]) & np.isfinite(score[ix])]
        pos = y[ix] == 1
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        if n_pos and n_neg:
            r = pd.Series(score[ix]).rank().to_numpy()
            aucs.append((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(aucs)) if aucs else float("nan")


# ─── Le modèle qui grandit pendant la simulation ────────────────────────

class GrowingNoesis:
    """NOESIS pour UN pli de test f : 4 cellules (f, g), nourries essai acquis par essai acquis."""

    def __init__(self, data: Trials, test_fold: int):
        self.d, self.f = data, test_fold
        self.cells = [Accumulator(data.x.shape[1]) for _ in range(N_GROUPS)]
        self.test = np.flatnonzero(data.fold == test_fold)

    def add_person(self, rows: np.ndarray) -> None:
        """Ajoute les essais acquis d'une personne ; t est centré-réduit sur SES lignes d'entraînement de la cellule."""
        d = self.d
        for g, acc in enumerate(self.cells):
            r = rows[d.group[rows] != g]
            if len(r):
                acc.add(d.x[r], z_person(d.rating[r], d.people[r]))

    def evaluate(self) -> float:
        d, score = self.d, np.full(len(self.d.x), np.nan)
        for g, acc in enumerate(self.cells):
            te = self.test[d.group[self.test] == g]
            if acc.n < 2 or not len(te):
                continue
            beta, mu, sd = acc.fit()
            score[te] = ((d.x[te] - mu) / sd) @ beta
        return subject_auc_mean(score, d.y, d.people, self.test)


# ─── Les stratégies (mode B : n'utilisent que les essais déjà acquis) ─────

class Strategy:
    def __init__(self, name: str, data: Trials, rng: np.random.Generator):
        self.name, self.d, self.rng = name, data, rng
        self.acquired: list[int] = []
        self.video_n: dict = {}
        self.theme_n: dict = {}
        self._info = None

    def record(self, rows: np.ndarray) -> None:
        self.acquired.extend(rows.tolist())
        for i in rows:
            v, th = self.d.video[i], self.d.theme[i]
            self.video_n[v] = self.video_n.get(v, 0) + 1
            self.theme_n[th] = self.theme_n.get(th, 0) + 1
        if self.name == "information" and self._info is not None:
            for i in rows:                                         # Sherman-Morrison : A ← A + z zᵀ
                z = (self.d.x[i] - self._info[1]) / self._info[2]
                a = self._info[0] @ z
                self._info[0] -= np.outer(a, a) / (1.0 + z @ a)

    def refresh(self) -> None:
        """Recalcule l'état coûteux (stratégie « information ») à chaque point d'évaluation."""
        if self.name != "information" or len(self.acquired) < 2:
            return
        x = self.d.x[self.acquired]
        mu, sd = x.mean(0), x.std(0) + 1e-9
        z = (x - mu) / sd
        self._info = [np.linalg.inv(z.T @ z + ALPHA * np.eye(z.shape[1])), mu, sd]

    def _video_scores(self, rows: np.ndarray, stat) -> np.ndarray:
        """Score par vidéo candidate, à partir des essais acquis ; vidéo jamais acquise → médiane des scores."""
        if not self.acquired:
            return np.zeros(len(rows))
        acq = np.asarray(self.acquired)
        table = pd.DataFrame({"video": self.d.video[acq], "r": self.d.rating[acq]}).groupby("video")["r"]
        known = stat(table)
        s = pd.Series(self.d.video[rows]).map(known).to_numpy(float)
        fill = np.nanmedian(known.to_numpy(float)) if np.isfinite(known.to_numpy(float)).any() else 0.0
        return np.where(np.isfinite(s), s, fill)

    def choose(self, rows: np.ndarray, k: int) -> np.ndarray:
        """Les k essais (vidéos) à enregistrer parmi `rows`, les essais réellement vus par l'arrivant."""
        tie = self.rng.random(len(rows))                               # départage au hasard
        d = self.d
        if self.name == "hasard":
            return rows[np.argsort(tie)[:k]]
        if self.name == "couverture":
            th = np.array([self.theme_n.get(t, 0) for t in d.theme[rows]])
            vi = np.array([self.video_n.get(v, 0) for v in d.video[rows]])
            picked, th = [], th.astype(float)
            for _ in range(k):                                       # glouton : le thème le moins couvert d'abord
                key = np.lexsort((tie, vi, th))
                j = next(j for j in key if j not in picked)
                picked.append(j)
                th[d.theme[rows] == d.theme[rows[j]]] += 1
            return rows[picked]
        if self.name == "polarisation":
            s = self._video_scores(rows, lambda t: (t.mean() - 5.0).abs())
            return rows[np.lexsort((tie, -s))[:k]]
        if self.name == "désaccord":
            s = self._video_scores(rows, lambda t: t.std(ddof=0).where(t.count() >= 2))
            return rows[np.lexsort((tie, -s))[:k]]
        if self.name == "information":
            if self._info is None:
                return rows[np.argsort(tie)[:k]]
            inv, mu, sd = [m.copy() if isinstance(m, np.ndarray) else m for m in self._info]
            acq = np.asarray(self.acquired)
            means = pd.DataFrame(d.x[acq]).groupby(d.video[acq]).mean()
            z = np.full((len(rows), d.x.shape[1]), np.nan)
            have = np.isin(d.video[rows], means.index)
            z[have] = (means.loc[d.video[rows][have]].to_numpy() - mu) / sd
            picked = []
            for _ in range(k):
                gain = np.full(len(rows), -np.inf)
                ok = have.copy()
                ok[picked] = False
                gain[ok] = ((z[ok] @ inv) * z[ok]).sum(1)
                if np.isfinite(gain).any():
                    med = np.median(gain[ok])
                    gain[~have] = med                                 # jamais acquise → médiane
                else:
                    gain[:] = 0.0
                gain[picked] = -np.inf
                j = int(np.lexsort((tie, -gain))[0])
                picked.append(j)
                if have[j]:
                    a = inv @ z[j]
                    inv -= np.outer(a, a) / (1.0 + z[j] @ a)
            return rows[picked]
        raise ValueError(self.name)


# ─── Une simulation ─────────────────────────────────────────────────────

def simulate(data: Trials, test_fold: int, strategy: str, seed: int, session: int = 15, every: int = 12,
             chosen_log: list | None = None) -> list[dict]:
    """Un pli de test, une stratégie, un ordre d'arrivée (graine). Renvoie la courbe AUC = f(arrivants)."""
    rows_of = data.rows_of()
    pool = sorted({p for p, r in rows_of.items() if data.fold[r[0]] != test_fold})
    order = np.random.default_rng([seed, test_fold]).permutation(pool)          # même ordre pour toutes les stratégies
    rng = np.random.default_rng([seed, test_fold, STRATEGIES.index(strategy)])
    model, strat, curve = GrowingNoesis(data, test_fold), Strategy(strategy, data, rng), []
    for i, person in enumerate(order, 1):
        rows = rows_of[person]
        chosen = strat.choose(rows, min(session, len(rows)))
        model.add_person(chosen)                                      # ← la note n'est lue qu'à l'acquisition
        strat.record(chosen)
        if chosen_log is not None:
            chosen_log.append(chosen.tolist())
        if i % every == 0 or i == len(order):
            curve.append({"arrivants": i, "essais": len(strat.acquired), "auc": model.evaluate()})
            strat.refresh()
    return curve


def ceiling(data: Trials, test_fold: int) -> float:
    """Plafond : NOESIS appris sur TOUS les essais du pool (= cross_fit de NOESIS sur ce pli)."""
    model = GrowingNoesis(data, test_fold)
    for p, rows in data.rows_of().items():
        if data.fold[rows[0]] != test_fold:
            model.add_person(rows)
    return model.evaluate()
