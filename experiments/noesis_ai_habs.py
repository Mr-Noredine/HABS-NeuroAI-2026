"""NOESIS-AI v2 adapté à HABS : banques de traces, vacuité vraie, fusion vacuité/dissonance, transport Birkhoff-Sinkhorn,
gadget de fiabilité natif et isolation non supervisée d'une banque défaillante par participant.

Banques : EEG (29 traces), COEUR (ECG, 6), PEAU_RESP (GSR + respiration, 12), FOULE_VIDEO et FOULE_THEME (47 chacune :
moyenne des AUTRES spectateurs, sans aucune note). Mode « corps » : les trois premières seulement.

Protocole (anti-fuite, identique à foule.py) : 4 plis de participants × 4 groupes de thèmes ; rôles 70/15/15 de
L.neural_split. Pour la cellule (f, g) :
- encodeurs (régression logistique L2) ajustés sur les participants « fit », thèmes ≠ g ; C choisi par validation
  interne PAR THÈMES sur ces mêmes participants « fit » (jamais les thèmes g, jamais es/comb/test) ;
- paramètres de fusion (fiabilités r_b, transport K) et poids de l'ensemble appris sur les participants « comb »
  des groupes h ≠ g, notés par un encodeur « paire » (g, h) ajusté sur les « fit » des thèmes ∉ {g, h}
  (STRICT_SECOND_ORDER ; False = modèle de LEUR cellule (f, h) comme foule.py, qui a vu les notes « fit » du groupe g) ;
- seuils d'isolation (dissonance) et seuil booléen : participants « es », sans aucune note, sessions rééchantillonnées
  à la taille des sessions testées ;
- test : participants du pli f sur les thèmes du groupe g. Aucune note du groupe g (de quiconque) ni d'un participant
  de test n'atteint la cellule (f, g) : tests d'invariance de tests/test_noesis_ai_habs.py.
Usage : python -m experiments.noesis_ai_habs --table T --labels L --out O [--refs0 P0] [--refs12 DIR] [--quick]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t
from sklearn.linear_model import LogisticRegression

from experiments import foule as F
from experiments import legacy as L
from experiments import noesis_x as X

TARGETS = ("valence", "arousal")
BODY = ("EEG", "COEUR", "PEAU_RESP")
CROWD = ("FOULE_VIDEO", "FOULE_THEME")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1)          # forte régularisation : ~190 vidéos d'entraînement seulement
RAW_PREFIX = {"EEG": ("eeg_",), "COEUR": ("ecg_",), "PEAU_RESP": ("gsr_", "resp_")}
COVERAGES = (.5, .6, .7, .8, .9, 1.0)
# Second ordre (leçon 3) : True = les arguments es/comb qui apprennent la fusion d'une cellule (f, g) viennent
# d'encodeurs « paires » sans le groupe g ; False = protocole de foule.py (encodeurs des cellules (f, h), qui ont vu
# les notes des participants « fit » sur les vidéos du groupe g).
STRICT_SECOND_ORDER = True


# --------------------------------------------------------------------------- noyau mathématique
class Product(t.autograd.Function):
    """Produit sur l'axe 0, gradient par préfixes/suffixes : aucune division (facteurs nuls autorisés)."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.prod(0)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        one = t.ones_like(x[:1])
        pre = t.cat((one, x[:-1].cumprod(0)))
        suf = t.cat((x[1:].flip([0]).cumprod(0).flip([0]), one))
        return g * pre * suf


def sinkhorn(logits: t.Tensor, steps: int = 30) -> t.Tensor:
    """Matrice doublement stochastique (Birkhoff) ; dernière normalisation par lignes exacte (transport conservatif)."""
    z = logits
    for _ in range(steps):
        z = z - t.logsumexp(z, dim=0, keepdim=True)
        z = z - t.logsumexp(z, dim=1, keepdim=True)
    return z.exp()


def bank_states(p: t.Tensor, novelty: t.Tensor | None = None):
    """Banque -> (I, O) avec vacuité vraie : confiance c = max(p, 1 - p) (× e^{-nouveauté} avec la porte de densité),
    I = c p, O = c (1 - p), U = 1 - c. Toujours I + O = c <= 1."""
    conf = t.maximum(p, 1 - p)
    if novelty is not None:
        conf = conf * t.exp(-novelty)
    return conf * p, conf * (1 - p)


def noesis_forward(p, novelty, r_logit, k_logit, mask=None):
    """p, novelty : (N, B) ; r_logit : (B,) ; k_logit : (2, 2) ; mask : (N, B) de 0/1 (isolation). Fusion frontière
    S_I = 1 - Π(1 - r_b I_b), S_O = 1 - Π(1 - r_b O_b) ; (I, O) = (S_I(1-S_O), S_O(1-S_I)) ; V = (1-S_I)(1-S_O) ;
    D = S_I S_O ; transport Sinkhorn des classes (haut, bas) ; gadget natif r_eff = 1 - D appliqué à (I, O) (clamp UNDEC,
    jamais OUT) ; U_p = 1 - r_eff (I + O) ; score s = I_p + U_p / 2."""
    I, O = bank_states(p, novelty)
    r = t.sigmoid(r_logit)[None, :].expand_as(p)
    if mask is not None:
        r = r * mask
    s_i = 1 - Product.apply((1 - r * I).T)
    s_o = 1 - Product.apply((1 - r * O).T)
    i_f, o_f = s_i * (1 - s_o), s_o * (1 - s_i)
    vac, dis = (1 - s_i) * (1 - s_o), s_i * s_o
    k = sinkhorn(k_logit)
    y_i, y_o = k[0, 0] * i_f + k[0, 1] * o_f, k[0, 0] * o_f + k[0, 1] * i_f
    r_eff = 1 - dis
    i_p, o_p = r_eff * y_i, r_eff * y_o
    u_p = 1 - i_p - o_p
    return {"s": i_p + u_p / 2, "I_b": I, "O_b": O, "S_I": s_i, "S_O": s_o, "I": i_f, "O": o_f, "V": vac, "D": dis,
            "I_p": i_p, "O_p": o_p, "U_p": u_p}


def relay_spectral_radius(k_logit: t.Tensor, x: t.Tensor | None = None) -> float:
    """Rayon spectral de la jacobienne de l'application de point fixe du relais par rapport à son propre état (nœuds
    libres). Le relais est acyclique (un support nécessaire depuis des nœuds clampés) : la valeur attendue est 0."""
    x = t.tensor([.4, .3]) if x is None else x

    def step(y):                                   # état libre y -> transport de l'entrée clampée x (y n'y entre pas)
        k = sinkhorn(k_logit)
        return t.stack((k[0, 0] * x[0] + k[0, 1] * x[1], k[0, 0] * x[1] + k[0, 1] * x[0])) + 0 * y
    jac = t.autograd.functional.jacobian(step, t.zeros(2))
    return float(t.linalg.eigvals(jac).abs().max())


# --------------------------------------------------------------------------- données et banques
def load_table(table: Path, labels: Path, keys: Path | None = None) -> tuple[pd.DataFrame, dict]:
    rows = pd.read_csv(table, sep="\t", low_memory=False).drop_duplicates(["participant", "recording", "video"])
    if keys is not None:
        k = pd.read_csv(keys, sep="\t", usecols=["participant", "recording", "video", "cellule"], low_memory=False)
        k = k[k.cellule >= 0].drop_duplicates(["participant", "recording", "video"])
        rows = rows.merge(k[["participant", "recording", "video"]], on=["participant", "recording", "video"])
    rows = rows.reset_index(drop=True)
    theme_of, _ = F.label_maps(labels)
    d = rows[["participant", "recording", "video"] + list(L.NN_FEATURES)].copy()
    d["participant"] = d.participant.astype(str)
    d["theme"] = [theme_of.get(v, re.sub(r"_\d+\.mp4$", "", v)) for v in d.video.astype(str)]
    for tg in TARGETS:
        r = pd.to_numeric(rows[f"rating_{tg}"], errors="coerce").to_numpy(float)
        d[f"y_{tg}"] = np.where(np.isfinite(r) & (r != L.VALENCE_MIDPOINT), (r > L.VALENCE_MIDPOINT).astype(float), np.nan)
    return d, theme_of


def bank_columns(cols: list[str], body_only: bool = False) -> dict[str, list[str]]:
    b = {"EEG": [c for c in cols if c.startswith("soi__eeg_")],
         "COEUR": [c for c in cols if c.startswith("soi__ecg_")],
         "PEAU_RESP": [c for c in cols if c.startswith(("soi__gsr_", "soi__resp_"))]}
    if not body_only:
        b["FOULE_VIDEO"] = [c for c in cols if c.startswith("foule__")]
        b["FOULE_THEME"] = [c for c in cols if c.startswith("theme__")]
    return b


class Context:
    """Table d'analyse, faits sans label, rôles des plis (identiques à foule.py)."""
    def __init__(self, d: pd.DataFrame, theme_of: dict):
        self.d, self.theme_of = d, theme_of
        self.people = d.participant.astype(str).to_numpy()
        self.vid = d.video.astype(str).to_numpy()
        self.y = {tg: d[f"y_{tg}"].to_numpy(float) for tg in TARGETS}
        folds = L.participant_folds(d[["participant"]].to_dict("records"))
        self.roles = [L.neural_split(self.people, tr, te, f) for f, (tr, te) in enumerate(folds)]
        self.set_facts(d)

    def set_facts(self, d: pd.DataFrame) -> None:
        facts, cols = X.perceive(d)
        self.facts, self.cols = facts, cols
        self.banks = bank_columns(cols)
        self.Xb = {b: facts[c].to_numpy(float) for b, c in self.banks.items()}
        self.Xall = facts[cols].to_numpy(float)
        self.Xbody = facts[[c for b in BODY for c in self.banks[b]]].to_numpy(float)
        self.raw = {b: d[[c for c in L.NN_FEATURES if c.startswith(RAW_PREFIX[b])]].to_numpy(float) for b in BODY}


# --------------------------------------------------------------------------- ajustements
def fit_logit(Xm: np.ndarray, y: np.ndarray, idx: np.ndarray, C: float) -> tuple:
    idx = idx[np.isfinite(y[idx])]
    mu, sd = Xm[idx].mean(0), Xm[idx].std(0) + 1e-9
    clf = LogisticRegression(C=C, max_iter=400).fit((Xm[idx] - mu) / sd, y[idx].astype(int))
    return mu, sd, clf


def predict_logit(model: tuple, Xm: np.ndarray, idx: np.ndarray) -> np.ndarray:
    mu, sd, clf = model
    return clf.predict_proba((Xm[idx] - mu) / sd)[:, 1]


def mean_subject_auc(score, y, people, idx) -> float:
    per = F.subject_aucs(score, y, people, idx)
    return float(np.mean(list(per.values()))) if per else np.nan


def select_C(Xm, y, people, fit_by_group: dict, g: int, grid, inner: list[int]) -> float:
    """Validation interne PAR THÈMES sur les seuls participants « fit » : apprendre sur les groupes ∉ {g, k}, valider sur
    le groupe k (thèmes non vus). Ni le groupe g, ni les rôles es/comb/test n'interviennent."""
    best, best_c = -np.inf, grid[0]
    for C in grid:
        aucs = []
        for k in inner:
            tr = np.concatenate([fit_by_group[h] for h in fit_by_group if h not in (g, k)])
            va = fit_by_group[k]
            sc = np.full(len(y), np.nan)
            sc[va] = predict_logit(fit_logit(Xm, y, tr, C), Xm, va)
            aucs.append(mean_subject_auc(sc, y, people, va))
        if np.nanmean(aucs) > best:
            best, best_c = np.nanmean(aucs), C
    return best_c


def density_stats(Z: np.ndarray) -> tuple:
    mu = Z.mean(0)
    a = Z - mu
    cov = a.T @ a / max(1, len(a) - 1) + .1 * np.eye(Z.shape[1])
    prec = np.linalg.inv(cov)
    q = max(float(np.quantile(((a @ prec) * a).sum(1), .90)), .1)
    return mu, prec, q


def novelty(Z: np.ndarray, dens: tuple) -> np.ndarray:
    mu, prec, q = dens
    a = Z - mu
    return np.clip(((a @ prec) * a).sum(1) / q - 1, 0, None)


def fit_fusion(P, NOV, y, density: bool, steps: int = 60) -> tuple[t.Tensor, t.Tensor]:
    """Fiabilités r_b et transport K appris sur les essais « comb » (autres groupes de thèmes) : entropie croisée de s."""
    ok = np.isfinite(y)
    p, nov, yy = t.tensor(P[ok]), t.tensor(NOV[ok]) if density else None, t.tensor(y[ok])
    r_logit = t.full((P.shape[1],), 2.0, requires_grad=True)
    k_logit = (5 * t.eye(2)).clone().requires_grad_(True)
    opt = t.optim.LBFGS([r_logit, k_logit], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = noesis_forward(p, nov, r_logit, k_logit)["s"].clamp(1e-6, 1 - 1e-6)
        loss = t.nn.functional.binary_cross_entropy(s, yy) + 1e-3 * (k_logit ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return r_logit.detach(), k_logit.detach()


def fit_ensemble(P, y, steps: int = 60) -> t.Tensor:
    ok = np.isfinite(y)
    p, yy = t.tensor(P[ok]), t.tensor(y[ok])
    w = t.zeros(P.shape[1], requires_grad=True)
    opt = t.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        q = (p * t.softmax(w, 0)).sum(1).clamp(1e-6, 1 - 1e-6)
        loss = t.nn.functional.binary_cross_entropy(q, yy)
        loss.backward()
        return loss
    opt.step(closure)
    return t.softmax(w.detach(), 0)


# --------------------------------------------------------------------------- isolation non supervisée
def dissonance_matrix(P: np.ndarray) -> np.ndarray:
    """D_ij moyen sur les essais et les deux classes : (1 - (1 - p_i)(1 - p_j)) (1 - p_i p_j)."""
    B = P.shape[1]
    out = np.zeros((B, B))
    for Q in (P, 1 - P):
        a, b = Q[:, :, None], Q[:, None, :]
        out += ((1 - (1 - a) * (1 - b)) * (1 - a * b)).mean(0)
    return out / 2


def isolation_statistic(P: np.ndarray) -> tuple[float, int]:
    D = dissonance_matrix(P)
    Ck = D.sum(1) - np.diag(D)
    order = np.sort(Ck)
    return float(order[-1] - order[-2]), int(np.argmax(Ck))


def dead_banks(raw: dict, rows: np.ndarray, names: list[str]) -> list[int]:
    """Banque du corps « morte » pour un participant : au moins la moitié de ses traces brutes sans aucune variation."""
    out = []
    for j, b in enumerate(names):
        if b in raw and len(rows) > 2:
            x = raw[b][rows]
            n = np.isfinite(x).sum(0)               # trace absente (aucune valeur finie : capteur manquant) = morte ;
            m = np.nansum(x, 0) / np.maximum(n, 1)  # np.nanstd y rendait NaN (« Degrees of freedom <= 0 ») et
            sd = np.sqrt(np.nansum((x - m) ** 2, 0) / np.maximum(n, 1))   # NaN < 1e-9 est faux : jamais isolée
            if np.mean((n == 0) | (sd < 1e-9)) >= .5:
                out.append(j)
    return out


def session_rows(people_te: np.ndarray) -> int:
    """Taille typique d'une session testée (essais d'un participant dans UNE cellule) : effectifs seuls, sans note."""
    return int(np.median(np.unique(people_te, return_counts=True)[1])) if len(people_te) else 0


def isolation_threshold(P_es: np.ndarray, people_es: np.ndarray, rng: np.random.Generator, n_boot: int,
                        n_rows: int | None = None) -> float:
    """99e centile de la statistique de dissonance sur des sessions rééchantillonnées de participants « es » (propres).
    n_rows : taille des sessions rééchantillonnées, celle des sessions testées (un seul groupe de thèmes, alors que les
    essais « es » d'un participant couvrent les trois autres) ; sinon la statistique nulle serait trop concentrée."""
    ids = np.unique(people_es)
    if not len(ids):
        return np.inf
    vals = []
    for _ in range(n_boot):
        rows = np.flatnonzero(people_es == rng.choice(ids))
        vals.append(isolation_statistic(P_es[rng.choice(rows, n_rows or len(rows))])[0])
    return float(np.quantile(vals, .99))


# --------------------------------------------------------------------------- protocole par partition
MODELS = ("ridge47", "ridge141", "ensemble", "noesis", "noesis_u", "noesis_corps")


def _concat(parts) -> np.ndarray:
    parts = [np.asarray(x, int) for x in parts if len(x)]
    return np.concatenate(parts) if parts else np.zeros(0, int)


def crisp_threshold(states: dict) -> float:
    """Seuil du squelette booléen, SANS label : maximise la part d'essais à IN unique qui suit la décision continue."""
    s, ip, op = states["s"], states["I_p"], states["O_p"]
    best = (-1.0, .15)
    for q in np.linspace(.025, .65, 26):
        hi, lo = ip >= q, op >= q
        ok = (hi ^ lo) & (hi == (s > .5))
        if ok.mean() > best[0]:
            best = (float(ok.mean()), float(q))
    return best[1]


def apply_cell(ob: dict, Pr, NOVr, rows, people, raw, isolate: bool) -> tuple[dict, dict]:
    """Sorties d'une cellule sur des essais (entrées éventuellement corrompues). Isolation : banque morte (traces plates)
    ou dissonance au-dessus du seuil calibré ; fiabilité r_k = 0 pour tout le participant, sans label ni copie propre."""
    mask = np.ones_like(Pr)
    flags = {}
    if isolate:
        for p in np.unique(people[rows]):
            ix = people[rows] == p
            flagged = set(dead_banks(raw, rows[ix], list(ob["names"])))
            stat, k = isolation_statistic(Pr[ix])
            if stat > ob["thr"]:
                flagged.add(k)
            for j in flagged:
                mask[ix, j] = 0
            flags[p] = sorted(flagged)
    outs = {}
    for name, (r_logit, k_logit), dens, nb in (("noesis", ob["fusion"], True, Pr.shape[1]),
                                               ("noesis_u", ob["fusion_u"], False, Pr.shape[1]),
                                               ("noesis_corps", ob["fusion_corps"], True, len(BODY))):
        o = noesis_forward(t.tensor(Pr[:, :nb]), t.tensor(NOVr[:, :nb]) if dens else None, r_logit, k_logit,
                           t.tensor(mask[:, :nb]))
        outs[name] = {k: v.detach().numpy() for k, v in o.items() if v.dim() == 1}
    w = ob["ens"].numpy()[None, :] * mask
    outs["ensemble"] = {"s": (Pr * w).sum(1) / np.clip(w.sum(1), 1e-9, None)}
    return outs, flags


def pair_arguments(ctx: Context, y, s: dict, tg, fit_by_group: dict, ob: dict, g: int, groups: list, n: int) -> tuple:
    """Second ordre strict : arguments es/comb du groupe h ≠ g produits par un encodeur « paire » (g, h) ajusté sur les
    participants « fit » des thèmes ∉ {g, h}, avec le C déjà choisi pour la cellule (f, g) (sélection sans le groupe g).
    Ainsi aucune note du groupe g, de QUICONQUE, n'entre dans la fusion, l'ensemble ou les seuils de la cellule (f, g)."""
    names = list(ob["names"])
    Pc, Nc = np.full((n, len(names)), np.nan), np.full((n, len(names)), np.nan)
    used = []
    for h in groups:
        if h == g:
            continue
        rows_h = _concat(s[r][tg[s[r]] == h] for r in ("es", "comb"))
        fit_gh = _concat(fit_by_group[k] for k in groups if k not in (g, h))
        for j, b in enumerate(names):
            m = fit_logit(ctx.Xb[b], y, fit_gh, ob["banks"][b][2])
            dens = density_stats((ctx.Xb[b][fit_gh] - m[0]) / m[1])
            Pc[rows_h, j] = predict_logit(m, ctx.Xb[b], rows_h)
            Nc[rows_h, j] = novelty((ctx.Xb[b][rows_h] - m[0]) / m[1], dens)
        used.append({"cell": None, "objet": f"encodeurs_paire_{g}_{h}", "rows": fit_gh, "test": ob["test"], "group": g})
    return Pc, Nc, used


def run_partition(ctx: Context, split: int, target: str, quick: bool, rng: np.random.Generator,
                  log=print, strict: bool | None = None) -> dict:
    """Une partition de thèmes, une cible. Arguments stockés PAR PLI (un essai « comb » d'un pli est « test » d'un
    autre) ; la sortie « P »/« NOV » ne garde, pour chaque essai, que les arguments de SA cellule de test."""
    strict = STRICT_SECOND_ORDER if strict is None else strict
    y, people = ctx.y[target], ctx.people
    tg = F.theme_groups(ctx.vid, ctx.theme_of, L.SEED + split)
    themes = ctx.d.theme.astype(str).to_numpy()
    groups = list(range(F.THEME_GROUPS))
    grid = (1e-3, 1e-2) if quick else C_GRID
    names = list(ctx.banks)
    n, B = len(y), len(names)
    P_out, NOV_out = np.full((n, B), np.nan), np.full((n, B), np.nan)
    scores = {m: np.full(n, np.nan) for m in MODELS}
    states = {m: {} for m in ("noesis", "noesis_u", "noesis_corps")}
    cell = np.full(n, -1)
    cells, used = {}, []
    for f in ([0] if quick else range(len(ctx.roles))):
        s = ctx.roles[f]
        P, NOV = np.full((n, B), np.nan), np.full((n, B), np.nan)       # arguments du pli f seulement
        fit_by_group = {h: s["fit"][(tg[s["fit"]] == h) & np.isfinite(y[s["fit"]])] for h in groups}
        objs = {}
        for g in groups:
            inner = [h for h in groups if h != g][:1 if quick else 3]
            fit = _concat(fit_by_group[h] for h in groups if h != g)
            rows_g = _concat(s[r][tg[s[r]] == g] for r in ("es", "comb", "test"))
            test_g = s["test"][tg[s["test"]] == g]
            cell[test_g] = f * F.THEME_GROUPS + g
            ob = {"names": names, "banks": {}, "test": test_g}
            for j, b in enumerate(names):
                C = select_C(ctx.Xb[b], y, people, fit_by_group, g, grid, inner)
                m = fit_logit(ctx.Xb[b], y, fit, C)
                dens = density_stats((ctx.Xb[b][fit] - m[0]) / m[1])
                ob["banks"][b] = (m, dens, C)
                P[rows_g, j] = predict_logit(m, ctx.Xb[b], rows_g)
                NOV[rows_g, j] = novelty((ctx.Xb[b][rows_g] - m[0]) / m[1], dens)
            for name, Xm in (("ridge47", ctx.Xbody), ("ridge141", ctx.Xall)):
                C = select_C(Xm, y, people, fit_by_group, g, grid, inner)
                ob[name] = (fit_logit(Xm, y, fit, C), C)
                scores[name][test_g] = predict_logit(ob[name][0], Xm, test_g)
            used.append({"cell": (f, g), "objet": "encodeurs+scaler+densite+selection_C", "rows": fit,
                         "test": test_g, "group": g})
            ob["fit"] = fit
            objs[g] = ob
        for g in groups:                            # fusion, ensemble, seuils : autres groupes de thèmes seulement
            ob = objs[g]
            comb_o = _concat(s["comb"][tg[s["comb"]] == h] for h in groups if h != g)
            es_o = _concat(s["es"][tg[s["es"]] == h] for h in groups if h != g)
            if strict:                              # arguments es/comb sans aucune note du groupe g
                Pc, Nc, prov = pair_arguments(ctx, y, s, tg, fit_by_group, ob, g, groups, n)
            else:                                   # arguments des cellules (f, h) : leurs encodeurs ont vu le groupe g
                Pc, Nc = P, NOV
                prov = [{"objet": f"encodeurs_cellule_{h}_pour_comb", "rows": objs[h]["fit"]} for h in groups if h != g]
            used += [{**u, "cell": (f, g), "test": ob["test"], "group": g} for u in prov]
            ob["fusion"] = fit_fusion(Pc[comb_o], Nc[comb_o], y[comb_o], density=True)
            ob["fusion_u"] = fit_fusion(Pc[comb_o], Nc[comb_o], y[comb_o], density=False)
            ob["fusion_corps"] = fit_fusion(Pc[comb_o][:, :len(BODY)], Nc[comb_o][:, :len(BODY)], y[comb_o], density=True)
            ob["ens"] = fit_ensemble(Pc[comb_o], y[comb_o])
            te = ob["test"]
            ob["thr"] = isolation_threshold(Pc[es_o], people[es_o], rng, 60 if quick else 300,
                                            session_rows(people[te]))
            es_states = noesis_forward(t.tensor(Pc[es_o]), t.tensor(Nc[es_o]), *ob["fusion"])
            ob["crisp"] = crisp_threshold({k: v.detach().numpy() for k, v in es_states.items() if v.dim() == 1})
            used += [{"cell": (f, g), "objet": "fusion+ensemble", "rows": comb_o, "test": ob["test"], "group": g},
                     {"cell": (f, g), "objet": "seuils_dissonance+booleen", "rows": es_o, "test": ob["test"], "group": g}]
            outs, _ = apply_cell(ob, P[te], NOV[te], te, people, ctx.raw, isolate=False)
            for m_, o in outs.items():
                scores[m_][te] = o["s"]
                if m_ in states:
                    for k, v in o.items():
                        states[m_].setdefault(k, np.full(n, np.nan))[te] = v
            P_out[te], NOV_out[te] = P[te], NOV[te]
            cells[(f, g)] = ob
        log(f"  tirage {split} {target} pli {f} : 4 cellules")
    return {"tg": tg, "cell": cell, "scores": scores, "states": states, "P": P_out, "NOV": NOV_out, "cells": cells,
            "used": used, "themes": themes, "strict": strict}


# --------------------------------------------------------------------------- métriques
def per_subject(score, y, people, idx) -> dict:
    return F.subject_aucs(np.asarray(score, float), y, people, idx)


def bank_aucs(part: dict, y, people, idx, names: list[str]) -> dict:
    """Leçon 6 : AUC par sujet de chaque banque seule (arguments de SA cellule de test). Une fusion qui dépasse
    nettement sa meilleure banque seule est un signal d'alerte de fuite."""
    return {f"banque_{b}": per_subject(part["P"][:, j], y, people, idx) for j, b in enumerate(names)}


def ece_brier(p, y, idx, bins: int = 10) -> dict:
    ok = idx[np.isfinite(p[idx]) & np.isfinite(y[idx])]
    pp, yy = np.clip(p[ok], 0, 1), y[ok]
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(pp, edges) - 1, 0, bins - 1)
    ece = sum(abs(yy[k == b].mean() - pp[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any())
    return {"ece": round(float(ece), 4), "brier": round(float(np.mean((pp - yy) ** 2)), 4)}


def selective_auc(score, unc, y, people, idx) -> dict:
    """AUC par sujet sur les essais gardés : chaque participant garde la part c de ses essais les moins incertains."""
    out = {}
    for c in COVERAGES:
        keep = []
        for p in np.unique(people[idx]):
            ix = idx[(people[idx] == p) & np.isfinite(unc[idx])]
            keep.append(ix[np.argsort(unc[ix], kind="stable")[:max(2, int(np.ceil(c * len(ix))))]])
        out[str(c)] = round(mean_subject_auc(score, y, people, _concat(keep)), 4)
    return out


# --------------------------------------------------------------------------- pannes de capteurs (tirage 0)
def corrupted_inputs(ctx: Context, part: dict, kind: str, frac: float, rng: np.random.Generator) -> tuple:
    """Banques corrompues pour les participants de test (débranchement GSR au niveau brut puis z robuste recalculé ;
    inversion ou bruit σ = 4 sur EEG ; bruit σ = 4 sur la foule de la vidéo). Rend (Xb, Xbody, Xall, raw)."""
    te = np.flatnonzero(part["cell"] >= 0)
    if kind == "gsr_off":
        d2 = ctx.d.copy()
        gsr = [c for c in L.NN_FEATURES if c.startswith("gsr_")]
        hit = te[rng.random(len(te)) < frac] if frac < 1 else te
        d2.loc[d2.index[hit], gsr] = 0.0
        tmp = Context.__new__(Context)
        tmp.d = d2
        Context.set_facts(tmp, d2)
        return tmp.Xb, tmp.Xbody, tmp.Xall, tmp.raw
    Xb = {b: v.copy() for b, v in ctx.Xb.items()}
    bank = "EEG" if kind.startswith("eeg") else "FOULE_VIDEO"
    if kind.endswith("invert"):
        Xb[bank][te] = -Xb[bank][te]
    else:
        Xb[bank][te] = Xb[bank][te] + rng.normal(0, 4, Xb[bank][te].shape)
    body = np.hstack([Xb[b] for b in BODY])
    return Xb, body, np.hstack([Xb[b] for b in ctx.banks]), ctx.raw


def rescore(ctx: Context, part: dict, y, Xb, Xbody, Xall, raw, isolate: bool) -> tuple[dict, dict, dict]:
    """Rejoue chaque cellule sur des entrées (éventuellement corrompues). Les drapeaux d'isolation sont rendus PAR
    SESSION (participant, cellule) : un participant de test apparaît dans les quatre cellules de son pli."""
    n = len(y)
    sc = {m: np.full(n, np.nan) for m in MODELS}
    unc = {}
    flags = {}
    for (f, g), ob in part["cells"].items():
        te = ob["test"]
        Pr = np.column_stack([predict_logit(ob["banks"][b][0], Xb[b], te) for b in ob["names"]])
        Nr = np.column_stack([novelty((Xb[b][te] - ob["banks"][b][0][0]) / ob["banks"][b][0][1], ob["banks"][b][1])
                              for b in ob["names"]])
        outs, fl = apply_cell(ob, Pr, Nr, te, ctx.people, raw, isolate)
        flags.update({(p, f, g): v for p, v in fl.items()})
        for m_, o in outs.items():
            sc[m_][te] = o["s"]
            for k in ("V", "D", "U_p"):
                if k in o:
                    unc.setdefault(f"{m_}_{k}", np.full(n, np.nan))[te] = o[k]
        sc["ridge47"][te] = predict_logit(ob["ridge47"][0], Xbody, te)
        sc["ridge141"][te] = predict_logit(ob["ridge141"][0], Xall, te)
    return sc, unc, flags


# --------------------------------------------------------------------------- certificats
def certificate(ob: dict, Pr: np.ndarray, Nr: np.ndarray, mask: np.ndarray, truth: float) -> dict:
    names = list(ob["names"])
    r_logit, k_logit = ob["fusion"]
    st = noesis_forward(t.tensor(Pr[None]), t.tensor(Nr[None]), r_logit, k_logit, t.tensor(mask[None]))
    dec = bool(st["s"].item() > .5)

    def decision(keep):
        mk = np.zeros(len(names))
        mk[list(keep)] = mask[list(keep)]
        o = noesis_forward(t.tensor(Pr[None]), t.tensor(Nr[None]), r_logit, k_logit, t.tensor(mk[None]))
        return bool(o["s"].item() > .5), float(o["s"].item())
    import itertools
    alive = [j for j in range(len(names)) if mask[j] > 0]
    suff = next((sub for k in range(1, len(alive) + 1) for sub in itertools.combinations(alive, k)
                 if decision(sub)[0] == dec and abs(decision(sub)[1] - .5) > 1e-3), None)

    def flips(sub):                     # s = 0,5 (toutes les banques retirées) : abstention, pas une bascule vers « bas »
        d_, s_ = decision([j for j in alive if j not in sub])
        return d_ != dec and abs(s_ - .5) > 1e-3
    flip = next((sub for k in range(1, len(alive) + 1) for sub in itertools.combinations(alive, k) if flips(sub)), None)
    return {"banques": {b: {"p_haut": round(float(Pr[j]), 3), "I": round(float(st["I_b"][0, j]), 3),
                            "O": round(float(st["O_b"][0, j]), 3),
                            "U": round(float(1 - st["I_b"][0, j] - st["O_b"][0, j]), 3),
                            "r": round(float(t.sigmoid(r_logit)[j]), 3), "isolee": bool(mask[j] == 0)}
                        for j, b in enumerate(names)},
            "fusion": {k: round(float(st[k].item()), 3) for k in ("S_I", "S_O", "V", "D", "I_p", "O_p", "U_p", "s")},
            "decision": "haut" if dec else "bas", "verite": None if not np.isfinite(truth) else ("haut" if truth else "bas"),
            "sous_ensemble_suffisant": [names[j] for j in suff] if suff else None,
            "sous_ensemble_basculant": [names[j] for j in flip] if flip else None}


# --------------------------------------------------------------------------- références (NOESIS-X, S2 + décalage)
def load_refs(ctx: Context, refs0: Path | None, refs12: Path | None) -> dict:
    """Scores essai par essai des références, alignés sur la table : tirage 0 = job GPU (témoignages neuronaux),
    tirages 1-2 = rejeu local de foule.py (témoignages ridge, comme sur le GPU)."""
    out = {}
    keys = ctx.d[["participant", "recording", "video"]].astype(str)
    for split, path in ((0, refs0), (1, refs12 / "predictions_tirage1.tsv" if refs12 else None),
                        (2, refs12 / "predictions_tirage2.tsv" if refs12 else None)):
        if path is None or not Path(path).is_file():
            continue
        r = pd.read_csv(path, sep="\t", low_memory=False).astype({"participant": str, "recording": str, "video": str})
        r = r[r.cellule >= 0].drop_duplicates(["participant", "recording", "video"])
        m = keys.merge(r, on=["participant", "recording", "video"], how="left")
        out[split] = {"cellule": m.cellule.to_numpy(float)}
        for tg in TARGETS:
            for name, col in (("noesis_x", f"noesis_x_{tg}"), ("s2_decal", f"noesis_foule_decal_0.5_{tg}")):
                if col in m:
                    out[split][f"{name}_{tg}"] = m[col].to_numpy(float)
    return out


# --------------------------------------------------------------------------- expériences
def experiments(ctx: Context, refs: dict, quick: bool, out: Path, log=print) -> dict:
    t0 = time.monotonic()
    rng = np.random.default_rng(L.SEED)
    people = ctx.people
    res = {"protocole": {"essais": len(ctx.d), "participants": int(len(set(people))), "videos": int(len(set(ctx.vid))),
                         "rapide": quick, "grille_C": (1e-3, 1e-2) if quick else C_GRID,
                         "second_ordre_strict": STRICT_SECOND_ORDER},
           "exp1": {}, "exp2": {}, "exp3": {}, "exp4": {}, "fuites": {"violations": 0, "verifications": 0}}
    parts, per_all = {}, {}
    for split in ([0] if quick else [0, 1, 2]):
        for tg in TARGETS:
            part = run_partition(ctx, split, tg, quick, rng, log)
            parts[(split, tg)] = part
            y = ctx.y[tg]
            idx = np.flatnonzero(part["cell"] >= 0)
            per = {m: per_subject(part["scores"][m], y, people, idx) for m in MODELS}
            if split in refs:
                same = np.mean(refs[split]["cellule"][idx] == part["cell"][idx])
                res["protocole"][f"accord_cellules_ref_tirage{split}"] = round(float(same), 4)
                for name in ("noesis_x", "s2_decal"):
                    if f"{name}_{tg}" in refs[split]:
                        per[name] = per_subject(refs[split][f"{name}_{tg}"], y, people, idx)
            for u in part["used"]:                 # assertions anti-fuite (identifiants)
                rows, te = u["rows"], u["test"]
                bad_p = set(people[rows]) & set(people[te])
                bad_t = set(part["themes"][rows]) & set(part["themes"][te])
                res["fuites"]["verifications"] += 1
                res["fuites"]["violations"] += int(bool(bad_p) or bool(bad_t))
            per.update(bank_aucs(part, y, people, idx, list(ctx.banks)))
            block = {m: F.summary(v) for m, v in per.items()}
            for a, b in (("noesis", "ridge141"), ("noesis", "ensemble"), ("noesis", "noesis_x"), ("noesis", "s2_decal"),
                         ("noesis_u", "noesis"), ("noesis_corps", "ridge47")):
                if a in per and b in per:
                    block[f"{a}_contre_{b}"] = F.summary(per[a], per[b]).get("delta")
            best = max((m for m in per if m.startswith("banque_")), key=lambda m: block[m]["auc"] or 0)
            block["meilleure_banque"] = best             # leçon 6 : choisie sur le test, donc alarme prudente
            for a in ("noesis", "ensemble"):
                block[f"{a}_contre_meilleure_banque"] = F.summary(per[a], per[best]).get("delta")
            # Métrique de foule.py : rang-probit par sujet ET par cellule. L'AUC brute mélange les quatre cellules d'un
            # sujet ; leurs décalages suivent les notes des AUTRES groupes (vidéos partagées) : biais négatif sous
            # l'hypothèse nulle (synthétique nul : noesis 0,477 brut, z = -3,3, 32 graines ; 0,496 intra-cellule, 24).
            block["intra_cellule"] = {m: F.summary(per_subject(F.cell_probit(part["scores"][m], people, part["cell"]),
                                                               y, people, idx))["auc"] for m in MODELS}
            res["exp1"][f"tirage{split}_{tg}"] = block
            per_all[(split, tg)] = per
            out.mkdir(parents=True, exist_ok=True)     # scores essai par essai : comparaison locale aux références
            pd.DataFrame({"participant": people, "recording": ctx.d.recording.astype(str).to_numpy(), "video": ctx.vid,
                          "cellule": part["cell"], "y": y, **part["scores"]}).to_csv(
                out / f"scores_tirage{split}_{tg}.tsv", sep="\t", index=False)
            log(f"[AI] tirage {split} {tg} : " + " | ".join(f"{m} {block[m]['auc']}" for m in per))
    for tg in TARGETS:                             # moyenne des tirages : AUC par sujet moyennée sur les tirages
        splits = [s for s in (0, 1, 2) if (s, tg) in per_all]
        common = set.intersection(*[set(per_all[(s, tg)]) for s in splits])
        avg = {m: {p: float(np.mean([per_all[(s, tg)][m][p] for s in splits if p in per_all[(s, tg)][m]]))
                   for p in set().union(*[per_all[(s, tg)][m].keys() for s in splits if m in per_all[(s, tg)]])}
               for m in common}
        res["exp1"][f"moyenne_{tg}"] = {m: F.summary(v) for m, v in avg.items()}

    # ---- expérience 2 : pannes (tirage 0)
    scen = [("propre", None, 0.0), ("gsr_off", "gsr_off", .25), ("gsr_off", "gsr_off", .5), ("gsr_off", "gsr_off", 1.0),
            ("eeg_invert", "eeg_invert", 1.0), ("eeg_noise", "eeg_noise", 1.0), ("foule_noise", "foule_noise", 1.0)]
    if quick:
        scen = [scen[0], scen[2], scen[5]]
    flat = {p for p in np.unique(people) if dead_banks(ctx.raw, np.flatnonzero(people == p), ["PEAU_RESP"])}
    res["exp2"]["gsr_plate_native"] = sorted(flat)
    unc_store = {}
    for tg in TARGETS:
        part, y = parts[(0, tg)], ctx.y[tg]
        idx = np.flatnonzero(part["cell"] >= 0)
        test_people = set(people[idx])
        rows_out = {}
        for label, kind, frac in scen:
            X_ = (ctx.Xb, ctx.Xbody, ctx.Xall, ctx.raw) if kind is None else corrupted_inputs(ctx, part, kind, frac, rng)
            for iso in (False, True):
                sc, unc, flags = rescore(ctx, part, y, *X_, isolate=iso)
                key = f"{label}_{frac}_{'isolation' if iso else 'brut'}"
                row = {m: F.summary(per_subject(sc[m], y, people, idx))["auc"] for m in MODELS}
                if iso:
                    target_bank = {"gsr_off": 2, "eeg_invert": 0, "eeg_noise": 0, "foule_noise": 3}.get(kind)
                    healthy = [v for k, v in flags.items() if k[0] not in flat]          # sessions (participant, cellule)
                    if kind is None:
                        row["fausses_alertes"] = round(float(np.mean([bool(v) for v in healthy])), 4) if healthy else None
                        fl = [p for p in test_people if p in flat]
                        fl_s = [v for k, v in flags.items() if k[0] in flat]
                        row["gsr_plate_detectee"] = round(float(np.mean([2 in v for v in fl_s])), 4) if fl_s else None
                        for m in ("noesis", "ensemble"):
                            rows_out[f"plats_{m}_isolation"] = F.summary(per_subject(sc[m], y, people, idx[np.isin(people[idx], fl)]))["auc"] if fl else None
                    else:
                        row["isolation_correcte"] = round(float(np.mean([target_bank in v for v in flags.values()])), 4)
                elif kind is None:
                    fl = [p for p in test_people if p in flat]
                    for m in ("noesis", "ensemble", "ridge141"):
                        rows_out[f"plats_{m}_brut"] = F.summary(per_subject(sc[m], y, people, idx[np.isin(people[idx], fl)]))["auc"] if fl else None
                rows_out[key] = row
                if label in ("propre", "eeg_noise") and not iso:
                    unc_store[(tg, label)] = (sc, unc)
        res["exp2"][tg] = rows_out
        log(f"[AI] pannes {tg} : " + " | ".join(f"{k} noesis {v['noesis']}" for k, v in rows_out.items() if isinstance(v, dict)))

    # ---- expérience 3 : calibration et abstention sélective (tirage 0)
    for tg in TARGETS:
        part, y = parts[(0, tg)], ctx.y[tg]
        idx = np.flatnonzero(part["cell"] >= 0)
        blk = {"calibration": {m: ece_brier(part["scores"][m], y, idx) for m in MODELS}}
        for label in ("propre", "eeg_noise"):
            if (tg, label) not in unc_store:
                continue
            sc, unc = unc_store[(tg, label)]
            crit = {"marge_noesis": (sc["noesis"], -np.abs(sc["noesis"] - .5)),
                    "vacuite": (sc["noesis"], unc["noesis_V"]), "dissonance": (sc["noesis"], unc["noesis_D"]),
                    "U_p_densite": (sc["noesis"], unc["noesis_U_p"]), "U_p_sans_densite": (sc["noesis_u"], unc["noesis_u_U_p"]),
                    "marge_ridge141": (sc["ridge141"], -np.abs(sc["ridge141"] - .5)),
                    "marge_ensemble": (sc["ensemble"], -np.abs(sc["ensemble"] - .5))}
            blk[f"selectif_{label}"] = {k: selective_auc(s_, u_, y, people, idx) for k, (s_, u_) in crit.items()}
        res["exp3"][tg] = blk

    # ---- expérience 4 : squelette booléen et certificats (tirage 0, valence)
    part, y = parts[(0, "valence")], ctx.y["valence"]
    agree, unique = [], []
    certs = {}
    for (f, g), ob in part["cells"].items():
        te = ob["test"]
        st = {k: part["states"]["noesis"][k][te] for k in ("s", "I_p", "O_p")}
        hi, lo = st["I_p"] >= ob["crisp"], st["O_p"] >= ob["crisp"]
        u = hi ^ lo
        unique.append(u)
        agree.append(hi[u] == (st["s"][u] > .5))
    unique, agree = np.concatenate(unique), np.concatenate(agree)
    res["exp4"]["booleen"] = {"couverture_IN_unique": round(float(unique.mean()), 4),
                              "accord_continu": round(float(agree.mean()), 4) if len(agree) else None}
    P, Nv = part["P"], part["NOV"]
    idx = np.flatnonzero(part["cell"] >= 0)
    cell_of = {i: (int(part["cell"][i]) // F.THEME_GROUPS, int(part["cell"][i]) % F.THEME_GROUPS) for i in idx}
    s_all = part["scores"]["noesis"]
    picks = {}
    fl_rows = [i for i in idx if people[i] in flat]
    if fl_rows:
        picks["gsr_plate"] = fl_rows[0]
    body, crowd = np.nanmean(P[idx, :3], 1) - .5, np.nanmean(P[idx, 3:], 1) - .5
    picks["conflit_corps_foule"] = int(idx[np.argmax(-body * crowd)])
    ok = idx[np.isfinite(y[idx]) & ((s_all[idx] > .5) == (y[idx] == 1))]
    picks["typique"] = int(ok[np.argsort(np.abs(s_all[ok] - .5))[len(ok) // 2]])
    for name, i in picks.items():
        ob = part["cells"][cell_of[i]]
        rows_p = ob["test"][people[ob["test"]] == people[i]]
        mask = np.ones(P.shape[1])
        for j in dead_banks(ctx.raw, rows_p, list(ob["names"])):
            mask[j] = 0
        stat, k = isolation_statistic(P[rows_p])
        if stat > ob["thr"]:
            mask[k] = 0
        certs[name] = {"participant": people[i], "video": ctx.vid[i], **certificate(ob, P[i], Nv[i], mask, y[i])}
    res["exp4"]["certificats"] = certs
    res["temps_s"] = round(time.monotonic() - t0, 1)
    figures(res, out)
    return res


def figures(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"ridge47": "#999999", "ridge141": "#56B4E9", "ensemble": "#E69F00", "noesis": "#009E73",
           "noesis_u": "#0072B2", "noesis_corps": "#CC79A7", "noesis_x": "#D55E00", "s2_decal": "#000000"}
    lab = {"ridge47": "Ridge corps (47)", "ridge141": "Ridge complet (141)", "ensemble": "Ensemble de banques",
           "noesis": "NOESIS-AI v2", "noesis_u": "NOESIS-AI v2 (sans densité)", "noesis_corps": "NOESIS-AI v2 corps seul",
           "noesis_x": "NOESIS-X (référence)", "s2_decal": "S2 + décalage (référence)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, tg in zip(axes, TARGETS):
        keys = [k for k in (f"tirage0_{tg}", f"tirage1_{tg}", f"tirage2_{tg}", f"moyenne_{tg}") if k in res["exp1"]]
        models = [m for m in col if any(m in res["exp1"][k] for k in keys)]
        for j, m in enumerate(models):
            xs, ys, lo, hi = [], [], [], []
            for i, k in enumerate(keys):
                b = res["exp1"][k].get(m)
                if b and b.get("auc") is not None:
                    ci = b.get("ic95") or [b["auc"], b["auc"]]
                    xs.append(i + (j - len(models) / 2) * .09); ys.append(b["auc"]); lo.append(b["auc"] - ci[0]); hi.append(ci[1] - b["auc"])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=5, color=col[m], label=lab[m], capsize=2)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k.split("_")[0].replace("tirage", "partition ").replace("moyenne", "moyenne") for k in keys])
        ax.axhline(.5, color="#cccccc", lw=1)
        ax.set_title(tg)
        ax.set_ylabel("AUC moyenne par sujet (IC 95 %)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig1_cross_partition.{ext}", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, tg in zip(axes, TARGETS):
        rows = res["exp2"].get(tg, {})
        scen = [k for k in rows if isinstance(rows[k], dict) and k.endswith("_brut")]
        for m, iso in (("ridge141", False), ("ensemble", False), ("ensemble", True), ("noesis", False), ("noesis", True)):
            ys = [rows[k.replace("_brut", "_isolation") if iso else k][m] for k in scen]
            ax.plot(range(len(scen)), ys, "o-" if iso else "o--", color=col[m], label=f"{lab[m]}{' + isolation' if iso else ''}")
        ax.set_xticks(range(len(scen)))
        ax.set_xticklabels([k.replace("_brut", "").replace("_", " ") for k in scen], rotation=30, ha="right", fontsize=7)
        ax.set_title(f"{tg} : pannes sur les participants de test")
        ax.set_ylabel("AUC moyenne par sujet")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_fault_robustness.{ext}", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for r, tg in enumerate(TARGETS):
        for c, label in enumerate(("propre", "eeg_noise")):
            ax = axes[r, c]
            curves = res["exp3"].get(tg, {}).get(f"selectif_{label}", {})
            for k, v in curves.items():
                ax.plot([float(x) for x in v], list(v.values()), "o-", ms=3, label=k)
            ax.set_title(f"{tg}, {'données propres' if label == 'propre' else 'EEG bruité (σ = 4)'}")
            ax.set_xlabel("couverture")
            ax.set_ylabel("AUC sélective par sujet")
            ax.invert_xaxis()
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig3_calibration_abstention.{ext}", dpi=200)
    plt.close(fig)


def run(data_dir: Path, out_dir: Path) -> dict:
    """Job GPU (job.json "ai") : extraction identique à l'étape F (rated_features.tsv, 20 227 essais uniques), puis
    passe rapide écrite d'abord (filet si l'échéance de 3300 s coupe le job), puis protocole complet. Sans références :
    noesis_x / s2_decal se comparent en local à partir des scores_tirage*.tsv exportés."""
    start = time.monotonic()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_path = next(data_dir / n for n in ("labels_train.csv", "labels.csv") if (data_dir / n).is_file())
    L.SUBSET = "all"
    L.TARGET, L.BINARY = "valence", True
    t.set_num_threads(8)
    t.set_default_dtype(t.float64)        # local à l'exécution : l'import ne change rien pour les autres modules
    print(f"[AI] NOESIS-AI v2, racine {data_dir}, labels {label_path.name}", flush=True)
    rated = L.collect_labeled(data_dir, L.index_labels(label_path), {})
    for r in rated:
        r.pop("_tensor", None)
    table = out_dir / "rated_features.tsv"
    pd.DataFrame(rated, columns=["participant", "recording", "marker", "video", "label",
                                 "rating_valence", "rating_arousal", *L.TABLE_FEATURES]).to_csv(table, sep="\t", index=False)
    del rated
    print(f"[AI] extraction {time.monotonic() - start:.0f} s", flush=True)
    d, theme_of = load_table(table, label_path)
    ctx = Context(d, theme_of)
    status = {"status": "RUNNING", "etape": "AI_v2"}
    for quick, name in ((True, "rapide"), (False, "complet")):
        res = experiments(ctx, {}, quick, out_dir / name)
        (out_dir / name / "resultats.json").write_text(json.dumps(L._json_safe(res), ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
        status.update({f"secondes_{name}": res["temps_s"], f"fuites_{name}": res["fuites"]})
        print(f"[AI] passe {name} terminée en {res['temps_s']} s ; fuites : {res['fuites']}", flush=True)
        (out_dir / "status.json").write_text(json.dumps(status, ensure_ascii=False))
    status.update({"status": "COMPLETE", "secondes": round(time.monotonic() - start, 1)})
    (out_dir / "status.json").write_text(json.dumps(status, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="NOESIS-AI v2 sur les traces HABS (banques, pannes, calibration, certificats)")
    ap.add_argument("--table", type=Path, default=Path("out/gpu_f2/rated_features.tsv"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels_train.csv"))
    ap.add_argument("--keys", type=Path, default=Path("out/gpu_x12/foule/predictions.tsv"))
    ap.add_argument("--refs0", type=Path, default=Path("out/gpu_x12/foule/predictions.tsv"))
    ap.add_argument("--refs12", type=Path, default=None, help="dossier du rejeu local (predictions_tirage1/2.tsv)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="tirage 0, pli 0, grille réduite : vérification < 2 min")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t.set_num_threads(4)
    t.set_default_dtype(t.float64)
    d, theme_of = load_table(a.table, a.labels, a.keys if a.keys and a.keys.is_file() else None)
    ctx = Context(d, theme_of)
    refs = load_refs(ctx, a.refs0 if a.refs0 and a.refs0.is_file() else None, a.refs12)
    res = experiments(ctx, refs, a.quick, a.out)
    (a.out / "resultats.json").write_text(json.dumps(L._json_safe(res), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[AI] terminé en {res['temps_s']} s ; fuites : {res['fuites']}", flush=True)


if __name__ == "__main__":
    main()
