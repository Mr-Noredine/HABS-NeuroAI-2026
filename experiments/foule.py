"""Étape F (EXPLORATOIRE, 2026-11-23) : la « foule physiologique » comme argument NOESIS.

Constat local (281 participants) : la physiologie d'une personne décrit surtout la VIDÉO, pas
l'écart de la personne au public. Moyenner les scores physiologiques des AUTRES spectateurs de la
même vidéo (sans leurs notes) débruite cette mesure. On le teste sur des THÈMES vidéo jamais vus.

Protocole (fixé avant le run, voir CRITERE) :
  * plis par participant (legacy.participant_folds, 4 plis) découpés par legacy.neural_split en
    fit / es (arrêt précoce) / comb (poids NOESIS) / test ;
  * x 4 groupes de thèmes (84 thèmes x 3 extraits) : une cellule (pli, groupe) n'apprend que sur
    les autres thèmes ; ses arguments sont calculés pour tous les essais du groupe tenu à part ;
  * arguments « soi » : score du corps de la personne (ridge 47 variables, ShallowConvNet,
    réseau physio, EEGNet) ; arguments « foule » : moyenne des mêmes scores chez les autres
    spectateurs de la vidéo + modèle niveau vidéo sur la physiologie moyenne ;
  * méta-attaque NOESIS : un argument de foule est sapé s'il repose sur moins de FOULE_MIN
    autres spectateurs ; les arguments « soi » gardent les sapes capteurs habituelles.
Aucune note d'un participant de test n'entre dans un modèle, un poids ou une normalisation.

GPU : process.process() appelle run() dès que le jeu complet est présent.
Local : python -m experiments.foule --table <rated_features.tsv> --labels <labels_train.csv> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import legacy as L

FOULE_MIN = 8                     # seuil de sape, fixé a priori (courbe locale : ~0,60 à 8 spectateurs)
THEME_GROUPS = 4
THEME_SPLITS = 3                  # tirages de thèmes ; arguments neuronaux sur le n° 0 seulement
ALPHA_ESSAI, ALPHA_VIDEO = 300.0, 30.0
NEURAL_ARGS = ("shallow", "eegnet", "physio_net")      # ordre = priorité sous l'échéance
NEURAL_SEEDS = 3                  # F2 : le bruit de graine est commun à toute la foule, on le moyenne
BUDGET_S = 3300.0
ANALYSIS_RESERVE_S = 600.0        # temps gardé pour la couche NOESIS et l'écriture
SIZES = (1, 2, 4, 8, 16, 32, 64)
TARGETS = ("valence", "arousal")
SOURCES = ("ridge", "shallow", "physio_net", "eegnet")
CRITERE = {
    "statut": "EXPLORATOIRE : réplication de bout en bout, participants déjà regardés",
    "principal": "noesis_foule - noesis_soi > 0, IC 95 % bootstrap par participant excluant 0, "
                 "valence ET arousal, tirage de thèmes n° 0",
    "metrique": "AUC moyenne par sujet de test, thèmes jamais vus, scores rang-probit par sujet et par cellule",
    "fixe_le": "2026-11-23, avant tout run de ce module",
}
# Étape F2 (2026-11-24, EXPLORATOIRE, après lecture du job e3b247) : chaque amélioration est
# désactivable pour l'ablation. La courbe de foule plafonne vers 32-64 spectateurs : le bruit
# individuel est déjà moyenné ; restent la correspondance physiologie -> émotion de la vidéo et le
# bruit de MODÈLE, commun à tous les spectateurs, que la moyenne de foule n'enlève pas.
F2 = {
    "cible_consensus": False,   # modèles d'essai sur la note moyenne de la vidéo : neutre en local, rejeté
    "foule_theme": True,        # foule élargie aux 3 extraits du thème (tous tenus à part), sans notes
    "croise": False,            # arguments de foule de l'autre cible : gain dû à la fuite corrigée, rejeté
    "capteurs_fiables": False,  # foule restreinte aux essais dont le capteur de l'argument est fiable
    "spectral": True,           # GPU : arguments DE-ridge et Riemann-ridge (EEG brut), tirage n° 0
    "synchronie": True,         # GPU : synchronie inter-spectateurs (ISC EEG et physio), tirage n° 0
    "poids_nonneg": True,       # poids NOESIS ajustés sous contrainte w >= 0 (et non coupés après coup)
    "poids_population": "comb", # sujets du pli qui apprennent les poids : comb | hors_fit (es+comb) | tous (fit+es+comb)
    "decalage_brut": True,      # S2 : niveau d'émotion du groupe de thèmes, en échelle brute (voir DECAL_*)
    "noesis_x": True,           # X : couche explicable (traces de signaux, règles LPP, témoignages, CDLFP)
}
# Pénalité L2 des poids NOESIS. Local, 9 arguments : 1 et 10 font pareil (au plus 0,002 d'écart) ;
# 50 et 200 coûtent. 10 est retenu avant le run, par prudence : le GPU donne ~34 arguments par cellule.
NOESIS_L2 = float(__import__("os").environ.get("FOULE_L2", "10"))
SPECTRAL_GRIDS = {"de": (1.0, 10.0, 100.0, 1000.0), "riemann": (10.0, 100.0, 1000.0, 10000.0),
                  "sync": (1.0, 10.0, 100.0, 1000.0)}
# Synchronie (étape S, 2026-11-24) : ce que la foule partage est une réponse VERROUILLÉE sur le film,
# invisible sur un essai isolé. ISC d'un essai = corrélation de son signal avec la moyenne des AUTRES
# spectateurs de la vidéo (Hasson 2004 ; Dmochowski 2012 : l'ISC monte sur les scènes émotionnellement
# intenses). Aucune note n'est lue.
SYNC_BANDS = {"large": (1.0, 20.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
SYNC_WIN = 32                       # enveloppe : puissance par fenêtre de 0,25 s à 128 Hz
CRITERE_SYNC = {
    "statut": "EXPLORATOIRE",
    "principal": "noesis_foule - noesis_foule_sans_sync > 0, IC 95 % bootstrap par participant excluant 0, "
                 "AROUSAL, tirage de thèmes n° 0 (hypothèse : la synchronie indexe l'intensité) ; valence secondaire",
    "fixe_le": "2026-11-24, avant le run GPU de l'étape S",
}
CRITERE_F2 = {
    "statut": "EXPLORATOIRE : mêmes participants que l'étape F",
    "principal": "noesis_foule (F2) - noesis_foule (F, job e3b247) > 0, différence appariée par sujet, "
                 "IC 95 % bootstrap excluant 0, valence ET arousal, tirage de thèmes n° 0",
    "fixe_le": "2026-11-24, avant le run GPU de F2",
}
ALL_SOURCES = SOURCES + ("de", "riemann", "sync")
SENSOR = {s: ("physio",) if s == "physio_net" else ("eeg",) for s in ALL_SOURCES}
L.NOESIS_ARGS.update({f"soi_{s}": SENSOR[s] for s in ALL_SOURCES})
for _s in (*ALL_SOURCES, "video"):
    for _p in ("foule", "theme", "x_foule", "x_theme"):
        L.NOESIS_ARGS[f"{_p}_{_s}"] = ("foule",)


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float):
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    b = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda xn: ((xn - mu) / sd) @ b + y.mean()


def crowd(score: np.ndarray, vid: np.ndarray, people: np.ndarray, pool: np.ndarray,
          targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne des scores des AUTRES personnes du pool ayant vu la même vidéo, et leur nombre."""
    p = np.flatnonzero(pool & np.isfinite(score))
    df = pd.DataFrame({"v": vid[p], "q": people[p], "s": score[p]})
    sv = df.groupby("v").s.agg(["sum", "count"])
    sq = df.groupby(["v", "q"]).s.agg(["sum", "count"])
    tv, tq = vid[targets], people[targets]
    mi = pd.MultiIndex.from_arrays([tv, tq])
    s = np.nan_to_num(sv["sum"].reindex(tv).to_numpy(float)) - np.nan_to_num(sq["sum"].reindex(mi).to_numpy(float))
    c = np.nan_to_num(sv["count"].reindex(tv).to_numpy(float)) - np.nan_to_num(sq["count"].reindex(mi).to_numpy(float))
    return np.where(c > 0, s / np.maximum(c, 1), np.nan), c


def consensus(value: np.ndarray, vid: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Cible débruitée : moyenne de value sur les essais idx de la même vidéo (NaN si aucun)."""
    ok = idx[np.isfinite(value[idx])]
    m = pd.Series(value[ok]).groupby(vid[ok]).mean()
    return m.reindex(vid[idx]).to_numpy(float)


def spectral_features(tensors: list, people: np.ndarray, vid: np.ndarray | None = None) -> dict:
    """DE par bande et canal (z robuste par sujet), espace tangent riemannien recentré par sujet et
    (étape S) synchronie inter-spectateurs ; tensors et vid dans l'ordre des essais."""
    _, names, eeg, physio = L.neural_arrays(tensors)
    out = {}
    if F2.get("synchronie") and vid is not None:
        out["sync"] = sync_features(L.subject_zscore(eeg, people, (0, 2)), L.subject_zscore(physio, people, (0, 2)), vid)
    if not F2["spectral"]:
        return out
    de = L.de_features(eeg)
    for p in np.unique(people):
        ix = people == p
        med = np.median(de[ix], axis=0)
        mad = 1.4826 * np.median(np.abs(de[ix] - med), axis=0)
        de[ix] = (de[ix] - med) / np.where(mad > 1e-9, mad, 1.0)
    return {**out, "de": np.clip(de, -5, 5), "riemann": L.riemann_features(eeg, names, people)}


# Étape S2 (2026-11-24, EXPLORATOIRE ; trouvaille du sous-agent expert). Le rang-probit par sujet ET par
# cellule efface le niveau moyen d'émotion de chaque groupe de thèmes, qui est une information réelle.
# Décalage = moyenne, sur les essais du sujet dans la cellule, de la moyenne NON pondérée des 4 arguments de
# foule ridge en échelle brute : notes z-scorées par sujet sur les SEULS essais d'entraînement de la cellule,
# ridge SANS ordonnée à l'origine, arguments mis à l'échelle (non centrés) dans la cellule. Score final =
# noesis_foule (probit par cellule) + λ × décalage, sans aucune sélection dans le job.
# λ = 0,5 est fixé AVANT le run GPU, d'après le rejeu local (ridge seul) sur les 3 tirages :
#   - avec λ = 0,5, le gain est positif dans les 6 cas tirage × cible ;
#   - avec λ = 1, il est meilleur sur le tirage 0 mais négatif sur le tirage 2 en valence.
DECAL_LAMBDA = 0.5
DECAL_SENSIBILITE = (1.0, 1.5, 2.0)
# Étape X (2026-11-25) : NOESIS-X, couche explicable (experiments/noesis_x.py). Décision fixée AVANT le job, d'après
# le rejeu local des sorties S2 (développement plis 0-1, confirmation plis 2-3 : valence 0,779, arousal 0,729 contre
# 0,759 / 0,702 pour S2 + décalage). Poids des familles appris en croisé (cellules f' != f ET g' != g).
X_RESERVE_S = 300.0               # couche X (sans règles) seulement s'il reste au moins ce temps
X_RULES_RESERVE_S = 480.0         # passe « règles » du tirage 0, en fin de job, s'il reste ce temps par cible
CRITERE_X = {
    "statut": "CONFIRMATOIRE pour l'intégration (rejeu local déjà regardé sur ces participants)",
    "principal": "noesis_x - noesis_foule_decal_0.5 > 0, IC 95 % bootstrap par participant excluant 0, "
                 "valence ET arousal, tirage de thèmes n° 0",
    "secondaires": ["tirages 1-2 (témoignages ridge seulement) : même comparaison",
                    "part transparente (signal + règles) des contributions",
                    "fidélité : retirer les 3 arguments principaux baisse |marge| plus que 3 au hasard",
                    "décision par accord transparent/témoignages contre plus grande marge (attendu défavorable)"],
    "attendu_local": {"valence": 0.779, "arousal": 0.729, "s2_decal": {"valence": 0.759, "arousal": 0.702}},
    "fixe_le": "2026-11-25, avant le run GPU X",
}
# Étape X v1.2 (2026-11-25, après le job b06cda : critère X atteint au tirage 0, valence perdante aux tirages 1-2).
# Trois variantes calculées dans le même job (quelques secondes chacune), hypothèses fixées AVANT le run :
#   noesis_x          (v1.2a, annoncée) : α du signal = 1e4 (choisi sur les plis 0-1 en local), arguments ridge en témoignages ;
#   noesis_x_robuste  (v1.2b) : idem + signal centré par (sujet, cellule) + décalage à λ = 0,5 fixe (structure de S2) ;
#   noesis_x_v11      (référence) : réglages du job b06cda (α = 100, sans témoignages ridge).
X_VARIANTES = {"noesis_x": {"signal_alpha": 1e4},
               "noesis_x_robuste": {"signal_alpha": 1e4, "center_signal": True, "offset_fixed": 0.5},
               "noesis_x_v11": {"signal_alpha": 100.0, "exclude": ("soi_ridge", "foule_ridge", "theme_ridge")}}
CRITERE_X2 = {
    "statut": "CONFIRMATOIRE (hypothèses écrites avant le run v1.2)",
    "H1_robuste": "noesis_x_robuste - noesis_foule_decal_0.5 : borne basse de l'IC 95 % > -0,01 en valence aux tirages 1 ET 2 "
                  "(l'échec venait des poids appris sur l'information de niveau des groupes de thèmes)",
    "H2_annoncee": "même critère pour noesis_x (v1.2a)",
    "H3_tirage0": "critère X du tirage 0 toujours atteint par noesis_x (v1.2a)",
    "avertissement_local": "contrôle local au tirage 0 (témoignages ridge seuls) : v1.1 0,757, v1.2a 0,736, v1.2b 0,735 en valence ; "
                           "le tirage 0 ne reproduit pas l'échec des tirages 1-2, d'où le test sur GPU",
    "fixe_le": "2026-11-25, avant le run GPU X v1.2",
}
CRITERE_DECAL = {
    "statut": "EXPLORATOIRE",
    "principal": "noesis_foule_decal_0.5 - noesis_foule > 0, IC 95 % bootstrap par participant excluant 0, "
                 "valence ET arousal, tirage de thèmes n° 0 (λ = 0,5 fixé avant le run GPU)",
    "fixe_le": "2026-11-24, avant le run GPU S2",
}


def ridge0(x: np.ndarray, y: np.ndarray, alpha: float):
    """Ridge SANS ordonnée à l'origine (variables standardisées, cible non centrée) : garde le niveau."""
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    b = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ y)
    return lambda xn: ((xn - mu) / sd) @ b


def raw_offset(x, rating, vid, th, people, ok, held, test) -> np.ndarray:
    """Décalage brut par (sujet, cellule) pour les essais de test ; ok = essais d'entraînement de la cellule."""
    zf = pd.Series(rating[ok]).groupby(people[ok]).transform(
        lambda s_: (s_ - s_.mean()) / (s_.std(ddof=0) + 1e-9)).to_numpy()
    sc = ridge0(x[ok], zf, ALPHA_ESSAI)(x)
    dv = pd.DataFrame(x[ok]).assign(v=vid[ok], r=zf).groupby("v").mean()
    sv = ridge0(dv.drop(columns="r").to_numpy(), dv.r.to_numpy(), ALPHA_VIDEO)(x)
    z = np.nan_to_num(np.column_stack([crowd(a, grp, people, held, test)[0] for a in (sc, sv) for grp in (vid, th)]))
    m = (z / (z.std(0) + 1e-9)).mean(1)
    m = m / (m.std() + 1e-9)
    return pd.Series(m).groupby(people[test]).transform("mean").to_numpy()


def loo_corr(x: np.ndarray) -> np.ndarray:
    """x (n, k, t) : corrélation de chaque ligne avec la moyenne des n-1 AUTRES, par canal k -> (n, k)."""
    n = len(x)
    if n < 3:
        return np.full(x.shape[:2], np.nan)
    m = (x.sum(0, keepdims=True) - x) / (n - 1)
    xc, mc = x - x.mean(-1, keepdims=True), m - m.mean(-1, keepdims=True)
    den = np.sqrt((xc ** 2).sum(-1) * (mc ** 2).sum(-1))
    return np.where(den > 1e-12, (xc * mc).sum(-1) / np.maximum(den, 1e-12), np.nan)


def sync_features(eeg: np.ndarray, physio: np.ndarray, vid: np.ndarray) -> np.ndarray:
    """Par essai : ISC EEG (signal filtré et enveloppe, 4 bandes, moyenne des canaux) et ISC physio
    (FC, GSR, dérivée de la GSR, respiration) avec les autres spectateurs de la même vidéo."""
    n, t = len(eeg), eeg.shape[2]
    freqs = np.fft.rfftfreq(t, 1 / L.NEURAL_FS)
    out = np.full((n, 2 * len(SYNC_BANDS) + 4), np.nan, np.float32)
    for v in np.unique(vid):
        ix = np.flatnonzero(vid == v)
        if len(ix) < 3:
            continue
        x = eeg[ix].astype(np.float32)
        x -= x.mean(-1, keepdims=True)
        spec = np.fft.rfft(x, axis=-1)
        for b, (lo, hi) in enumerate(SYNC_BANDS.values()):
            xb = np.fft.irfft(np.where((freqs >= lo) & (freqs < hi), spec, 0), n=t, axis=-1)
            with np.errstate(invalid="ignore"):
                out[ix, b] = np.nanmean(loo_corr(xb), axis=1)
                env = np.log((xb[..., : t // SYNC_WIN * SYNC_WIN] ** 2).reshape(len(ix), x.shape[1], -1, SYNC_WIN)
                             .mean(-1) + 1e-6)
                out[ix, len(SYNC_BANDS) + b] = np.nanmean(loo_corr(env), axis=1)
        ph = physio[ix][:, :3].astype(np.float32)               # FC, GSR, respiration (pupille exclue)
        ph = np.concatenate([ph, np.diff(ph[:, 1:2], axis=-1, prepend=ph[:, 1:2, :1])], axis=1)
        with np.errstate(invalid="ignore"):
            out[ix, 2 * len(SYNC_BANDS):] = loo_corr(ph)
    return np.nan_to_num(out)


def ridge_selected(x, target, ybin, people, fit, es, grid):
    """Ridge sur la cible (consensus ou note), pénalité choisie sur les sujets es (AUC par sujet)."""
    ok = fit[np.isfinite(target[fit])]
    va = es[np.isfinite(ybin[es])]
    mu, sd = x[ok].mean(0), x[ok].std(0) + 1e-9
    z = ((x[ok] - mu) / sd).astype(np.float32)
    ym = target[ok].mean()
    gram = (z.T @ z).astype(np.float64)              # une seule fois pour toute la grille
    rhs = z.T.astype(np.float64) @ (target[ok] - ym)
    zva = (x[va] - mu) / sd
    best_b, best_auc = None, -np.inf
    for a in grid:
        b = np.linalg.solve(gram + a * np.eye(len(gram)), rhs)
        auc = np.nan_to_num(L.mean_subject_auc(zva @ b + ym, ybin[va], people[va]), nan=-1)
        if auc > best_auc:
            best_b, best_auc = b, auc
    return ((x - mu) / sd) @ best_b + ym


def _logistic(x: np.ndarray, t: np.ndarray, lam: float) -> np.ndarray:
    """Régression logistique L2 (Newton), ordonnée à l'origine non pénalisée ; renvoie les pentes."""
    x = np.column_stack([np.ones(len(x)), x])
    w, pen = np.zeros(x.shape[1]), lam * np.r_[0, np.ones(x.shape[1] - 1)]
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = x.T @ (x * (p * (1 - p))[:, None]) + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(h, x.T @ (p - t) + pen * w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w[1:]


def nonneg_weights(z: np.ndarray, y: np.ndarray, lam: float | None = None) -> np.ndarray:
    """Poids NOESIS réellement contraints à w >= 0 (F2). L'ancien calcul ajuste sans contrainte puis
    coupe les poids négatifs : avec deux arguments corrélés, il garde le grand poids positif sans le
    poids négatif qui le compensait. Ici on retire l'argument le plus négatif et on réajuste."""
    lam = NOESIS_L2 if lam is None else lam
    ok = np.isfinite(y)
    z, t = z[ok], y[ok]
    active = np.ones(z.shape[1], bool)
    w = np.zeros(z.shape[1])
    while active.any():
        wa = _logistic(z[:, active], t, lam)
        if (wa >= 0).all():
            w[active] = wa
            break
        active[np.flatnonzero(active)[np.argmin(wa)]] = False
    return w if w.sum() > 0 else np.ones_like(w)


def crowd_sample(score, vid, people, pool, targets, n, rng) -> np.ndarray:
    """Comme crowd(), mais avec n autres spectateurs tirés au hasard (courbe taille de foule)."""
    out = np.full(len(targets), np.nan)
    for v in np.unique(vid[targets]):
        cand = np.flatnonzero(pool & (vid == v) & np.isfinite(score))
        cand = cand[rng.permutation(len(cand))]
        for j in np.flatnonzero(vid[targets] == v):
            others = cand[people[cand] != people[targets[j]]][:n]
            if len(others):
                out[j] = score[others].mean()
    return out


def theme_groups(vid: np.ndarray, theme_of: dict, seed: int) -> np.ndarray:
    themes = sorted({theme_of.get(v, re.sub(r"_\d+\.mp4$", "", v)) for v in vid})
    order = np.random.default_rng(seed).permutation(themes)
    group = {t: k % THEME_GROUPS for k, t in enumerate(order)}
    return np.asarray([group[theme_of.get(v, re.sub(r"_\d+\.mp4$", "", v))] for v in vid])


def cell_probit(score: np.ndarray, people: np.ndarray, cell: np.ndarray) -> np.ndarray:
    out = np.full(len(score), np.nan)
    for c in np.unique(cell[cell >= 0]):
        ix = np.flatnonzero((cell == c) & np.isfinite(score))
        if len(ix):
            out[ix] = L._subject_probit(score[ix], people[ix])
    return out


def subject_aucs(score, y, people, idx) -> dict:
    out = {}
    for p in np.unique(people[idx]):
        ix = idx[people[idx] == p]
        ix = ix[np.isfinite(y[ix]) & np.isfinite(score[ix])]
        if 0 < y[ix].sum() < len(ix):
            out[str(p)] = float(L.auc_score(y[ix] == 1, score[ix]))
    return out


def summary(per: dict, ref: dict | None = None) -> dict:
    a = np.asarray(list(per.values()))
    out = {"auc": round(float(a.mean()), 4) if len(a) else None, "sujets": len(a),
           "ic95": L.bootstrap_ci(a) if len(a) > 1 else None}
    if ref:
        common = sorted(set(per) & set(ref))
        d = np.asarray([per[k] - ref[k] for k in common])
        if len(d) > 1:
            out["delta"] = {"moyenne": round(float(d.mean()), 4), "ic95": L.bootstrap_ci(d), "sujets": len(d)}
    return out


def f3_task(score, rating, people, day, order, idx) -> dict:
    """Tâche du paquet F3 : sens du changement de note entre vidéos consécutives du jour 2 (U-bal)."""
    us, acc = [], []
    for p in np.unique(people[idx]):
        ix = idx[(people[idx] == p) & (day[idx] == 2)]
        ix = ix[np.isfinite(order[ix]) & np.isfinite(score[ix]) & np.isfinite(rating[ix])]
        ix = ix[np.argsort(order[ix])]
        if len(ix) < 4:
            continue
        consec = np.diff(order[ix]) == 1
        dr, ds = np.diff(rating[ix])[consec], np.diff(score[ix])[consec]
        keep = dr != 0
        inc, ok = dr[keep] > 0, np.sign(ds[keep]) == np.sign(dr[keep])
        if inc.sum() >= 3 and (~inc).sum() >= 3:
            u = np.where(ok, 1.0, -1.0)
            us.append(.5 * (u[inc].mean() + u[~inc].mean()))
            acc.append(ok.mean())
    return {"U_bal": round(float(np.mean(us)), 4) if us else None,
            "precision": round(float(np.mean(acc)), 4) if acc else None, "sujets": len(us)}


def decisions(traces, stack, y, idx_order) -> dict:
    """Décisions NOESIS (hors abstention) contre le stacking le plus confiant à couverture égale."""
    dec = {i: t["decision"] for _, i, t in traces}
    idx = np.asarray([i for i in idx_order if i in dec and np.isfinite(y[i])])
    made = np.asarray([dec[i] in ("high", "low") for i in idx])
    if not made.any():
        return {"couverture": 0.0}
    correct = np.asarray([(dec[i] == "high") == (y[i] == 1) for i in idx[made]])
    conf = np.abs(stack[idx])
    top = idx[np.argsort(-conf)[:made.sum()]]
    return {"couverture": round(float(made.mean()), 4), "precision_noesis": round(float(correct.mean()), 4),
            "precision_stack_meme_couverture": round(float(np.mean((stack[top] > 0) == (y[top] == 1))), 4)}


def _neural_scores(rows, tensors, people, vid, theme_split, roles, y2, deadline, log) -> dict:
    """Arguments neuronaux, cellule par cellule (tirage de thèmes n° 0) ; {} si PyTorch absent."""
    try:
        torch, _ = L._torch_models()
    except ImportError as exc:
        log["neural"] = {"status": "TORCH_UNAVAILABLE", "reason": str(exc)}
        return {}
    _, _, eeg, physio = L.neural_arrays(tensors)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    inputs = {False: L.subject_zscore(eeg, people, (0, 2)).astype(np.float16)}
    if any(L.NEURAL_SPECS.get(n, {}).get("align") for n in NEURAL_ARGS):
        inputs[True] = L.euclidean_align(eeg, people)
    phys = L.subject_zscore(physio, people, (0, 2))
    starts = list(range(0, L.NEURAL_SECONDS * L.NEURAL_FS - L.NEURAL_CROP + 1, L.NEURAL_FS))
    out, status, t0 = {}, {}, time.monotonic()
    for name in NEURAL_ARGS:
        spec = L.NEURAL_SPECS.get(name)
        if spec is None:
            status[name] = "ABSENT"
            continue
        # sc[f, i] : score de l'essai i par le modèle de la cellule (pli f, groupe de i) ; un essai
        # peut être « comb » dans un pli et « test » dans un autre : chaque pli garde SES scores.
        sc = np.full((len(roles), len(rows), 2), np.nan)
        done = 0
        for f, s in enumerate(roles):
            for g in range(THEME_GROUPS):
                if time.monotonic() > deadline:
                    break
                held = theme_split == g
                fit, es = s["fit"][~held[s["fit"]]], s["es"][~held[s["es"]]]
                pool = np.flatnonzero(held)
                phys_f = L.fold_physio(phys, vid, fit, spec.get("pupil", False))
                ytr = y2
                if F2["cible_consensus"]:
                    # Étiquettes douces sur fit = part de « haut » parmi les sujets fit de la vidéo ;
                    # es garde les étiquettes binaires pour l'arrêt précoce (AUC par sujet).
                    ytr = y2.copy()
                    for k in range(y2.shape[1]):
                        ytr[fit, k] = consensus(y2[:, k], vid, fit)
                preds = []
                for seed in range(NEURAL_SEEDS):
                    model, _ = L.train_network(spec, inputs[spec["align"]], phys_f, ytr, people, fit, es,
                                               L.SEED + 1000 * f + 100 * g + seed, device, deadline)
                    preds.append(L._predict(model, torch, inputs[spec["align"]][pool], phys_f[pool],
                                            device, starts)["score"])
                sc[f, pool] = np.mean(preds, axis=0)
                done += 1
                print(f"[FOULE] {name} pli {f + 1} groupe {g + 1} ({time.monotonic() - t0:.0f} s)", flush=True)
        status[name] = "COMPLETE" if done == len(roles) * THEME_GROUPS else f"INCOMPLETE_{done}_CELLULES"
        if status[name] == "COMPLETE":
            out[name] = sc
    log["neural"] = {"status": status, "device": device, "seeds": NEURAL_SEEDS,
                     "seconds": round(time.monotonic() - t0, 1)}
    return out


def weight_population(s: dict, held: np.ndarray) -> np.ndarray:
    """Sujets du pli dont les essais du groupe tenu à part servent à apprendre les poids des AUTRES cellules.
    Leurs arguments viennent du modèle de leur cellule, qui n'a jamais vu ces thèmes ; les sujets de test n'y
    sont jamais. « comb » est le choix d'origine (15 % des sujets d'entraînement)."""
    roles = {"comb": ("comb",), "hors_fit": ("es", "comb"), "tous": ("fit", "es", "comb")}[F2["poids_population"]]
    return np.concatenate([s[r][held[s[r]]] for r in roles])


def _layers(t, soi, fou, R, cells, nf, n, people, y, reliable, E, group=None) -> dict:
    sans = [a for a in soi + fou if not a.endswith("_sync")]
    """Couches NOESIS soi / foule / foule seule, pli par pli sur les arguments de CE pli ; remplit E."""
    layers = {}
    todo = [("soi", soi), ("foule", soi + fou), ("foule_seule", fou)]
    if len(sans) < len(soi + fou):                 # étape S : même couche sans les arguments de synchronie
        todo.append(("foule_sans_sync", sans))
    if group is not None:                          # ablation : ancienne normalisation, cellules mélangées
        todo.append(("foule_zmix", soi + fou))
    for name, names in todo:
        merged = {m: np.full(n, np.nan) for m in ("noesis", "stack", "mean")}
        weights, traces = [], []
        for f in range(nf):
            # Rang-probit par sujet ET par cellule (groupe de thèmes) AVANT la couche : les essais qui
            # apprennent les poids viennent de 3 cellules, donc de 3 modèles aux échelles différentes ;
            # les mélanger brouillait surtout les réseaux (job 32715d : poids neuronaux ~0).
            by_cell = group is not None and name != "foule_zmix"
            src = {a: (cell_probit(R[t][a][f], people, group) if by_cell else R[t][a][f]) for a in names}
            lay = L.noesis_layer(src, names, cells[f], people, y[t], reliable)
            for m in merged:
                ok = np.isfinite(lay[m])
                merged[m][ok] = lay[m][ok]
            weights += lay["weights"]
            traces += [(f * THEME_GROUPS + c, i, tr_) for c, i, tr_ in lay["traces"]]
        layers[name] = {**merged, "weights": weights, "traces": traces}
        for m in merged:
            E[f"{m}_{name}"] = merged[m]
    return layers


def _noesis_x(t, rows, people, vid, th, cell, yt, P, per, test_idx, rules: bool, out: Path | None,
              prefix: str = "noesis_x", tag: str = "", **variant):
    """Étape X : NOESIS-X sur les cellules du tirage ; témoignages = arguments P de la couche (hors ridge,
    couvert par la famille de signal), décalage en échelle brute. Retourne (bloc de résultats, scores)."""
    from experiments import noesis_x as X
    keep = np.flatnonzero(cell >= 0)
    d = pd.DataFrame({"participant": people[keep], "video": vid[keep], "theme": th[keep],
                      "cellule": cell[keep], f"y_{t}": yt[keep]})
    d["f_"], d["g_"] = d.cellule // THEME_GROUPS, d.cellule % THEME_GROUPS
    feats = pd.DataFrame([rows[i] for i in keep], columns=list(L.NN_FEATURES)).apply(pd.to_numeric, errors="coerce")
    d = pd.concat([d, feats.reset_index(drop=True)], axis=1)
    testimony = pd.DataFrame({f"{k}_{t}": np.asarray(v, float)[keep] for k, v in P.items()
                              if not k.startswith(("noesis_", "stack_", "mean_", "courbe_"))})
    r = X.run(d, testimony, t, use_rules=rules, certify_undecided=False, log=lambda s_: None, **variant)
    n = len(people)

    def full(v):
        o = np.full(n, np.nan)
        o[keep] = v
        return o
    ns = len(r["names"]) - 1 - len(r["testimony_names"])
    C = r["contrib"]
    dec = np.where(r["decision"] == "high", 1.0, np.where(r["decision"] == "low", 0.0, np.nan))
    scores = {prefix: full(r["score"]), f"{prefix}_cdlfp": full(r["cdlfp"]),
              f"{prefix}_signal": full(C[:, :ns].sum(1)), f"{prefix}_regles": full(C[:, ns]),
              f"{prefix}_temoignages": full(C[:, ns + 1:].sum(1))}
    pers = {k: subject_aucs(v, yt, people, test_idx) for k, v in scores.items()}
    ref = f"noesis_foule_decal_{DECAL_LAMBDA}"
    pos = {i: j for j, i in enumerate(keep)}
    loc = np.asarray([pos[i] for i in test_idx if i in pos])
    block = {"modeles": {k: summary(pers[k], per["noesis_foule"]) for k in pers},
             "contre_s2_decal": summary(pers[prefix], per[ref]) if ref in per else None,
             "variante": {k: list(v) if isinstance(v, tuple) else v for k, v in variant.items()},
             "part_transparente": round(float(np.mean(r["transparent_share"][loc])), 4),
             "poids_familles": {nm: round(float(np.mean(r["weights"][:, j])), 4)
                                for j, nm in enumerate(r["family_names"])},
             "regles": bool(rules), "temoignages": r["testimony_names"],
             "diagnostics": X.diagnostics(r, loc)}
    if out is not None:
        with (out / f"explications_{prefix}{tag}_{t}.jsonl").open("w", encoding="utf-8") as fh:
            for j, i in enumerate(keep):
                fh.write(json.dumps({"participant": people[i], "recording": rows[i]["recording"], "video": vid[i],
                                     "cellule": int(cell[i]), **X.trace_record(r, r["facts"], j)},
                                    ensure_ascii=False) + "\n")
        tdir = out / "theories_noesis_x"
        tdir.mkdir(exist_ok=True)
        for (f, g), kb in r.get("kbs", {}).items():
            (tdir / f"{t}_cellule{f * THEME_GROUPS + g:02d}.pl").write_text(X.export_gorgias(kb, t), encoding="utf-8")
    return block, {**scores, f"{prefix}_decision": full(dec)}


def foule_experiment(rows: list[dict], tensors: list | None, theme_of: dict, order_of: dict,
                     out: Path, deadline: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    log: dict = {}
    if tensors is not None and any(t is not None for t in tensors):
        keep = L.neural_arrays(tensors)[0]
        rows, tensors = [rows[i] for i in keep], [tensors[i] for i in keep]
    else:
        tensors = None
    n = len(rows)
    people = np.asarray([str(r["participant"]) for r in rows])
    vid = np.asarray([str(r["video"]) for r in rows])
    day = pd.Series([str(r["recording"]) for r in rows]).str.extract(r"day-(\d)", expand=False).astype(float).to_numpy()
    order = np.asarray([order_of.get((p, int(d) if d == d else -1, v), np.nan) for p, d, v in zip(people, day, vid)], float)
    rating = {t: np.asarray([pd.to_numeric(r.get(f"rating_{t}"), errors="coerce") for r in rows], float) for t in TARGETS}
    y = {t: np.where(np.isfinite(rating[t]) & (rating[t] != L.VALENCE_MIDPOINT),
                     (rating[t] > L.VALENCE_MIDPOINT).astype(float), np.nan) for t in TARGETS}
    rz = {}
    for t in TARGETS:
        z = np.full(n, np.nan)
        for p in np.unique(people):
            ix = np.flatnonzero((people == p) & np.isfinite(rating[t]))
            if len(ix) > 1:
                z[ix] = (rating[t][ix] - rating[t][ix].mean()) / (rating[t][ix].std() + 1e-9)
        rz[t] = z
    scaled = L.normalize_by_participant(rows)                 # sans étiquette : toute la physiologie du sujet
    x = np.clip(np.nan_to_num(np.asarray([[q.get(c, np.nan) for c in L.NN_FEATURES] for q in scaled], float)), -5, 5)
    folds = L.participant_folds(rows)
    roles = [L.neural_split(people, tr, te, f) for f, (tr, te) in enumerate(folds)]
    reliable = [L.sensor_reliability(r, None) for r in rows]
    for rel in reliable:
        rel["physio"] = rel.get("ecg", True) or rel.get("gsr", True) or rel.get("resp", True)
    y2 = np.column_stack([y[t] for t in TARGETS]).astype(np.float32)
    th = np.asarray([theme_of.get(v, re.sub(r"_\d+\.mp4$", "", v)) for v in vid])
    sens_ok = {k: np.asarray([bool(r.get(k, True)) for r in reliable]) for k in ("eeg", "physio")}
    print(f"[FOULE] {n} essais, {len(set(people))} participants, {len(set(vid))} vidéos, "
          f"{len(set(th))} thèmes, F2={F2}", flush=True)
    spec_x = {}
    if tensors is not None and (F2["spectral"] or F2.get("synchronie")):
        try:
            spec_x = spectral_features(tensors, people, vid)
            log["spectral"] = {k: list(v.shape) for k, v in spec_x.items()}
        except Exception as exc:                   # noqa: BLE001 — journalisé, on continue sans
            log["spectral"] = {"status": "FAILED", "reason": repr(exc)}
            print(f"[FOULE] arguments spectraux en échec : {exc!r}", flush=True)

    results, export = {"critere": CRITERE, "tirages": {}}, {}
    nf = len(roles)
    fold_of_test = np.full(n, -1)
    for f, s in enumerate(roles):
        fold_of_test[s["test"]] = f
    x_ctx: dict = {}                             # étape X : contexte du tirage 0 pour la passe « règles »
    for split in range(THEME_SPLITS):
        tg = theme_groups(vid, theme_of, L.SEED + split)
        cell = np.full(n, -1)                    # cellule de TEST (chaque essai est testé dans un seul pli)
        # R[t][arg][f, i] : argument de l'essai i vu par le pli f. Un essai « comb » du pli f est
        # « test » d'un autre pli : sans cette dimension, un pli écraserait les valeurs d'un autre
        # et les poids appliqués à un sujet pourraient dépendre de ses propres notes.
        R = {t: {} for t in TARGETS}
        T = {t: {} for t in TARGETS}             # valeurs lues seulement sur les essais de test
        n_view = np.full(n, np.nan)
        cells = [[] for _ in range(nf)]

        def put(t, k, f, idx, val):
            R[t].setdefault(k, np.full((nf, n), np.nan))[f, idx] = val

        def put_test(t, k, idx, val):
            T[t].setdefault(k, np.full(n, np.nan))[idx] = val

        def put_crowds(t, src, f, tgt, own, held):
            """Arguments de foule d'une source : même vidéo, et (F2) même thème ; jamais de note."""
            pool = held & sens_ok[SENSOR.get(src, ("eeg",))[0]] if F2["capteurs_fiables"] else held
            m_, c_ = crowd(own, vid, people, pool, tgt)
            put(t, f"foule_{src}", f, tgt, m_)
            if F2["foule_theme"]:
                put(t, f"theme_{src}", f, tgt, crowd(own, th, people, pool, tgt)[0])
            return c_

        def target_of(t, ok):
            return consensus(rz[t], vid, ok) if F2["cible_consensus"] else rz[t][ok]
        for f, s in enumerate(roles):
            test_pool = np.zeros(n, bool)
            test_pool[s["test"]] = True
            for g in range(THEME_GROUPS):
                held = tg == g
                fit = s["fit"][~held[s["fit"]]]
                test = s["test"][held[s["test"]]]
                pop = weight_population(s, held)
                tgt = np.r_[pop, test]
                cell[test] = f * THEME_GROUPS + g
                cells[f].append({"comb": pop, "test": test})
                for t in TARGETS:
                    ok = fit[np.isfinite(rz[t][fit])]
                    sc = ridge_fit(x[ok], target_of(t, ok), ALPHA_ESSAI)(x)
                    dv = pd.DataFrame(x[ok]).assign(v=vid[ok], r=rz[t][ok]).groupby("v").mean()
                    sv = ridge_fit(dv.drop(columns="r").to_numpy(), dv.r.to_numpy(), ALPHA_VIDEO)(x)
                    put(t, "soi_ridge", f, tgt, sc[tgt])
                    if F2.get("decalage_brut") and len(test):
                        put_test(t, "decalage_brut", test,
                                 raw_offset(x, rating[t], vid, th, people, ok, held, test))
                    n_view[tgt] = crowd(sc, vid, people, held, tgt)[1]     # sape : spectateurs de la vidéo
                    put_crowds(t, "ridge", f, tgt, sc, held)
                    put_crowds(t, "video", f, tgt, sv, held)
                    put_test(t, "foule_ridge_stricte", test, crowd(sc, vid, people, held & test_pool, test)[0])
                    if split == 0:
                        rng = np.random.default_rng(L.SEED + 17 * f + g)
                        for m in SIZES:
                            put_test(t, f"courbe_{m}", test, crowd_sample(sc, vid, people, held, test, m, rng))
                        put_test(t, "courbe_0", test, sc[test])
        if split == 0 and tensors is not None and time.monotonic() < deadline - ANALYSIS_RESERVE_S:
            try:                                   # un échec neuronal ne doit pas perdre le job
                neural = _neural_scores(rows, tensors, people, vid, tg, roles, y2,
                                        deadline - ANALYSIS_RESERVE_S, log)
            except Exception as exc:               # noqa: BLE001 — journalisé, repli sur ridge
                log["neural"] = {"status": "FAILED", "reason": repr(exc)}
                print(f"[FOULE] arguments neuronaux en échec : {exc!r}", flush=True)
                neural = {}
            for name in NEURAL_ARGS:
                if name not in neural:
                    continue
                for k, t in enumerate(TARGETS):
                    for f, s in enumerate(roles):
                        own = neural[name][f, :, k]
                        for g in range(THEME_GROUPS):
                            held = tg == g
                            tgt = np.r_[weight_population(s, held), s["test"][held[s["test"]]]]
                            put(t, f"soi_{name}", f, tgt, own[tgt])
                            put_crowds(t, name, f, tgt, own, held)
        if split == 0 and spec_x and time.monotonic() < deadline - ANALYSIS_RESERVE_S / 2:
            t_sp = time.monotonic()
            for name, xs in spec_x.items():        # après les réseaux : ils ont la priorité
                for f, s in enumerate(roles):
                    for g in range(THEME_GROUPS):
                        held = tg == g
                        fit, es = s["fit"][~held[s["fit"]]], s["es"][~held[s["es"]]]
                        tgt = np.r_[weight_population(s, held), s["test"][held[s["test"]]]]
                        for t in TARGETS:
                            ok = fit[np.isfinite(rz[t][fit])]
                            target = np.full(n, np.nan)
                            target[ok] = target_of(t, ok)
                            own = ridge_selected(xs, target, y[t], people, ok, es, SPECTRAL_GRIDS[name])
                            put(t, f"soi_{name}", f, tgt, own[tgt])
                            put_crowds(t, name, f, tgt, own, held)
                print(f"[FOULE] spectral {name} ({time.monotonic() - t_sp:.0f} s)", flush=True)
            log["spectral_secondes"] = round(time.monotonic() - t_sp, 1)
        if F2["croise"]:                           # l'autre cible, mêmes plis, mêmes cellules
            for t, o in (TARGETS, TARGETS[::-1]):
                for k in [k for k in R[o] if k.startswith(("foule_", "theme_"))]:
                    R[t][f"x_{k}"] = R[o][k]
        for i, rel in enumerate(reliable):
            rel["foule"] = bool(np.isfinite(n_view[i]) and n_view[i] >= FOULE_MIN)
        test_idx = np.concatenate([c["test"] for cf in cells for c in cf])
        # Poids NOESIS d'une cellule (pli f, groupe g) appris sur les sujets comb des AUTRES groupes de
        # thèmes. Correctif du 2026-11-24 : apprendre sur les comb du même groupe lisait les notes
        # d'autres personnes sur les vidéos testées. Avec beaucoup d'arguments, la combinaison
        # mémorisait leur note moyenne (job d32f09 : valence 0,826 annoncée, 0,764 sans cette fuite).
        cells_layer = [[{"comb": np.concatenate([c["comb"] for h, c in enumerate(cf) if h != g]),
                         "test": cf[g]["test"]} for g in range(len(cf))] for cf in cells]
        res_split = {}
        split_export = {}                    # rejeu local : export de chaque tirage (FOULE_EXPORT_SPLITS)
        for t in TARGETS:
            soi = [k for k in R[t] if k.startswith("soi_")]
            fou = [k for k in R[t] if k.startswith(("foule_", "theme_", "x_"))]
            # valeurs de test : chaque essai lu dans le pli où il est testé
            E = {k: np.where(fold_of_test >= 0, v[np.clip(fold_of_test, 0, None), np.arange(n)], np.nan)
                 for k, v in R[t].items()}
            E.update(T[t])
            layers = {}
            weight_fn = L.argument_weights           # restauré après la couche (autres pipelines intacts)
            if F2["poids_nonneg"]:
                L.argument_weights = nonneg_weights
            try:
                layers = _layers(t, soi, fou, R, cells_layer, nf, n, people, y, reliable, E, group=tg)
            finally:
                L.argument_weights = weight_fn
            P = {k: cell_probit(v, people, cell) for k, v in E.items()}
            if "decalage_brut" in E:                 # S2 : le décalage garde son échelle (pas de probit)
                P["decalage_brut"] = E["decalage_brut"]
                for lam in (DECAL_LAMBDA, *DECAL_SENSIBILITE):
                    P[f"noesis_foule_decal_{lam}"] = P["noesis_foule"] + lam * E["decalage_brut"]
            per = {k: subject_aucs(v, y[t], people, test_idx) for k, v in P.items()}
            res = {"modeles": {k: summary(per[k], per["noesis_soi"]) for k in per if not k.startswith("courbe_")},
                   "arguments": {"soi": soi, "foule": fou},
                   "poids_noesis_foule": layers["foule"]["weights"],
                   "sape_foule": round(float(np.mean([not reliable[i]["foule"] for i in test_idx])), 4),
                   "decisions": {k: decisions(layers[k]["traces"], E[f"stack_{k}"], y[t], test_idx)
                                 for k in ("soi", "foule")}}
            if "noesis_foule_sans_sync" in per:     # étape S : apport de la synchronie, apparié par sujet
                res["sync_contre_sans"] = summary(per["noesis_foule"], per["noesis_foule_sans_sync"])
            if f"noesis_foule_decal_{DECAL_LAMBDA}" in per:    # S2 : apport du décalage, apparié par sujet
                res["decal_contre_base"] = {str(lam): summary(per[f"noesis_foule_decal_{lam}"], per["noesis_foule"])
                                            for lam in (DECAL_LAMBDA, *DECAL_SENSIBILITE)}
            if "noesis_foule_zmix" in per:          # z par cellule contre cellules mélangées, apparié par sujet
                res["zcellule_contre_zmix"] = summary(per["noesis_foule"], per["noesis_foule_zmix"])
            if F2.get("noesis_x"):
                xs_all = {}
                for prefix, variant in X_VARIANTES.items():
                    if time.monotonic() > deadline - X_RESERVE_S:
                        break
                    t_x = time.monotonic()
                    try:                           # un échec de la couche X ne doit pas perdre le job
                        res[prefix], xs = _noesis_x(t, rows, people, vid, th, cell, y[t], P, per, test_idx,
                                                    rules=False, out=out if split == 0 and prefix == "noesis_x" else None,
                                                    prefix=prefix, **variant)
                        xs_all.update(xs)
                        m_ = res[prefix]["contre_s2_decal"] or {}
                        print(f"[FOULE] X {prefix} tirage {split} {t} : {res[prefix]['modeles'][prefix]['auc']} "
                              f"(contre S2+décalage {m_.get('delta', {}).get('moyenne')} {m_.get('delta', {}).get('ic95')}, "
                              f"{time.monotonic() - t_x:.0f} s)", flush=True)
                    except Exception as exc:       # noqa: BLE001 — journalisé
                        res[prefix] = {"status": "FAILED", "reason": repr(exc)}
                        print(f"[FOULE] couche X {prefix} en échec : {exc!r}", flush=True)
                if split == 0:
                    x_ctx[t] = {"P": dict(P), "per": per, "cell": cell.copy(), "test_idx": test_idx}
                P.update(xs_all)
            if split == 0:
                res["courbe_taille_foule"] = {str(m): summary(per[f"courbe_{m}"])["auc"] for m in (0, *SIZES)}
                dev = set(L.DEV_PARTICIPANTS)
                for grp, keep_p in (("dev23", lambda p: p in dev), ("autres", lambda p: p not in dev)):
                    sub = lambda d: {p: v for p, v in d.items() if keep_p(p)}
                    res[f"sous_groupe_{grp}"] = {k: summary(sub(per[k]), sub(per["noesis_soi"]))
                                                 for k in ("noesis_soi", "noesis_foule", "stack_foule")}
                res["tache_F3"] = {k: f3_task(P[k], rating[t], people, day, order, test_idx)
                                   for k in ("soi_ridge", "noesis_soi", "foule_ridge", "noesis_foule", "stack_foule",
                                             f"noesis_foule_decal_{DECAL_LAMBDA}") if k in P}
                export[t] = P
                with (out / f"reasoning_foule_{t}.jsonl").open("w", encoding="utf-8") as fh:
                    for c, i, tr_ in layers["foule"]["traces"]:
                        fh.write(json.dumps(L._json_safe({"cellule": c, "participant": people[i],
                                                          "recording": rows[i]["recording"], "video": vid[i],
                                                          "spectateurs": n_view[i], **tr_}),
                                            ensure_ascii=False) + "\n")
            res_split[t] = res
            if split > 0 and os.environ.get("FOULE_EXPORT_SPLITS"):
                split_export[t] = P
            d = res["modeles"]["noesis_foule"].get("delta", {})
            print(f"[FOULE] tirage {split} {t} : soi {res['modeles']['noesis_soi']['auc']} -> foule "
                  f"{res['modeles']['noesis_foule']['auc']} (delta {d.get('moyenne')} {d.get('ic95')})", flush=True)
        results["tirages"][str(split)] = res_split
        if split_export:
            pd.DataFrame({"participant": people, "recording": [r["recording"] for r in rows], "video": vid,
                          "cellule": cell, **{f"y_{t}": y[t] for t in TARGETS},
                          **{f"{k}_{t}": v for t in split_export for k, v in split_export[t].items()
                             if not k.startswith("courbe_")}}).to_csv(out / f"predictions_tirage{split}.tsv",
                                                                     sep="\t", index=False)
        if split == 0:
            pd.DataFrame({"participant": people, "recording": [r["recording"] for r in rows], "video": vid,
                          "theme": [theme_of.get(v, v) for v in vid], "jour": day, "ordre": order,
                          "cellule": cell, "spectateurs": n_view,
                          **{f"y_{t}": y[t] for t in TARGETS},
                          **{f"{k}_{t}": v for t in export for k, v in export[t].items()
                             if not k.startswith("courbe_")}}).to_csv(out / "predictions.tsv", sep="\t", index=False)
        if time.monotonic() > deadline:
            results["arret"] = f"échéance atteinte après le tirage {split}"
            break
    for t, ctx in x_ctx.items():                 # passe « règles » (v1.2a) en fin de job, si le temps le permet
        if os.environ.get("FOULE_X_REGLES", "1") == "0":
            break
        if time.monotonic() > deadline - X_RULES_RESERVE_S:
            results.setdefault("journal_x", {})[t] = "règles sautées : temps insuffisant"
            continue
        t_x = time.monotonic()
        try:
            blk, xs = _noesis_x(t, rows, people, vid, th, ctx["cell"], y[t], ctx["P"], ctx["per"], ctx["test_idx"],
                                rules=True, out=out, prefix="noesis_x", tag="_regles", **X_VARIANTES["noesis_x"])
            results["tirages"]["0"][t]["noesis_x_regles"] = blk
            pd.DataFrame({"participant": people, "recording": [r["recording"] for r in rows], "video": vid,
                          **{f"{k}_{t}": v for k, v in xs.items()}}).to_csv(
                out / f"predictions_noesis_x_regles_{t}.tsv", sep="\t", index=False)
            print(f"[FOULE] X règles tirage 0 {t} : {blk['modeles']['noesis_x']['auc']} "
                  f"({time.monotonic() - t_x:.0f} s)", flush=True)
        except Exception as exc:                 # noqa: BLE001 — journalisé
            results["tirages"]["0"][t]["noesis_x_regles"] = {"status": "FAILED", "reason": repr(exc)}
            print(f"[FOULE] passe règles X en échec : {exc!r}", flush=True)
    prim = results["tirages"]["0"]
    met = {}
    for t in TARGETS:
        d = prim[t]["modeles"]["noesis_foule"].get("delta", {})
        ci = d.get("ic95")
        met[t] = {"delta": d.get("moyenne"), "ic95": ci, "atteint": bool(ci and ci[0] > 0)}
    results["critere_principal"] = {"par_cible": met, "atteint": all(v["atteint"] for v in met.values())}
    results["parametres"] = {"foule_min": FOULE_MIN, "groupes_themes": THEME_GROUPS, "tirages": THEME_SPLITS,
                             "alpha_essai": ALPHA_ESSAI, "alpha_video": ALPHA_VIDEO, "plis": L.FOLDS,
                             "graine": L.SEED, "variables": len(L.NN_FEATURES), "essais": n,
                             "participants": len(set(people)), "graines": NEURAL_SEEDS, "f2": dict(F2)}
    results["critere_f2"] = CRITERE_F2
    dec = {t: prim[t].get("decal_contre_base", {}).get(str(DECAL_LAMBDA), {}).get("delta", {}) for t in TARGETS}
    results["critere_decal"] = {**CRITERE_DECAL, "par_cible": {t: {"delta": d.get("moyenne"), "ic95": d.get("ic95")}
                                                               for t, d in dec.items()},
                                "atteint": all(d.get("ic95") and d["ic95"][0] > 0 for d in dec.values())}
    results["critere_sync"] = {**CRITERE_SYNC, "par_cible": {
        t: {"delta": prim[t].get("sync_contre_sans", {}).get("delta", {}).get("moyenne"),
            "ic95": prim[t].get("sync_contre_sans", {}).get("delta", {}).get("ic95")} for t in TARGETS}}
    ci = results["critere_sync"]["par_cible"]["arousal"]["ic95"]
    results["critere_sync"]["atteint"] = bool(ci and ci[0] > 0)
    xd = {t: (prim[t].get("noesis_x") or {}).get("contre_s2_decal") or {} for t in TARGETS}
    results["critere_x"] = {**CRITERE_X, "par_cible": {t: {"auc": (prim[t].get("noesis_x") or {}).get("modeles", {})
                                                            .get("noesis_x", {}).get("auc"),
                                                            "delta": d_.get("delta", {}).get("moyenne"),
                                                            "ic95": d_.get("delta", {}).get("ic95")}
                                                        for t, d_ in xd.items()}}
    results["critere_x"]["atteint"] = all(v["ic95"] and v["ic95"][0] > 0 for v in results["critere_x"]["par_cible"].values())
    def _x2(prefix):
        out_ = {}
        for sp in ("1", "2"):
            blk = (results["tirages"].get(sp, {}).get("valence", {}) or {}).get(prefix) or {}
            dlt = (blk.get("contre_s2_decal") or {}).get("delta", {})
            out_[sp] = {"delta": dlt.get("moyenne"), "ic95": dlt.get("ic95"),
                        "atteint": bool(dlt.get("ic95") and dlt["ic95"][0] > -0.01)}
        return {"par_tirage": out_, "atteint": all(v["atteint"] for v in out_.values())}
    results["critere_x2"] = {**CRITERE_X2, "H1": _x2("noesis_x_robuste"), "H2": _x2("noesis_x"),
                             "H3": results["critere_x"]["atteint"]}
    results["journal"] = {**log, "secondes": round(time.monotonic() - t0, 1)}
    (out / "metrics.json").write_text(json.dumps(L._json_safe(results), ensure_ascii=False, indent=1,
                                                 allow_nan=False), encoding="utf-8")
    print(f"[FOULE] critère principal : {results['critere_principal']}", flush=True)
    return results


def label_maps(label_path: Path) -> tuple[dict, dict]:
    lab = pd.read_csv(label_path, low_memory=False)
    # Thème = racine du nom de fichier (accident_2.mp4 -> accident) : 84 racines <-> 84 thèmes.
    # La colonne video_theme vaut « TESTSUBJECT » sur les lignes masquées : inutilisable seule.
    videos = lab.video.dropna().astype(str).unique()
    theme = {v: re.sub(r"_\d+\.mp4$", "", v) for v in videos}
    o = lab.assign(o=pd.to_numeric(lab.get("video_presentation_order"), errors="coerce"),
                   d=pd.to_numeric(lab.day, errors="coerce")).dropna(subset=["o", "d"])
    order = {(str(p), int(d), str(v)): float(x) for p, d, v, x in zip(o.participant_id, o.d, o.video, o.o)}
    return theme, order


def full_dataset(data_dir: Path) -> bool:
    data_dir = Path(data_dir)
    if not any((data_dir / n).is_file() for n in ("labels_train.csv", "labels.csv")):
        return False
    people = {p.parent.name for p in data_dir.glob(f"{L.SOURCE}/P*/*emotion-video*.bdf")}
    return len(people) >= 8


def run(data_dir: Path, out_dir: Path) -> dict:
    start = time.monotonic()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_path = next(data_dir / n for n in ("labels_train.csv", "labels.csv") if (data_dir / n).is_file())
    L.SUBSET = "all"                                          # dev 23 + confirmation, analysés ensemble
    L.TARGET, L.BINARY = "valence", True
    print(f"[FOULE] étape F, racine {data_dir}, labels {label_path.name}", flush=True)
    per: dict = {}
    rated = L.collect_labeled(data_dir, L.index_labels(label_path), per)
    tensors = [r.pop("_tensor", None) for r in rated]
    print(f"[FOULE] extraction {time.monotonic() - start:.0f} s, {len(rated)} essais", flush=True)
    pd.DataFrame(rated, columns=["participant", "recording", "marker", "video", "label",
                                 "rating_valence", "rating_arousal", *L.TABLE_FEATURES]).to_csv(
        out_dir / "rated_features.tsv", sep="\t", index=False)
    theme, order = label_maps(label_path)
    res = foule_experiment(rated, tensors, theme, order, out_dir / "foule", start + BUDGET_S)
    (out_dir / "status.json").write_text(json.dumps(
        {"status": "COMPLETE", "etape": "F", "secondes": round(time.monotonic() - start, 1),
         "critere_principal_atteint": res["critere_principal"]["atteint"]}, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Étape F : foule physiologique comme argument NOESIS")
    ap.add_argument("--data", type=Path, help="racine du jeu complet (extraction BDF)")
    ap.add_argument("--table", type=Path, help="rated_features.tsv déjà extrait (rejeu, arguments ridge)")
    ap.add_argument("--labels", type=Path, help="labels_train.csv (thèmes, ordre) pour --table")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--f2", action="append", default=[], metavar="CLE=0|1",
                    help="active/désactive une amélioration F2 (ablation), ex. --f2 foule_theme=0")
    a = ap.parse_args()
    for kv in a.f2:
        k, v = kv.split("=")
        if k not in F2:
            ap.error(f"clé F2 inconnue : {k}")
        F2[k] = v if k == "poids_population" else v not in ("0", "false", "non")
    if a.table:
        rows = pd.read_csv(a.table, sep="\t", low_memory=False).to_dict("records")
        theme, order = label_maps(a.labels)
        foule_experiment(rows, None, theme, order, a.out, time.monotonic() + 10 * BUDGET_S)
    else:
        run(a.data, a.out)


if __name__ == "__main__":
    main()
