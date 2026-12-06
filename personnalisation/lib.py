"""Shared model library: per-fold experts (clip prior, person calibration, running state, previous clip, neighbours) + a torch stacker.  DEV people only unless OPEN_TEST=1."""
import os
import numpy as np, pandas as pd, torch
from common import *

OPEN_TEST = os.environ.get("OPEN_TEST", "0") == "1"
L, Q = load(open_test=OPEN_TEST); n = len(L); has = (L.n_rep >= 1).values; fold_row = L.fold.fillna(-1).astype(int).values
pids = pd.factorize(L.participant_id)[0]; NP = pids.max() + 1; clip = pd.factorize(L.video)[0]; NC = clip.max() + 1; f = L.f.values
Lh = L.copy(); Lh["h"] = has.astype(int); hrank = np.where(has, (Lh.groupby("participant_id").h.cumsum() - 1).values, -1)
prev = np.r_[0, np.arange(n - 1)]; prev_ok = L.prev_ok.values & has[prev] & has
ar_dev = (L.rating_arousal - L.rating_arousal.where(L.set == "dev").groupby(L.video).transform("mean")).abs().values      # clip means from DEV raters only (identical in dev mode; keeps test labels out of the expressiveness feature)
_P = pd.read_csv(table("participants"), low_memory=False); _P["age"] = pd.to_numeric(_P.age, errors="coerce"); _P["gender"] = _P.gender.str.lower()
_d = L.groupby("participant_id").first().join(_P.set_index("participant_id")[["age", "gender"]], rsuffix="_p"); age_p = _d.reindex(pd.factorize(L.participant_id)[1]).age_p.values; gen_p = _d.reindex(pd.factorize(L.participant_id)[1]).gender_p.values


def emotion_axes():
    """Arousal / valence coordinates of each emotion (z-scored within person, single-emotion DEV trials), standardised across emotions -> (2, K) tensor."""
    dv = (L.set == "dev").values & (L.n_rep == 1).values; Z = L.copy()
    for c in ("rating_valence", "rating_arousal"): Z[c] = Z.groupby("participant_id")[c].transform(lambda s_: (s_ - s_.mean()) / s_.std())
    a = np.array([Z[dv & (L.rep.str[0] == e).values].rating_arousal.mean() for e in EMOS]); v = np.array([Z[dv & (L.rep.str[0] == e).values].rating_valence.mean() for e in EMOS])
    return torch.tensor(np.stack([(a - a.mean()) / a.std(), (v - v.mean()) / v.std()]), dtype=torch.float32)


def neighbour_features(k, V, ncal, topk=20, min_co=8, kappa=1.0):
    """Collaborative filtering on deviations (reported mixture - clip prior).  Pool = training people only.  Returns raw (n,K) arrays: cosine-, agreement- and demographic-neighbour predictions."""
    dev = np.where(has[:, None], Q - V, 0.0); A = np.zeros((NP, NC, K), np.float32); cnt = np.zeros((NP, NC), np.float32); Ac = np.zeros_like(A); cc = np.zeros_like(cnt)
    r = np.flatnonzero(has); np.add.at(A, (pids[r], clip[r]), dev[r]); np.add.at(cnt, (pids[r], clip[r]), 1); rc = r[hrank[r] < ncal]; np.add.at(Ac, (pids[rc], clip[rc]), dev[rc]); np.add.at(cc, (pids[rc], clip[rc]), 1)
    A = A / np.maximum(cnt, 1)[:, :, None]; Ac = Ac / np.maximum(cc, 1)[:, :, None]; M = cnt > 0; Mc = cc > 0
    pool = np.unique(pids[(fold_row != k) & has]); Ap, Mp = A[pool], M[pool]; n2q = (Ap ** 2).sum(2); Nc = np.zeros((n, K)); Na = np.zeros((n, K)); Nd = np.zeros((n, K))
    for p in range(NP):
        rows = np.flatnonzero((pids == p) & has)
        if len(rows) == 0: continue
        xp, mp = Ac[p], Mc[p]; sel = pool != p; co = Mp.astype(np.float32) @ mp.astype(np.float32); num = Ap.reshape(len(pool), -1) @ xp.reshape(-1)
        den = np.sqrt(((Mp.astype(np.float32) @ (xp ** 2).sum(1)) * (n2q @ mp.astype(np.float32))) + 1e-9); cos = num / den
        mn = np.minimum(np.abs(Ap), np.abs(xp)[None]); agree = (np.sign(Ap) * np.sign(xp)[None] * mn).sum((1, 2)) / (mn.sum((1, 2)) + 1e-9)
        okq = sel & (co >= min_co)
        for name, s, out in (("cos", cos, Nc), ("agree", agree, Na)):
            sc = np.where(okq & (s > 0), s, 0.0); nb = np.argsort(-sc)[:topk]; nb = nb[sc[nb] > 0]
            if len(nb) == 0: continue
            w = sc[nb][:, None] * Mp[nb][:, clip[rows]].T.T                                    # (nb, rows)
            out[rows] = (np.einsum("qr,qrk->rk", w, Ap[nb][:, clip[rows], :]) / (w.sum(0)[:, None] + kappa))
        if not np.isnan(age_p[p]) and isinstance(gen_p[p], str):
            same = sel & (gen_p[pool] == gen_p[p]) & (np.abs(age_p[pool] - age_p[p]) <= 8)
            if same.any():
                w = Mp[same][:, clip[rows]].astype(np.float32); Nd[rows] = np.einsum("qr,qrk->rk", w, Ap[same][:, clip[rows], :]) / (w.sum(0)[:, None] + kappa)
    return Nc, Na, Nd


def features(k, lam=0.9, ncal=20, neighbours=False, lam2=0.98):
    tr = (fold_row != k) & has; cons, g = clip_consensus(L, Q, tr); V = cons["mix"]; Vp = np.where(prev_ok[:, None], V[prev], g)
    D = np.zeros((n, K)); D2 = np.zeros((n, K)); Pc = np.tile(g, (n, 1)); ex = np.zeros((n, 2))
    for p in range(NP):
        idx = np.flatnonzero((pids == p) & has)
        if len(idx) == 0: continue
        run = np.zeros(K); w = 0.0; run2 = np.zeros(K); w2 = 0.0
        for j in idx:
            D[j] = run / w if w > 0 else 0; run = lam * run + (Q[j] - V[j]); w = lam * w + 1
            D2[j] = run2 / w2 if w2 > 0 else 0; run2 = lam2 * run2 + (Q[j] - V[j]); w2 = lam2 * w2 + 1
        cal = idx[:ncal]; Pc[idx] = (Q[cal].sum(0) + 3 * g) / (len(cal) + 3); ex[idx, 0] = entropy(Q[cal]).mean(); ex[idx, 1] = np.nanmean(ar_dev[cal])
    resA = L.rating_arousal.values - cons["aro"]; resV = L.rating_valence.values - cons["val"]; RS = np.zeros((n, 4))                      # running (lam .9 / .98) mean of the person's PAST rating deviations from the clip consensus
    for p in range(NP):
        idx = np.flatnonzero((pids == p) & has); ra, rv, wa, wv = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
        for j in idx:
            RS[j] = [ra[0] / wa[0] if wa[0] > 0 else 0, rv[0] / wv[0] if wv[0] > 0 else 0, ra[1] / wa[1] if wa[1] > 0 else 0, rv[1] / wv[1] if wv[1] > 0 else 0]
            for q, lam_ in enumerate((lam, lam2)):
                if np.isfinite(resA[j]): ra[q] = lam_ * ra[q] + resA[j]; wa[q] = lam_ * wa[q] + 1
                if np.isfinite(resV[j]): rv[q] = lam_ * rv[q] + resV[j]; wv[q] = lam_ * wv[q] + 1
    mu, sd = ex[tr].mean(0), ex[tr].std(0) + 1e-6; ctx = np.c_[f - 0.5, np.log1p(np.maximum(hrank, 0)), entropy(V), (ex - mu) / sd]; cm, cs = ctx[tr].mean(0), ctx[tr].std(0) + 1e-6
    F = dict(V=V, Vp=Vp, D=D, D2=D2, Pc=Pc, ex=(ex - mu) / sd, g=g, ctx=(ctx - cm) / cs, RS=RS / 2.0)
    if neighbours: F["Nc"], F["Na"], F["Nd"] = neighbour_features(k, V, ncal)
    return F


def fit_predict(F, rows_tr, rows_te, comps, steps=80):
    """comps: dict of on/off flags: v,p,d,m (log-prob experts), nc,na,nd (neighbour deviations), tf, tx (temperature terms)."""
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    X = {"v": torch.log(T(F["V"]) + 1e-9), "p": torch.log(T(F["Pc"]) + 1e-9), "m": torch.log(T(F["Vp"]) + 1e-9), "d": T(F["D"]) * 5, "d2": T(F["D2"]) * 5}
    for nm, key in (("nc", "Nc"), ("na", "Na"), ("nd", "Nd")):
        if key in F: X[nm] = T(F[key]) * 10
    fpos, ex, Qt = T(f), T(F["ex"]), T(Q); w = {nm: torch.tensor(1.0 if nm == "v" else 0.0, requires_grad=True) for nm in X}; b = torch.zeros(K, requires_grad=True); t = torch.zeros(4, requires_grad=True)
    GM = T(F["G"]) if (comps.get("gates") and "G" in F) else None; Aax = emotion_axes() if (GM is not None and not comps.get("fullmap")) else None; Aq = torch.zeros(GM.shape[1], K if comps.get("fullmap") else 2, requires_grad=True) if GM is not None else None
    act = [nm for nm in X if comps.get(nm)]; C = T(F["ctx"]) if "ctx" in F else None; U = torch.zeros(C.shape[1], len(act), requires_grad=True) if (comps.get("moe") and C is not None) else None
    def logits(rows):
        z = sum((w[nm] + ((C[rows] @ U[:, j])[:, None] if U is not None else 0)) * X[nm][rows] for j, nm in enumerate(act)); tau = torch.exp(t[0] + comps.get("tf", 0) * t[1] * (fpos[rows] - 0.5) + comps.get("tx", 0) * (t[2] * ex[rows, 0] + t[3] * ex[rows, 1])); return tau[:, None] * z + b + ((GM[rows] @ Aq if comps.get("fullmap") else (GM[rows] @ Aq) @ Aax) if GM is not None else 0)
    opt = torch.optim.LBFGS(list(w.values()) + [b, t] + ([U] if U is not None else []) + ([Aq] if Aq is not None else []), lr=1.0, max_iter=steps, line_search_fn="strong_wolfe"); r = torch.tensor(rows_tr)
    def closure():
        opt.zero_grad(); loss = -(Qt[r] * torch.log_softmax(logits(r), 1)).sum(1).mean() + 1e-3 * (b ** 2).sum() + 1e-2 * (t[1:] ** 2).sum() + (1e-2 * (U ** 2).sum() if U is not None else 0) + (comps.get("ridge", 0.03) * (Aq ** 2).sum() if Aq is not None else 0); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad(): P = torch.softmax(logits(torch.tensor(rows_te)), 1).numpy()
    return P, {nm: float(v) for nm, v in w.items() if comps.get(nm)} | {"t": t.detach().numpy().round(3).tolist()} | ({"gate_alpha_beta": Aq.detach().numpy().round(3).tolist()} if Aq is not None else {})
