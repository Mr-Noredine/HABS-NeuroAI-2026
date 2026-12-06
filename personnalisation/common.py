"""Shared data layer for the personalisation experiments (dev people by default; the locked test set is only opened with open_test=True)."""
import os
import numpy as np, pandas as pd

DATA = os.environ.get("HABS_DATA", "D:/dev/habs-data")
EMOS = ["joy", "excitement", "surprise", "curiosity", "sensuality", "relaxation", "neutral", "guilt", "sadness", "fear", "anger", "disgust"]
def table(name):
    """labels / participants: the HF copy is *_train.csv, the mounted /data copy is plain .csv"""
    p = f"{DATA}/{name}_train.csv"; return p if os.path.exists(p) else f"{DATA}/{name}.csv"


SELF = ["self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3"]; K = len(EMOS); EI = {e: i for i, e in enumerate(EMOS)}


def softmax(z): z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
def ce(P, Q): return -(Q * np.log(P + 1e-12)).sum(1)
def entropy(Q): return -(Q * np.log(Q + 1e-12)).sum(1)


def load(open_test=False):
    """Trials of cohorts 2-5 (clean), with order, soft target Q, previous-trial links, split info.  Returns (L, Q)."""
    L = pd.read_csv(table("labels"), low_memory=False)
    L = L[(L.final_emotion_label != "TESTSUBJECT") & ~(L[SELF] == "TESTSUBJECT").any(axis=1) & (L.cohort >= 2)].copy()
    sp = pd.read_csv(os.path.join(os.path.dirname(__file__), "split.csv")); L = L.merge(sp[["participant_id", "set", "fold"]], on="participant_id", how="left")
    if not open_test: L = L[L.set == "dev"]
    L["rep"] = L[SELF].apply(lambda r: [x for x in r if isinstance(x, str)], axis=1); L["n_rep"] = L.rep.str.len()
    for c in ("rating_valence", "rating_arousal", "video_presentation_order", "age"): L[c] = pd.to_numeric(L[c], errors="coerce") if c in L else np.nan
    L["day"] = pd.to_numeric(L.day, errors="coerce"); L = L.dropna(subset=["video_presentation_order"]).sort_values(["participant_id", "video_presentation_order"]).reset_index(drop=True)
    L["order"] = L.video_presentation_order.astype(int); L["rank"] = L.groupby("participant_id").cumcount(); L["n_trials"] = L.groupby("participant_id")["rank"].transform("size")
    L["f"] = L["rank"] / (L.n_trials - 1)
    prev = L.groupby("participant_id").shift(1); ok = (prev.order == L.order - 1) & (prev.day == L.day)       # previous trial only if it is the immediately preceding presentation of the same day
    L["prev_ok"] = ok.values; L["prev_video"] = np.where(ok, prev.video, None)
    Q = np.zeros((len(L), K))
    for i, rep in enumerate(L.rep):
        if rep:
            w = np.array([1, .5, .25][:len(rep)], float); w /= w.sum()
            for e, x in zip(rep, w): Q[i, EI[e]] = x
    return L, Q


def clip_consensus(L, Q, mask_fit):
    """Leave-participant-out clip statistics from the rows in mask_fit (dev people): mean mixture (smoothed), mean valence, mean arousal, n raters -> arrays aligned with L rows."""
    vid, pid = pd.factorize(L.video)[0], pd.factorize(L.participant_id)[0]; nv, npp = vid.max() + 1, pid.max() + 1; has = (L.n_rep >= 1).values
    out = {}
    g = Q[mask_fit & has].mean(0)
    Sq = np.zeros((nv, K)); Nq = np.zeros(nv); m = mask_fit & has; np.add.at(Sq, vid[m], Q[m]); np.add.at(Nq, vid[m], 1)
    key = vid * npp + pid; Sqo = {};
    own = pd.DataFrame(Q[m]).groupby(key[m]).sum(); ownn = pd.Series(1, index=key[m]).groupby(level=0).sum()
    S_, N_ = Sq[vid].copy(), Nq[vid].copy(); inside = mask_fit & has
    idx = np.flatnonzero(inside); S_[idx] -= own.loc[key[idx]].values; N_[idx] -= ownn.loc[key[idx]].values
    out["mix"] = (S_ + 5 * g) / (N_[:, None] + 5)
    for c, name in (("rating_valence", "val"), ("rating_arousal", "aro")):
        y = L[c].values; ok = mask_fit & ~np.isnan(y); s = np.zeros(nv); n = np.zeros(nv); np.add.at(s, vid[ok], y[ok]); np.add.at(n, vid[ok], 1)
        ownS = pd.Series(y[ok]).groupby(key[ok]).sum(); ownN = pd.Series(1, index=key[ok]).groupby(level=0).sum(); S2, N2 = s[vid].copy(), n[vid].copy(); ii = np.flatnonzero(ok)
        S2[ii] -= ownS.loc[key[ii]].values; N2[ii] -= ownN.loc[key[ii]].values; out[name] = np.where(N2 > 0, S2 / np.maximum(N2, 1), np.nan)
    return out, g
