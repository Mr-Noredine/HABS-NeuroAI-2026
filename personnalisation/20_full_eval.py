"""20 - FULL-DATASET evaluation of body signals on top of the personal agent (v2).  Needs gates_all.csv.gz + gsr_qc.csv from the gate job (all participants).
Joint fit (agent experts + body-signal terms trained together, no nested-fit optimism):
   gates  : logits += sum_g gate_g * (alpha_g * arousal_axis + beta_g * valence_axis)          gate off => exactly zero
   EEG    : logits += z_eeg @ W        (W: 18 x 12, ridge)   continuous, person-z-scored band powers, frontal alpha asymmetry, theta/beta
Gates (per-person thresholds from the person's own signals; PREREG.md v1.5): heart rate >= p85 | blink burst (>=3 in 3 s, raw EEG) | sweat (usable GSR & SCR >= p90) | CALM: calm_score >= p80,
   calm_score = mean of available [z(log RMSSD), -z(breathing rate), -z(breathing irregularity)] (>= 2 available).   NO eye-tracker data.
Reference rows: global prior, video prior only.   Paired by participant, bootstrap CI; decision rule: CI excludes 0 AND gain >= 0.01 nats.
  python 20_full_eval.py                                          DEV: 5-fold CV over the 253 dev people (also selects the EEG ridge strength)
  OPEN_TEST=1 python 20_full_eval.py --frozen --eeg-ridge R       FINAL: train on all dev, score the locked test people ONCE (refuses to run twice: out/TEST_OPENED, which stores file hashes)
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import lib
from lib import *

ap = argparse.ArgumentParser(); ap.add_argument("--frozen", action="store_true"); ap.add_argument("--gates-dir", default="out/gates"); ap.add_argument("--eeg-ridge", type=float, default=None); args = ap.parse_args()
TEST = lib.OPEN_TEST
if TEST and not args.frozen: sys.exit("OPEN_TEST=1 requires --frozen (model, thresholds and PREREG committed).")
if TEST and os.path.exists("out/TEST_OPENED"): sys.exit("The locked test set has already been scored (out/TEST_OPENED). It may be opened once.")
rng = np.random.default_rng(0); NCAL = 20; BASE = dict(v=1, p=1, d=1, d2=1, tx=1, moe=1); GATE_RIDGE = 0.03
_all = os.path.join(os.path.dirname(os.path.abspath(args.gates_dir)), "gates_all.csv.gz")
G = pd.read_csv(_all) if os.path.exists(_all) else pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{args.gates_dir}/P*_day*.csv"))], ignore_index=True)
print(len(G), "gate rows from", G.pid.nunique(), "people (all participants; only DEV people are used unless --frozen)")
QC = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(args.gates_dir)), "gsr_qc.csv"))
QC["usable"] = (QC.clamped_frac < 0.2) & (QC.median_uS >= 1.5) & (QC.sd_1s_means_uS >= 0.05)      # PREREG v1.3: usable GSR sensor, from the data, no labels
G = G.merge(QC[["pid", "day", "usable"]], on=["pid", "day"], how="left"); G["usable"] = G.usable.fillna(False).astype(bool); G.loc[~G.usable, "gsr_peak_uS"] = np.nan; print("usable GSR participant-days:", int(QC.usable.sum()), "of", len(QC))
def pz(col, transform=None):
    x = G[col] if transform is None else transform(G[col]); return G.assign(_x=x).groupby("pid")["_x"].transform(lambda s: (s - s.mean()) / (s.std() if s.std() > 0 else np.nan))
qq = lambda c, q: G.groupby("pid")[c].transform(lambda s: s.quantile(q))
G["hr_z"] = pz("hr_delta"); G["gsr_z"] = pz("gsr_peak_uS"); G["blink_z"] = pz("blink_count")
HAS_V2 = {"rmssd_ms", "resp_rate_bpm", "resp_cv"} <= set(G.columns)
if HAS_V2:
    G["rmssd_z"] = pz("rmssd_ms", lambda s: np.log(s.clip(lower=1.0))); G["rate_z"] = pz("resp_rate_bpm"); G["cv_z"] = pz("resp_cv")
    comp = pd.concat([G.rmssd_z, -G.rate_z, -G.cv_z], axis=1); G["calm_score"] = comp.mean(axis=1).where(comp.notna().sum(axis=1) >= 2); G["g_calm"] = (G.calm_score >= qq("calm_score", .80)).astype(float).where(G.calm_score.notna(), 0.0)
G["g_hr"] = (G.hr_delta >= qq("hr_delta", .85)).astype(float).where(G.hr_delta.notna(), 0.0); G["g_blink"] = G.blink_burst.fillna(0.0).astype(float); G["g_sweat"] = ((G.gsr_peak_uS >= qq("gsr_peak_uS", .90)) & G.usable).astype(float)
GATES = ["g_hr", "g_blink", "g_sweat"] + (["g_calm"] if HAS_V2 else []); CONT = ["hr_z", "blink_z", "gsr_z"] + (["calm_score"] if HAS_V2 else [])
EEGC = sorted(c for c in G.columns if c.startswith("eeg_"))
for c in EEGC: G[c + "_z"] = pz(c)
EEGZ = [c + "_z" for c in EEGC]; print("gates:", GATES, "| EEG features:", len(EEGC))
if TEST and EEGC and args.eeg_ridge is None: sys.exit("--eeg-ridge (selected on dev) is required with --frozen when EEG features are present.")
key = (L.participant_id + "|" + L.video + "|" + L.start_marker.astype(float).astype(int).astype(str)).values; kidx = {k: i for i, k in enumerate(key)}
G["row"] = [kidx.get(f"{p}|{v}|{int(m)}", -1) for p, v, m in zip(G.pid, G.video, G.marker)]; G = G[G.row >= 0].drop_duplicates("row").set_index("row"); have = np.zeros(n, bool); have[G.index.values] = True
def mat(cols): M = np.zeros((n, len(cols))); M[G.index.values] = G[cols].fillna(0).values; return M
def only(cols, g): M = mat(cols); j = cols.index(g); out = np.zeros_like(M); out[:, j] = M[:, j]; return out
EEG_R = [args.eeg_ridge] if TEST else [0.003, 0.03, 0.3]
VARS = {"video prior only": (dict(v=1), None), "base agent": (dict(BASE), None), f"+ gated signals (all {len(GATES)})": (BASE | dict(gates=1, ridge=GATE_RIDGE), lambda: mat(GATES)),
        "+ same signals ungated": (BASE | dict(gates=1, ridge=GATE_RIDGE), lambda: mat(CONT))}
for g in GATES: VARS[f"+ gate alone: {g[2:]}"] = (BASE | dict(gates=1, ridge=GATE_RIDGE), (lambda g=g: only(GATES, g)))
if EEGC:
    for r_ in EEG_R: VARS[f"+ EEG add-on (ridge {r_})"] = (BASE | dict(gates=1, fullmap=1, ridge=r_), lambda: mat(EEGZ))
res = {v: np.full(n, np.nan) for v in list(VARS) + ["global prior"]}
for k in ([None] if TEST else range(5)):
    F = features(-1 if TEST else k, ncal=NCAL, lam2=0.98)
    tr = (have & has & (hrank >= NCAL) & (L.set == "dev").values) if TEST else (fold_row != k) & has & (hrank >= NCAL) & have
    te = ((L.set == "test").values & has & (hrank >= NCAL) & have) if TEST else (fold_row == k) & has & (hrank >= NCAL) & have; rtr, rte = np.flatnonzero(tr), np.flatnonzero(te)
    res["global prior"][rte] = ce(np.tile(F["g"], (len(rte), 1)), Q[rte])
    for v, (comps, builder) in VARS.items():
        if builder is not None: F["G"] = builder()
        P, par = fit_predict(F, rtr, rte, comps); res[v][rte] = ce(P, Q[rte])
    print("TEST" if TEST else f"fold {k}", f"{len(rte)} trials", flush=True)
ev = ~np.isnan(res["base agent"]); H = entropy(Q)[ev].mean()
out = {"mode": "TEST" if TEST else "DEV", "trials": int(ev.sum()), "people": int(len(set(pids[ev]))), "KL": {v: float(np.nanmean(res[v]) - H) for v in res}, "paired_vs_base": {}, "firing_rates": {g: float(G[g].mean()) for g in GATES}, "eeg_ridge_used": args.eeg_ridge}
for v in [x for x in VARS if x != "base agent"] + ["global prior"]:
    d = pd.DataFrame({"p": pids[ev], "d": res[v][ev] - res["base agent"][ev]}).groupby("p").d.mean().values; bs = [rng.choice(d, len(d)).mean() for _ in range(1000)]; ci = [float(x) for x in np.percentile(bs, [2.5, 97.5])]
    out["paired_vs_base"][v] = dict(delta=float(d.mean()), ci=ci, helps=bool(ci[1] < 0 and d.mean() <= -0.01), people_improved=int((d < 0).sum()), n_people=len(d))
tag = "test" if TEST else "dev"; json.dump(out, open(f"out/p20v2_{tag}_results.json", "w"), indent=1)
if TEST:
    h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); json.dump({"scored": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": {f: h(f) for f in ("PREREG.md", "split.csv", "20_full_eval.py", "lib.py", "common.py")}}, open("out/TEST_OPENED", "w"), indent=1)
fig, ax = plt.subplots(figsize=(10, 5.4)); ks = [k for k in out["paired_vs_base"] if k not in ("global prior", "video prior only")]
for i, kname in enumerate(ks): v = out["paired_vs_base"][kname]; ax.plot(v["ci"], [i, i], color="#86b6ef", linewidth=3); ax.plot(v["delta"], i, "o", color="#1c5cab")
ax.axvline(0, color="#888", linewidth=1); ax.axvline(-0.01, color="#e34948", linestyle="--", linewidth=1); ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=8.5); ax.invert_yaxis(); ax.set_xlabel("change in KL vs the personal agent (negative = better; dashed = pre-registered 0.01-nat threshold)")
ax.set_title(f"Body signals on top of the personal agent, {tag.upper()}: {out['people']} people, {out['trials']} trials", loc="left", fontweight="bold", fontsize=10.5); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(f"out/P20v2_{tag}.png", dpi=150)
print(json.dumps({k: v for k, v in out.items() if k != "paired_vs_base"}, indent=1)); [print(f"  {k:36s} {v['delta']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]  helps={v['helps']}  improved {v['people_improved']}/{v['n_people']}") for k, v in out["paired_vs_base"].items()]
