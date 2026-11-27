"""Corps seul, version dynamique (exploratoire) : la réponse de chaque essai, rapportée à la ligne de base qui le précède.

Ce que l'extraction officielle n'a jamais mesuré : l'EMG du visage (70–240 Hz, perdu dans PREPROCESSED, filtré sous
~45 Hz), les saccades (EOG horizontal F7 − F8), et le décours seconde par seconde du cœur et de la peau.
EEG, EMG et EOG viennent de CURATED ; ECG, conductance et respiration de PREPROCESSED (comme le job gates).

Fenêtres relatives au début de la vidéo t0 : base [t0−2, t0[, w1 [t0+0,5, t0+3,5[, w2 [t0+3,5, t0+6,5[,
w3 [t0+6,5, t0+9,5[ ; rien après la fin de la vidéo (l'écran de notation suit : mouvements des yeux et de la main).
  emg_<voie>_d1..3, emg_<voie>_lvl        EMG par voie : log puissance moins la base, et niveau absolu ;
  emg_<groupe>_d1..3, emg_asym_*          front / tempe, gauche / droite, asymétrie droite − gauche ;
  eeg_<région>_<bande>_d1..3              thêta / alpha / bêta par région, log puissance moins la base ;
  eog_sacc_d1..3, eog_range_d1..3         saccades horizontales : taux et amplitude, moins la base ;
  hr_b0..9, hr_min_0_4, hr_max_4_10       fréquence cardiaque seconde par seconde moins la base [t0−3, t0[ ;
  gsr_b0..9, scr_amp, scr_rise, scr_lat   conductance seconde par seconde (µS), réponse cutanée 1–5 s ;
  resp_amp_d1..3, resp_rate_d1..3         respiration : amplitude (log rapport) et rythme, moins la base ;
  blink_rate_d1..3, blink_lat             clignements (Fp1/Fp2) : taux moins la base, latence du premier.
Séquences (corps_sequences.npz) : 38 voies à 4 Hz de t0−2 à t0+10 (48 pas), pour les modèles temporels.
Lecture BDF, conversion de la conductance, fréquence cardiaque et clignements : fonctions du job gates (Youssef El Otmani).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, iirnotch, sosfiltfilt, tf2sos, welch

from gates.bdf import bandpass, detect_blinks, load_map, read_channels, segment_events
from gates.extract import gsr_to_uS, heart_rate

FS = 1000.0
EMG_L = ["Fp1", "AF7", "AF3", "F7", "FT7", "T7", "F9", "T9", "TP7", "P9"]
EMG_R = ["Fp2", "AF8", "AF4", "F8", "FT8", "T8", "F10", "T10", "TP8", "P10"]
EMG_GROUPS = {"front_L": ["Fp1", "AF7", "AF3", "F7"], "front_R": ["Fp2", "AF8", "AF4", "F8"],
              "temp_L": ["FT7", "T7", "F9", "T9", "TP7"], "temp_R": ["FT8", "T8", "F10", "T10", "TP8"]}
EEG_REGIONS = {"frontal": ["F3", "F4", "Fz", "AF3", "AF4"], "central": ["C3", "C4", "FC1", "FC2", "CP1", "CP2"],
               "posterior": ["P3", "P4", "Pz", "O1", "O2", "POz"], "temporal": ["T7", "T8", "FT7", "FT8"]}
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
WIN = {"base": (-2.0, 0.0), "w1": (0.5, 3.5), "w2": (3.5, 6.5), "w3": (6.5, 9.5)}
SEQ_HZ, SEQ_START, SEQ_STEPS = 4, -2.0, 48
SEQ_CHANNELS = ([f"emg_{c}" for c in EMG_L + EMG_R] + [f"eeg_{r}_{b}" for r in EEG_REGIONS for b in BANDS]
                + ["hr", "gsr", "resp", "eog_h", "eog_vel", "blinks"])
KEYS = ["participant", "day", "marker", "video"]


def emg_filter(x: np.ndarray, fs: float = FS) -> np.ndarray:
    y = bandpass(x, fs, 70, 240, order=4)
    for f0 in (100.0, 150.0, 200.0):                       # harmoniques du secteur à 50 Hz
        b, a = iirnotch(f0, 30, fs)
        y = sosfiltfilt(tf2sos(b, a), y)
    return y


def _seg(x, t0, a, b, fs=FS):
    i0, i1 = int(round((t0 + a) * fs)), int(round((t0 + b) * fs))
    if i0 < 0 or i1 > len(x) or i1 <= i0:
        return None
    return x[i0:i1]


def _logpow(x):
    return float(np.log10(np.mean(x * x) + 1e-6)) if x is not None and len(x) else np.nan


def _bandlog(x, fs=FS):
    """log puissance thêta / alpha / bêta d'un segment (un seul Welch)."""
    if x is None or len(x) < fs:
        return {b: np.nan for b in BANDS}
    f, p = welch(x, fs=fs, nperseg=int(fs))
    return {b: float(np.log10(np.trapezoid(p[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)]) + 1e-9))
            for b, (lo, hi) in BANDS.items()}


def _bins(x, n_bins, fs=FS, how="mean"):
    """Moyenne (ou log puissance) par pas de 1/SEQ_HZ s depuis le début de la session."""
    k = int(fs / SEQ_HZ)
    v = np.asarray(x[: n_bins * k], float).reshape(n_bins, k)
    with np.errstate(all="ignore"):
        return np.log10(np.mean(v * v, 1) + 1e-6) if how == "logpow" else np.nanmean(v, 1)


def _robust(e):
    med = np.nanmedian(e)
    return (e - med) / (1.4826 * np.nanmedian(np.abs(e - med)) + 1e-9)


def session_signals(chan: dict) -> dict:
    """Signaux filtrés une seule fois par session, et leurs enveloppes à 4 Hz."""
    n = min(len(v) for v in chan.values())
    nb = int(n // (FS / SEQ_HZ))
    sig = {"n": n, "nb": nb, "emg": {c: emg_filter(v[:n]) for c, v in chan.items() if c in EMG_L + EMG_R},
           "eeg": {c: bandpass(v[:n], FS, 1, 40, order=3) for c, v in chan.items()
                   if any(c in r for r in EEG_REGIONS.values())}}
    env = {f"emg_{c}": _bins(x, nb, how="logpow") for c, x in sig["emg"].items()}
    for reg, chs in EEG_REGIONS.items():
        for bn, (lo, hi) in BANDS.items():
            per = [_bins(bandpass(sig["eeg"][c], FS, lo, hi, order=3), nb, how="logpow") for c in chs if c in sig["eeg"]]
            env[f"eeg_{reg}_{bn}"] = np.mean(per, 0) if per else np.full(nb, np.nan)
    tb = (np.arange(nb) + .5) / SEQ_HZ
    if "ecg" in chan:
        sig["hr_t"], sig["hr"] = heart_rate(chan["ecg"], FS)
        if len(sig["hr"]) > 3:
            j = np.clip(np.searchsorted(sig["hr_t"], tb), 1, len(sig["hr_t"]) - 1)
            gap = np.minimum(np.abs(tb - sig["hr_t"][j - 1]), np.abs(sig["hr_t"][j] - tb))
            env["hr"] = np.where(gap < 2, np.interp(tb, sig["hr_t"], sig["hr"]), np.nan)
    if "gsr" in chan:
        us = gsr_to_uS(chan["gsr"])
        k = int(.25 * FS)
        ok = np.isfinite(us)
        sm = np.convolve(np.where(ok, us, 0), np.ones(k) / k, "same") / np.maximum(np.convolve(ok, np.ones(k) / k, "same"), 1e-9)
        sig["gsr"] = np.where(np.convolve(ok, np.ones(k), "same") >= .8 * k, sm, np.nan)
        env["gsr"] = _bins(sig["gsr"][:n], nb)
    if "resp" in chan:
        sig["resp"] = bandpass(chan["resp"], FS, .1, 1.0, order=2)
        r = _bins(sig["resp"][:n], nb)
        env["resp"] = (r - np.nanmean(r)) / (np.nanstd(r) + 1e-9)
    if "F7" in chan and "F8" in chan:
        h = bandpass(chan["F7"][:n] - chan["F8"][:n], FS, .1, 15, order=2)
        vel = np.abs(np.gradient(h)) * FS
        thr = 6 * 1.4826 * np.median(np.abs(vel - np.median(vel)))
        sig["eog_h"], sig["sacc"] = h, find_peaks(vel, height=thr, distance=int(.1 * FS))[0] / FS
        env["eog_h"], env["eog_vel"] = _robust(_bins(h, nb)), _robust(_bins(vel, nb))
    if "Fp1" in chan and "Fp2" in chan:
        sig["blinks"] = detect_blinks(chan["Fp1"], chan["Fp2"], FS)
        env["blinks"] = np.bincount(np.clip((sig["blinks"] * SEQ_HZ).astype(int), 0, nb - 1), minlength=nb)[:nb].astype(float)
    sig["env"] = env
    return sig


def trial_sequence(sig: dict, t0: float) -> np.ndarray:
    s0 = int(round((t0 + SEQ_START) * SEQ_HZ))
    out = np.full((len(SEQ_CHANNELS), SEQ_STEPS), np.nan, np.float32)
    if s0 < 0 or s0 + SEQ_STEPS > sig["nb"]:
        return out
    for i, c in enumerate(SEQ_CHANNELS):
        if c in sig["env"]:
            out[i] = sig["env"][c][s0:s0 + SEQ_STEPS]
    return out


def trial_features(sig: dict, t0: float) -> dict:
    out = {}
    for c, x in sig["emg"].items():
        lp = {w: _logpow(_seg(x, t0, *ab)) for w, ab in WIN.items()}
        for k, w in enumerate(("w1", "w2", "w3"), 1):
            out[f"emg_{c}_d{k}"] = lp[w] - lp["base"]
        out[f"emg_{c}_lvl"] = float(np.nanmean([lp[w] for w in ("w1", "w2", "w3")]))
    for gname, chs in EMG_GROUPS.items():
        for k in (1, 2, 3):
            out[f"emg_{gname}_d{k}"] = float(np.nanmean([out.get(f"emg_{c}_d{k}", np.nan) for c in chs]))
    for side in ("front", "temp"):
        for k in (1, 2, 3):
            out[f"emg_asym_{side}_d{k}"] = out[f"emg_{side}_R_d{k}"] - out[f"emg_{side}_L_d{k}"]
    for reg, chs in EEG_REGIONS.items():
        per = {w: [_bandlog(_seg(sig["eeg"][c], t0, *ab)) for c in chs if c in sig["eeg"]] for w, ab in WIN.items()}
        for bn in BANDS:
            v = {w: float(np.nanmean([p[bn] for p in per[w]])) if per[w] else np.nan for w in WIN}
            for k, w in enumerate(("w1", "w2", "w3"), 1):
                out[f"eeg_{reg}_{bn}_d{k}"] = v[w] - v["base"]
    if "sacc" in sig:
        st = sig["sacc"]

        def rate_s(a, b):
            return float(((st >= t0 + a) & (st < t0 + b)).sum() / (b - a))

        def rng(a, b):
            s = _seg(sig["eog_h"], t0, a, b)
            return float(np.log10(np.ptp(s) + 1e-3)) if s is not None and len(s) else np.nan

        for k, w in enumerate(("w1", "w2", "w3"), 1):
            out[f"eog_sacc_d{k}"] = rate_s(*WIN[w]) - rate_s(*WIN["base"])
            out[f"eog_range_d{k}"] = rng(*WIN[w]) - rng(*WIN["base"])
    if "hr" in sig and len(sig["hr"]):
        tm, hr = sig["hr_t"], sig["hr"]
        base = hr[(tm >= t0 - 3) & (tm < t0)]
        b0 = float(np.median(base)) if len(base) >= 2 else np.nan
        bins = []
        for k in range(10):
            v = hr[(tm >= t0 + k) & (tm < t0 + k + 1)]
            bins.append(float(np.mean(v)) - b0 if len(v) else np.nan)
            out[f"hr_b{k}"] = bins[-1]
        out["hr_min_0_4"] = float(np.nanmin(bins[:4])) if np.isfinite(bins[:4]).any() else np.nan
        out["hr_max_4_10"] = float(np.nanmax(bins[4:])) if np.isfinite(bins[4:]).any() else np.nan
    if "gsr" in sig:
        g = sig["gsr"]
        base = _seg(g, t0, -2, 0)
        b0 = float(np.nanmean(base)) if base is not None and np.isfinite(base).any() else np.nan
        for k in range(10):
            v = _seg(g, t0, k, k + 1)
            out[f"gsr_b{k}"] = float(np.nanmean(v)) - b0 if v is not None and np.isfinite(v).any() else np.nan
        w = _seg(g, t0, 1, 5)
        if w is not None and np.isfinite(w).mean() > .8:
            dv = np.diff(np.nan_to_num(w, nan=np.nanmean(w))[::50]) * 20       # µS/s à 20 Hz
            out["scr_amp"] = float(np.nanmax(w) - np.nanmin(w[:max(1, len(w) // 4)]))
            out["scr_rise"] = float(np.max(dv)) if len(dv) else np.nan
            out["scr_lat"] = float(1 + np.argmax(dv) / 20) if len(dv) else np.nan
    if "resp" in sig:
        r = sig["resp"]
        seg = {w: _seg(r, t0, *ab) for w, ab in WIN.items()}
        amp = {w: float(np.std(s)) if s is not None and len(s) else np.nan for w, s in seg.items()}
        rate = {w: float(np.sum(np.diff(np.sign(s)) > 0) / (len(s) / FS)) if s is not None and len(s) else np.nan
                for w, s in seg.items()}
        for k, w in enumerate(("w1", "w2", "w3"), 1):
            out[f"resp_amp_d{k}"] = float(np.log((amp[w] + 1e-9) / (amp["base"] + 1e-9)))
            out[f"resp_rate_d{k}"] = rate[w] - rate["base"]
    if "blinks" in sig:
        bt = sig["blinks"]

        def rate_b(a, b):
            return float(((bt >= t0 + a) & (bt < t0 + b)).sum() / (b - a))

        b0 = rate_b(-3, 0)
        for k, w in enumerate(("w1", "w2", "w3"), 1):
            out[f"blink_rate_d{k}"] = rate_b(*WIN[w]) - b0
        after = bt[(bt >= t0) & (bt < t0 + 10)]
        out["blink_lat"] = float(after[0] - t0) if len(after) else 10.0
    return out


def corps_day(args, task: str = "emotion-video", trial_type: str = "emotion_video"):
    """→ (lignes de traits, séquences (n, 38, 48), message d'erreur) pour une session."""
    data_dir, pid, day = args
    cur = data_dir / "CURATED" / pid / f"{pid}_day-{day}_task-{task}_multimodal.bdf"
    pre = data_dir / "PREPROCESSED" / pid / f"{pid}_day-{day}_task-{task}_multimodal.bdf"
    meta = data_dir / "PREPROCESSED" / pid / f"{pid}_day-{day}_metadata.json"
    if not cur.exists() or not meta.exists():
        return [], None, f"{pid} day {day}: fichier absent"
    try:
        ev, org = segment_events(meta, task)
        ev = [e for e in ev if e.get("trial_type") == trial_type]
        ix = load_map(cur)
        want = [c for c in EMG_L + EMG_R + sorted({c for r in EEG_REGIONS.values() for c in r}) if c in ix]
        raw = read_channels(cur, sorted({ix[c] for c in want}))
        chan = {c: raw[ix[c]][0].astype(float) for c in want}
        src, ixp = (pre, load_map(pre)) if pre.exists() else (cur, ix)
        phys = [k for k in ("ecg", "gsr", "resp") if k in ixp]
        rawp = read_channels(src, [ixp[k] for k in phys])
        chan.update({k: rawp[ixp[k]][0].astype(float) for k in phys})
        sig = session_signals(chan)
        rows, seqs = [], []
        for e in ev:
            t0 = float(e["onset_s"]) - org
            rows.append({"participant": pid, "day": int(day), "marker": e.get("marker_id"), "video": e.get("media_file"),
                         **trial_features(sig, t0)})
            seqs.append(trial_sequence(sig, t0))
        return rows, (np.stack(seqs) if seqs else None), ""
    except Exception as exc:                      # une session illisible ne doit pas arrêter le job
        return [], None, f"{pid} day {day}: {exc!r}"


def _job(args):
    return corps_day(args)


def extract(data_dir: Path, out_dir: Path, workers: int = 32, budget_min: float = 22) -> Path:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.monotonic()
    days = sorted({(p.parent.name, p.name.split("_day-")[1].split("_")[0])
                   for p in (data_dir / "CURATED").glob("P*/P*_day-*_task-emotion-video_multimodal.bdf")})
    print(f"[CORPS] {len(days)} sessions CURATED", flush=True)
    rows, seqs, errors, late = [], [], [], 0
    ex = ProcessPoolExecutor(max_workers=workers)
    futs = [ex.submit(_job, (data_dir, p, d)) for p, d in days]
    for k, fu in enumerate(as_completed(futs), 1):
        r, s, err = fu.result()
        if r and s is not None:
            rows += r
            seqs.append(s)
        if err:
            errors.append(err)
        if k % 50 == 0:
            print(f"[CORPS] {k}/{len(days)} sessions, {time.monotonic() - t0:.0f} s", flush=True)
        if time.monotonic() - t0 > budget_min * 60:
            late = len(days) - k
            print(f"[CORPS] budget atteint, {late} sessions abandonnées", flush=True)
            break
    ex.shutdown(wait=False, cancel_futures=True)
    feats = Path(out_dir) / "corps_features.csv.gz"
    pd.DataFrame(rows).to_csv(feats, index=False, compression="gzip")
    if seqs:
        keys = pd.DataFrame(rows)[KEYS]
        np.savez_compressed(Path(out_dir) / "corps_sequences.npz", x=np.concatenate(seqs).astype(np.float16),
                            channels=np.array(SEQ_CHANNELS), participant=keys.participant.astype(str).to_numpy(),
                            day=keys.day.to_numpy(), marker=keys.marker.to_numpy(), video=keys.video.astype(str).to_numpy())
    (Path(out_dir) / "extraction_status.json").write_text(json.dumps(
        {"sessions": len(days), "essais": len(rows), "abandonnees_budget": late, "n_erreurs": len(errors),
         "erreurs": errors[:50], "secondes": round(time.monotonic() - t0, 1)}, ensure_ascii=False))
    print(f"[CORPS] {len(rows)} essais, {len(errors)} erreurs, {time.monotonic() - t0:.0f} s", flush=True)
    return feats


# ------------------------------------------------------------------ évaluation (16 cellules × 3 partitions, corps seul)
def robust_z(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float).copy()
    for g in np.unique(groups):
        ix = groups == g
        with np.errstate(all="ignore"):
            med = np.nanmedian(x[ix], 0)
            mad = 1.4826 * np.nanmedian(np.abs(x[ix] - med), 0)
            sd = np.where(mad > 1e-9, mad, np.nanstd(x[ix], 0) + 1e-9)
            x[ix] = (x[ix] - med) / sd
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -5, 5)


def load_corps(corps_csv: Path, table: Path) -> pd.DataFrame:
    """Traits corps alignés ligne à ligne sur protocole.load_table(table)."""
    keys = pd.read_csv(table, sep="\t", usecols=["participant", "recording", "marker", "video"], low_memory=False) \
        .drop_duplicates(["participant", "recording", "video"]).reset_index(drop=True)
    keys["participant"] = keys.participant.astype(str)
    keys["day"] = keys.recording.astype(str).str.extract(r"day-(\d+)")[0].astype(int)
    c = pd.read_csv(corps_csv, low_memory=False)
    c["participant"] = c.participant.astype(str)
    c = c.drop_duplicates(KEYS)
    m = keys[KEYS].merge(c, on=KEYS, how="left")
    assert len(m) == len(keys)
    return m


def evaluate(table: Path, corps_csv: Path, gates_csv: Path | None, out_dir: Path, hgb: bool = True) -> dict:
    """Variantes corps seul, même protocole que NOESIS-Trace ; écrit corps_metrics.json et corps_poids.tsv."""
    from noesis_trace.extraction import NN_FEATURES, bootstrap_ci
    from noesis_trace.modele import z_person
    from noesis_trace.protocole import cells, load_table, participant_fold, subject_aucs, theme_groups
    from noesis_trace.signaux_gates import GATES, load_gates
    t_start = time.monotonic()
    d = load_table(table)
    raw = pd.read_csv(table, sep="\t", low_memory=False).drop_duplicates(["participant", "recording", "video"]) \
        .reset_index(drop=True)
    people = d.participant.astype(str).to_numpy()
    base = [raw[list(NN_FEATURES)].to_numpy(float)]
    if gates_csv is not None and Path(gates_csv).is_file():
        g = load_gates(gates_csv, table)
        gv = g[list(GATES)].to_numpy(float)
        gv[g.gsr_valid.to_numpy(float) != 1, 1:3] = np.nan
        base.append(gv)
    X0 = robust_z(np.column_stack(base), people)
    cm = load_corps(corps_csv, table)
    ccols = [c for c in cm.columns if c not in KEYS]
    Xc = robust_z(cm[ccols].to_numpy(float), people)
    covered = float(np.isfinite(cm[ccols].to_numpy(float)).any(1).mean())
    variants = {"V0_reference_52": X0, "V1_corps_dynamique": Xc, "V2_reference_plus_corps": np.column_stack([X0, Xc])}
    f_, themes = participant_fold(d), d.theme.to_numpy()
    res = {"essais": len(d), "couverture_corps": round(covered, 4), "traits_corps": len(ccols), "variantes": {}}
    poids = {}

    def protocol(X, tg, model):
        rating, y = d[f"rating_{tg}"].to_numpy(float), d[f"y_{tg}"].to_numpy(float)
        per_split, coefs = [], []
        for split in range(3):
            score = np.full(len(d), np.nan)
            for f, gg, tr, te in cells(f_, theme_groups(themes, split)):
                tr = tr[np.isfinite(rating[tr])]
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
                z = (X - mu) / sd
                t = z_person(rating, people, tr)
                if model == "ridge":
                    b = np.linalg.solve(z[tr].T @ z[tr] + 1e4 * np.eye(z.shape[1]), z[tr].T @ (t - t.mean()))
                    score[te] = z[te] @ b
                    coefs.append(b)
                else:
                    from sklearn.ensemble import HistGradientBoostingRegressor
                    m = HistGradientBoostingRegressor(max_iter=250, learning_rate=.04, max_leaf_nodes=15,
                                                      min_samples_leaf=80, l2_regularization=1.0,
                                                      random_state=split * 16 + f * 4 + gg).fit(z[tr], t)
                    score[te] = m.predict(z[te])
            idx = np.flatnonzero(np.isfinite(score) & np.isfinite(y))
            per_split.append(subject_aucs(score, y, people, idx))
        return per_split, (np.mean(coefs, 0) if coefs else None)

    ref = {}
    jobs = [(n, "ridge") for n in variants] + ([("V2_reference_plus_corps", "hgb")] if hgb else [])
    for name, model in jobs:
        key = f"{name}__{model}"
        res["variantes"][key] = {}
        for tg in ("valence", "arousal"):
            per_split, coef = protocol(variants[name], tg, model)
            subj = sorted(set.intersection(*[set(p) for p in per_split]))
            avg = {s: float(np.mean([p[s] for p in per_split])) for s in subj}
            out = {"par_tirage": [round(float(np.mean(list(p.values()))), 4) for p in per_split],
                   "moyenne": round(float(np.mean(list(avg.values()))), 4), "ic95": bootstrap_ci(list(avg.values()))}
            if name == "V0_reference_52" and model == "ridge":
                ref[tg] = per_split
            elif tg in ref:
                gains = []
                for k, p in enumerate(per_split):
                    common = sorted(set(p) & set(ref[tg][k]))
                    diff = [p[s] - ref[tg][k][s] for s in common]
                    gains.append({"gain": round(float(np.mean(diff)), 4), "ic95": bootstrap_ci(diff)})
                out["gain_vs_reference_par_tirage"] = gains
            res["variantes"][key][tg] = out
            if coef is not None and name == "V1_corps_dynamique":
                poids[tg] = coef
            print(f"[CORPS] {key} {tg} {out['moyenne']} {out['par_tirage']} ({time.monotonic() - t_start:.0f} s)", flush=True)
    if poids:
        pd.DataFrame({"trait": ccols, **{f"poids_{tg}": np.round(v, 5) for tg, v in poids.items()}}) \
            .to_csv(Path(out_dir) / "corps_poids.tsv", sep="\t", index=False)
    res["secondes"] = round(time.monotonic() - t_start, 1)
    (Path(out_dir) / "corps_metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def run(data_dir: Path, out_dir: Path, table: Path, gates_csv: Path | None) -> None:
    """Étape exploratoire du job : extraction CURATED puis évaluation ; n'arrête jamais le run officiel."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        feats = extract(Path(data_dir), out_dir)
        if Path(table).is_file():
            evaluate(Path(table), feats, gates_csv, out_dir)
        (out_dir / "status.json").write_text(json.dumps({"status": "COMPLETE"}))
    except Exception as exc:
        import traceback
        (out_dir / "status.json").write_text(json.dumps({"status": "FAILED", "erreur": repr(exc),
                                                         "trace": traceback.format_exc()[-3000:]}, ensure_ascii=False))
        print(f"[CORPS] échec : {exc!r}", flush=True)
