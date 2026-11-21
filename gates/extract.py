"""Per-trial body signals for every participant-day of the dataset, in parallel, with a checkpoint per participant-day (out_dir/gates/<pid>_day<d>.csv).

Per 10-s video trial (no labels needed):
  hr_delta                heart rate in the video minus the pre-stimulus window (-6..-4 s)                              [PREPROCESSED ECG]
  rmssd_ms                heart-rate variability (RMSSD of R-R intervals in the video window)                           [PREPROCESSED ECG]
  resp_rate_bpm, resp_cv  breathing rate and irregularity (CV of breath intervals) in the 20-s window -5..+15 s          [PREPROCESSED respiration]
  gsr_valid, gsr_level_uS, gsr_peak_uS   non-clamped GSR fraction, tonic level, SCR amplitude, microsiemens               [PREPROCESSED GSR]
  blink_count, blink_burst   blinks from RAW Fp1/Fp2 EEG (CURATED) and >= 3 blinks within 3 s                            [CURATED EEG]
  eeg_<region>_<band>     log10 power (uV^2) of delta/theta/alpha/beta over frontal, central, parietal, occipital regions, from blink-free 1-s epochs [PREPROCESSED EEG]
  eeg_faa, eeg_tbr_front  frontal alpha asymmetry (log alpha F4 - log alpha F3) and frontal theta/beta ratio (log)
Per participant-day (gsr_qc.csv): clamped fraction, median level, slow variability of the GSR -> 'usable' sensor rule applied at analysis time.
GSR validity: a sample is invalid when non-finite or <= -2.14e6 uV (the SenseBox clamp; real sentinel -2147483.648); readings beyond +-1 V are valid.  Eye-tracker data is NOT read (organisers: misaligned).
"""
import json, os, re, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import find_peaks
from .bdf import read_channels, load_map, segment_events, bandpass, detect_blinks

VOLT, RKOHM = [-2.14, -1.99755, -1.59528, .0167, 1.70074, 2.00199], [1000, 500, 250, 125, 50, 25]
CLAMP_UV = -2.14e6
REGIONS = {"frontal": ["Fz", "F3", "F4"], "central": ["C3", "C4"], "parietal": ["Pz", "P3", "P4"], "occipital": ["O1", "O2", "POz"]}
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def gsr_to_uS(v):
    """SenseBox voltage (uV) -> microsiemens; clamped / non-finite samples -> NaN."""
    v = np.asarray(v, float); bad = ~np.isfinite(v) | (v <= CLAMP_UV)
    return np.where(bad, np.nan, 1000 / np.interp(np.where(bad, 0, v) / 1e6, VOLT, RKOHM))


def blink_burst(times, t0, win=3.0, n=3):
    """(blink count in the 10-s video window, burst flag: >= n blinks within any `win` seconds)."""
    times = np.asarray(times, float); x = np.sort(times[(times >= t0) & (times < t0 + 10)]); return int(len(x)), int(max([((x >= a) & (x < a + win)).sum() for a in x] + [0]) >= n)


def heart_beats(ecg, fs=1000.0):
    """R-peak times (s)"""
    x = bandpass(ecg, fs, 5, 25); x = -x if abs(np.percentile(x, .5)) > abs(np.percentile(x, 99.5)) else x
    pk, _ = find_peaks(x, prominence=0.4 * np.percentile(x, 99.5), distance=int(0.33 * fs)); return pk / fs


def heart_rate(beats):
    """instantaneous heart rate -> (times, bpm)"""
    rr = np.diff(beats); ok = (rr > 0.4) & (rr < 1.5); return (beats[1:] + beats[:-1])[ok] / 2, 60 / rr[ok]


def rmssd(beats, t0, dur=10.0):
    """RMSSD (ms) of the R-R intervals of beats inside [t0, t0+dur); NaN if fewer than 5 beats."""
    b = beats[(beats >= t0) & (beats < t0 + dur)]
    if len(b) < 5: return np.nan
    rr = np.diff(b); rr = rr[(rr > 0.4) & (rr < 1.5)]; return float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000) if len(rr) >= 4 else np.nan


def breath_peaks(resp, fs=1000.0):
    """breath (inspiration-peak) times (s) from the low-passed respiration belt signal"""
    x = bandpass(resp, fs, 0.05, 0.7); sd = np.median(np.abs(x - np.median(x))) * 1.4826
    pk, _ = find_peaks(x, prominence=0.5 * sd, distance=int(1.5 * fs)); return pk / fs


def resp_features(peaks, t_lo, t_hi):
    """(breaths per minute, CV of breath intervals) from the breath peaks inside [t_lo, t_hi); NaN if fewer than 3 breaths"""
    b = np.asarray(peaks)[(peaks >= t_lo) & (peaks < t_hi)]
    if len(b) < 3: return np.nan, np.nan
    iv = np.diff(b); return float(60 / iv.mean()), float(iv.std() / iv.mean())


def band_powers(epochs, fs=1000):
    """epochs (n_epoch, 1000 samples, 1 s each) -> {band: mean power (uV^2)} averaged over epochs"""
    x = epochs - epochs.mean(1, keepdims=True); P = (np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2).mean(0); f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    return {b: float(P[(f >= lo) & (f < hi)].sum()) for b, (lo, hi) in BANDS.items()}


def eeg_features(eeg, t0, blinks, fs=1000):
    """eeg: {channel: 1-D array}; 10 one-second epochs of the video; epochs within 0.4 s of a blink are dropped (need >= 4 clean)."""
    keep = [e for e in range(10) if blinks is None or not ((blinks >= t0 + e - 0.4) & (blinks < t0 + e + 1.4)).any()]
    if len(keep) < 4: return {}
    chan = {}
    for c, x in eeg.items():
        i0 = int(t0 * fs)
        if i0 + 10 * fs > len(x) or i0 < 0: return {}
        chan[c] = band_powers(np.stack([x[i0 + e * fs: i0 + (e + 1) * fs] for e in keep]).astype(float))
    out = {}
    for reg, cs in REGIONS.items():
        cs = [c for c in cs if c in chan]
        for b in BANDS:
            if cs: out[f"eeg_{reg}_{b}"] = float(np.log10(np.mean([chan[c][b] for c in cs]) + 1e-9))
    if "F3" in chan and "F4" in chan: out["eeg_faa"] = float(np.log10(chan["F4"]["alpha"] + 1e-9) - np.log10(chan["F3"]["alpha"] + 1e-9))
    if "eeg_frontal_theta" in out and "eeg_frontal_beta" in out: out["eeg_tbr_front"] = out["eeg_frontal_theta"] - out["eeg_frontal_beta"]
    return out


def process_day(data_dir, pid, day):
    """-> (trial DataFrame, QC dict) for one participant-day."""
    pre = data_dir / "PREPROCESSED" / pid / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"; cur = data_dir / "CURATED" / pid / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"
    meta = data_dir / "PREPROCESSED" / pid / f"{pid}_day-{day}_metadata.json"; ev, org = segment_events(meta, "emotion-video"); ev = sorted([e for e in ev if e["trial_type"] == "emotion_video"], key=lambda e: e["onset_s"])
    ix = load_map(pre); eeg_names = [c for cs in REGIONS.values() for c in cs if c in ix]; idx = [ix["ecg"], ix["gsr"], ix["resp"]] + [ix[c] for c in eeg_names]
    d = read_channels(pre, idx); ecg, gs, rs = (d[ix[k]][0].astype(float) for k in ("ecg", "gsr", "resp")); eeg = {c: d[ix[c]][0] for c in eeg_names}; fs = 1000.0
    beats = heart_beats(ecg, fs); tm, hr = heart_rate(beats); breaths = breath_peaks(rs, fs); us = gsr_to_uS(gs); clamp = ~np.isfinite(us); m1 = us[: len(us) // 1000 * 1000].reshape(-1, 1000)
    qc = dict(pid=pid, day=day, clamped_frac=float(clamp.mean()), median_uS=float(np.nanmedian(us)) if (~clamp).any() else np.nan, sd_1s_means_uS=float(np.nanstd(np.nanmean(m1, 1))) if m1.size and (~clamp).any() else np.nan)
    bt = None
    if cur.exists():
        ixc = load_map(cur); dc = read_channels(cur, [ixc["Fp1"], ixc["Fp2"]]); bt = detect_blinks(dc[ixc["Fp1"]][0], dc[ixc["Fp2"]][0], fs)
    rows = []
    for e in ev:
        t0 = e["onset_s"] - org; r = dict(pid=pid, day=day, marker=e["marker_id"], video=e["media_file"], onset_s=t0)
        v = (tm >= t0) & (tm < t0 + 10); b = (tm >= t0 - 6) & (tm < t0 - 4); r["hr_delta"] = float(hr[v].mean() - hr[b].mean()) if v.sum() >= 3 and b.sum() >= 1 else np.nan
        r["rmssd_ms"] = rmssd(beats, t0); r["resp_rate_bpm"], r["resp_cv"] = resp_features(breaths, t0 - 5, t0 + 15)
        i0, i1, ib0, ib1 = max(int((t0 - 2) * fs), 0), int((t0 + 12) * fs), max(int((t0 - 2) * fs), 0), int(t0 * fs); seg = us[i0:i1]; r["gsr_valid"] = float(np.isfinite(seg).mean()) if len(seg) else np.nan
        ok = r["gsr_valid"] >= 0.8 if len(seg) else False
        r["gsr_level_uS"] = float(np.nanmean(us[ib0:ib1])) if ok and np.isfinite(us[ib0:ib1]).any() else np.nan
        r["gsr_peak_uS"] = float(np.nanmax(us[int(t0 * fs):i1]) - np.nanmean(us[ib0:ib1])) if ok and np.isfinite(us[ib0:ib1]).any() and np.isfinite(us[int(t0 * fs):i1]).any() else np.nan
        r["blink_count"], r["blink_burst"] = blink_burst(bt, t0) if bt is not None else (np.nan, np.nan)
        r.update(eeg_features(eeg, t0, bt))
        rows.append(r)
    return pd.DataFrame(rows), qc


def _job(args):
    data_dir, out_dir, pid, day = args; out = out_dir / "gates" / f"{pid}_day{day}.csv"
    if out.exists(): return pid, day, "skipped", None
    try:
        df, qc = process_day(Path(data_dir), pid, day); tmp = out.with_suffix(".csv.tmp"); df.to_csv(tmp, index=False); os.replace(tmp, out)
        (out_dir / "gates" / f"{pid}_day{day}.qc.json").write_text(json.dumps(qc)); return pid, day, "done", None
    except Exception as ex: return pid, day, "failed", f"{ex!r}\n{traceback.format_exc()}"


def list_days(data_dir, shard="0/1"):
    si, sn = map(int, shard.split("/")); pat = re.compile(r"(P\d+)_day-(\d+)_task-emotion-video_multimodal\.bdf$"); days = []
    for f in sorted((Path(data_dir) / "PREPROCESSED").glob("P*/P*_day-*_task-emotion-video_multimodal.bdf")):
        m = pat.search(f.name)
        if m: days.append((m.group(1), int(m.group(2))))
    pids = sorted({p for p, _ in days}); mine = {p for i, p in enumerate(pids) if i % sn == si}; return [d for d in days if d[0] in mine]


def run(data_dir, out_dir, workers=None, shard="0/1", budget_min=50):
    data_dir, out_dir = Path(data_dir), Path(out_dir); (out_dir / "gates").mkdir(parents=True, exist_ok=True); t0 = time.time(); jobs = list_days(data_dir, shard)
    todo = [(data_dir, out_dir, p, d) for p, d in jobs if not (out_dir / "gates" / f"{p}_day{d}.csv").exists()]; workers = workers or min(32, os.cpu_count() or 4)
    print(f"[gates] {len(jobs)} participant-days, {len(jobs) - len(todo)} already done, {len(todo)} to do, {workers} workers, budget {budget_min} min", flush=True)
    failed, budget_hit, done = [], False, 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, a) for a in todo]
        for f in as_completed(futs):
            pid, day, status, err = f.result(); done += status == "done"
            if status == "failed": failed.append(dict(pid=pid, day=day, error=err)); print(f"[gates] FAILED {pid} day {day}: {err.splitlines()[0]}", flush=True)
            if done % 25 == 0 and status == "done": print(f"[gates] {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if budget_min and (time.time() - t0) / 60 > budget_min and not budget_hit:
                budget_hit = True; print(f"[gates] time budget of {budget_min} min reached; cancelling the rest (re-run resumes)", flush=True); ex.shutdown(wait=False, cancel_futures=True); break
    files = sorted((out_dir / "gates").glob("P*_day*.csv")); qcs = [json.loads(p.read_text()) for p in sorted((out_dir / "gates").glob("*.qc.json"))]
    if files: pd.concat([pd.read_csv(f) for f in files], ignore_index=True).to_csv(out_dir / "gates_all.csv.gz", index=False, compression="gzip")
    if qcs: pd.DataFrame(qcs).to_csv(out_dir / "gsr_qc.csv", index=False)
    summary = dict(participant_days_total=len(jobs), participant_days_written=len(files), failed=failed, workers=workers, shard=shard, budget_reached=budget_hit, minutes=round((time.time() - t0) / 60, 2))
    (out_dir / "gates_summary.json").write_text(json.dumps(summary, indent=1)); print("[gates]", json.dumps({k: v for k, v in summary.items() if k != "failed"}), flush=True)
