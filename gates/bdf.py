"""Minimal dependency-free BDF reader (24-bit, per-channel sampling rates), record_map/metadata helpers and a raw-EEG blink detector.
Only EEG, ECG and GSR channels are ever indexed; the eye-tracker group of the record_map is deliberately ignored."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, peak_widths


def read_header(path):
    with open(path, "rb") as f:
        h = f.read(256); ns = int(h[252:256]); n_rec = int(h[236:244]); rec_dur = float(h[244:252]); sh = f.read(256 * ns)
    def fld(off, w): return [sh[off * ns + i * w: off * ns + (i + 1) * w].decode("latin1").strip() for i in range(ns)]
    offs = np.cumsum([0, 16, 80, 8, 8, 8, 8, 8, 80, 8])
    pmin, pmax, dmin, dmax = (np.array(fld(offs[k], 8), float) for k in (3, 4, 5, 6)); spr = np.array(fld(offs[8], 8), int)
    return dict(ns=ns, n_rec=n_rec, rec_dur=rec_dur, pmin=pmin, pmax=pmax, dmin=dmin, dmax=dmax, spr=spr, header_bytes=256 * (ns + 1), rates=spr / rec_dur)


def read_channels(path, idx):
    """{channel index: (physical values float32, sampling rate)}"""
    H = read_header(path); spr = H["spr"]; rec_bytes = int(spr.sum()) * 3
    raw = np.fromfile(path, dtype=np.uint8, offset=H["header_bytes"]); n_rec = min(H["n_rec"], len(raw) // rec_bytes); raw = raw[: n_rec * rec_bytes].reshape(n_rec, rec_bytes)
    starts = np.r_[0, np.cumsum(spr)] * 3; out = {}
    for c in idx:
        b = raw[:, starts[c]: starts[c + 1]].reshape(n_rec * spr[c], 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16); v = np.where(v >= 1 << 23, v - (1 << 24), v)
        gain = (H["pmax"][c] - H["pmin"][c]) / (H["dmax"][c] - H["dmin"][c]); out[c] = (((v - H["dmin"][c]) * gain + H["pmin"][c]).astype(np.float32), float(H["rates"][c]))
    return out


def load_map(bdf_path):
    """channel name -> index for EEG electrodes + 'ecg', 'resp', 'gsr' (nothing else)."""
    rm = json.load(open(Path(bdf_path).with_suffix(".record_map"), encoding="utf-8")); groups = {k.lower(): v for k, v in rm["stream_map"]["0"].items()}
    eeg = groups["eeg"]; a, _ = eeg["channel_ranges"]; ix = {c["name"]: a + i for i, c in enumerate(eeg["correction"]["Channels"])}
    for k in ("ecg", "resp", "gsr"): ix[k] = groups[k]["channel_indices"][0]
    return ix


def segment_events(meta_path, task):
    m = json.load(open(meta_path, encoding="utf-8")); return m["events"], float(m["dataset_export"]["segments"][task]["metadata_time_origin_s"])


def bandpass(x, fs, lo, hi, order=3):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=fs, output="sos"), np.asarray(x, float))


def detect_blinks(fp1, fp2, fs=1000, k_mad=6.0, floor_uv=20.0, min_ms=40, max_ms=450, refractory_ms=150):
    """Blink = common-mode positive peak on Fp1/Fp2 (0.5-8 Hz), prominence >= max(floor_uv, k_mad * robust SD of the recording), width 40-450 ms.  Returns peak times (s)."""
    x = 0.5 * (bandpass(fp1, fs, 0.5, 8) + bandpass(fp2, fs, 0.5, 8)); thr = max(floor_uv, k_mad * np.median(np.abs(x - np.median(x))) * 1.4826)
    pk, pr = find_peaks(x, prominence=thr, distance=int(refractory_ms * fs / 1000)); w = peak_widths(x, pk, rel_height=0.5)[0] / fs * 1000
    return pk[(w >= min_ms) & (w <= max_ms)] / fs
