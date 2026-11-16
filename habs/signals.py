"""Lecture partielle et conversions physiques issues du pipeline HABS historique."""
from __future__ import annotations
import json
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter,find_peaks,sosfiltfilt,welch
from .constants import *

def electrode_region(name: str) -> str:
    n = name.strip().upper()
    if n.startswith(("FT", "TP", "T9", "T7", "T8", "T10")):
        return "temporal"
    if n.startswith(("PO", "P", "O")):
        return "posterior"
    if n.startswith(("FC", "CP", "C")):
        return "central"
    return "frontal"


def sensor_layout(bdf: Path, reader) -> dict:
    sidecar = bdf.with_suffix(".record_map")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Sidecar indispensable manquant : {sidecar}")
    info = json.loads(sidecar.read_text(encoding="utf-8"))
    labels = reader.getSignalLabels()
    rates = reader.getSampleFrequencies()
    units = reader.getPhysicalDimension
    result = {"eeg": [], "ecg": [], "gsr": [], "resp": []}
    for stream in info.get("stream_map", {}).values():
        for name, spec in stream.items():
            if name.lower() in ("bdf annotations", "edf annotations"):
                continue
            if "channel_ranges" in spec:
                first, last = spec["channel_ranges"]
                indices = list(range(int(first), int(last) + 1))
            else:
                indices = [int(i) for i in spec.get("channel_indices", [])]
            corr = spec.get("correction", {})
            kind = str(corr.get("RecordType", name)).lower()
            if kind == "eeg":
                target = "eeg"
            elif kind == "ecg":
                target = "ecg"
            elif kind in ("gsr", "eda"):
                target = "gsr"
            elif kind in ("resp", "respiration"):
                target = "resp"
            else:
                continue
            details = corr.get("Channels", [])
            if len(details) != len(indices):
                raise ValueError(f"Record map incohérente : {kind}")
            for idx, detail in zip(indices, details):
                if not 0 <= idx < len(labels):
                    raise ValueError(f"Indice de canal hors limites : {idx}")
                name_full = str(detail.get("name", ""))
                if not (name_full == labels[idx] or
                        (len(labels[idx]) == 16 and name_full.startswith(labels[idx]))):
                    raise ValueError(f"Canal {idx} : désaccord BDF / record_map")
                result[target].append((idx, name_full, float(rates[idx]),
                                       str(units(idx)).strip()))
    if not result["eeg"]:
        raise ValueError(f"Aucune électrode EEG répertoriée dans {sidecar}")
    rates_eeg = [x[2] for x in result["eeg"]]
    if not np.allclose(rates_eeg, rates_eeg[0], rtol=1e-4):
        raise ValueError("Les canaux EEG n'ont pas une fréquence commune")
    return result


def read_window(reader, layout: dict, start_s: float, seconds: float) -> dict:
    sample_counts = reader.getNSamples()
    result = {"eeg_names": [], "eeg": None, "eeg_fs": 0.0}
    eeg_samples = []
    for idx, name, fs, unit in layout["eeg"]:
        factor = TO_UV.get(unit.lower())
        if factor is None:
            raise ValueError(f"Unité EEG inconnue : {name}={unit!r}")
        a, n = max(0, round(start_s * fs)), round(seconds * fs)
        if n < round(fs * 2) or a + n > sample_counts[idx]:
            raise ValueError(f"Fenêtre hors bornes pour EEG {name}")
        values = np.asarray(reader.readSignal(idx, a, n), dtype=float) * factor
        eeg_samples.append(values)
        result["eeg_names"].append(name)
        result["eeg_fs"] = fs
    result["eeg"] = np.vstack(eeg_samples)
    result.update(read_physio(reader, layout, start_s, seconds))
    return result


def read_physio(reader, layout: dict, start_s: float, seconds: float) -> dict:
    sample_counts = reader.getNSamples()
    result = {}
    for sensor in ("ecg", "gsr", "resp"):
        result[sensor] = None
        if not layout[sensor]:
            continue
        idx, name, fs, unit = layout[sensor][0]
        a, n = max(0, round(start_s * fs)), round(seconds * fs)
        if n < 8 or a + n > sample_counts[idx]:
            continue
        result[sensor] = (np.asarray(reader.readSignal(idx, a, n), dtype=float),
                          fs, unit)
    return result


def physiological_features(raw: dict) -> dict:
    output = {k: float("nan") for k in PHYSIO_FEATURES + EXTRA_PHYSIO}
    ecg = raw.get("ecg")
    if ecg is not None:
        values, fs, _ = ecg
        if len(values) >= 3 * fs and np.isfinite(values).all():
            try:
                sos = butter(3, [5.0, min(20.0, fs * .4)],
                             fs=fs, btype="bandpass", output="sos")
                sig = sosfiltfilt(sos, values)
                # On évalue les deux polarités, car les dérivations ECG varient.
                peaks_a, _ = find_peaks(sig, distance=int(.32 * fs),
                                        prominence=max(float(np.std(sig)), 1e-12))
                peaks_b, _ = find_peaks(-sig, distance=int(.32 * fs),
                                        prominence=max(float(np.std(sig)), 1e-12))
                peaks = peaks_a if len(peaks_a) >= len(peaks_b) else peaks_b
                rr = np.diff(peaks) / fs
                rr = rr[(rr >= .35) & (rr <= 1.5)]
                if len(rr) >= 2:
                    output["ecg_bpm"] = float(60 / np.median(rr))
                    output["ecg_rr_variability"] = float(np.std(rr))
                if len(rr) >= 3:
                    output["ecg_rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
            except (ValueError, FloatingPointError):
                pass
    gsr = raw.get("gsr")
    if gsr is not None:
        values, fs, unit = gsr
        if np.isfinite(values).all() and len(values) >= 5:
            unit = unit.lower()
            # sample/ annonce "uS" (en-tête ET record_map) alors que ses valeurs
            # brutes (~ -1,9e6) sont des µV, comme dans la release Hugging Face
            # qui annonce "uV". Une conductance cutanée réelle reste < 100 µS.
            if unit in ("us", "µs", "μs") and np.median(np.abs(values)) > 1000:
                unit = "uv"
            if unit in ("uv", "µv", "μv"):
                # Table tension -> résistance (SenseBox ANT Neuro) : identique à
                # uV_to_uS() du bdf_loader.py officiel (version à jour du template
                # HABS), confirmé par les organisateurs le 2026-11-09.
                voltage_v = [-2.14, -1.99755, -1.59528, .0167, 1.70074, 2.00199]
                resistance_kohm = [1000, 500, 250, 125, 50, 25]
                resistance = np.interp(values / 1e6, voltage_v, resistance_kohm)
                us = 1000 / resistance
            elif unit in ("us", "µs", "μs"):
                us = values
            else:
                us = None
            if us is not None:
                output["gsr_median_us"] = float(np.median(us))
                output["gsr_std_us"] = float(np.std(us))
                x = np.arange(len(us), dtype=float) / fs
                x -= x.mean()
                output["gsr_slope_us_s"] = float(
                    np.dot(x, us - us.mean()) / max(np.dot(x, x), 1e-12))
                k = max(1, int(round(.5 * fs)))
                smooth = np.convolve(us, np.ones(k) / k, mode="valid")
                if len(smooth) > 1:
                    output["gsr_phasic_us_s"] = float(np.mean(np.clip(np.diff(smooth) * fs, 0, None)))
    resp = raw.get("resp")
    if resp is not None:
        values, fs, _ = resp
        if np.isfinite(values).all() and len(values) > 3 * fs:
            output["resp_std"] = float(np.std(values))
            freqs, power = welch(values, fs=fs,
                                 nperseg=min(len(values), round(4 * fs)))
            mask = (freqs >= .1) & (freqs <= .6)
            output["resp_slow_power"] = float(np.trapezoid(
                power[mask], x=freqs[mask]))
    return output


def normal_day(x) -> str:
    if pd.isna(x):
        return ""
    found = re.search(r"\d+", str(x))
    return str(int(found.group())) if found else ""


def session_events(bdf: Path, task: str) -> list[tuple[dict, float]]:
    session_name = bdf.name.split("_task-")[0] + "_metadata.json"
    meta_path = bdf.with_name(session_name)
    if not meta_path.exists():
        return []
    d = json.loads(meta_path.read_text(encoding="utf-8"))
    segment = d.get("dataset_export", {}).get("segments", {}).get(task)
    if not segment or segment.get("file") != bdf.name:
        return []
    try:
        origin = float(segment["metadata_time_origin_s"])
        duration = float(segment["duration_s"])
    except (ValueError, KeyError, TypeError):
        return []
    events = []
    for e in d.get("events", []):
        if task == "emotion-video" and e.get("trial_type") != "emotion_video":
            continue
        if task == "artefact" and e.get("trial_type") != "artefact":
            continue
        onset = float(e.get("onset_s", -1)) - origin
        event_duration = float(e.get("duration_s") or 0)
        if onset >= -0.02 and onset + min(event_duration, 2) <= duration + .02:
            events.append((e, max(onset, 0)))
    return events


def gsr_microsiemens(values: np.ndarray, unit: str) -> np.ndarray | None:
    unit = str(unit).strip().lower()
    if unit in ("us", "µs", "μs") and np.median(np.abs(values)) > 1000:
        unit = "uv"                  # même correction que physiological_features
    if unit in ("uv", "µv", "μv"):
        return 1000 / np.interp(values / 1e6, [-2.14, -1.99755, -1.59528, .0167, 1.70074, 2.00199],
                                [1000, 500, 250, 125, 50, 25])
    return values if unit in ("us", "µs", "μs") else None


def gaze_layout(bdf: Path, reader, layout: dict) -> dict | None:
    info = json.loads(bdf.with_suffix(".record_map").read_text(encoding="utf-8"))
    for stream in info.get("stream_map", {}).values():
        for spec in stream.values():
            corr = spec.get("correction", {}) if isinstance(spec, dict) else {}
            if str(corr.get("RecordType", "")).lower() != "oculometry":
                continue
            idx = (list(range(int(spec["channel_ranges"][0]), int(spec["channel_ranges"][1]) + 1))
                   if "channel_ranges" in spec else [int(i) for i in spec.get("channel_indices", [])])
            names = [str(c.get("name", "")).lower() for c in corr.get("Channels", [])]
            pupils = [i for i, n in zip(idx, names) if n.startswith("pupildiameter")]
            rate = float(corr.get("EffectiveSamplingFrequency") or corr.get("SamplingFrequency") or 0)
            onset = float(corr.get("OnsetSeconds") or 0.0)
            master = layout["eeg"][0]
            sfreq, n_master = master[2], int(reader.getNSamples()[master[0]])
            native = round(n_master * rate / sfreq)
            filler, onset_idx = round(onset * rate), round(onset * sfreq)
            if not pupils or not 0 < rate < sfreq or not filler < native - 1:
                return None
            return {"pupils": pupils, "sfreq": sfreq, "n_master": n_master, "native": native,
                    "filler": filler, "onset_idx": onset_idx,
                    "stored": int(min(reader.getNSamples()[i] for i in pupils))}
    return None


def pupil_series(reader, g: dict, start_s: float, seconds: float) -> np.ndarray | None:
    n = PHYSIO_FS * NEURAL_SECONDS
    scale = (g["native"] - g["filler"] - 1) / (g["n_master"] - 1 - g["onset_idx"])
    j0 = max(g["filler"], int(np.floor(g["filler"] + (start_s * g["sfreq"] - g["onset_idx"]) * scale)))
    j1 = min(g["stored"], int(np.ceil(g["filler"] + ((start_s + seconds) * g["sfreq"] - g["onset_idx"]) * scale)) + 1)
    if j1 - j0 < 10:
        return None
    vals = np.vstack([reader.readSignal(i, j0, j1 - j0) for i in g["pupils"]]).astype(float)
    vals[~(vals > 0)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmean(vals, axis=0)
    t = (g["onset_idx"] + (np.arange(j0, j1) - g["filler"]) / scale) / g["sfreq"] - start_s
    b = np.floor(t * PHYSIO_FS).astype(int)
    ok = (b >= 0) & (b < n) & np.isfinite(d)
    out = np.full(n, np.nan)
    if ok.any():
        sums = np.bincount(b[ok], weights=d[ok], minlength=n)
        counts = np.bincount(b[ok], minlength=n)
        out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    good = np.isfinite(out)
    if good.sum() < n / 2:
        return None
    return np.interp(np.arange(n), np.flatnonzero(good), out[good]).astype(np.float32)
