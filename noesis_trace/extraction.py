"""Extraction : BDF → traces physiologiques par essai (EEG par bandes et régions, ECG, GSR, respiration).

Copie conforme du code d'extraction des jobs F à X (experiments/legacy.py), réduite aux fonctions utilisées."""
from __future__ import annotations
import json
import multiprocessing
import os
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from scipy.stats import rankdata


SEED = 2026


WINDOW_SECONDS = 6.0


MAX_PARTICIPANTS = 0                 # 0 = tous


MAX_TRIALS = 100                     # essais notés max par session


SOURCE = "PREPROCESSED"


TARGET = "valence"                   # étiquette de la table ; les deux notes sont gardées


BINARY = True


VALENCE_MIDPOINT = 5.0


WORKERS = max(0, int(os.getenv("HABS_WORKERS", "0")))


FOLDS = 4


CHANNEL_SCREEN = False


BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 42.0),
}


REGIONS = ("frontal", "central", "posterior", "temporal")


EEG_FEATURES = [f"eeg_{band}_{region}" for band in BANDS for region in REGIONS]
EEG_FEATURES += [f"eeg_{band}_relative" for band in BANDS]
EEG_FEATURES += ["eeg_alpha_asymmetry"]


QUALITY_FEATURES = ["eeg_bad_channel_fraction", "eeg_flat_channel_fraction", "eeg_muscle_index"]


PHYSIO_FEATURES = ["ecg_bpm", "ecg_rr_variability", "gsr_median_us",
                   "gsr_std_us", "gsr_slope_us_s", "resp_std", "resp_slow_power"]


SENSOR_PHYSIO = {"ecg": ["ecg_bpm", "ecg_rr_variability"],
                 "gsr": ["gsr_median_us", "gsr_std_us", "gsr_slope_us_s"],
                 "resp": ["resp_std", "resp_slow_power"]}


ALL_FEATURES = EEG_FEATURES + [f for fs in SENSOR_PHYSIO.values() for f in fs]   # prédicteurs


FRONTAL_PAIRS = [("Fp1", "Fp2"), ("AF3", "AF4"), ("AF7", "AF8"), ("F1", "F2"), ("F3", "F4"),
                 ("F5", "F6"), ("F7", "F8"), ("FC1", "FC2"), ("FC3", "FC4"), ("FC5", "FC6")]


LATE_PHYSIO_WINDOW = (3.0, 10.0)


EXTRA_PHYSIO = ["ecg_rmssd", "gsr_phasic_us_s"]


EXPLORATORY_FEATURES = (["eeg_alpha_asymmetry_pairs", "eeg_theta_beta_frontal",
                         "eeg_beta_alpha_posterior"] + EXTRA_PHYSIO
                        + [f"{f}_late" for f in PHYSIO_FEATURES + EXTRA_PHYSIO])


TABLE_FEATURES = list(dict.fromkeys(ALL_FEATURES + PHYSIO_FEATURES + QUALITY_FEATURES
                                    + EXPLORATORY_FEATURES))


TO_UV = {"v": 1e6, "mv": 1e3, "uv": 1.0, "µv": 1.0,
         "μv": 1.0, "nv": 1e-3}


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


def late_physio(reader, layout: dict, onset: float, event_duration: float,
                recording_duration: float) -> dict:
    lo, hi = LATE_PHYSIO_WINDOW
    start = onset + lo
    seconds = min(hi, event_duration) - lo
    seconds = min(seconds, recording_duration - start - .03)
    if seconds < 3.0:
        return {}
    feats = physiological_features(read_physio(reader, layout, start, seconds))
    return {f"{k}_late": v for k, v in feats.items()}


def eeg_features(data: np.ndarray, names: list[str], fs: float) -> dict:
    result = {k: float("nan") for k in EEG_FEATURES + QUALITY_FEATURES}
    if data.ndim != 2 or data.shape[0] < 4 or data.shape[1] < 2 * fs:
        raise ValueError("EEG trop court ou nombre de canaux insuffisant")
    finite = np.isfinite(data).all(axis=1)
    clean = data[finite]
    names = [n for n, ok in zip(names, finite) if ok]
    if clean.shape[0] < 4:
        raise ValueError("EEG non fini sur trop de canaux")
    p2p = np.ptp(clean, axis=1)
    result["eeg_bad_channel_fraction"] = float(np.mean(p2p > 350.0))
    result["eeg_flat_channel_fraction"] = float(np.mean(p2p < 0.5))
    if CHANNEL_SCREEN:
        # Les fractions ci-dessus décrivent TOUS les canaux ; les spectres ne
        # sont calculés que sur les canaux plausibles (critère V30.2).
        sd = clean.std(axis=1)
        spread = np.percentile(clean, 99, axis=1) - np.percentile(clean, 1, axis=1)
        keep = (sd >= .05) & (sd <= 150.0) & (spread < 450.0)
        if keep.sum() < 4:
            raise ValueError("moins de 4 canaux EEG plausibles après tri")
        clean, names = clean[keep], [n for n, k in zip(names, keep) if k]
    reref = clean - np.median(clean, axis=0, keepdims=True)
    reref -= reref.mean(axis=1, keepdims=True)
    nperseg = min(reref.shape[1], max(256, round(2 * fs)))
    f, psd = welch(reref, fs=fs, nperseg=nperseg,
                   noverlap=nperseg // 2, axis=1)
    total_mask = (f >= 1) & (f <= 42)
    total_power = np.trapezoid(psd[:, total_mask], x=f[total_mask], axis=1)
    # Indice EMG : 30-42 Hz rapporté à 4-42 Hz, SANS le delta (la dérive des
    # données CURATED non filtrées écrasait le ratio 30-42 / 1-42, qui valait
    # alors exactement eeg_gamma_relative). L'EMG est localisé (temporaux,
    # mâchoire) : on prend le 90e percentile des canaux, pas la médiane.
    emg_mask = (f >= 30) & (f <= 42)
    ref_mask = (f >= 4) & (f <= 42)
    emg_power = np.trapezoid(psd[:, emg_mask], x=f[emg_mask], axis=1)
    ref_power = np.trapezoid(psd[:, ref_mask], x=f[ref_mask], axis=1)
    result["eeg_muscle_index"] = float(
        np.quantile(emg_power / np.maximum(ref_power, 1e-12), .9))
    regions = np.asarray([electrode_region(n) for n in names])
    band_power = {}
    for band, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f <= hi)
        power = np.trapezoid(psd[:, mask], x=f[mask], axis=1)
        band_power[band] = power
        for region in REGIONS:
            values = power[regions == region]
            result[f"eeg_{band}_{region}"] = (
                float(np.log1p(np.median(values))) if len(values)
                else float("nan"))
        result[f"eeg_{band}_relative"] = float(np.median(
            power / np.maximum(total_power, 1e-12)))
    # Ce contraste frontal gauche/droite est descriptif, non un diagnostic.
    try:
        p = dict(zip(names, band_power["alpha"]))
        result["eeg_alpha_asymmetry"] = float(
            np.log1p(p["F4"]) - np.log1p(p["F3"]))
    except KeyError:
        pass
    # Exploratoire (H3) : même contraste moyenné sur les paires disponibles,
    # rapports de bandes (différences de log1p des médianes régionales).
    alpha = {n.lower(): v for n, v in zip(names, band_power["alpha"])}
    pairs = [np.log1p(alpha[r.lower()]) - np.log1p(alpha[l.lower()])
             for l, r in FRONTAL_PAIRS if l.lower() in alpha and r.lower() in alpha]
    result["eeg_alpha_asymmetry_pairs"] = float(np.mean(pairs)) if pairs else float("nan")
    result["eeg_theta_beta_frontal"] = result["eeg_theta_frontal"] - result["eeg_beta_frontal"]
    result["eeg_beta_alpha_posterior"] = result["eeg_beta_posterior"] - result["eeg_alpha_posterior"]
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


def featurize_window(reader, layout: dict, start_s: float, seconds: float) -> dict:
    raw = read_window(reader, layout, start_s, seconds)
    f = eeg_features(raw["eeg"], raw["eeg_names"], raw["eeg_fs"])
    f.update(physiological_features(raw))
    return f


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


def choose_window(onset: float, event_duration: float,
                  recording_duration: float) -> tuple[float, float] | None:
    delay = 1.0 if event_duration >= 4.5 else 0.0
    start = onset + delay
    seconds = min(WINDOW_SECONDS, event_duration - delay,
                  recording_duration - start - .03)
    if seconds < 2.5:
        return None
    return max(0.0, start), seconds


def target_label(row: dict) -> str | None:
    if BINARY:
        v = pd.to_numeric(row.get(f"rating_{TARGET}"), errors="coerce")
        if pd.isna(v) or v == VALENCE_MIDPOINT:
            return None
        return "high" if v > VALENCE_MIDPOINT else "low"
    return str(row["final_emotion_label"]).strip().lower()


def index_labels(path: Path) -> dict:
    if not path.exists():
        return {}
    df = pd.read_csv(path, na_values=["TESTSUBJECT"], low_memory=False)
    required = {"participant_id", "day", "video", "start_marker",
                "final_emotion_label"} | ({f"rating_{TARGET}"} if BINARY else set())
    if not required.issubset(df.columns):
        print("[LABELS] colonnes obligatoires absentes")
        return {}
    unique = {}
    duplicates = set()
    for row in df.to_dict("records"):
        if pd.isna(row.get("final_emotion_label")) or pd.isna(row.get("start_marker")):
            continue
        flagged = pd.to_numeric(row.get("flagged_outliers", 0), errors="coerce")
        if pd.notna(flagged) and flagged == 1:
            continue
        try:
            key = (str(row["participant_id"]).strip(), normal_day(row["day"]),
                   int(float(row["start_marker"])),
                   str(row["video"]).strip().lower().split("/")[-1])
        except (ValueError, TypeError):
            continue
        if not key[1] or not key[3] or key[3] == "nan":
            continue
        # Tous les essais notés sont gardés avec leurs deux notes (table
        # rated_features.tsv : valence ET arousal évaluables sur les mêmes
        # lignes) ; label = cible courante, None si la note vaut 5 ou manque.
        info = {"label": target_label(row),
                **{f"rating_{d}": pd.to_numeric(row.get(f"rating_{d}"), errors="coerce")
                   for d in ("valence", "arousal")}}
        if info["label"] is None and all(pd.isna(info[f"rating_{d}"]) for d in ("valence", "arousal")):
            continue
        if key in unique:
            duplicates.add(key)
        else:
            unique[key] = info
    for key in duplicates:
        unique.pop(key, None)
    print(f"[LABELS] cible={TARGET} : {sum(v['label'] is not None for v in unique.values())} "
          f"étiquettes uniques fiables ({len(unique)} essais notés) ; "
          f"{len(duplicates)} clés ambiguës exclues")
    return unique


def parallel_map(func, items: list, workers: int | None = None) -> list:
    workers = min(workers or permutation_workers(), len(items))
    if workers > 1:
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                return pool.map(func, items, chunksize=1)
        except (OSError, ValueError) as err:
            print(f"[PARALLELE] indisponible ({err}) : séquentiel", flush=True)
    return [func(x) for x in items]


def _featurize_recording(job: tuple) -> tuple[list[dict], float]:
    import pyedflib
    bdf, participant, matches = job
    rows, started = [], time.monotonic()
    try:
        with pyedflib.EdfReader(str(bdf)) as reader:
            layout = sensor_layout(bdf, reader)
            duration = float(reader.getFileDuration())
            for event, onset, info in matches:
                w = choose_window(onset, float(event.get("duration_s") or 0), duration)
                if w is None:
                    continue
                try:
                    feat = featurize_window(reader, layout, *w)
                    feat.update(late_physio(reader, layout, onset,
                                            float(event.get("duration_s") or 0), duration))
                    rows.append({"participant": participant, "recording": bdf.stem,
                                 "marker": int(event["marker_id"]),
                                 "video": event.get("media_file"), **info, **feat})
                except (ValueError, OSError) as exc:
                    print(f"  [SKIP essai] {bdf.name}: {exc}")
    except (OSError, ValueError, FileNotFoundError) as exc:
        print(f"  [SKIP session] {bdf.name}: {exc}")
    return rows, time.monotonic() - started


def collect_labeled(data_dir: Path, labels: dict, timing: dict | None = None) -> list[dict]:
    if not labels:
        return []
    jobs, used = [], []
    recordings = sorted(data_dir.glob(f"{SOURCE}/P*/P*_task-emotion-video_*.bdf"))
    for bdf in recordings:
        participant = bdf.parent.name
        if MAX_PARTICIPANTS and participant not in used and len(used) >= MAX_PARTICIPANTS:
            break
        day = normal_day(bdf.name.split("_day-")[-1].split("_")[0])
        events = session_events(bdf, "emotion-video")
        matches = []
        for event, onset in events:
            try:
                marker = int(event.get("marker_id"))
            except (ValueError, TypeError):
                continue
            video = str(event.get("media_file") or "").strip().lower().split("/")[-1]
            info = labels.get((participant, day, marker, video))
            if info is not None:
                matches.append((event, onset, info))
        if not matches:
            continue
        print(f"[TRAIN] {bdf.name} : {len(matches)} essais notés appariés")
        if participant not in used:
            used.append(participant)
        jobs.append((bdf, participant, matches[:MAX_TRIALS]))
    # Lecture des BDF en parallèle, une session par tâche, ordre conservé.
    print(f"[EXTRACTION] {len(jobs)} sessions, {len(used)} participants"
          f", {min(permutation_workers(), max(1, len(jobs)))} processus", flush=True)
    rows = []
    for (bdf, participant, _), (part, seconds) in zip(jobs, parallel_map(_featurize_recording, jobs)):
        rows += part
        if timing is not None:      # chronométrage (dimensionnement des jobs GPU)
            entry = timing.setdefault(participant, {"seconds": 0.0, "trials": 0, "recordings": 0})
            entry["seconds"] += seconds
            entry["trials"] += len(part)
            entry["recordings"] += 1
    return rows


def participant_folds(rows: list[dict], k: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    k = k or FOLDS
    people = sorted(set(str(r["participant"]) for r in rows))
    order = np.random.default_rng(SEED).permutation(people)
    splits = []
    for held in np.array_split(order, k):
        held = set(held)
        if len(set(people) - held) < 2 or not held:
            raise ValueError(f"{k} plis impossibles avec {len(people)} participants")
        splits.append((np.asarray([i for i, r in enumerate(rows)
                                   if str(r["participant"]) not in held], dtype=int),
                       np.asarray([i for i, r in enumerate(rows)
                                   if str(r["participant"]) in held], dtype=int)))
    return splits


def auc_score(positive, score) -> float:
    positive = np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return 0.5
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def permutation_workers() -> int:
    if WORKERS:
        return WORKERS
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    avail = None
    try:
        with open("/proc/meminfo") as f:
            avail = next(int(line.split()[1]) / 1024 for line in f if line.startswith("MemAvailable"))
        with open("/sys/fs/cgroup/memory.max") as f:      # limite d'un conteneur
            limit = f.read().strip()
        if limit != "max":
            with open("/sys/fs/cgroup/memory.current") as f:
                avail = min(avail, (int(limit) - int(f.read())) / 2 ** 20)
    except (OSError, ValueError, StopIteration):
        pass
    by_memory = int(avail // 500) if avail is not None else 2
    return max(1, min(cpus - 1, 32, by_memory))


def bootstrap_ci(values, n: int = 2000) -> list[float] | None:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return None
    idx = np.random.default_rng(SEED + 11).integers(0, len(v), (n, len(v)))
    return [round(float(q), 4) for q in np.quantile(v[idx].mean(axis=1), [.025, .975])]


NN_FEATURES = [f for f in TABLE_FEATURES if f not in QUALITY_FEATURES]

