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
NEURAL_ARGS = ("shallow", "physio_net", "eegnet")      # ordre = priorité sous l'échéance
NEURAL_SEEDS = 2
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
L.NOESIS_ARGS.update({f"soi_{s}": ("physio",) if s == "physio_net" else ("eeg",) for s in SOURCES})
L.NOESIS_ARGS.update({f"foule_{s}": ("foule",) for s in SOURCES})
L.NOESIS_ARGS["foule_video"] = ("foule",)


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
                preds = []
                for seed in range(NEURAL_SEEDS):
                    model, _ = L.train_network(spec, inputs[spec["align"]], phys_f, y2, people, fit, es,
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
    print(f"[FOULE] {n} essais, {len(set(people))} participants, {len(set(vid))} vidéos, "
          f"{len(set(theme_of.get(v, v) for v in vid))} thèmes", flush=True)

    results, export = {"critere": CRITERE, "tirages": {}}, {}
    nf = len(roles)
    fold_of_test = np.full(n, -1)
    for f, s in enumerate(roles):
        fold_of_test[s["test"]] = f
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
        for f, s in enumerate(roles):
            test_pool = np.zeros(n, bool)
            test_pool[s["test"]] = True
            for g in range(THEME_GROUPS):
                held = tg == g
                fit = s["fit"][~held[s["fit"]]]
                comb, test = s["comb"][held[s["comb"]]], s["test"][held[s["test"]]]
                tgt = np.r_[comb, test]
                cell[test] = f * THEME_GROUPS + g
                cells[f].append({"comb": comb, "test": test})
                for t in TARGETS:
                    ok = fit[np.isfinite(rz[t][fit])]
                    sc = ridge_fit(x[ok], rz[t][ok], ALPHA_ESSAI)(x)
                    dv = pd.DataFrame(x[ok]).assign(v=vid[ok], r=rz[t][ok]).groupby("v").mean()
                    sv = ridge_fit(dv.drop(columns="r").to_numpy(), dv.r.to_numpy(), ALPHA_VIDEO)(x)
                    put(t, "soi_ridge", f, tgt, sc[tgt])
                    m_, n_view[tgt] = crowd(sc, vid, people, held, tgt)
                    put(t, "foule_ridge", f, tgt, m_)
                    put(t, "foule_video", f, tgt, crowd(sv, vid, people, held, tgt)[0])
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
                            tgt = np.r_[s["comb"][held[s["comb"]]], s["test"][held[s["test"]]]]
                            put(t, f"soi_{name}", f, tgt, own[tgt])
                            put(t, f"foule_{name}", f, tgt, crowd(own, vid, people, held, tgt)[0])
        for i, rel in enumerate(reliable):
            rel["foule"] = bool(np.isfinite(n_view[i]) and n_view[i] >= FOULE_MIN)
        test_idx = np.concatenate([c["test"] for cf in cells for c in cf])
        res_split = {}
        for t in TARGETS:
            soi = [f"soi_{s_}" for s_ in SOURCES if f"soi_{s_}" in R[t]]
            fou = [f"foule_{s_}" for s_ in SOURCES if f"foule_{s_}" in R[t]] + ["foule_video"]
            # valeurs de test : chaque essai lu dans le pli où il est testé
            E = {k: np.where(fold_of_test >= 0, v[np.clip(fold_of_test, 0, None), np.arange(n)], np.nan)
                 for k, v in R[t].items()}
            E.update(T[t])
            layers = {}
            for name, names in (("soi", soi), ("foule", soi + fou), ("foule_seule", fou)):
                merged = {m: np.full(n, np.nan) for m in ("noesis", "stack", "mean")}
                weights, traces = [], []
                for f in range(nf):              # couche NOESIS pli par pli, sur les arguments de CE pli
                    lay = L.noesis_layer({a: R[t][a][f] for a in names}, names, cells[f], people, y[t], reliable)
                    for m in merged:
                        ok = np.isfinite(lay[m])
                        merged[m][ok] = lay[m][ok]
                    weights += lay["weights"]
                    traces += [(f * THEME_GROUPS + c, i, tr_) for c, i, tr_ in lay["traces"]]
                layers[name] = {**merged, "weights": weights, "traces": traces}
                for m in merged:
                    E[f"{m}_{name}"] = merged[m]
            P = {k: cell_probit(v, people, cell) for k, v in E.items()}
            per = {k: subject_aucs(v, y[t], people, test_idx) for k, v in P.items()}
            res = {"modeles": {k: summary(per[k], per["noesis_soi"]) for k in per if not k.startswith("courbe_")},
                   "arguments": {"soi": soi, "foule": fou},
                   "poids_noesis_foule": layers["foule"]["weights"],
                   "sape_foule": round(float(np.mean([not reliable[i]["foule"] for i in test_idx])), 4),
                   "decisions": {k: decisions(layers[k]["traces"], E[f"stack_{k}"], y[t], test_idx)
                                 for k in ("soi", "foule")}}
            if split == 0:
                res["courbe_taille_foule"] = {str(m): summary(per[f"courbe_{m}"])["auc"] for m in (0, *SIZES)}
                dev = set(L.DEV_PARTICIPANTS)
                for grp, keep_p in (("dev23", lambda p: p in dev), ("autres", lambda p: p not in dev)):
                    sub = lambda d: {p: v for p, v in d.items() if keep_p(p)}
                    res[f"sous_groupe_{grp}"] = {k: summary(sub(per[k]), sub(per["noesis_soi"]))
                                                 for k in ("noesis_soi", "noesis_foule", "stack_foule")}
                res["tache_F3"] = {k: f3_task(P[k], rating[t], people, day, order, test_idx)
                                   for k in ("soi_ridge", "noesis_soi", "foule_ridge", "noesis_foule", "stack_foule")}
                export[t] = P
                with (out / f"reasoning_foule_{t}.jsonl").open("w", encoding="utf-8") as fh:
                    for c, i, tr_ in layers["foule"]["traces"]:
                        fh.write(json.dumps(L._json_safe({"cellule": c, "participant": people[i],
                                                          "recording": rows[i]["recording"], "video": vid[i],
                                                          "spectateurs": n_view[i], **tr_}),
                                            ensure_ascii=False) + "\n")
            res_split[t] = res
            d = res["modeles"]["noesis_foule"].get("delta", {})
            print(f"[FOULE] tirage {split} {t} : soi {res['modeles']['noesis_soi']['auc']} -> foule "
                  f"{res['modeles']['noesis_foule']['auc']} (delta {d.get('moyenne')} {d.get('ic95')})", flush=True)
        results["tirages"][str(split)] = res_split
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
                             "participants": len(set(people))}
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
    a = ap.parse_args()
    if a.table:
        rows = pd.read_csv(a.table, sep="\t", low_memory=False).to_dict("records")
        theme, order = label_maps(a.labels)
        foule_experiment(rows, None, theme, order, a.out, time.monotonic() + 10 * BUDGET_S)
    else:
        run(a.data, a.out)


if __name__ == "__main__":
    main()
