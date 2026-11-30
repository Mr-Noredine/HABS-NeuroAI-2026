"""Chaîne complète NOESIS-Trace : BDF → traces nommées → modèle traçable → règles fiables et explications.

GPU HABS : run(data_dir, out_dir) (appelé par process.py). Rejeu local d'une table déjà extraite :
    python -m noesis_trace --table rated_features.tsv --out out/trace
Sorties : metrics.json, regles_<cible>.tsv, explications_<cible>.jsonl (tirage 0), predictions.tsv,
fig_regles.png, fig_sources.png, status.json. Avec les signaux gates de Youssef El Otmani (gates/, gates_all.csv.gz),
le modèle lit 156 traces : nos 141 et ses 15 (fréquence cardiaque, réponse cutanée, clignements). Avec l'EMG du visage
mesuré dans CURATED (noesis_trace/corps.py → corps_features.csv.gz, signaux_emg.py), il en lit 396 (+ 240).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from noesis_trace import extraction as E
from noesis_trace.modele import ALPHA, cross_fit, reading
from noesis_trace.protocole import (TARGETS, THEME_SPLITS, load_table, participant_fold, subject_aucs, summary,
                                    theme_groups)
from noesis_trace.regles import evaluate_rules, explain, reliability, rule_text
from noesis_trace.signaux_emg import emg_traces, load_emg
from noesis_trace.signaux_gates import gates_traces, load_gates
from noesis_trace.traces import perceive, source

# Ensembles de traces comparés : (sources, familles). Famille « mesures » = nos 47 mesures, « gates » = signaux de Youssef,
# « emg » = EMG du visage (CURATED).
SOURCE_SETS = {"corps": (("soi",), ("mesures",)), "foule_video": (("foule",), ("mesures",)),
               "foule_theme": (("theme",), ("mesures",)), "foule": (("foule", "theme"), ("mesures",)),
               "trace141": (("soi", "foule", "theme"), ("mesures",)), "gates": (("soi", "foule", "theme"), ("gates",)),
               "trace156": (("soi", "foule", "theme"), ("mesures", "gates")),
               "emg": (("soi", "foule", "theme"), ("emg",)), "corps_tout": (("soi",), ("mesures", "gates", "emg")),
               "tout": (("soi", "foule", "theme"), ("mesures", "gates", "emg"))}
MODELE = "tout"                                   # modèle final : toutes les traces (141, + 15 gates, + 240 EMG si présents)


def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def analyse(table: Path, out: Path, gates: Path | None = None, emg: Path | None = None, log=print) -> dict:
    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    d = load_table(table)
    people, f_ = d.participant.to_numpy(), participant_fold(d)
    facts, names = perceive(d)
    x = facts[names].to_numpy(float)
    family = ["mesures"] * len(names)
    if gates is not None and Path(gates).is_file():
        xg, gnames = gates_traces(load_gates(Path(gates), table), people, d.video.to_numpy(), d.theme.to_numpy())
        x, names, family = np.column_stack([x, xg]), names + gnames, family + ["gates"] * len(gnames)
    if emg is not None and Path(emg).is_file():
        xe, enames = emg_traces(load_emg(Path(emg), table), people, d.video.to_numpy(), d.theme.to_numpy())
        x, names, family = np.column_stack([x, xe]), names + enames, family + ["emg"] * len(enames)
    family = np.array(family)
    sets = {k: v for k, v in SOURCE_SETS.items() if np.isin(family, v[1]).any()}
    src = np.array([source(n) for n in names])
    res = {"protocole": {"essais": len(d), "participants": int(d.participant.nunique()), "videos": int(d.video.nunique()),
                         "themes": int(d.theme.nunique()), "traces": len(names), "alpha": ALPHA, "tirages": THEME_SPLITS,
                         "cellules": "4 plis de participants x 4 groupes de thèmes jamais vus"},
           "sources": {}, "modele": {}, "abstention": {}, "regles": {}}
    pred = d[["participant", "recording", "video", "theme"]].copy()
    for tg in TARGETS:
        rating, y = d[f"rating_{tg}"].to_numpy(float), d[f"y_{tg}"].to_numpy(float)
        per_split, weights, per_model = [], [], {k: [] for k in sets}
        for split in range(THEME_SPLITS):
            g_ = theme_groups(d.theme.to_numpy(), split)
            for name, (keep, fams) in sets.items():
                m = np.isin(src, keep) & np.isin(family, fams)
                fitd = cross_fit(x[:, m], rating, people, f_, g_)
                idx = np.flatnonzero((fitd["cell"] >= 0) & np.isfinite(y))
                per = subject_aucs(fitd["score"], y, people, idx)
                per_model[name].append(per)
                res["sources"].setdefault(tg, {}).setdefault(name, {})[f"tirage{split}"] = summary(per)
                if name == MODELE:
                    final, final_idx = fitd, idx
            c = np.abs(np.nan_to_num(final["contrib"]))
            weights.append((c / (c.sum(1, keepdims=True) + 1e-12))[final_idx].mean(0))
            rd = reading(final["contrib"], final["cell"])
            res["modele"].setdefault(tg, {})[f"tirage{split}"] = summary(per_model[MODELE][-1], per_model["corps"][-1])
            if "gates" in sets:                      # apport des signaux de Youssef : tout (156) − nos 141
                res.setdefault("apport_gates", {}).setdefault(tg, {})[f"tirage{split}"] = summary(
                    per_model["trace156"][-1], per_model["trace141"][-1]).get("delta")
            if "emg" in sets:                        # apport de l'EMG du visage : tout (396) − 156
                res.setdefault("apport_emg", {}).setdefault(tg, {})[f"tirage{split}"] = summary(
                    per_model[MODELE][-1], per_model["trace156"][-1]).get("delta")
            ab = {}
            for cov in (0.25, 0.5, 0.75, 1.0):        # abstention : on ne garde que les marges les plus nettes
                keep_i = []
                for k in range(16):
                    ix = final_idx[final["cell"][final_idx] == k]
                    keep_i.append(ix[np.argsort(-np.abs(rd["marge"][ix]))[: max(1, int(round(cov * len(ix))))]])
                ab[str(cov)] = summary(subject_aucs(final["score"], y, people, np.concatenate(keep_i)))["auc"]
            res["abstention"].setdefault(tg, {})[f"tirage{split}"] = ab
            per_split.append(evaluate_rules(x, rating, y, people, f_, g_))
            if split == 0:
                pred[f"score_{tg}"], pred[f"y_{tg}"] = final["score"], y
                pred[f"marge_{tg}"] = rd["marge"]
                with (out / f"explications_{tg}.jsonl").open("w", encoding="utf-8") as fh:
                    for i in final_idx:
                        fh.write(json.dumps({"participant": people[i], "video": d.video[i], "note": rating[i],
                                             **explain(final["contrib"][i], names, {k: v[i] for k, v in rd.items()},
                                                       tg, facts.n_foule[i])}, ensure_ascii=False) + "\n")
            log(f"[TRACE] {tg} tirage {split} : " + " | ".join(
                f"{k} {res['sources'][tg][k][f'tirage{split}']['auc']}" for k in sets), flush=True)
        res["modele"][tg]["moyenne_tirages"] = round(float(np.mean(
            [res["modele"][tg][f"tirage{s}"]["auc"] for s in range(THEME_SPLITS)])), 4)
        rel = reliability(names, per_split, np.mean(weights, 0))
        rel.insert(1, "regle", [rule_text(r, tg) for r in rel.itertuples()])
        rel.to_csv(out / f"regles_{tg}.tsv", sep="\t", index=False)
        res["regles"][tg] = {"fiables": int(rel.fiable.sum()), "fiables_par_source": rel[rel.fiable].source.value_counts().to_dict(),
                             "top": rel.head(10)[["regle", "auc_moyenne", "stabilite", "poids", "fiable"]].to_dict("records")}
    pred.to_csv(out / "predictions.tsv", sep="\t", index=False)
    res["temps_s"] = round(time.monotonic() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(_json(res), ensure_ascii=False, indent=1), encoding="utf-8")
    figures(res, out)
    return res


def figures(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"soi": "#999999", "foule": "#0072B2", "theme": "#009E73"}
    short = {"corps propre : ": "corps · ", "foule de la vidéo : ": "foule vidéo · ", "foule du thème : ": "foule thème · "}

    def label(r):
        s = r.regle.replace("SI ", "").replace(" ↑ ALORS ", " ↑ → ")
        for a, b in short.items():
            s = s.replace(a, b)
        return s
    fig, axes = plt.subplots(2, 1, figsize=(10, 11))
    for ax, tg in zip(axes, TARGETS):
        rel = pd.read_csv(out / f"regles_{tg}.tsv", sep="\t")
        rel = pd.concat([rel.head(10), rel[rel.source == "soi"].head(3)])[::-1]      # 10 meilleures + 3 du corps propre
        err = np.array([rel.auc_moyenne - rel.ic95_bas_min, np.zeros(len(rel))])
        ax.barh(range(len(rel)), rel.auc_moyenne - .5, left=.5, xerr=err, color=[colors[s] for s in rel.source],
                edgecolor=["black" if f else "none" for f in rel.fiable], capsize=2)
        ax.set_yticks(range(len(rel)), [label(r) for r in rel.itertuples()], fontsize=8)
        ax.axvline(.5, color="k", lw=.8)
        ax.set_xlim(.5, max(.72, rel.auc_moyenne.max() + .01))
        ax.set_title(f"{tg} : règle seule, AUC hors échantillon", fontsize=10)
    axes[-1].set_xlabel("AUC par sujet (3 tirages ; trait : borne basse IC 95 %)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, ["corps propre", "foule de la vidéo", "foule du thème"], loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(out / "fig_regles.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    present = [s for s in SOURCE_SETS if s in res["sources"][TARGETS[0]]]
    labels = {"corps": "corps propre\n(47)", "foule_video": "foule vidéo\n(47)", "foule_theme": "foule thème\n(47)",
              "foule": "foule\n(94)", "trace141": "nos mesures\n(141)", "gates": "gates, Youssef\n(15)",
              "trace156": "mesures + gates\n(156)", "emg": "EMG visage\n(240)", "corps_tout": "corps propre\ntout",
              "tout": f"tout\n({res['protocole']['traces']})"}
    for k, tg in enumerate(TARGETS):
        vals = [[res["sources"][tg][s][f"tirage{i}"]["auc"] for i in range(THEME_SPLITS)] for s in present]
        pos = np.arange(len(present)) + (k - .5) * .38
        ax.bar(pos, [np.mean(v) - .5 for v in vals], .36, bottom=.5, label=tg,
               yerr=[[np.mean(v) - min(v) for v in vals], [max(v) - np.mean(v) for v in vals]], capsize=3)
    ax.set_xticks(range(len(present)), [labels[s] for s in present], fontsize=8)
    ax.axhline(.5, color="k", lw=.8)
    ax.set_ylabel("AUC par sujet (moyenne et étendue des 3 tirages)")
    ax.set_title("Ce qui porte la prédiction : sources de traces")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_sources.png", dpi=180)
    plt.close(fig)


def labels_path(data_dir: Path) -> Path | None:
    return next((data_dir / n for n in ("labels_train.csv", "labels.csv") if (data_dir / n).is_file()), None)


def extract(data_dir: Path, out: Path) -> Path:
    """BDF emotion-video notés → rated_features.tsv (une ligne par essai noté, deux notes, 59 colonnes de traces)."""
    rated = E.collect_labeled(data_dir, E.index_labels(labels_path(data_dir)), {})
    table = out / "rated_features.tsv"
    pd.DataFrame(rated, columns=["participant", "recording", "marker", "video", "label",
                                 "rating_valence", "rating_arousal", *E.TABLE_FEATURES]).to_csv(table, sep="\t", index=False)
    return table


def demo(data_dir: Path, out: Path) -> None:
    """Sans notes (sample/) : extraction des traces sur quelques fenêtres, pour vérifier la lecture des BDF."""
    import pyedflib
    examples = []
    for bdf in sorted(data_dir.glob(f"{E.SOURCE}/P*/*.bdf"))[:2]:
        task = bdf.name.split("_task-")[-1].split("_")[0]
        with pyedflib.EdfReader(str(bdf)) as reader:
            layout, duration = E.sensor_layout(bdf, reader), float(reader.getFileDuration())
            for event, onset in E.session_events(bdf, task)[:3]:
                w = E.choose_window(onset, float(event.get("duration_s") or 0), duration)
                if w is not None:
                    examples.append({"recording": bdf.stem, "debut_s": round(w[0], 2),
                                     "features": _json(E.featurize_window(reader, layout, *w))})
    (out / "sample_features.json").write_text(json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "status.json").write_text(json.dumps({"status": "DEMO_ONLY", "fenetres": len(examples)}))


def full_dataset(data_dir: Path) -> bool:
    """Jeu complet = notes présentes et au moins 8 participants avec des BDF emotion-video (pas sample/)."""
    people = {p.parent.name for p in data_dir.glob(f"{E.SOURCE}/P*/*emotion-video*.bdf")}
    return labels_path(data_dir) is not None and len(people) >= 8


def run(data_dir: Path, out_dir: Path) -> None:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not full_dataset(data_dir):
        demo(data_dir, out_dir)
        return
    t0 = time.monotonic()
    table = extract(data_dir, out_dir)
    print(f"[TRACE] extraction {time.monotonic() - t0:.0f} s", flush=True)
    gates = out_dir / "gates_all.csv.gz"
    try:                                          # signaux gates de Youssef El Otmani (gates/extract.py)
        from gates.extract import run as run_gates
        run_gates(data_dir, out_dir, shard="0/1", budget_min=20)
        print(f"[TRACE] gates {time.monotonic() - t0:.0f} s", flush=True)
    except Exception as exc:                      # le modèle reste valable sur les 141 traces
        print(f"[TRACE] gates indisponibles : {exc!r}", flush=True)
    emg = out_dir / "corps_features.csv.gz"
    try:                                          # EMG du visage, CURATED (noesis_trace/corps.py, ~5 min sur le GPU)
        from noesis_trace.corps import extract as extract_corps
        extract_corps(data_dir, out_dir, workers=32, budget_min=15)
        print(f"[TRACE] EMG du visage {time.monotonic() - t0:.0f} s", flush=True)
    except Exception as exc:                      # le modèle reste valable sur les 156 traces
        print(f"[TRACE] EMG du visage indisponible : {exc!r}", flush=True)
    res = analyse(table, out_dir, gates if gates.is_file() else None, emg if emg.is_file() else None)
    (out_dir / "status.json").write_text(json.dumps(
        {"status": "COMPLETE", "secondes": round(time.monotonic() - t0, 1),
         "traces": res["protocole"]["traces"],
         "auc_moyenne_tirages": {tg: res["modele"][tg]["moyenne_tirages"] for tg in TARGETS},
         "regles_fiables": {tg: res["regles"][tg]["fiables"] for tg in TARGETS}}, ensure_ascii=False))
