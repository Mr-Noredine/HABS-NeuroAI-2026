"""NEUROQUEST × NOESIS-Trace sur HABS : la simulation d'acquisition, après le run NOESIS du même job.

Entrée : les fichiers que noesis_trace.pipeline.run vient d'écrire dans out_dir (rated_features.tsv,
gates_all.csv.gz, corps_features.csv.gz). Sorties dans out_dir/neuroquest/ :
    curves.csv                 AUC par sujet de NOESIS à chaque point, pour chaque (cible, pli, stratégie, graine)
    results.json               AULC, comparaisons à hasard (IC95, Wilcoxon, Holm), décision de la règle
    neuroquest_vs_hasard.png   la courbe demandée : NOESIS qui apprend au hasard vs avec NEUROQUEST
    toutes_strategies.png      les 5 stratégies
    videos_recommandees.tsv    si la règle retient une stratégie : l'ordre des vidéos à enregistrer

Local (table déjà extraite) : python -m neuroquest_acq --run-dir chemin/vers/sorties_du_job --quick
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from neuroquest_acq.simulation import STRATEGIES, Strategy, Trials, ceiling, simulate

TARGETS = ("valence", "arousal")
SEEDS, SESSION, EVERY = 20, 15, 12            # fixés dans le protocole (§22), avant tout calcul
COLORS = {"hasard": "#8a8f98", "couverture": "#2a78d6", "polarisation": "#eb6834", "désaccord": "#52514e",
          "information": "#1baa7a"}


def build_traces(run_dir: Path) -> dict:
    """Les 396 traces du modèle « tout » de NOESIS, construites par noesis_trace exactement comme dans analyse()."""
    from noesis_trace.protocole import load_table, participant_fold, theme_groups
    from noesis_trace.signaux_emg import emg_traces, load_emg
    from noesis_trace.signaux_gates import gates_traces, load_gates
    from noesis_trace.traces import perceive
    table = run_dir / "rated_features.tsv"
    d = load_table(table)
    people, video, theme = d.participant.to_numpy(), d.video.to_numpy(), d.theme.to_numpy()
    facts, names = perceive(d)
    blocks = [facts[names].to_numpy(float)]
    if (run_dir / "gates_all.csv.gz").is_file():
        blocks.append(gates_traces(load_gates(run_dir / "gates_all.csv.gz", table), people, video, theme)[0])
    if (run_dir / "corps_features.csv.gz").is_file():
        blocks.append(emg_traces(load_emg(run_dir / "corps_features.csv.gz", table), people, video, theme)[0])
    arrays = {"x": np.column_stack(blocks), "people": people.astype(str), "video": video.astype(str),
              "theme": theme.astype(str), "fold": participant_fold(d), "group": theme_groups(theme, 0)}
    for tg in TARGETS:
        arrays[f"rating_{tg}"], arrays[f"y_{tg}"] = d[f"rating_{tg}"].to_numpy(float), d[f"y_{tg}"].to_numpy(float)
    return arrays


def trials(arrays: dict, target: str) -> Trials:
    return Trials(arrays["x"], arrays[f"rating_{target}"], arrays[f"y_{target}"], arrays["people"],
                  arrays["video"], arrays["theme"], arrays["fold"], arrays["group"])


_DATA: dict = {}


def _init(arrays):
    _DATA.update({tg: trials(arrays, tg) for tg in TARGETS})


def _job(args):
    target, fold, strategy, seed = args
    return [{"cible": target, "pli": fold, "stratégie": strategy, "graine": seed, **c}
            for c in simulate(_DATA[target], fold, strategy, seed, SESSION, EVERY)]


def _bootstrap(values: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values))).mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def compare(a: pd.Series, b: pd.Series) -> dict:
    from scipy.stats import wilcoxon
    diff = (a - b).dropna().to_numpy()
    return {"écart": float(diff.mean()), "IC95": _bootstrap(diff), "graines_mieux": int((diff > 0).sum()),
            "graines": len(diff), "p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0}


def recommended_order(data: Trials, strategy: str, length: int = 60) -> pd.DataFrame:
    """Ordre des vidéos à enregistrer : la stratégie retenue, nourrie de TOUS les essais (304 personnes).

    Une « séance » fictive peut choisir parmi toutes les vidéos ; on garde l'ordre des `length` premiers choix.
    """
    strat = Strategy(strategy, data, np.random.default_rng(0))
    strat.record(np.arange(len(data.x)))
    strat.refresh()
    first = pd.Series(np.arange(len(data.x))).groupby(data.video).first().to_numpy()   # un essai par vidéo
    picked = strat.choose(first, min(length, len(first)))
    return pd.DataFrame({"rang": np.arange(1, len(picked) + 1), "video": data.video[picked],
                         "theme": data.theme[picked]})


def figures(per_seed: pd.Series, results: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def band(ax, tg, s, label, color, ls="-"):
        g = per_seed.loc[(tg, s)].groupby("arrivants")
        mean, half = g.mean(), 1.96 * g.std() / np.sqrt(g.count())
        ax.fill_between(mean.index, mean - half, mean + half, color=color, alpha=0.15, lw=0)
        ax.plot(mean, color=color, lw=2, ls=ls, label=label)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tg in zip(axes, TARGETS):
        nq, ok = results[tg]["neuroquest"], results["décision"][tg] is not None
        band(ax, tg, "hasard", "hasard", COLORS["hasard"], "--")
        band(ax, tg, nq, f"NEUROQUEST ({nq})", COLORS[nq])
        ax.axhline(results["plafond"][tg], color="#8a8f98", lw=1, ls=":", label="plafond : tout le pool")
        c = results[tg]["comparaisons"][f"{nq} − hasard"]
        verdict = "retenu par la règle §22" if ok else "NON significatif (règle §22)"
        ax.set_title(f"NOESIS {tg} — écart AULC {c['écart']:+.4f} [{c['IC95'][0]:+.4f}, {c['IC95'][1]:+.4f}]\n"
                     f"{verdict}", fontsize=10)
        ax.set_xlabel(f"nouveaux participants enregistrés ({SESSION} vidéos chacun)")
        ax.set_ylabel("AUC par sujet de NOESIS\n(personnes et thèmes jamais vus)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"NOESIS apprend-il plus vite quand NEUROQUEST choisit les vidéos ? "
                 f"({results['graines']} ordres d'arrivée, bande = IC95)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "neuroquest_vs_hasard.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, tg in zip(axes, TARGETS):
        for s in STRATEGIES:
            band(ax, tg, s, s, COLORS[s], "--" if s == "hasard" else "-")
        ax.axhline(results["plafond"][tg], color="#8a8f98", lw=1, ls=":")
        ax.set_title(f"NOESIS {tg} : les 5 stratégies", fontsize=10)
        ax.set_xlabel(f"nouveaux participants enregistrés ({SESSION} vidéos chacun)")
        ax.set_ylabel("AUC par sujet")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "toutes_strategies.png", dpi=150)


CHECKPOINT = "curves_partial.csv"
KEY = ["cible", "pli", "stratégie", "graine"]
BUDGET_MIN = float(os.environ.get("NEUROQUEST_BUDGET_MIN", 50))   # NOESIS ~16 min avant nous ; job surveillé 90 min


def _load_checkpoint(path: Path) -> pd.DataFrame:
    """Simulations déjà sauvegardées ; une dernière ligne tronquée (coupure pendant l'écriture) est ignorée,
    et une simulation n'est comptée que si toute sa courbe est présente (marqueur `fin`)."""
    if not path.is_file():
        return pd.DataFrame()
    try:
        c = pd.read_csv(path, on_bad_lines="skip")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    if c.empty or "fin" not in c:
        return pd.DataFrame()
    if "points" not in c:
        return pd.DataFrame()
    c = c.dropna(subset=KEY + ["arrivants", "auc", "fin", "points"])
    c = c[c["stratégie"].isin(STRATEGIES) & c["cible"].isin(TARGETS)]
    for col in ("pli", "graine", "arrivants", "essais", "auc", "points", "fin"):
        c[col] = pd.to_numeric(c[col], errors="coerce")
    c = c.dropna(subset=["pli", "graine", "arrivants", "essais", "auc", "points", "fin"]).drop_duplicates(
        KEY + ["arrivants"])
    c[["pli", "graine", "arrivants", "essais"]] = c[["pli", "graine", "arrivants", "essais"]].astype("int64")
    size = c.groupby(KEY)["arrivants"].transform("size")
    whole = (size == c["points"]) & c.groupby(KEY)["fin"].transform("max").eq(1)   # courbe complète, rien de perdu
    return c[whole].drop(columns=["fin", "points"]).reset_index(drop=True)


def _append(path: Path, rows: list[dict]) -> None:
    """Ajoute UNE simulation complète au fichier de sauvegarde, et force l'écriture sur disque."""
    frame = pd.DataFrame(rows)
    frame["points"] = len(frame)
    frame["fin"] = 0
    frame.loc[frame.index[-1], "fin"] = 1                         # la courbe est complète quand ce marqueur est écrit
    new = not path.is_file() or path.stat().st_size == 0
    if not new:                                                   # coupure en pleine ligne : repartir à la ligne
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                with path.open("a", encoding="utf-8", newline="") as out:
                    out.write("\n")
    with path.open("a", encoding="utf-8", newline="") as fh:
        frame.to_csv(fh, header=new, index=False)
        fh.flush()
        os.fsync(fh.fileno())


def _simulate_all(todo, arrays, workers, partial, deadline, t0, already, total, log) -> bool:
    """Lance les simulations ; sauvegarde chacune dès qu'elle finit. Renvoie True si le budget a arrêté le run."""
    from concurrent.futures import FIRST_COMPLETED, wait
    if not todo:
        return False
    done_n, stopped = already, False
    pool = ProcessPoolExecutor(workers, initializer=_init, initargs=(arrays,))
    try:
        pending, queue = set(), list(todo)
        while queue or pending:
            while queue and len(pending) < 2 * workers and not stopped:
                pending.add(pool.submit(_job, queue.pop(0)))
            finished, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for fut in finished:
                _append(partial, fut.result())
                done_n += 1
                if done_n % 40 == 0 or done_n == total:
                    log(f"[NEUROQUEST] {done_n}/{total} simulations ({time.monotonic() - t0:.0f} s)", flush=True)
            if deadline and time.monotonic() > deadline and not stopped:
                stopped = True                                    # on n'en lance plus ; on finit celles en cours
                queue.clear()
                log("[NEUROQUEST] budget de temps atteint : fin des simulations en cours, puis arrêt propre", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return stopped


def _status(out: Path, complete: bool, curves: pd.DataFrame, jobs: list, t0: float) -> None:
    n = len(set(curves[KEY].itertuples(index=False, name=None))) if len(curves) else 0
    (out / "statut.json").write_text(json.dumps(
        {"complet": complete, "simulations_sauvegardées": n, "simulations_prévues": len(jobs),
         "secondes": round(time.monotonic() - t0, 1),
         "reprendre": "télécharger ce dossier, puis : python -m neuroquest_acq --run-dir <dossier du job>"},
        indent=1, ensure_ascii=False), encoding="utf-8")


def run(run_dir: Path, out: Path | None = None, seeds: int = SEEDS, workers: int | None = None, log=print,
        budget_min: float | None = BUDGET_MIN) -> dict:
    t0 = time.monotonic()
    run_dir = Path(run_dir)
    out = Path(out or run_dir / "neuroquest")
    out.mkdir(parents=True, exist_ok=True)
    arrays = build_traces(run_dir)
    if not np.isfinite(arrays["x"]).all():
        raise ValueError("traces non finies")
    _init(arrays)
    workers = workers or max(1, min(32, (os.cpu_count() or 2) - 1))
    log(f"[NEUROQUEST] {arrays['x'].shape[0]} essais × {arrays['x'].shape[1]} traces, "
        f"{len(set(arrays['people']))} personnes, {workers} processus", flush=True)
    ceil = {tg: float(np.mean([ceiling(_DATA[tg], f) for f in range(4)])) for tg in TARGETS}
    log(f"[NEUROQUEST] plafond (tous les essais du pool) : {ceil}", flush=True)

    # graines à l'extérieur : un run interrompu garde des graines COMPLÈTES, équilibrées entre cibles et stratégies
    jobs = [(tg, f, s, seed) for seed in range(seeds) for tg in TARGETS for f in range(4) for s in STRATEGIES]
    partial = out / CHECKPOINT
    curves = _load_checkpoint(partial)
    done = set(curves[KEY].itertuples(index=False, name=None)) if len(curves) else set()
    todo = [j for j in jobs if j not in done]
    if done:
        log(f"[NEUROQUEST] reprise : {len(jobs) - len(todo)}/{len(jobs)} simulations déjà sauvegardées", flush=True)
    deadline = t0 + budget_min * 60 if budget_min else None
    stopped = _simulate_all(todo, arrays, workers, partial, deadline, t0, len(jobs) - len(todo), len(jobs), log)
    curves = _load_checkpoint(partial)
    complete = len(set(curves[KEY].itertuples(index=False, name=None))) == len(jobs) if len(curves) else False
    _status(out, complete, curves, jobs, t0)
    if not complete:
        log(f"[NEUROQUEST] ARRÊT PROPRE ({'budget de temps atteint' if stopped else 'incomplet'}) : "
            f"{len(set(curves[KEY].itertuples(index=False, name=None))) if len(curves) else 0}/{len(jobs)} "
            f"simulations sauvegardées dans {partial.name}. Pour finir : télécharger le dossier du job, puis en local "
            f"`python -m neuroquest_acq --run-dir <dossier du job>` (reprend où on s'est arrêté ; un nouveau job HABS, "
            f"lui, repart de zéro car son dossier de sortie est neuf).", flush=True)
        return {"complet": False}
    curves = curves.sort_values(["cible", "pli", "stratégie", "graine", "arrivants"]).reset_index(drop=True)
    curves.to_csv(out / "curves.csv", index=False)

    # une courbe par (cible, stratégie, graine) : moyenne des 4 plis de test (= chaque personne testée une fois)
    per_seed = curves.groupby(["cible", "stratégie", "graine", "arrivants"])["auc"].mean()
    aulc = per_seed.groupby(["cible", "stratégie", "graine"]).mean()
    last = per_seed.groupby(["cible", "stratégie", "graine"]).last()
    results = {"complet": True, "plafond": ceil, "graines": seeds, "séance": SESSION, "essais": int(len(arrays["x"])),
               "personnes": int(len(set(arrays["people"])))}
    tests = []
    for tg in TARGETS:
        results[tg] = {"AULC": {s: float(aulc.loc[(tg, s)].mean()) for s in STRATEGIES},
                       "AUC_finale": {s: float(last.loc[(tg, s)].mean()) for s in STRATEGIES}, "comparaisons": {}}
        for s in STRATEGIES[1:]:
            c = results[tg]["comparaisons"][f"{s} − hasard"] = compare(aulc.loc[(tg, s)], aulc.loc[(tg, "hasard")])
            tests.append((tg, s, c))
    for rank, (_, _, c) in enumerate(sorted(tests, key=lambda t: t[2]["p"])):          # Holm, 8 comparaisons
        c["p_holm"] = min(1.0, c["p"] * (len(tests) - rank))
        c["retenue"] = bool(c["p_holm"] < 0.05 and c["IC95"][0] > 0)
    results["décision"] = {}
    for tg in TARGETS:
        kept = [s for t, s, c in tests if t == tg and c["retenue"]]
        best = max(STRATEGIES[1:], key=lambda s: results[tg]["AULC"][s])
        results["décision"][tg] = max(kept, key=lambda s: results[tg]["AULC"][s]) if kept else None
        results[tg]["neuroquest"] = results["décision"][tg] or best      # la figure montre la meilleure, verdict affiché
        if results["décision"][tg]:
            recommended_order(_DATA[tg], results["décision"][tg]).to_csv(
                out / f"videos_recommandees_{tg}.tsv", sep="\t", index=False)
    results["temps_s"] = round(time.monotonic() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    figures(per_seed, results, out)
    for tg in TARGETS:
        r = results[tg]
        log(f"[NEUROQUEST] {tg} : plafond {ceil[tg]:.3f} · " + " · ".join(
            f"{s} {r['AULC'][s]:.4f}" for s in STRATEGIES), flush=True)
        for name, c in r["comparaisons"].items():
            log(f"[NEUROQUEST]   {name} : {c['écart']:+.4f} [{c['IC95'][0]:+.4f}, {c['IC95'][1]:+.4f}] "
                f"p_holm {c['p_holm']:.3g}", flush=True)
    log(f"[NEUROQUEST] décision (règle §22) : {results['décision']} ({results['temps_s']} s)", flush=True)
    return results
