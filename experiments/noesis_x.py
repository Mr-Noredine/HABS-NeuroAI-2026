"""NOESIS-X : émotion expliquée par des traces de signaux de la foule et de la personne.

Chaîne (aucune note de la vidéo tenue hors n'est lue) :
1. perception sans label : faits = features z robustes du corps propre, de la foule de la vidéo
   (moyenne des AUTRES spectateurs) et de la foule du thème ;
2. connaissance LPP apprise sur le train de la cellule : règles conjonctives (support, précision,
   stabilité inter-sujets), priorités de spécificité, priorités apprises à travers le point fixe (U2) ;
3. raisonnement : point fixe NOESIS bicanal (relations réifiées, méta-attaques, sapes épistémiques) ;
4. certificat : graphe aplati en AF de Dung, acceptation crédule/sceptique (préférée) par le solveur v6 ;
5. lecture graduée pour l'AUC et explication en français par essai.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import legacy as L
from habs.reasoning import closed_completion

FEATURES = list(L.NN_FEATURES)
SOURCES = {"soi": "corps propre", "foule": "foule de la vidéo", "theme": "foule du thème"}
X_RECIPE = {"min_precision": .70, "min_support": 30, "max_conditions": 2, "max_per_class": 16}
FOULE_MIN = 8
SOLVER = Path(os.environ.get("NOESIS_SOLVER", str(Path.home() / "dossier_personnel_invention/3_Solveur_ICCMA_Archives/noesis_iccma_2027/noesis")))


# --------------------------------------------------------------------------- perception
def robust_z(x: np.ndarray, people: np.ndarray) -> np.ndarray:
    """z robuste par personne (médiane/MAD de TOUS ses essais : sans label), écrêté à ±5."""
    x = np.asarray(x, float).copy()
    for p in np.unique(people):
        ix = people == p
        med = np.nanmedian(x[ix], 0)
        mad = 1.4826 * np.nanmedian(np.abs(x[ix] - med), 0)
        sd = np.where(mad > 1e-9, mad, np.nanstd(x[ix], 0) + 1e-9)
        x[ix] = (x[ix] - med) / sd
    return np.clip(np.nan_to_num(x), -5, 5)


def leave_self_out_mean(z: np.ndarray, group: np.ndarray, people: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne, pour chaque essai, des essais du même groupe appartenant à d'AUTRES personnes."""
    g = pd.Series(group).astype(str)
    gp = g + "\x1f" + pd.Series(people).astype(str)
    zf = pd.DataFrame(z)
    tot, n = zf.groupby(g.values).transform("sum").to_numpy(), g.map(g.value_counts()).to_numpy()
    own, m = zf.groupby(gp.values).transform("sum").to_numpy(), gp.map(gp.value_counts()).to_numpy()
    cnt = (n - m).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (tot - own) / cnt[:, None]
    return np.nan_to_num(out), cnt


def perceive(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Table de faits numériques (sans label) : soi_*, foule_*, theme_*, et tailles de foule."""
    people = d.participant.astype(str).to_numpy()
    z = robust_z(d[FEATURES].to_numpy(float), people)
    fv, nv = leave_self_out_mean(z, d.video.astype(str).to_numpy(), people)
    ft, _ = leave_self_out_mean(z, d.theme.astype(str).to_numpy(), people)
    cols = {}
    for j, f in enumerate(FEATURES):
        cols[f"soi__{f}"], cols[f"foule__{f}"], cols[f"theme__{f}"] = z[:, j], fv[:, j], ft[:, j]
    facts = pd.DataFrame(cols, index=d.index)
    facts["n_foule"] = nv
    return facts, [c for c in facts.columns if c != "n_foule"]


# --------------------------------------------------------------------------- connaissance
def learn(facts: pd.DataFrame, cols: list[str], y: np.ndarray, people: np.ndarray, idx: np.ndarray,
          u2: bool = False) -> dict:
    """Règles + spécificité (learn_rules) ; priorités U2 apprises à travers le point fixe si u2 (coûteux)."""
    idx = idx[np.isfinite(y[idx])]
    sub = facts.iloc[idx]
    rows = sub[cols].to_dict("records")
    for r, yy in zip(rows, y[idx]):
        r["label"] = "high" if yy == 1 else "low"
    old = (L.RULE_MAX_CONDITIONS, L.RULE_MAX_PER_CLASS)
    L.RULE_MAX_CONDITIONS, L.RULE_MAX_PER_CLASS = X_RECIPE["max_conditions"], X_RECIPE["max_per_class"]
    try:
        kb = L.learn_rules(rows, cols, "label", list(map(int, idx)), min_support=X_RECIPE["min_support"],
                           min_precision=X_RECIPE["min_precision"], subjects=list(people[idx]))
    finally:
        L.RULE_MAX_CONDITIONS, L.RULE_MAX_PER_CLASS = old
    kb["prior_high"] = float(np.mean(y[idx] == 1))
    kb["u2"] = L.train_priorities(kb, rows) if u2 else {"trained": False}
    return kb


def rule_masks(kb: dict, facts: pd.DataFrame, ix: np.ndarray) -> np.ndarray:
    """Applicabilité (essais × règles) ; une valeur absente ne satisfait aucune condition."""
    out = np.ones((len(ix), len(kb["rules"])), bool)
    for j, r in enumerate(kb["rules"]):
        for c in r["conditions"]:
            v = facts[c["field"]].to_numpy(float)[ix]
            out[:, j] &= np.isfinite(v) & ((v <= c["value"]) if c["op"] == "lte" else (v > c["value"]))
    return out


def crowd_rule(rule: dict) -> bool:
    return any(c["field"].startswith(("foule__", "theme__")) for c in rule["conditions"])


# --------------------------------------------------------------------------- raisonnement
def graph_of(kb: dict, app: list[int], sapped: set[str]) -> tuple[set, list, set, set]:
    """Graphe NOESIS restreint aux règles applicables (comme reason_with_rules), relations réifiées."""
    rules = [kb["rules"][i] for i in app]
    ids = {r["id"] for r in rules}
    nodes = {f"arg:{r['id']}" for r in rules}
    rel, premises, asserted = [], set(), set()
    for i, a in enumerate(rules):
        for b in rules[i + 1:]:
            if a["conclusion"] != b["conclusion"]:
                rel += [(f"atk:{a['id']}->{b['id']}", f"arg:{a['id']}", f"arg:{b['id']}"),
                        (f"atk:{b['id']}->{a['id']}", f"arg:{b['id']}", f"arg:{a['id']}")]
    for p in kb["priorities"]:
        if {p["stronger"], p["weaker"]} <= ids:
            prem = f"pref:{p['id']}"
            nodes.add(prem); premises.add(prem); asserted.add(prem)
            rel.append((f"meta:{p['id']}", prem, f"atk:{p['weaker']}->{p['stronger']}"))
    hit = [r["id"] for r in rules if r["id"] in sapped]
    if hit:
        nodes.add("epistemic:foule_insuffisante"); premises.add("epistemic:foule_insuffisante")
        asserted.add("epistemic:foule_insuffisante")
        rel += [(f"undermine:{rid}", "epistemic:foule_insuffisante", f"arg:{rid}") for rid in hit]
    return nodes, rel, premises, asserted


def reason(kb: dict, facts: dict, sapped: set[str]) -> dict:
    """Point fixe NOESIS de l'essai (faits réels) ; le résultat ne dépend que des règles applicables
    et des sapes, d'où le cache par configuration dans run_cell."""
    return L.reason_with_rules(kb, facts, sapped=sapped)


# --------------------------------------------------------------------------- certificat (solveur v6)
def flatten(nodes: set, rel: list, premises: set, asserted: set, conclusions: dict) -> tuple[list, list, dict]:
    """Aplatissement des relations réifiées en AF de Dung (sémantique complète préservée) :
    relation r = (s -> d) : arguments E_r « r est efficace », N_s « s n'est pas IN », N_r « r n'est pas IN » ;
    s -> N_s, r -> N_r, N_s -> E_r, N_r -> E_r, E_r -> d. Prémisse affirmée = argument non attaqué ;
    prémisse non affirmée = retirée avec ses relations (toujours OUT). Conclusion c : NOT_c attaqué
    par chaque règle de c, et C_c attaqué par NOT_c (C_c IN ssi une règle de c est IN)."""
    drop = premises - asserted
    rel = [r for r in rel if r[1] not in drop]
    args = sorted((set(nodes) | {r[0] for r in rel} | {r[1] for r in rel} | {r[2] for r in rel}) - drop)
    att = []
    for rid, s, d in rel:
        e, ns, nr = f"E[{rid}]", f"N[{s}]", f"N[{rid}]"
        att += [(s, ns), (rid, nr), (ns, e), (nr, e), (e, d)]
    for c, members in conclusions.items():
        att += [(m, f"NOT[{c}]") for m in members] + [(f"NOT[{c}]", f"C[{c}]")]
    names = sorted(set(args) | {a for a, _ in att} | {b for _, b in att})
    index = {n: i + 1 for i, n in enumerate(names)}
    return names, sorted({(index[a], index[b]) for a, b in att}), index


def solver_query(task: str, n: int, attacks: list, query: int) -> bool | None:
    if not SOLVER.exists():
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".af", delete=False) as fh:
        fh.write(f"p af {n}\n" + "".join(f"{a} {b}\n" for a, b in attacks))
        path = fh.name
    try:
        res = subprocess.run([str(SOLVER), "-p", task, "-f", path, "-a", str(query)],
                             capture_output=True, text=True, timeout=60)
        head = res.stdout.strip().split("\n")[0] if res.stdout.strip() else ""
        return {"YES": True, "NO": False}.get(head)
    finally:
        os.unlink(path)


def certify(kb: dict, app: list[int], sapped: set[str]) -> dict:
    """Pour chaque conclusion : crédule (DC-PR) et sceptique (DS-PR) sur l'AF aplati."""
    nodes, rel, premises, asserted = graph_of(kb, app, sapped)
    conc = {}
    for i in app:
        conc.setdefault(kb["rules"][i]["conclusion"], []).append(f"arg:{kb['rules'][i]['id']}")
    names, attacks, index = flatten(nodes, rel, premises, asserted, conc)
    out = {}
    for c in conc:
        q = index[f"C[{c}]"]
        out[c] = {"credulous": solver_query("DC-PR", len(names), attacks, q),
                  "skeptical": solver_query("DS-PR", len(names), attacks, q)}
    return out


# --------------------------------------------------------------------------- lecture et explication
def score_v27(kb: dict, verdict: dict) -> float:
    return L.rule_score(verdict, kb["prior_high"])


def explain(kb: dict, verdict: dict, cert: dict | None = None, n_foule: float | None = None) -> str:
    def cond_txt(c):
        src, feat = c["field"].split("__", 1)
        return f"{SOURCES.get(src, src)} : {feat} {'>' if c['op'] == 'gt' else '≤'} {c['value']:.2f}"
    rules = {r["id"]: r for r in kb["rules"]}
    lines = [f"Décision : {verdict['decision']} ({verdict['status']})"]
    for t in verdict["applicable_rules"]:
        r = rules[t["rule_id"]]
        q = r["quality"]
        lines.append(f"  [{t['state']}] {t['rule_id']} → {r['conclusion']} si " + " ET ".join(map(cond_txt, r["conditions"]))
                     + f" (support {q['support']}, précision {q['empirical_precision']:.2f})")
    for p in verdict.get("effective_priorities", []):
        lines.append(f"  préférence efficace : {p}")
    for rid in verdict.get("undermined_rules", []):
        lines.append(f"  sapé (foule < {FOULE_MIN} spectateurs) : {rid}")
    if cert:
        for c, v in cert.items():
            lines.append(f"  certificat {c} : crédule={v['credulous']} sceptique={v['skeptical']}")
    if n_foule is not None:
        lines.append(f"  taille de foule : {int(n_foule)}")
    return "\n".join(lines)


def ridge_fit_predict(x: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    tr = tr[np.isfinite(y[tr])]
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
    z = (x - mu) / sd
    w = np.linalg.solve(z[tr].T @ z[tr] + alpha * np.eye(z.shape[1]), z[tr].T @ (y[tr] - y[tr].mean()))
    return z[te] @ w


# --------------------------------------------------------------------------- CDLFP (article v7, déf. cdlfp)
def cdlfp(incoming: dict, clamps: dict, weights: dict | None = None, alpha: float = 1.0,
          iters: int = 500, tol: float = 1e-12) -> dict:
    """Plus petit point fixe de G_{K,c,w} par itération de Kleene depuis ⊥_K (v7, déf. 4.2).
    incoming : noeud -> liste de (relation, source) ; les relations sont des noeuds (réification).
    clamps : noeud -> (I, O) cohérent (I + O <= 1). weights : relation -> w_r (1 par défaut).
    e_r = w_r I_s I_r ; d_r = 1 - w_r (1 - O_s)(1 - O_r) ; A_v = prod d_r ; R_v = 1 - prod (1 - e_r).
    Retourne noeud -> (I, O, score) avec score = I (1 - O)^alpha."""
    nodes = set(incoming) | set(clamps)
    for v, inc in incoming.items():
        for r, s in inc:
            nodes.update((r, s))
    weights = weights or {}
    st = {v: clamps.get(v, (0.0, 0.0)) for v in nodes}
    for _ in range(iters):
        new, delta = {}, 0.0
        for v in nodes:
            if v in clamps:
                new[v] = clamps[v]
                continue
            a, keep = 1.0, 1.0
            for r, s in incoming.get(v, ()):
                w = weights.get(r, 1.0)
                (i_s, o_s), (i_r, o_r) = st[s], st[r]
                a *= 1.0 - w * (1.0 - o_s) * (1.0 - o_r)
                keep *= 1.0 - w * i_s * i_r
            new[v] = (a, 1.0 - keep)
            delta = max(delta, abs(new[v][0] - st[v][0]), abs(new[v][1] - st[v][1]))
        st = new
        if delta < tol:
            break
    return {v: (i, o, i * (1.0 - o) ** alpha) for v, (i, o) in st.items()}


def accrual_graph(pro: list[float], con: list[float], undercut_pro=(), undercut_con=()) -> tuple[dict, dict]:
    """Graphe d'accumulation : argument a_j attaqué par son doute clampé (1 - p_j, p_j) et, s'il est sapé,
    par un argument épistémique clampé (1, 0) ; HAUT attaqué par NON_HAUT (que chaque argument pour HAUT
    attaque) et par chaque argument pour BAS ; symétriquement pour BAS."""
    inc, cl = {"HAUT": [], "BAS": [], "NON_HAUT": [], "NON_BAS": []}, {}
    for side, ps, cut in (("pro", pro, set(undercut_pro)), ("con", con, set(undercut_con))):
        for j, p in enumerate(ps):
            a = f"{side}{j}"
            cl[f"doute:{a}"] = (1.0 - p, p)
            inc[a] = [(f"r:doute->{a}", f"doute:{a}")]
            if j in cut:
                cl[f"epist:{a}"] = (1.0, 0.0)
                inc[a].append((f"r:epist->{a}", f"epist:{a}"))
            if side == "pro":
                inc["NON_HAUT"].append((f"r:{a}->NON_HAUT", a)); inc["BAS"].append((f"r:{a}->BAS", a))
            else:
                inc["NON_BAS"].append((f"r:{a}->NON_BAS", a)); inc["HAUT"].append((f"r:{a}->HAUT", a))
    inc["HAUT"].append(("r:NON_HAUT->HAUT", "NON_HAUT")); inc["BAS"].append(("r:NON_BAS->BAS", "NON_BAS"))
    return inc, cl


def accrual_closed(c_pos: np.ndarray, c_neg: np.ndarray, kappa: float) -> tuple[np.ndarray, np.ndarray]:
    """Forme close du point fixe CDLFP du graphe d'accumulation avec p_j = 1 - exp(-kappa |c_j|) :
    I_HAUT = (1 - e^{-kappa C+}) e^{-kappa C-}, I_BAS = (1 - e^{-kappa C-}) e^{-kappa C+}, O = 1 - I
    (clamps serrés), score alpha = 1 : s = I^2. C+ / C- : sommes des contributions non sapées."""
    qp, qn = np.exp(-kappa * c_pos), np.exp(-kappa * c_neg)
    return (1 - qp) * qn, (1 - qn) * qp


# --------------------------------------------------------------------------- familles d'arguments
TESTIMONY = ("soi_ridge", "foule_ridge", "theme_ridge",       # v1.2 : arguments ridge de foule (S2), en témoignages
             "soi_shallow", "foule_shallow", "theme_shallow", "soi_eegnet", "foule_eegnet", "theme_eegnet",
             "soi_physio_net", "foule_physio_net", "theme_physio_net", "soi_sync", "foule_sync", "theme_sync",
             "soi_de", "foule_de", "theme_de", "soi_riemann", "foule_riemann", "theme_riemann",
             "foule_video", "theme_video", "decalage_brut")


def is_crowd(name: str) -> bool:
    return name.startswith(("foule", "theme", "decalage"))


def signal_family(facts: pd.DataFrame, cols: list[str], y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                  alpha: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Arguments de signal transparents : ridge sur les faits (train de la cellule) ;
    contribution de la trace j pour l'essai i : beta_j * z_ij. Retourne (contributions, beta)."""
    x = facts[cols].to_numpy(float)
    tr = tr[np.isfinite(y[tr])]
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
    z = (x - mu) / sd
    beta = np.linalg.solve(z[tr].T @ z[tr] + alpha * np.eye(z.shape[1]), z[tr].T @ (y[tr] - y[tr].mean()))
    return z[te] * beta, beta


def rule_family(facts: pd.DataFrame, cols: list[str], y: np.ndarray, people: np.ndarray, tr: np.ndarray,
                te: np.ndarray, certify_undecided: bool = False) -> dict:
    """Règles LPP apprises + point fixe booléen NOESIS par configuration (cache) ; contribution signée
    des règles restées IN (poids v27), statut, et certificat du solveur v6 pour les configurations indécises."""
    kb = learn(facts, cols, y, people, tr)
    app = rule_masks(kb, facts, te)
    weak = facts["n_foule"].to_numpy()[te] < FOULE_MIN
    crowd = np.array([crowd_rule(r) for r in kb["rules"]], bool)
    rows = facts.iloc[te][cols].to_dict("records")
    cache = {}
    contrib, status, level, keys = np.zeros(len(te)), np.empty(len(te), object), np.empty(len(te), object), []
    for k in range(len(te)):
        a = tuple(np.flatnonzero(app[k]))
        sap = tuple(i for i in a if weak[k] and crowd[i])
        key = (a, sap)
        if key not in cache:
            sapped = {kb["rules"][i]["id"] for i in sap}
            verdict = reason(kb, rows[k], sapped)
            lvl = "certain" if verdict["status"] == "SUPPORTED" else "aucun"
            cert = None
            if certify_undecided and verdict["status"] != "SUPPORTED" and a:
                cert = certify(kb, list(a), sapped)
                sk = [c for c, v in cert.items() if v["skeptical"]]
                cr = [c for c, v in cert.items() if v["credulous"]]
                lvl = "certain_PR" if len(sk) == 1 else "possible" if cr else "aucun"
            s = sum((1.0 if t["conclusion"] == "high" else -1.0) * t["quality"]["weight"]
                    for t in verdict["applicable_rules"] if t["state"] == "IN")
            cache[key] = (verdict, s, lvl, cert)
        verdict, s, lvl, _ = cache[key]
        contrib[k], status[k], level[k] = s, verdict["status"], lvl
        keys.append(key)
    return {"kb": kb, "contrib": contrib, "status": status, "level": level, "keys": keys, "cache": cache}


# --------------------------------------------------------------------------- protocole complet
def run(d: pd.DataFrame, testimony: pd.DataFrame, target: str, use_rules: bool = True,
        certify_undecided: bool = False, lam: float = 10.0, signal_alpha: float = 100.0,
        center_signal: bool = False, offset_fixed: float | None = None, exclude: tuple = (), log=print) -> dict:
    """center_signal : traces de signal centrées par (sujet, cellule) (aucune information de niveau du groupe de thèmes) ;
    offset_fixed : le décalage brut sort de la combinaison apprise et s'ajoute avec ce λ fixe, comme dans S2
    (score = probit par (sujet, cellule) du noyau + λ × décalage)."""
    """NOESIS-X sur toutes les cellules (f, g). Familles : signal (transparent), règles (transparent),
    témoignages (modèles de foule du run S2). Poids des familles appris en croisé : cellule (f, g) apprise
    sur les cellules f' != f ET g' != g (aucune note des participants ni des thèmes de la cellule)."""
    from experiments import foule as F
    people = d.participant.astype(str).to_numpy()
    f_, g_ = d.f_.to_numpy(), d.g_.to_numpy()
    y = d[f"y_{target}"].to_numpy(float)
    facts, cols = perceive(d)
    n = len(d)
    S = np.zeros((n, len(cols)))
    R = np.zeros(n)
    rstatus, rlevel = np.empty(n, object), np.empty(n, object)
    kbs = {}
    for f in range(4):
        for g in range(4):
            tr = np.flatnonzero((f_ != f) & (g_ != g))
            te = np.flatnonzero((f_ == f) & (g_ == g))
            S[te], _ = signal_family(facts, cols, y, tr, te, alpha=signal_alpha)
            if use_rules:
                rf = rule_family(facts, cols, y, people, tr, te, certify_undecided)
                R[te], rstatus[te], rlevel[te] = rf["contrib"], rf["status"], rf["level"]
                kbs[(f, g)] = rf["kb"]
            log(f"  [{target}] cellule ({f},{g}) : {len(te)} essais" + (f", {len(rf['kb']['rules'])} règles" if use_rules else ""))
    cell = d.cellule.to_numpy()
    def zcell(v):
        out = np.zeros_like(v, dtype=float)
        for c in np.unique(cell):
            ix = cell == c
            out[ix] = v[ix] / (np.nanstd(v[ix]) + 1e-9)
        return np.nan_to_num(out)
    # Témoignages : probit par (sujet, cellule) comme dans la couche S2, sauf le décalage brut, constant par
    # (sujet, cellule) par construction, qui entre en échelle brute (z dans la cellule) comme dans S2.
    names_t = [m for m in TESTIMONY if f"{m}_{target}" in testimony.columns and m not in exclude
               and not (offset_fixed is not None and m == "decalage_brut")]
    if center_signal:                                     # rang intra-(sujet, cellule) seulement
        key = pd.Series(people).astype(str) + "\x1f" + pd.Series(cell).astype(str)
        S = S - pd.DataFrame(S).groupby(key.values).transform("mean").to_numpy()
    T = (np.column_stack([zcell(testimony[f"{m}_{target}"].to_numpy(float)) if m == "decalage_brut" else
                          np.nan_to_num(F.cell_probit(testimony[f"{m}_{target}"].to_numpy(float), people, cell))
                          for m in names_t]) if names_t else np.zeros((n, 0)))
    s_sum = S.sum(1)
    fam = np.column_stack([zcell(s_sum), zcell(R) if use_rules else np.zeros(n), T])
    names = ["signal", "regles"] + names_t
    W = np.zeros((16, fam.shape[1]))
    for f in range(4):
        for g in range(4):
            fit = (f_ != f) & (g_ != g) & np.isfinite(y)
            W[f * 4 + g] = F.nonneg_weights(fam[fit], y[fit], lam=lam)
    w = W[cell]                                            # poids de la cellule de chaque essai
    sd_s = np.array([s_sum[cell == c].std() + 1e-9 for c in range(16)])[cell]
    sd_r = np.array([R[cell == c].std() + 1e-9 for c in range(16)])[cell]
    contrib_signal = S * (w[:, :1] / sd_s[:, None])        # traces de signal, en unités de score
    contrib_rules = R * w[:, 1] / sd_r if use_rules else np.zeros(n)
    contrib_test = T * w[:, 2:]
    allc = np.column_stack([contrib_signal, contrib_rules, contrib_test])
    crowd_mask = np.array([c.startswith(("foule__", "theme__")) for c in cols] + [False] + [is_crowd(m) for m in names_t])
    weak = facts["n_foule"].to_numpy() < FOULE_MIN
    alive = np.where(weak[:, None] & crowd_mask[None, :], 0.0, allc)      # sapes épistémiques
    c_pos, c_neg = np.clip(alive, 0, None).sum(1), np.clip(-alive, 0, None).sum(1)
    kappa = np.zeros(n)
    for c in range(16):
        ix = cell == c
        kappa[ix] = 1.0 / (np.median(c_pos[ix] + c_neg[ix]) + 1e-9)    # échelle sans label (transductive)
    i_h, i_l = accrual_closed(c_pos, c_neg, kappa)
    margin = c_pos - c_neg                    # limite de faible évidence de CDLFP : I_haut − I_bas → κ (C+ − C−)
    core = margin
    if offset_fixed is not None:
        off = np.nan_to_num(testimony[f"decalage_brut_{target}"].to_numpy(float)) \
            if f"decalage_brut_{target}" in testimony.columns else np.zeros(n)
        margin = np.nan_to_num(F.cell_probit(core, people, cell)) + offset_fixed * off
    n_tr = len(cols) + 1
    m_tr, m_te = alive[:, :n_tr].sum(1), alive[:, n_tr:].sum(1)
    agree = (np.sign(m_tr) == np.sign(m_te)) & (m_tr != 0) & (m_te != 0)
    decision = np.where(~agree, "ABSTAIN", np.where(margin > 0, "high", "low"))
    transparent = np.abs(allc[:, :n_tr]).sum(1) / (np.abs(allc).sum(1) + 1e-12)
    return {"score": margin, "core": core, "cdlfp": i_h ** 2 - i_l ** 2, "linear": margin, "i_high": i_h, "i_low": i_l,
            "decision": decision, "margin_transparent": m_tr, "margin_testimony": m_te,
            "contrib": allc, "names": cols + ["regles"] + names_t, "testimony_names": names_t,
            "weights": W, "family_names": names,
            "transparent_share": transparent, "rule_status": rstatus, "rule_level": rlevel, "kbs": kbs,
            "kappa": kappa, "y": y, "people": people, "cell": cell, "facts": facts}


# --------------------------------------------------------------------------- explication en français
_BANDS = {"delta": "delta", "theta": "thêta", "alpha": "alpha", "beta": "bêta", "gamma": "gamma"}
_REGIONS = {"frontal": "frontal", "central": "central", "posterior": "postérieur", "temporal": "temporal",
            "relative": "relatif"}
_PHYSIO = {"ecg_bpm": "fréquence cardiaque", "ecg_rr_variability": "variabilité RR", "ecg_rmssd": "RMSSD cardiaque",
           "gsr_median_us": "conductance cutanée (niveau)", "gsr_std_us": "conductance cutanée (variabilité)",
           "gsr_slope_us_s": "conductance cutanée (pente)", "gsr_phasic_us_s": "conductance cutanée phasique",
           "resp_std": "amplitude respiratoire", "resp_slow_power": "respiration lente",
           "eeg_alpha_asymmetry": "asymétrie alpha frontale", "eeg_alpha_asymmetry_pairs": "asymétrie alpha (paires)",
           "eeg_theta_beta_frontal": "rapport thêta/bêta frontal", "eeg_beta_alpha_posterior": "rapport bêta/alpha postérieur"}
_MODELS = {"shallow": "ShallowConvNet", "eegnet": "EEGNet", "physio_net": "CNN physio", "sync": "synchronie",
           "de": "entropie différentielle", "riemann": "géométrie riemannienne", "video": "modèle vidéo",
           "ridge": "ridge sur les 47 traces"}
_POLES = {"valence": ("agréable", "désagréable"), "arousal": ("activation forte", "calme")}


def describe(name: str) -> str:
    """Nom lisible d'un argument : trace de signal (source : mesure) ou témoignage (modèle, source)."""
    if "__" in name:
        src, feat = name.split("__", 1)
        late = feat.endswith("_late")
        base = feat[:-5] if late else feat
        if base in _PHYSIO:
            label = _PHYSIO[base]
        elif base.startswith("eeg_"):
            parts = base.split("_")
            label = f"EEG {_BANDS.get(parts[1], parts[1])} {_REGIONS.get(parts[2], parts[2])}" if len(parts) == 3 else base
        else:
            label = base
        return f"{SOURCES.get(src, src)} : {label}{' (fin d’extrait)' if late else ''}"
    if name == "regles":
        return "règles LPP restées IN"
    if name == "decalage_brut":
        return "témoignage : décalage en échelle brute (foule)"
    src, model = name.split("_", 1)
    return f"témoignage : {_MODELS.get(model, model)} ({SOURCES.get(src, src)})"


def explain_trial(res: dict, facts: pd.DataFrame, i: int, target: str, k: int = 4) -> str:
    """Explication d'un essai : décision CDLFP, arguments pour et contre (contributions), sapes, règles."""
    names, c = res["names"], res["contrib"][i]
    hi, lo = _POLES[target]
    dec = {"high": hi.upper(), "low": lo.upper(), "ABSTAIN": "ABSTENTION (conflit ou preuves faibles)"}[res["decision"][i]]
    out = [f"Décision : {dec} — CDLFP : I_haut = {res['i_high'][i]:.2f}, I_bas = {res['i_low'][i]:.2f}"]
    for sign, title in ((1, f"Pour « {hi} »"), (-1, f"Pour « {lo} »")):
        ix = [j for j in np.argsort(-sign * c) if sign * c[j] > 0][:k]
        if ix:
            out.append(f"  {title} :")
            for j in ix:
                z = facts[names[j]].iloc[i] if names[j] in facts.columns else None
                zs = f" (z = {z:+.2f})" if z is not None else ""
                out.append(f"    {'+' if sign > 0 else '−'} {describe(names[j])}{zs} : {abs(c[j]):.3f}")
    n_f = facts["n_foule"].iloc[i]
    out.append(f"  Sapes : {'foule insuffisante (' + str(int(n_f)) + ' spectateurs) → arguments de foule retirés' if n_f < FOULE_MIN else 'aucune (foule de ' + str(int(n_f)) + ' spectateurs)'}")
    out.append(f"  Règles LPP : statut {res['rule_status'][i]}, certificat {res['rule_level'][i]}")
    return "\n".join(out)


# --------------------------------------------------------------------------- export LPP (syntaxe Gorgias)
def export_gorgias(kb: dict, target: str) -> str:
    """Théorie apprise d'une cellule écrite comme programme logique avec préférences (Gorgias, Kakas &
    Moraitis) : règles objets, priorités (prefer), complémentarité haut/bas, et condition épistémique
    foule_fiable exigée par toute règle qui lit la foule (sape quand moins de FOULE_MIN spectateurs)."""
    hi, lo = f"{target}_haute", f"{target}_basse"
    atom = lambda s: s.replace("__", "_").replace("-", "_").lower()
    lines = [f"% NOESIS-X — théorie apprise ({target}) : {len(kb['rules'])} règles, {len(kb['priorities'])} priorités",
             "% val(Trace, Valeur) : fait de perception (z robuste) ; n_foule(N) : spectateurs de la vidéo.",
             ":- dynamic val/2, n_foule/1.", "",
             f"foule_fiable :- n_foule(N), N >= {FOULE_MIN}.", ""]
    for r in kb["rules"]:
        body = []
        for k, c in enumerate(r["conditions"], 1):
            op = ">" if c["op"] == "gt" else "=<"
            body.append(f"val({atom(c['field'])}, V{k}), V{k} {op} {c['value']:.4f}")
        if crowd_rule(r):
            body.append("foule_fiable")
        q = r["quality"]
        lines.append(f"% support {q['support']}, précision {q['empirical_precision']:.3f}, poids v27 {q['weight']:.3f}")
        lines.append(f"rule({atom(r['id'])}, {hi if r['conclusion'] == 'high' else lo}, []) :- {', '.join(body)}.")
    if kb["priorities"]:
        lines.append("")
        for p in kb["priorities"]:
            lines.append(f"rule({atom(p['id'])}, prefer({atom(p['stronger'])}, {atom(p['weaker'])}), []).")
    lines += ["", f"complement({hi}, {lo}).", f"complement({lo}, {hi})."]
    return "\n".join(lines)


def trace_record(res: dict, facts: pd.DataFrame, i: int, k: int = 4) -> dict:
    """Trace compacte d'un essai pour l'export : décision, états CDLFP, arguments principaux pour et contre."""
    names, c = res["names"], res["contrib"][i]
    top = lambda sign: [{"argument": describe(names[j]), "contribution": round(float(c[j]), 4),
                         **({"z": round(float(facts[names[j]].iloc[i]), 3)} if names[j] in facts.columns else {})}
                        for j in [j for j in np.argsort(-sign * c) if sign * c[j] > 0][:k]]
    return {"decision": str(res["decision"][i]), "marge": round(float(res["score"][i]), 4),
            "I_haut": round(float(res["i_high"][i]), 4), "I_bas": round(float(res["i_low"][i]), 4),
            "pour_haut": top(1), "pour_bas": top(-1), "n_foule": int(facts["n_foule"].iloc[i]),
            "regles": None if res["rule_status"][i] is None else str(res["rule_status"][i])}


def diagnostics(res: dict, idx: np.ndarray, rng: np.random.Generator | None = None) -> dict:
    """Décisions par accord (contre la plus grande marge à couverture égale) et fidélité (top-3 contre 3 au hasard)."""
    rng = rng or np.random.default_rng(L.SEED)
    y, C, kap = res["y"][idx], res["contrib"][idx], res["kappa"][idx]
    dec, lin = res["decision"][idx], res["score"][idx]
    ok = np.isfinite(y)
    cov = (dec != "ABSTAIN") & ok
    k = int(cov.sum())
    top = np.argsort(-np.abs(np.where(ok, lin, 0)))[:k]
    acc_a = float(np.mean((dec[cov] == "high") == (y[cov] == 1))) if k else None
    acc_m = float(np.mean((lin[top] > 0) == (y[top] == 1))) if k else None
    def sc_of(M):
        return np.clip(M, 0, None).sum(1) - np.clip(-M, 0, None).sum(1)     # marge (score v1.1)
    base = np.abs(sc_of(C))
    Mt = C.copy(); np.put_along_axis(Mt, np.argsort(-np.abs(C), 1)[:, :3], 0.0, 1)
    Mr = C.copy()
    for r in range(len(Mr)):
        nz = np.flatnonzero(Mr[r])
        if len(nz):
            Mr[r, rng.choice(nz, min(3, len(nz)), replace=False)] = 0.0
    return {"couverture_accord": round(float(cov.mean()), 4), "precision_accord": acc_a,
            "precision_marge_meme_couverture": acc_m,
            "fidelite_baisse_top3": round(float(np.mean(base - np.abs(sc_of(Mt)))), 5),
            "fidelite_baisse_hasard3": round(float(np.mean(base - np.abs(sc_of(Mr)))), 5)}
