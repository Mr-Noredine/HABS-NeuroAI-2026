"""Tests bloquants de NOESIS-AI v2 sur HABS : mathématiques (cohérence, monotonie, gradients sans division, rayon
spectral) et anti-fuite (identifiants et invariance aux notes tenues à part)."""
import re
import unittest

import numpy as np
import pandas as pd
import importlib.util

HAS_TORCH = importlib.util.find_spec("torch") is not None   # CI GitHub sans PyTorch : tests sautés
if HAS_TORCH:
    import torch as t

from experiments import foule as F
from experiments import legacy as L
from experiments import noesis_x as X
if HAS_TORCH:
    from experiments import noesis_ai_habs as A


def synthetic(n_people=24, n_themes=8, seed=0):
    rng = np.random.default_rng(seed)
    videos = [f"theme{k}_{j}.mp4" for k in range(n_themes) for j in (1, 2, 3)]
    mu = {v: rng.normal() for v in videos}
    rows = []
    for p in range(n_people):
        for v in videos:
            r = {c: float(rng.normal()) for c in L.NN_FEATURES}
            for c in list(L.NN_FEATURES)[:6] + ["gsr_phasic_us_s", "ecg_bpm"]:
                r[c] += .6 * mu[v]
            val = float(np.clip(5 + 2 * mu[v] + rng.normal(0, .7), 1, 9))
            rows.append({"participant": f"P{p + 100:03d}", "recording": f"P{p + 100:03d}_day-1", "video": v,
                         **r, "rating_valence": val if val != 5 else 5.01, "rating_arousal": 10 - val if val != 5 else 4.99})
    d = pd.DataFrame(rows)
    d["theme"] = d.video.str.replace(r"_\d+\.mp4$", "", regex=True)
    for tg in ("valence", "arousal"):                      # sans A : utilisable sans PyTorch (tests de foule)
        r = d[f"rating_{tg}"].to_numpy(float)
        d[f"y_{tg}"] = (r > L.VALENCE_MIDPOINT).astype(float)
    return d, {v: v.rsplit("_", 1)[0] for v in videos}


class Float64:
    """Double précision le temps des tests de ce module seulement (comme main/run du module)."""
    @classmethod
    def setUpClass(cls):
        cls._dtype = t.get_default_dtype()
        t.set_default_dtype(t.float64)

    @classmethod
    def tearDownClass(cls):
        t.set_default_dtype(cls._dtype)


@unittest.skipUnless(HAS_TORCH, "PyTorch absent")
class MathTests(Float64, unittest.TestCase):
    def setUp(self):
        g = t.Generator().manual_seed(0)
        self.p = t.rand((64, 5), generator=g)
        self.nov = t.rand((64, 5), generator=g)
        self.r = t.randn(5, generator=g)
        self.k = t.randn((2, 2), generator=g)

    def test_coherence_everywhere(self):
        o = A.noesis_forward(self.p, self.nov, self.r, self.k)
        self.assertTrue(bool(((o["I_b"] + o["O_b"]) <= 1 + 1e-12).all()))
        self.assertTrue(bool(((o["I"] + o["O"]) <= 1 + 1e-12).all()))
        self.assertTrue(bool(((o["I_p"] + o["O_p"]) <= 1 + 1e-12).all()))
        self.assertTrue(bool((o["U_p"] >= -1e-12).all()))
        self.assertTrue(t.allclose(o["V"] + o["D"] + o["I"] + o["O"], t.ones(64)))      # partition des quatre états

    def test_u_p_increases_with_dissonance(self):
        """U_p = 1 - (1 - d)(I + O) : dU_p/dd = I + O >= 0."""
        i, o = t.rand(200, dtype=t.float64), t.rand(200, dtype=t.float64)
        tot = (i + o) / 2
        d = t.rand(200, dtype=t.float64, requires_grad=True)
        u = 1 - (1 - d) * tot
        g, = t.autograd.grad(u.sum(), d)
        self.assertTrue(bool((g >= 0).all()))
        o2 = A.noesis_forward(self.p, None, self.r, self.k)
        self.assertTrue(t.allclose(o2["U_p"], 1 - (1 - o2["D"]) * (o2["I"] + o2["O"])))

    def test_analytic_gradients_without_division(self):
        p = self.p[:6].clone().requires_grad_(True)
        r = self.r.clone().requires_grad_(True)
        k = self.k.clone().requires_grad_(True)
        f = lambda p_, r_, k_: A.noesis_forward(p_, None, r_, k_)["s"]
        self.assertTrue(t.autograd.gradcheck(f, (p, r, k), eps=1e-6, atol=1e-7))
        x = t.tensor([[0.0, .3], [.5, .0], [.2, .7]], requires_grad=True)          # facteurs nuls : pas de division
        self.assertTrue(t.autograd.gradcheck(A.Product.apply, (x,), eps=1e-6, atol=1e-7))

    def test_transport_is_conservative_and_contractive(self):
        k = A.sinkhorn(self.k)
        self.assertTrue(t.allclose(k.sum(1), t.ones(2), atol=1e-9))
        self.assertTrue(t.allclose(k.sum(0), t.ones(2), atol=1e-6))
        self.assertLess(A.relay_spectral_radius(self.k), 1.0)


@unittest.skipUnless(HAS_TORCH, "PyTorch absent")
class LeakTests(Float64, unittest.TestCase):
    def test_ids_and_held_ratings_never_reach_test_cell(self):
        d, theme_of = synthetic()
        ctx = A.Context(d, theme_of)
        rng = np.random.default_rng(0)
        part = A.run_partition(ctx, 0, "valence", True, rng, log=lambda s: None)
        people, themes = ctx.people, part["themes"]
        for u in part["used"]:
            self.assertFalse(set(people[u["rows"]]) & set(people[u["test"]]), u["objet"])
            self.assertFalse(set(themes[u["rows"]]) & set(themes[u["test"]]), u["objet"])
        # invariance : notes des participants de test (tous thèmes) et des non-fit (es, comb) sur le groupe tenu à part
        f, g = 0, 0
        s = ctx.roles[f]
        held = part["tg"] == g
        idx = np.concatenate([s["test"], s["es"][held[s["es"]]], s["comb"][held[s["comb"]]]])
        d2 = d.copy()
        perm = rng.permutation(len(idx))
        for c in ("rating_valence", "y_valence"):
            d2.loc[d2.index[idx], c] = d.loc[d.index[idx], c].to_numpy()[perm]
        ctx2 = A.Context(d2, theme_of)
        part2 = A.run_partition(ctx2, 0, "valence", True, np.random.default_rng(0), log=lambda s: None)
        te = part["cells"][(f, g)]["test"]
        for m in A.MODELS:
            np.testing.assert_allclose(part["scores"][m][te], part2["scores"][m][te], rtol=0, atol=1e-10, err_msg=m)


def permuted(d: pd.DataFrame, idx: np.ndarray, seed: int, target: str = "valence") -> pd.DataFrame:
    """Copie de d où les notes (brute et binaire) des lignes idx sont permutées entre elles."""
    d2 = d.copy()
    perm = np.random.default_rng(seed).permutation(len(idx))
    for c in (f"rating_{target}", f"y_{target}"):
        d2.loc[d2.index[idx], c] = d.loc[d.index[idx], c].to_numpy()[perm]
    return d2


def quiet(_):
    return None


@unittest.skipUnless(HAS_TORCH, "PyTorch absent")
class FullProtocolLeakTests(Float64, unittest.TestCase):
    """Protocole COMPLET (4 plis, comme sur le GPU), grille C réduite pour la vitesse. Cellule sondée : pli 0 (ses
    participants de test sont fit/es/comb des trois plis suivants), groupe de thèmes 1."""
    F_, G_ = 0, 1

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._grid = A.C_GRID
        A.C_GRID = (1e-3, 1e-2)
        cls.d, cls.theme_of = synthetic()
        cls.ctx = A.Context(cls.d, cls.theme_of)
        cls.part = cls._partition(cls.d)
        cls.te = cls.part["cells"][(cls.F_, cls.G_)]["test"]

    @classmethod
    def tearDownClass(cls):
        A.C_GRID = cls._grid
        super().tearDownClass()

    @classmethod
    def _partition(cls, d, quick=False, strict=None):
        return A.run_partition(A.Context(d, cls.theme_of), 0, "valence", quick, np.random.default_rng(0), quiet, strict)

    def assert_cell_unchanged(self, part2, what):
        for m in A.MODELS:
            np.testing.assert_allclose(self.part["scores"][m][self.te], part2["scores"][m][self.te], rtol=0, atol=1e-10,
                                       err_msg=f"{what} : {m}")

    def test_arguments_stored_per_fold(self):
        """Leçon 1 : un essai « comb » d'un pli est « test » d'un autre. Les arguments rendus (P, NOV) d'un essai de test
        sont ceux de SA cellule, et le certificat (expérience 4) reprend la décision notée. Avant le correctif, les
        plis suivants écrasaient P : 216 essais de test sur 576 portaient les arguments d'un autre pli."""
        ctx, part = self.ctx, self.part
        self.assertTrue((part["cell"] >= 0).all())
        for (f, g), ob in part["cells"].items():
            te = ob["test"]
            Pr = np.column_stack([A.predict_logit(ob["banks"][b][0], ctx.Xb[b], te) for b in ob["names"]])
            Nr = np.column_stack([A.novelty((ctx.Xb[b][te] - ob["banks"][b][0][0]) / ob["banks"][b][0][1],
                                            ob["banks"][b][1]) for b in ob["names"]])
            np.testing.assert_allclose(part["P"][te], Pr, rtol=0, atol=1e-12, err_msg=str((f, g)))
            np.testing.assert_allclose(part["NOV"][te], Nr, rtol=0, atol=1e-12, err_msg=str((f, g)))
            for i in te[:3]:
                cert = A.certificate(ob, part["P"][i], part["NOV"][i], np.ones(len(ob["names"])), ctx.y["valence"][i])
                self.assertEqual(cert["decision"] == "haut", bool(part["scores"]["noesis"][i] > .5), (f, g, i))

    def test_held_ratings_of_test_and_other_people_all_folds(self):
        """Leçons 1-2, protocole complet : notes des participants de test du pli 0 (tous thèmes ; ils entraînent les
        plis 1-3) et notes des AUTRES personnes non-fit (es, comb) sur les vidéos tenues à part : la cellule ne bouge pas."""
        s = self.ctx.roles[self.F_]
        held = self.part["tg"] == self.G_
        idx = np.concatenate([s["test"], s["es"][held[s["es"]]], s["comb"][held[s["comb"]]]])
        d2 = permuted(self.d, idx, 1)
        self.assertTrue((d2.y_valence != self.d.y_valence).any())
        self.assert_cell_unchanged(self._partition(d2), "test + es/comb")

    def test_second_order_fit_ratings_on_held_videos(self):
        """Leçon 3 : les notes des participants « fit » sur les vidéos tenues à part entraînent les encodeurs des cellules
        (0, h ≠ g). En mode strict (défaut), ces notes n'atteignent plus la fusion de la cellule (0, g) : invariance."""
        s = self.ctx.roles[self.F_]
        held = self.part["tg"] == self.G_
        idx = s["fit"][held[s["fit"]]]
        d2 = permuted(self.d, idx, 2)
        self.assertTrue((d2.y_valence != self.d.y_valence).any())
        self.assertTrue(self.part["strict"])
        self.assert_cell_unchanged(self._partition(d2), "fit sur le groupe tenu à part")

    def test_second_order_probe_sees_foule_protocol(self):
        """Puissance de la sonde : au protocole de foule.py (non strict), la même permutation bouge les scores fusionnés
        de la cellule ; les encodeurs (ridge47, ridge141) restent identiques ; la provenance est comptée en violation."""
        base = self._partition(self.d, quick=True, strict=False)
        s, held = self.ctx.roles[0], base["tg"] == self.G_
        idx = s["fit"][held[s["fit"]]]
        other = self._partition(permuted(self.d, idx, 2), quick=True, strict=False)
        te = base["cells"][(0, self.G_)]["test"]
        for m in ("ridge47", "ridge141"):
            np.testing.assert_allclose(base["scores"][m][te], other["scores"][m][te], rtol=0, atol=1e-10, err_msg=m)
        moved = max(float(np.max(np.abs(base["scores"][m][te] - other["scores"][m][te]))) for m in ("noesis", "ensemble"))
        self.assertGreater(moved, 1e-6)
        themes = base["themes"]
        bad = [u["objet"] for u in base["used"] if set(themes[u["rows"]]) & set(themes[u["test"]])]
        self.assertTrue(bad and all(o.startswith("encodeurs_cellule_") for o in bad), bad)

    def test_ids_with_pair_encoders(self):
        """Identifiants : aucun objet appris (y compris les encodeurs paires du second ordre) ne partage un participant ou
        un thème avec le test de sa cellule."""
        people, themes = self.ctx.people, self.part["themes"]
        objs = {u["objet"].rsplit("_", 2)[0] if u["objet"].startswith("encodeurs_paire") else u["objet"]
                for u in self.part["used"]}
        self.assertIn("encodeurs_paire", objs)
        for u in self.part["used"]:
            self.assertFalse(set(people[u["rows"]]) & set(people[u["test"]]), u["objet"])
            self.assertFalse(set(themes[u["rows"]]) & set(themes[u["test"]]), u["objet"])

    def test_isolation_flags_kept_per_session(self):
        """Expérience 2 : un participant est testé dans quatre cellules. Une GSR plate sur le seul groupe 0 doit rester
        visible (session (p, 0, 0)) ; avant le correctif, la dernière cellule écrasait le drapeau du participant."""
        part, ctx = self.part, self.ctx
        te0 = part["cells"][(0, 0)]["test"]
        p = ctx.people[te0[0]]
        raw = {b: v.copy() for b, v in ctx.raw.items()}
        rows = te0[ctx.people[te0] == p]
        raw["PEAU_RESP"][rows] = 1.0
        _, _, flags = A.rescore(ctx, part, ctx.y["valence"], ctx.Xb, ctx.Xbody, ctx.Xall, raw, isolate=True)
        sessions = {(q, f, g) for (f, g), ob in part["cells"].items() for q in np.unique(ctx.people[ob["test"]])}
        self.assertEqual(set(flags), sessions)
        self.assertIn(2, flags[(p, 0, 0)])
        self.assertTrue(all(2 not in flags[(p, 0, g)] for g in (1, 2, 3)))


@unittest.skipUnless(HAS_TORCH, "PyTorch absent")
class MetricTests(Float64, unittest.TestCase):
    def test_certificate_abstention_is_not_a_flip(self):
        """Retirer toutes les banques donne s = 0,5 (abstention) : ce n'est pas une bascule de « haut » vers « bas »."""
        ob = {"names": ["EEG", "COEUR"], "fusion": (t.tensor([2.0, 2.0]), 5 * t.eye(2))}
        cert = A.certificate(ob, np.array([.9, .9]), np.zeros(2), np.ones(2), 1.0)
        self.assertEqual(cert["decision"], "haut")
        self.assertIsNone(cert["sous_ensemble_basculant"])
        self.assertEqual(cert["sous_ensemble_suffisant"], ["EEG"])
        cert = A.certificate(ob, np.array([.9, .2]), np.zeros(2), np.ones(2), 1.0)      # vraie bascule : EEG
        self.assertEqual(cert["sous_ensemble_basculant"], ["EEG"])

    def test_isolation_threshold_matches_session_size(self):
        """Seuil nul calibré sur des sessions de la taille testée : sur des sessions propres d'un seul groupe de thèmes,
        le taux de fausses alertes reste proche du 1 % nominal (bien plus haut si l'on rééchantillonne 3 fois plus)."""
        rng = np.random.default_rng(0)
        n_people, n_rows = 60, 16
        P = np.clip(.5 + rng.normal(0, .12, (n_people * 3 * n_rows, 5)), .01, .99)
        people = np.repeat(np.arange(n_people), 3 * n_rows)
        thr = A.isolation_threshold(P, people, np.random.default_rng(1), 400, n_rows)
        test = np.clip(.5 + rng.normal(0, .12, (400, n_rows, 5)), .01, .99)
        alarms = np.mean([A.isolation_statistic(x)[0] > thr for x in test])
        self.assertLess(alarms, .05)
        thr_long = A.isolation_threshold(P, people, np.random.default_rng(1), 400)
        self.assertGreater(np.mean([A.isolation_statistic(x)[0] > thr_long for x in test]), alarms)

    def test_missing_sensor_is_a_dead_bank(self):
        """Capteur absent (traces toutes NaN) = banque morte, comme une trace plate. Avant : np.nanstd rendait NaN
        (avertissements « Degrees of freedom <= 0 » du job GPU) et NaN < 1e-9 étant faux, la banque restait vivante."""
        import warnings
        rng = np.random.default_rng(0)
        raw, rows = {"PEAU_RESP": rng.normal(size=(10, 12))}, np.arange(10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(A.dead_banks(raw, rows, ["PEAU_RESP"]), [])
            raw["PEAU_RESP"][:, :8] = np.nan                 # GSR absente (8 traces), respiration présente (4)
            self.assertEqual(A.dead_banks(raw, rows, ["PEAU_RESP"]), [0])
            raw["PEAU_RESP"][:, :8] = 1.0                    # GSR plate (plancher 1 µS)
            self.assertEqual(A.dead_banks(raw, rows, ["PEAU_RESP"]), [0])
            raw["PEAU_RESP"][::2, :8] = np.nan               # trous partiels : la variation reste mesurée
            raw["PEAU_RESP"][1::2, :8] = rng.normal(size=(5, 8))
            self.assertEqual(A.dead_banks(raw, rows, ["PEAU_RESP"]), [])

    def test_missing_traces_keep_thresholds_finite(self):
        """Avertissements NaN du job GPU : un participant sans GSR et une trace EEG absente chez un autre ne rendent aucun
        seuil (isolation, booléen) ni score NaN ; la banque PEAU_RESP du participant sans GSR est isolée."""
        d, theme_of = synthetic()
        gsr = [c for c in L.NN_FEATURES if c.startswith("gsr_")]
        p0, p1 = "P100", "P101"
        d.loc[d.participant == p0, gsr] = np.nan
        d.loc[d.participant == p1, L.NN_FEATURES[0]] = np.nan
        ctx = A.Context(d, theme_of)
        part = A.run_partition(ctx, 0, "valence", True, np.random.default_rng(0), quiet)
        for ob in part["cells"].values():
            self.assertTrue(np.isfinite(ob["thr"]) and np.isfinite(ob["crisp"]))
        te = np.flatnonzero(part["cell"] >= 0)
        for m in A.MODELS:
            self.assertTrue(np.isfinite(part["scores"][m][te]).all(), m)
        _, _, flags = A.rescore(ctx, part, ctx.y["valence"], ctx.Xb, ctx.Xbody, ctx.Xall, ctx.raw, isolate=True)
        mine = [v for k, v in flags.items() if k[0] == p0]
        if mine:                                            # p0 est testé au pli 0
            self.assertTrue(all(2 in v for v in mine))

    def test_experiments_quick_end_to_end(self):
        """Bout en bout (passe rapide) : aucune violation d'identifiants (provenance du second ordre comprise), AUC de
        chaque banque seule et écart fusion - meilleure banque (leçon 6), drapeaux d'isolation par session."""
        import tempfile
        from pathlib import Path
        d, theme_of = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            res = A.experiments(A.Context(d, theme_of), {}, True, Path(tmp), quiet)
        self.assertEqual(res["fuites"]["violations"], 0)
        self.assertGreater(res["fuites"]["verifications"], 0)
        blk = res["exp1"]["tirage0_valence"]
        self.assertIn(blk["meilleure_banque"], {f"banque_{b}" for b in ("EEG", "COEUR", "PEAU_RESP", "FOULE_VIDEO",
                                                                         "FOULE_THEME")})
        self.assertIn("noesis_contre_meilleure_banque", blk)
        self.assertEqual(set(blk["intra_cellule"]), set(A.MODELS))
        row = res["exp2"]["valence"]["propre_0.0_isolation"]
        self.assertTrue(0 <= row["fausses_alertes"] <= 1)
        self.assertTrue(res["protocole"]["second_ordre_strict"])


class CrowdTests(unittest.TestCase):
    """Leçons 4-5, sans PyTorch : traces de foule « laisse-soi-dehors », sans aucune note ; thème = racine du fichier."""
    def test_crowd_is_leave_self_out_and_label_free(self):
        d, _ = synthetic(n_people=10, n_themes=4)
        facts, cols = X.perceive(d)
        people, vid, theme = d.participant.to_numpy(), d.video.to_numpy(), d.theme.to_numpy()
        z = X.robust_z(d[X.FEATURES].to_numpy(float), people)
        for i in (0, 37, len(d) - 1):
            other_v = (vid == vid[i]) & (people != people[i])
            other_t = (theme == theme[i]) & (people != people[i])
            np.testing.assert_allclose(facts.loc[i, [f"foule__{c}" for c in X.FEATURES]], z[other_v].mean(0), atol=1e-12)
            np.testing.assert_allclose(facts.loc[i, [f"theme__{c}" for c in X.FEATURES]], z[other_t].mean(0), atol=1e-12)
        crowd = [c for c in cols if c.startswith(("foule__", "theme__"))]
        mine = people == people[0]
        d2 = d.copy()
        d2.loc[mine, X.FEATURES] = np.random.default_rng(1).normal(0, 9, (mine.sum(), len(X.FEATURES)))
        for c in ("rating_valence", "rating_arousal", "y_valence", "y_arousal"):
            d2[c] = np.random.default_rng(2).permutation(d2[c].to_numpy())
        f2, _ = X.perceive(d2)
        np.testing.assert_allclose(f2.loc[mine, crowd], facts.loc[mine, crowd], atol=1e-12)     # soi exclu de sa foule
        self.assertFalse(np.allclose(f2.loc[~mine, crowd], facts.loc[~mine, crowd]))
        d3 = d.copy()
        for c in ("rating_valence", "rating_arousal", "y_valence", "y_arousal"):
            d3[c] = np.random.default_rng(3).permutation(d3[c].to_numpy())
        pd.testing.assert_frame_equal(X.perceive(d3)[0], facts)                                    # aucune note lue
        self.assertFalse([c for c in cols if re.search(r"rating|label|y_(valence|arousal)", c)])

    @unittest.skipUnless(HAS_TORCH, "PyTorch absent")
    def test_theme_from_file_root_when_video_theme_masked(self):
        import tempfile
        from pathlib import Path
        d, _ = synthetic(n_people=3, n_themes=2)
        with tempfile.TemporaryDirectory() as tmp:
            table, labels = Path(tmp) / "t.tsv", Path(tmp) / "l.csv"
            d.drop(columns=["theme"]).to_csv(table, sep="\t", index=False)
            pd.DataFrame({"participant_id": d.participant, "day": 1, "video": d.video, "video_presentation_order": 1,
                          "video_theme": "TESTSUBJECT"}).to_csv(labels, index=False)
            d2, theme_of = A.load_table(table, labels)
        self.assertEqual(sorted(set(d2.theme)), ["theme0", "theme1"])
        self.assertNotIn("TESTSUBJECT", set(theme_of.values()))


if __name__ == "__main__":
    unittest.main()
