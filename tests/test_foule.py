"""Étape F (foule physiologique) : contrats sur données synthétiques, sans réseau ni GPU."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import foule as F
from experiments import legacy as L

SAFE = {"eeg_bad_channel_fraction": 0.0, "eeg_flat_channel_fraction": 0.0, "ecg_bpm": 70.0,
        "gsr_std_us": .1, "gsr_median_us": 2.0, "resp_std": 1.0}


def synthetic(n_people=30, n_themes=12, seed=0, tensors=False):
    """La note suit la vidéo ; chaque corps en porte une trace faible et bruitée."""
    rng = np.random.default_rng(seed)
    videos = [f"theme{k}_{j}.mp4" for k in range(n_themes) for j in (1, 2, 3)]
    mu = {v: rng.normal() for v in videos}
    signal = [c for c in L.NN_FEATURES if c not in SAFE][:6]
    rows, tens, order = [], [], {}
    for p in range(n_people):
        pid = f"P{p + 100:03d}"
        for k, v in enumerate(rng.permutation(videos)):
            feats = {c: float(rng.normal()) for c in L.TABLE_FEATURES}
            feats.update(SAFE)
            for c in signal:
                feats[c] += .5 * mu[v]
            val = float(np.clip(5 + 2 * mu[v] + rng.normal(0, .7), 1, 9))
            aro = float(np.clip(5 - 1.5 * mu[v] + rng.normal(0, .7), 1, 9))
            rows.append({"participant": pid, "recording": f"{pid}_day-2_task-emotion-video_multimodal",
                         "marker": 10000 + k, "video": v, "label": "high" if val > 5 else "low",
                         "rating_valence": val if val != 5 else 5.01, "rating_arousal": aro if aro != 5 else 5.01,
                         **feats})
            order[(pid, 2, v)] = float(k + 1)
            if tensors:
                eeg = rng.normal(0, 1, (4, L.NEURAL_FS * L.NEURAL_SECONDS)).astype(np.float32)
                eeg[0] += .5 * mu[v] * np.sin(np.linspace(0, 60, eeg.shape[1]))
                tens.append({"names": ("C3", "C4", "Pz", "Oz"), "eeg": eeg.astype(np.float16),
                             "physio": rng.normal(0, 1, (4, L.PHYSIO_FS * L.NEURAL_SECONDS)).astype(np.float32)})
    theme = {v: v.rsplit("_", 1)[0] for v in videos}
    return rows, (tens if tensors else None), theme, order


class FouleTests(unittest.TestCase):
    def setUp(self):
        self._splits = F.THEME_SPLITS
        F.THEME_SPLITS = 1
        self._x = F.F2["noesis_x"]
        F.F2["noesis_x"] = False                 # couche X testée à part (test_noesis_x_layer_written)

    def tearDown(self):
        F.THEME_SPLITS = self._splits
        F.F2["noesis_x"] = self._x

    def test_noesis_x_layer_written(self):
        """Étape X : scores, critère, explications et théories Gorgias écrits ; poids des familles >= 0."""
        rows, _, theme, order = synthetic(n_people=24, n_themes=8)
        F.F2["noesis_x"] = True
        with tempfile.TemporaryDirectory() as tmp:
            res = F.foule_experiment(rows, None, theme, order, Path(tmp), 1e18)
            for t in F.TARGETS:
                blk = res["tirages"]["0"][t]["noesis_x"]
                self.assertNotIn("status", blk, blk)
                self.assertGreater(blk["modeles"]["noesis_x"]["auc"], .6)
                self.assertTrue(all(w >= 0 for w in blk["poids_familles"].values()))
                lines = (Path(tmp) / f"explications_noesis_x_{t}.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), len(rows))
                self.assertIn("pour_haut", json.loads(lines[0]))
            self.assertIn("atteint", res["critere_x"])
            self.assertIn("H1", res["critere_x2"])
            for prefix in F.X_VARIANTES:
                self.assertIn("modeles", res["tirages"]["0"]["valence"][prefix])
            self.assertIn("modeles", res["tirages"]["0"]["arousal"]["noesis_x_regles"])
            self.assertTrue((Path(tmp) / "predictions_noesis_x_regles_valence.tsv").is_file())
            pred = pd.read_csv(Path(tmp) / "predictions.tsv", sep="\t")
            self.assertIn("noesis_x_valence", pred.columns)
            self.assertTrue(list((Path(tmp) / "theories_noesis_x").glob("valence_cellule*.pl")))

    def test_crowd_uses_other_people_only(self):
        vid = np.array(["a", "a", "a", "b", "a"])
        people = np.array(["1", "2", "3", "1", "1"])
        score = np.array([1., 2., 3., 10., 100.])
        m, c = F.crowd(score, vid, people, np.ones(5, bool), np.array([0, 1, 3]))
        self.assertAlmostEqual(m[0], 2.5)          # ni l'essai lui-même ni l'autre essai de la personne 1
        self.assertEqual(c[0], 2)
        self.assertAlmostEqual(m[1], (1 + 3 + 100) / 3)
        self.assertTrue(np.isnan(m[2]) and c[2] == 0)

    def test_theme_groups_keep_siblings_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            pd.DataFrame({"participant_id": ["P1", "P1", "P2", "P2"], "day": [1, 1, 2, 2],
                          "video": ["acc_1.mp4", "acc_2.mp4", "acc_3.mp4", "dog_1.mp4"],
                          "video_theme": ["accidents", "TESTSUBJECT", "accidents", "animals"],
                          "video_presentation_order": [1, 2, "TESTSUBJECT", 1]}).to_csv(path, index=False)
            theme, order = F.label_maps(path)
        self.assertEqual({theme[v] for v in ("acc_1.mp4", "acc_2.mp4", "acc_3.mp4")}, {"acc"})
        self.assertEqual(order, {("P1", 1, "acc_1.mp4"): 1.0, ("P1", 1, "acc_2.mp4"): 2.0,
                                 ("P2", 2, "dog_1.mp4"): 1.0})
        vid = np.array([f"t{k}_{j}.mp4" for k in range(20) for j in (1, 2, 3)])
        g = F.theme_groups(vid, {}, 7)
        for k in range(20):
            self.assertEqual(len(set(g[k * 3:k * 3 + 3])), 1)
        self.assertEqual(set(g), set(range(F.THEME_GROUPS)))

    def test_end_to_end_crowd_beats_self_and_is_written(self):
        rows, _, theme, order = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            res = F.foule_experiment(rows, None, theme, order, Path(tmp), 1e18)
            saved = json.loads((Path(tmp) / "metrics.json").read_text())
            pred = pd.read_csv(Path(tmp) / "predictions.tsv", sep="\t")
            self.assertTrue((Path(tmp) / "reasoning_foule_valence.jsonl").is_file())
        self.assertTrue(res["critere_principal"]["atteint"], res["critere_principal"])
        self.assertEqual(saved["critere"]["principal"], F.CRITERE["principal"])
        for t in F.TARGETS:
            m = saved["tirages"]["0"][t]["modeles"]
            self.assertGreater(m["noesis_foule"]["auc"], m["noesis_soi"]["auc"])
            self.assertIn("U_bal", saved["tirages"]["0"][t]["tache_F3"]["noesis_foule"])
        self.assertEqual(len(pred), len(rows))
        self.assertTrue((pred.cellule >= 0).any())

    def test_test_participant_labels_never_reach_their_own_scores(self):
        rows, _, theme, order = synthetic(seed=3)
        tested = {rows[i]["participant"] for i in L.participant_folds(rows)[0][1]}   # tout le pli 0
        changed = [dict(r) for r in rows]
        rng = np.random.default_rng(9)
        for r in changed:
            if r["participant"] in tested:
                r["rating_valence"] = float(rng.choice([1.0, 9.0]))
                r["rating_arousal"] = float(rng.choice([1.0, 9.0]))
        with tempfile.TemporaryDirectory() as tmp:
            F.foule_experiment(rows, None, theme, order, Path(tmp) / "a", 1e18)
            F.foule_experiment(changed, None, theme, order, Path(tmp) / "b", 1e18)
            a = pd.read_csv(Path(tmp) / "a" / "predictions.tsv", sep="\t")
            b = pd.read_csv(Path(tmp) / "b" / "predictions.tsv", sep="\t")
        cols = [c for c in a.columns if c.startswith(("soi_", "foule_", "noesis_", "stack_", "mean_"))]
        ia, ib = a[a.participant.isin(tested)], b[b.participant.isin(tested)]
        self.assertTrue(len(cols) > 10 and len(ia) > 0)
        for c in cols:
            np.testing.assert_allclose(ia[c].to_numpy(float), ib[c].to_numpy(float), equal_nan=True, err_msg=c)

    def test_nonneg_weights_refit_instead_of_clipping(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=4000)
        b = .9 * a + .3 * rng.normal(size=4000)            # b très corrélé à a
        y = (a - .8 * b + .3 * rng.normal(size=4000) > 0).astype(float)
        z = np.column_stack([a, b])
        clipped = L.argument_weights(z, y)                  # ancien calcul : b < 0 coupé, a gonflé
        w = F.nonneg_weights(z, y, lam=1.0)
        self.assertEqual(w[1], 0.0)
        np.testing.assert_allclose(w[0], F._logistic(a[:, None], y, 1.0)[0], rtol=1e-6)
        self.assertGreater(clipped[0], 1.5 * w[0])

    def test_f2_arguments_present_and_weights_restored(self):
        rows, _, theme, order = synthetic(seed=5)
        before = L.argument_weights
        with tempfile.TemporaryDirectory() as tmp:
            res = F.foule_experiment(rows, None, theme, order, Path(tmp), 1e18)
        self.assertIs(L.argument_weights, before)
        fou = res["tirages"]["0"]["valence"]["arguments"]["foule"]
        self.assertTrue({"foule_ridge", "theme_ridge", "theme_video"} <= set(fou))
        self.assertFalse(any(k.startswith("x_") for k in fou))       # croisés rejetés (F2 honnête)
        self.assertEqual(res["parametres"]["f2"], F.F2)

    def test_loo_corr_and_sync_features(self):
        rng = np.random.default_rng(0)
        shared = rng.normal(size=200)
        x = np.stack([[shared + .5 * rng.normal(size=200)] for _ in range(6)])        # (6, 1, 200)
        r = F.loo_corr(x)[:, 0]
        for i in range(6):
            m = np.delete(x[:, 0], i, axis=0).mean(0)
            self.assertAlmostEqual(r[i], np.corrcoef(x[i, 0], m)[0, 1], places=6)
        self.assertTrue(np.isnan(F.loo_corr(x[:2])).all())               # moins de 3 spectateurs
        # vidéo « synchrone » (composante commune verrouillée) contre vidéo sans composante commune
        T = L.NEURAL_FS * L.NEURAL_SECONDS
        s1 = np.sin(np.linspace(0, 80, T))
        eeg = np.stack([np.stack([s1 + rng.normal(size=T) for _ in range(3)]) for _ in range(8)]
                       + [rng.normal(size=(3, T)) for _ in range(8)]).astype(np.float32)
        phys = rng.normal(size=(16, 4, L.PHYSIO_FS * L.NEURAL_SECONDS)).astype(np.float32)
        f = F.sync_features(eeg, phys, np.array(["sync"] * 8 + ["bruit"] * 8))
        self.assertEqual(f.shape, (16, 2 * len(F.SYNC_BANDS) + 4))
        self.assertGreater(f[:8, 0].mean(), f[8:, 0].mean() + .2)        # ISC large bande

    def test_raw_offset_is_constant_per_subject_cell_and_scored(self):
        rows, _, theme, order = synthetic(seed=6)
        with tempfile.TemporaryDirectory() as tmp:
            res = F.foule_experiment(rows, None, theme, order, Path(tmp), 1e18)
            pred = pd.read_csv(Path(tmp) / "predictions.tsv", sep="\t")
        t = pred[pred.cellule >= 0]
        self.assertTrue((t.groupby(["participant", "cellule"]).decalage_brut_valence.nunique() == 1).all())
        lam = F.DECAL_LAMBDA
        np.testing.assert_allclose(t[f"noesis_foule_decal_{lam}_valence"],
                                   t.noesis_foule_valence + lam * t.decalage_brut_valence)
        self.assertIn("atteint", res["critere_decal"])
        self.assertIn(str(lam), res["tirages"]["0"]["arousal"]["decal_contre_base"])

    def test_consensus_uses_given_rows_only(self):
        v = np.array(["a", "a", "a", "b"])
        val = np.array([1., 3., 100., 7.])
        np.testing.assert_allclose(F.consensus(val, v, np.array([0, 1, 3])), [2., 2., 7.])

    def test_held_theme_ratings_never_reach_held_theme_scores(self):
        """Thèmes jamais vus. Pli 0, groupe de thèmes 0 : on permute les notes de chaque participant
        non-fit (comb, es, test) sur les vidéos de ce groupe ; la moyenne et l'écart-type du sujet ne
        changent pas. Les scores de test de la cellule (0, 0) ne doivent pas bouger. Avant le correctif,
        les poids NOESIS lisaient les notes des sujets comb sur ces mêmes vidéos. Les notes des sujets fit
        restent intactes : elles entraînent les modèles des autres cellules, sur lesquelles les poids
        sont appris. C'est un effet de second ordre, sans mémorisation des vidéos testées."""
        rows, _, theme, order = synthetic(seed=4)
        vid = np.array([r["video"] for r in rows])
        g0 = F.theme_groups(vid, theme, L.SEED) == 0
        changed = [dict(r) for r in rows]
        rng = np.random.default_rng(2)
        people = np.array([r["participant"] for r in rows])
        tr, te = L.participant_folds(rows)[0]
        fit0 = set(people[L.neural_split(people, tr, te, 0)["fit"]])
        for p in sorted(set(people) - fit0):
            ix = np.flatnonzero((people == p) & g0)
            for t in F.TARGETS:
                vals = [rows[i][f"rating_{t}"] for i in ix]
                for i, v in zip(ix, rng.permutation(vals)):
                    changed[i][f"rating_{t}"] = v
        with tempfile.TemporaryDirectory() as tmp:
            F.foule_experiment(rows, None, theme, order, Path(tmp) / "a", 1e18)
            F.foule_experiment(changed, None, theme, order, Path(tmp) / "b", 1e18)
            a = pd.read_csv(Path(tmp) / "a" / "predictions.tsv", sep="\t")
            b = pd.read_csv(Path(tmp) / "b" / "predictions.tsv", sep="\t")
        keep = a.cellule.to_numpy() == 0                    # pli 0, groupe de thèmes 0
        cols = [c for c in a.columns if c.startswith(("soi_", "foule_", "theme_", "x_", "noesis_", "stack_", "mean_"))]
        self.assertTrue(keep.sum() > 0 and len(cols) > 10)
        for c in cols:
            np.testing.assert_allclose(a.loc[keep, c].to_numpy(float), b.loc[keep, c].to_numpy(float),
                                       rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=c)

    def test_small_crowd_is_sapped(self):
        rows, _, theme, order = synthetic(n_people=8, n_themes=8)
        with tempfile.TemporaryDirectory() as tmp:
            res = F.foule_experiment(rows, None, theme, order, Path(tmp), 1e18)
        self.assertEqual(res["tirages"]["0"]["valence"]["sape_foule"], 1.0)     # 7 autres < FOULE_MIN

    def test_process_keeps_v3_on_sample(self):
        import process
        self.assertFalse(process._full_dataset(Path(__file__).resolve().parent.parent / "sample"))

    @unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "PyTorch absent")
    def test_neural_arguments_cpu_smoke(self):
        rows, tens, theme, order = synthetic(n_people=24, n_themes=8, tensors=True)
        saved = (L.NEURAL_EPOCHS, F.NEURAL_SEEDS, F.NEURAL_ARGS)
        L.NEURAL_EPOCHS, F.NEURAL_SEEDS, F.NEURAL_ARGS = 1, 1, ("shallow", "physio_net")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                res = F.foule_experiment(rows, tens, theme, order, Path(tmp), 1e18)
        finally:
            L.NEURAL_EPOCHS, F.NEURAL_SEEDS, F.NEURAL_ARGS = saved
        args = res["tirages"]["0"]["valence"]["arguments"]
        self.assertIn("soi_shallow", args["soi"])
        self.assertIn("foule_physio_net", args["foule"])
        self.assertEqual(res["journal"]["neural"]["status"], {"shallow": "COMPLETE", "physio_net": "COMPLETE"})
        self.assertIn("soi_riemann", args["soi"])          # F2 : arguments spectraux depuis l'EEG brut
        self.assertIn("theme_de", args["foule"])
        self.assertIn("theme_sync", args["foule"])         # étape S : synchronie inter-spectateurs
        self.assertIn("noesis_foule_sans_sync", res["tirages"]["0"]["valence"]["modeles"])
        self.assertIn("atteint", res["critere_sync"])


if __name__ == "__main__":
    unittest.main()
