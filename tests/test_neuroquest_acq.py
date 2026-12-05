"""Tests de NEUROQUEST × NOESIS (synthétique) : ridge identique à NOESIS, aucune note lue avant acquisition, chaîne complète."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuroquest_acq.run import build_traces, run, trials
from neuroquest_acq.simulation import STRATEGIES, Accumulator, ceiling, simulate, subject_auc_mean
from noesis_trace.modele import cross_fit, fit
from noesis_trace.protocole import subject_aucs
from tests.test_noesis_trace import synthetic


class NeuroquestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        synthetic(n_people=24, n_themes=12).to_csv(cls.dir / "rated_features.tsv", sep="\t", index=False)
        cls.arrays = build_traces(cls.dir)
        cls.d = trials(cls.arrays, "valence")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_accumulator_is_noesis_fit(self):
        rng = np.random.default_rng(3)
        x, t = rng.normal(size=(200, 7)), rng.normal(size=200)
        x[:, 3] = -1.5                                                  # colonne constante
        acc = Accumulator(7)
        for part in np.array_split(np.arange(200), 5):
            acc.add(x[part], t[part])
        for a, b in zip(acc.fit(alpha=50.0), fit(x, t, alpha=50.0)):
            np.testing.assert_allclose(a, b, atol=1e-8)

    def test_ceiling_is_noesis_cross_fit(self):
        """Tous les essais acquis : même AUC que cross_fit de NOESIS sur ce pli (personnes ET thèmes jamais vus)."""
        d = self.d
        res = cross_fit(d.x, d.rating, d.people, d.fold, d.group)
        for f in range(4):
            idx = np.flatnonzero((d.fold == f) & (res["cell"] >= 0) & np.isfinite(d.y))
            expected = np.mean(list(subject_aucs(res["score"], d.y, d.people, idx).values()))
            self.assertAlmostEqual(ceiling(d, f), expected, places=8)
            self.assertAlmostEqual(subject_auc_mean(res["score"], d.y, d.people, idx), expected, places=8)

    def test_strategies_read_only_acquired_ratings(self):
        """Changer les notes des essais jamais acquis (et des personnes de test) ne change aucun choix."""
        d = self.d
        for name in STRATEGIES:
            log = []
            simulate(d, 0, name, seed=2, session=10, every=4, chosen_log=log)
            taken = np.zeros(len(d.x), bool)
            taken[np.concatenate(log)] = True
            other = trials(self.arrays, "valence")
            other.rating = np.where(taken, d.rating, 10 - d.rating)
            log2 = []
            simulate(other, 0, name, seed=2, session=10, every=4, chosen_log=log2)
            self.assertEqual(log, log2, name)

    def test_full_run_writes_curve_and_results(self):
        out = self.dir / "neuroquest"
        res = run(self.dir, out, seeds=2, workers=1, log=lambda *a, **k: None)
        for f in ("curves.csv", "results.json", "neuroquest_vs_hasard.png", "toutes_strategies.png"):
            self.assertTrue((out / f).is_file(), f)
        saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(set(saved["valence"]["AULC"]), set(STRATEGIES))
        self.assertIn(res["valence"]["neuroquest"], STRATEGIES[1:])


class CheckpointTests(unittest.TestCase):
    """Coupure : ce qui est sauvegardé reste, la reprise saute le fait, le résultat final est identique."""

    def test_interrupted_then_resumed_equals_uninterrupted(self):
        import pandas as pd
        from neuroquest_acq.run import CHECKPOINT
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            synthetic(n_people=24, n_themes=12).to_csv(d / "rated_features.tsv", sep="\t", index=False)
            quiet = dict(seeds=2, workers=2, log=lambda *a, **k: None)
            ref = run(d, d / "ref", budget_min=None, **quiet)
            cut = run(d, d / "cut", budget_min=1e-9, **quiet)               # budget épuisé : arrêt propre
            self.assertFalse(cut["complet"])
            status = json.loads((d / "cut" / "statut.json").read_text(encoding="utf-8"))
            self.assertFalse(status["complet"])
            saved = status["simulations_sauvegardées"]
            self.assertGreater(saved, 0)
            self.assertLess(saved, status["simulations_prévues"])
            with (d / "cut" / CHECKPOINT).open("a", encoding="utf-8") as fh:  # coupure en pleine écriture
                fh.write("valence,0,hasard,1,12,")
            seen = []
            resumed = run(d, d / "cut", budget_min=None, seeds=2, workers=2, log=lambda m, **k: seen.append(m))
            self.assertTrue(any(f"reprise : {saved}/" in m for m in seen))
            self.assertTrue(resumed["complet"])
            a = pd.read_csv(d / "ref" / "curves.csv")
            b = pd.read_csv(d / "cut" / "curves.csv")
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(ref["valence"]["AULC"], resumed["valence"]["AULC"])


if __name__ == "__main__":
    unittest.main()
