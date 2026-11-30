"""Tests de NOESIS-Trace : cohérence de la lecture, anti-fuite, foule laisse-soi-dehors, chaîne complète (synthétique)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from noesis_trace.extraction import NN_FEATURES, QUALITY_FEATURES
from noesis_trace.modele import cross_fit, reading
from noesis_trace.pipeline import analyse
from noesis_trace.protocole import THEME_GROUPS, load_table, participant_fold, theme_groups
from noesis_trace.regles import rule_scores
from noesis_trace.signaux_emg import EMG, emg_traces, load_emg
from noesis_trace.signaux_gates import GATES, gates_traces, load_gates
from noesis_trace.traces import perceive


def synthetic(n_people=16, n_themes=8, seed=0) -> pd.DataFrame:
    """Chaque vidéo a un effet émotionnel ; deux mesures le reflètent chez tous les spectateurs, avec du bruit."""
    rng = np.random.default_rng(seed)
    rows = []
    effect = {f"theme{k}_{j}.mp4": rng.normal() for k in range(n_themes) for j in (1, 2, 3)}
    for p in range(n_people):
        for v, e in effect.items():
            feat = rng.normal(size=len(NN_FEATURES))
            feat[0] += 1.5 * e
            feat[1] -= 1.0 * e
            rows.append({"participant": f"P{p:03d}", "recording": f"P{p:03d}_day-1_task-emotion-video", "video": v,
                         "marker": 10000 + len(rows),
                         "rating_valence": float(np.clip(np.round(5 + 2 * e + rng.normal()), 1, 9)),
                         "rating_arousal": float(np.clip(np.round(5 - 2 * e + rng.normal()), 1, 9)),
                         **dict(zip(NN_FEATURES, feat))})
    return pd.DataFrame(rows)


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.table = Path(cls.tmp.name) / "rated_features.tsv"
        synthetic().to_csv(cls.table, sep="\t", index=False)
        cls.d = load_table(cls.table)
        cls.facts, cls.names = perceive(cls.d)
        cls.x = cls.facts[cls.names].to_numpy(float)
        cls.people, cls.f_ = cls.d.participant.to_numpy(), participant_fold(cls.d)
        cls.g_ = theme_groups(cls.d.theme.to_numpy(), 0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fit(self, rating):
        return cross_fit(self.x, rating, self.people, self.f_, self.g_)

    def test_feature_lists(self):
        self.assertEqual(len(NN_FEATURES), 47)
        self.assertFalse(set(QUALITY_FEATURES) & set(NN_FEATURES))
        self.assertEqual(len(self.names), 141)

    def test_contributions_sum_to_score_and_reading(self):
        r = self.fit(self.d.rating_valence.to_numpy(float))
        te = r["cell"] >= 0
        self.assertTrue(te.all())                       # chaque essai est testé dans exactement une cellule
        np.testing.assert_allclose(np.nansum(r["contrib"], 1), r["score"])
        rd = reading(r["contrib"], r["cell"])
        np.testing.assert_allclose(rd["c_pos"] - rd["c_neg"], rd["marge"])
        self.assertTrue(((rd["i_haut"] >= 0) & (rd["i_haut"] <= 1) & (rd["i_bas"] >= 0) & (rd["i_bas"] <= 1)).all())
        np.testing.assert_array_equal(np.sign(rd["i_haut"] - rd["i_bas"]), np.sign(rd["marge"]))

    def test_test_persons_ratings_never_used(self):
        rating = self.d.rating_valence.to_numpy(float)
        base = self.fit(rating)["score"]
        moved = rating.copy()
        fold0 = self.f_ == 0
        moved[fold0] = np.random.default_rng(1).permutation(moved[fold0])[::-1]
        np.testing.assert_allclose(self.fit(moved)["score"][fold0], base[fold0])

    def test_held_out_videos_ratings_never_used_even_from_others(self):
        rating = self.d.rating_valence.to_numpy(float)
        base = self.fit(rating)
        for g in range(THEME_GROUPS):
            moved = rating.copy()
            held = self.g_ == g                         # tous les spectateurs, pas seulement les testés
            moved[held] = 10 - moved[held]
            np.testing.assert_allclose(self.fit(moved)["score"][held], base["score"][held])
            sc0, _ = rule_scores(self.x, rating, self.f_, self.g_)
            sc1, _ = rule_scores(self.x, moved, self.f_, self.g_)
            np.testing.assert_allclose(sc1[held], sc0[held])

    def test_crowd_is_leave_self_out_and_label_free(self):
        d2 = self.d.copy()
        who = (d2.participant == "P000").to_numpy()
        half = who & (np.arange(len(d2)) % 2 == 0)      # un décalage constant ne changerait pas le z robuste
        d2.loc[half, NN_FEATURES[0]] += 50.0
        d2["rating_valence"] = 1.0                      # les traces ne lisent aucune note
        f2, _ = perceive(d2)
        changed = [f"foule__{NN_FEATURES[0]}", f"theme__{NN_FEATURES[0]}"]
        np.testing.assert_allclose(f2.loc[who, changed], self.facts.loc[who, changed])     # sa propre foule ne le voit pas
        self.assertFalse(np.allclose(f2.loc[~who, changed[0]], self.facts.loc[~who, changed[0]]))
        crowd = [c for c in self.names if not c.startswith("soi__") and c not in changed]
        np.testing.assert_allclose(f2[crowd].to_numpy(), self.facts[crowd].to_numpy())

    def test_full_analysis_writes_traceable_outputs(self):
        out = Path(self.tmp.name) / "out"
        res = analyse(self.table, out, log=lambda *a, **k: None)
        for name in ("metrics.json", "regles_valence.tsv", "regles_arousal.tsv", "explications_valence.jsonl",
                     "predictions.tsv", "fig_regles.png", "fig_sources.png"):
            self.assertTrue((out / name).is_file(), name)
        self.assertGreater(res["modele"]["valence"]["tirage0"]["auc"], .6)       # effet vidéo porté par la foule
        rules = pd.read_csv(out / "regles_valence.tsv", sep="\t")
        self.assertEqual(rules.trace.iloc[0].split("__")[1], NN_FEATURES[0])
        line = json.loads((out / "explications_valence.jsonl").open(encoding="utf-8").readline())
        self.assertIn(line["verdict"], ("agréable", "désagréable"))
        self.assertTrue(line["texte"].startswith("valence : "))

    def test_youssef_gates_signals_are_merged_and_scored(self):
        """Signaux gates (job de Youssef) : alignés sur la table, sans note, ajoutés au modèle et aux règles."""
        rng = np.random.default_rng(3)
        tab = pd.read_csv(self.table, sep="\t")
        effect = self.d.rating_arousal.to_numpy(float) - 5
        g = pd.DataFrame({"pid": tab.participant, "day": 1, "marker": tab.marker, "video": tab.video, "onset_s": 0.0,
                          "gsr_valid": 1.0, **{k: rng.normal(size=len(tab)) for k in GATES}})
        g["blink_count"] = 5 - effect + rng.normal(size=len(tab))           # moins de clignements quand c'est agité
        gfile = Path(self.tmp.name) / "gates_all.csv.gz"
        g.iloc[::-1].to_csv(gfile, index=False, compression="gzip")           # ordre différent : l'appariement doit suivre
        m = load_gates(gfile, self.table)
        np.testing.assert_array_equal(m.marker.to_numpy(), tab.drop_duplicates(["participant", "recording", "video"]).marker)
        xg, names = gates_traces(m, self.people, self.d.video.to_numpy(), self.d.theme.to_numpy())
        self.assertEqual(xg.shape, (len(self.d), 15))
        out = Path(self.tmp.name) / "out_gates"
        res = analyse(self.table, out, gfile, log=lambda *a, **k: None)
        self.assertEqual(res["protocole"]["traces"], 156)
        self.assertIn("apport_gates", res)
        rules = pd.read_csv(out / "regles_arousal.tsv", sep="\t")
        blink = rules[rules.trace == "theme__gates_blink_count"].iloc[0]
        self.assertEqual(blink.sens, "bas")
        self.assertGreater(blink.auc_moyenne, .6)

    def test_facial_emg_is_merged_label_free_and_named(self):
        """EMG du visage (corps.py, CURATED) : aligné sur la table, sans note, foule laisse-soi-dehors, règles lisibles."""
        rng = np.random.default_rng(4)
        tab = pd.read_csv(self.table, sep="\t")
        effect = self.d.rating_valence.to_numpy(float) - 5
        c = pd.DataFrame({"participant": tab.participant, "day": 1, "marker": tab.marker, "video": tab.video,
                          **{k: rng.normal(size=len(tab)) for k in EMG}})
        c["emg_Fp1_d1"] = -effect + rng.normal(size=len(tab))                 # froncement quand c'est désagréable
        c.loc[3, list(EMG)] = np.nan                                           # essai non couvert par CURATED
        cfile = Path(self.tmp.name) / "corps_features.csv.gz"
        c.iloc[::-1].to_csv(cfile, index=False, compression="gzip")
        m = load_emg(cfile, self.table)
        np.testing.assert_array_equal(m.marker.to_numpy(), tab.drop_duplicates(["participant", "recording", "video"]).marker)
        xe, names = emg_traces(m, self.people, self.d.video.to_numpy(), self.d.theme.to_numpy())
        self.assertEqual(xe.shape, (len(self.d), 3 * len(EMG)))
        self.assertTrue(np.isfinite(xe).all())
        who = self.people == "P000"
        half = who & (np.arange(len(m)) % 2 == 0)                              # change son z robuste
        m2 = m.copy()
        m2.loc[half, "emg_Fp1_d1"] += 50.0
        xe2, _ = emg_traces(m2, self.people, self.d.video.to_numpy(), self.d.theme.to_numpy())
        crowd = [k for k, n in enumerate(names) if not n.startswith("soi__")]
        np.testing.assert_allclose(xe2[who][:, crowd], xe[who][:, crowd])     # sa propre foule ne le voit pas
        self.assertFalse(np.allclose(xe2[~who][:, names.index("foule__emg_Fp1_d1")],
                                     xe[~who][:, names.index("foule__emg_Fp1_d1")]))
        out = Path(self.tmp.name) / "out_emg"
        res = analyse(self.table, out, emg=cfile, log=lambda *a, **k: None)
        self.assertEqual(res["protocole"]["traces"], 141 + 3 * len(EMG))
        self.assertIn("apport_emg", res)
        rules = pd.read_csv(out / "regles_valence.tsv", sep="\t")
        fp1 = rules[rules.trace == "foule__emg_Fp1_d1"].iloc[0]
        self.assertEqual(fp1.sens, "bas")
        self.assertEqual(fp1.description, "foule de la vidéo : EMG du visage Fp1 (front), 0,5–3,5 s")


if __name__ == "__main__":
    unittest.main()
