"""Tests bloquants de NOESIS-AI v2 sur HABS : mathématiques (cohérence, monotonie, gradients sans division, rayon
spectral) et anti-fuite (identifiants et invariance aux notes tenues à part)."""
import unittest

import numpy as np
import pandas as pd
import importlib.util

HAS_TORCH = importlib.util.find_spec("torch") is not None   # CI GitHub sans PyTorch : tests sautés
if HAS_TORCH:
    import torch as t

from experiments import foule as F
from experiments import legacy as L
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
    for tg in A.TARGETS:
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


if __name__ == "__main__":
    unittest.main()
