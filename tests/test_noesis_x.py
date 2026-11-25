"""Tests de NOESIS-X : CDLFP (article v7), aplatissement pour le solveur v6, perception sans fuite."""
import unittest

import numpy as np
import pandas as pd

from experiments import noesis_x as X
from habs.reasoning import closed_completion, solve_fixed_point


class TestCDLFP(unittest.TestCase):
    def test_closed_form_matches_kleene_iteration(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            cp, cn = rng.exponential(.5, rng.integers(1, 6)), rng.exponential(.5, rng.integers(0, 5))
            kappa = float(rng.uniform(.3, 2))
            p = lambda c: [1 - np.exp(-kappa * x) for x in c]
            inc, cl = X.accrual_graph(p(cp), p(cn))
            st = X.cdlfp(inc, cl)
            ih, il = X.accrual_closed(np.array([cp.sum()]), np.array([cn.sum()]), kappa)
            self.assertAlmostEqual(st["HAUT"][0], float(ih[0]), places=9)
            self.assertAlmostEqual(st["BAS"][0], float(il[0]), places=9)
            for v, (i, o, _) in st.items():
                self.assertLessEqual(i + o, 1 + 1e-9)          # théorème de cohérence (v7)

    def test_undercut_removes_argument(self):
        inc, cl = X.accrual_graph([.8, .3], [.5], undercut_pro=[0])
        ref_inc, ref_cl = X.accrual_graph([.3], [.5])
        a, b = X.cdlfp(inc, cl), X.cdlfp(ref_inc, ref_cl)
        self.assertAlmostEqual(a["HAUT"][0], b["HAUT"][0], places=9)
        self.assertAlmostEqual(a["BAS"][0], b["BAS"][0], places=9)

    def test_boolean_clamps_recover_noesis_fixed_point(self):
        # a <-> b avec une préférence (méta-attaque) neutralisant b -> a ; c attaque b.
        rel = [("r1", "a", "b"), ("r2", "b", "a"), ("m", "p", "r2")]
        nodes, rels = closed_completion({"a", "b", "p"}, rel, {"p"}, {"p"})
        bool_st, _, _ = solve_fixed_point(nodes, rels)
        inc = {}
        for rid, s, t in rels:
            inc.setdefault(t, []).append((rid, s))
        st = X.cdlfp(inc, {})
        for v in ("a", "b", "p", "r2"):
            self.assertEqual((round(st[v][0]), round(st[v][1])), bool_st[v])


class TestFlatten(unittest.TestCase):
    def test_flatten_preserves_grounded_on_rule_graph(self):
        nodes = {"arg:A", "arg:B", "pref:P"}
        rel = [("atk:A->B", "arg:A", "arg:B"), ("atk:B->A", "arg:B", "arg:A"), ("meta:P", "pref:P", "atk:B->A")]
        names, attacks, index = X.flatten(nodes, rel, {"pref:P"}, {"pref:P"}, {"high": ["arg:A"], "low": ["arg:B"]})
        n = len(names)
        att = {(a - 1, b - 1) for a, b in attacks}
        lab = {}                                             # grounded de Dung
        changed = True
        while changed:
            changed = False
            for v in range(n):
                if v in lab:
                    continue
                atk = [a for a, b in att if b == v]
                if all(lab.get(a) == "OUT" for a in atk):
                    lab[v], changed = "IN", True
                elif any(lab.get(a) == "IN" for a in atk):
                    lab[v], changed = "OUT", True
        self.assertEqual(lab.get(index["arg:A"] - 1), "IN")
        self.assertEqual(lab.get(index["arg:B"] - 1), "OUT")
        self.assertEqual(lab.get(index["C[high]"] - 1), "IN")
        self.assertEqual(lab.get(index["C[low]"] - 1), "OUT")

    @unittest.skipUnless(X.SOLVER.exists(), "solveur v6 absent")
    def test_solver_credulous_and_skeptical(self):
        nodes = {"arg:A", "arg:B"}
        rel = [("atk:A->B", "arg:A", "arg:B"), ("atk:B->A", "arg:B", "arg:A")]
        names, attacks, index = X.flatten(nodes, rel, set(), set(), {"high": ["arg:A"], "low": ["arg:B"]})
        q = index["C[high]"]
        self.assertTrue(X.solver_query("DC-PR", len(names), attacks, q))
        self.assertFalse(X.solver_query("DS-PR", len(names), attacks, q))
        rel.append(("meta:P", "pref:P", "atk:B->A"))
        names, attacks, index = X.flatten(nodes | {"pref:P"}, rel, {"pref:P"}, {"pref:P"},
                                          {"high": ["arg:A"], "low": ["arg:B"]})
        self.assertTrue(X.solver_query("DS-PR", len(names), attacks, index["C[high]"]))


class TestPerception(unittest.TestCase):
    def test_crowd_facts_exclude_self_and_use_no_label(self):
        d = pd.DataFrame({"participant": ["a", "b", "c", "a", "b", "c"], "video": ["v1"] * 3 + ["v2"] * 3,
                          "theme": ["t"] * 6})
        z = np.array([[1.0], [2.0], [6.0], [0.0], [4.0], [8.0]])
        m, cnt = X.leave_self_out_mean(z, d.video.to_numpy(), d.participant.to_numpy())
        self.assertAlmostEqual(m[0, 0], 4.0)                 # (2 + 6) / 2
        self.assertEqual(cnt[0], 2)
        t, _ = X.leave_self_out_mean(z, d.theme.to_numpy(), d.participant.to_numpy())
        self.assertAlmostEqual(t[0, 0], (2 + 6 + 4 + 8) / 4)  # autres personnes, toutes vidéos du thème


if __name__ == "__main__":
    unittest.main()
