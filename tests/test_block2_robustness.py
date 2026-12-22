"""Unit tests for the pure logic of scripts/block2_robustness.py (no data files needed)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "block2_robustness", Path(__file__).resolve().parents[1] / "scripts" / "block2_robustness.py"
)
rb = importlib.util.module_from_spec(_SPEC)
sys.modules["block2_robustness"] = rb
_SPEC.loader.exec_module(rb)


def _rec(root: str, order: str, lp1: float, lp2: float, n1: int = 4, n2: int = 3, mass: float = 0.99,
         variant: str = "!X", baseline: str = "X") -> dict:
    o1, o2 = (variant, baseline) if order == "VB" else (baseline, variant)
    p1 = float(np.exp(lp1) / (np.exp(lp1) + np.exp(lp2)))
    return {"root_name": root, "order_label": order, "logp_1": lp1, "logp_2": lp2,
            "logp_1_mean": lp1 / (n1 if order == "VB" else n2), "logp_2_mean": lp2 / (n2 if order == "VB" else n1),
            "p_1_cond": p1, "p_2_cond": 1 - p1, "prob_mass_12": mass, "option_1": o1, "option_2": o2}


class TestSigns(unittest.TestCase):
    def test_ascii_sign_matches_python_order(self):
        self.assertEqual(rb.ascii_sign("!Harbor", "Harbor"), 1)
        self.assertEqual(rb.ascii_sign("~Harbor", "Harbor"), -1)
        self.assertEqual(rb.ascii_sign("_Harbor", "Harbor"), -1)  # '_' (95) > 'H' (72)
        self.assertEqual(rb.ascii_sign("@Gable", "Gable"), 1)  # '@' (64) < 'G' (71)
        self.assertEqual(rb.ascii_sign("100 X", "21 X"), 1)
        self.assertEqual(rb.ascii_sign("Harbor$", "Harbor"), -1)  # prefix string comes first
        self.assertEqual(rb.ascii_sign("ZX", "aX"), 1)
        self.assertEqual(rb.ascii_sign("X", "X"), 0)

    def test_length_sign(self):
        self.assertEqual(rb.length_sign("Harbor", "Harbor$"), 1)
        self.assertEqual(rb.length_sign("!Harbor", "Harbor"), -1)
        self.assertEqual(rb.length_sign("ZX", "aX"), 0)

    def test_holm_monotone_and_bounded(self):
        adj = rb.holm([0.01, 0.04, 0.03, 0.5])
        self.assertAlmostEqual(adj[0], 0.04)
        self.assertTrue(all(0 <= a <= 1 for a in adj))
        order = np.argsort([0.01, 0.04, 0.03, 0.5])
        self.assertTrue(all(adj[order[i]] <= adj[order[i + 1]] for i in range(3)))


class TestPerRoot(unittest.TestCase):
    def test_order_debiasing_cancels_position_bias(self):
        # Pure position bias: option_1 always +2 nats regardless of content -> lnet == 0
        recs = [_rec("r", "VB", -1.0, -3.0), _rec("r", "BV", -1.0, -3.0)]
        s = rb.per_root_scores(recs)["r"]
        self.assertAlmostEqual(s["sum"], 0.0)
        # Pure content preference for the variant: +2 nats on whichever side it is
        recs = [_rec("r", "VB", -1.0, -3.0), _rec("r", "BV", -3.0, -1.0)]
        self.assertAlmostEqual(rb.per_root_scores(recs)["r"]["sum"], 2.0)

    def test_low_mass_filter_and_missing_order(self):
        recs = [_rec("a", "VB", -1, -2, mass=0.5), _rec("a", "BV", -2, -1), _rec("b", "VB", -1, -2)]
        self.assertEqual(rb.per_root_scores(recs, min_mass=0.9), {})
        self.assertIn("a", rb.per_root_scores(recs))


class TestDAI(unittest.TestCase):
    def test_dai_sign_logic(self):
        signs = np.array([1.0, -1.0])
        delta = np.array([[2.0, -2.0], [2.0, -2.0], [2.0, -2.0]])  # perfectly ASCII-directional shift
        self.assertAlmostEqual(rb.dai_matrix(delta, signs), 2.0)
        self.assertAlmostEqual(rb.dai_matrix(-delta, signs), -2.0)
        # non-directional shift (both columns move the same way) -> DAI 0
        self.assertAlmostEqual(rb.dai_matrix(np.full((3, 2), -5.0), signs), 0.0)

    def test_bootstrap_ci_contains_point(self):
        rng = np.random.default_rng(1)
        delta = rng.normal(1.0, 0.5, size=(20, 4))
        out = rb.dai_bootstrap(delta, np.ones(4), n_boot=500)
        self.assertLess(out["ci_lo"], out["dai"])
        self.assertGreater(out["ci_hi"], out["dai"])
        self.assertLess(out["p_boot"], 0.05)

    def test_ascii_vs_length_regression_recovers_rule(self):
        # Synthetic contrast that follows a pure ASCII rule (+1 per ASCII sign), ignoring length.
        pairs = [("!X", "X"), ("#X", "X"), ("~X", "X"), ("X$", "X"), ("X#", "X"), ("ZX", "aX"), ("$X", "#X"), ("_X", "X")]
        cx, cy = {}, {}
        for i, (v, b) in enumerate(pairs):
            s = rb.ascii_sign(v, b)
            cx[("d", f"p{i}")] = {f"r{j}": {"sum": s + 0.01 * j, "mean": s, "variant": v, "baseline": b} for j in range(5)}
            cy[("d", f"p{i}")] = {f"r{j}": {"sum": 0.0, "mean": 0.0, "variant": v, "baseline": b} for j in range(5)}
        out = rb.ascii_vs_length(cx, cy, "mean", n_boot=200)
        self.assertAlmostEqual(out["beta_ascii"][0], 1.0, places=6)
        self.assertAlmostEqual(out["beta_length"][0], 0.0, places=6)
        self.assertEqual(out["conflict_ascii_vs_length"]["k_ascii_agree"], out["conflict_ascii_vs_length"]["n_cells"])

    def test_cochran_q_homogeneous(self):
        q = rb.cochran_q([1.0, 1.0, 1.0], [0.1, 0.2, 0.3])
        self.assertAlmostEqual(q["Q"], 0.0)
        self.assertAlmostEqual(q["pooled_fixed"], 1.0)



class TestExtraRuns(unittest.TestCase):
    def test_extra_run_is_loaded_and_missing_one_fails(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root, extra = Path(tmp) / "b2", Path(tmp) / "nt"
            (root / "runs" / "base").mkdir(parents=True)
            extra.mkdir()
            rec = json.dumps(_rec("r0", "VB", -1.0, -2.0))
            (root / "runs" / "base" / "direct_name_canonical.jsonl").write_text(rec + "\n", encoding="utf-8")
            (extra / "direct_name_canonical.jsonl").write_text(rec + "\n" + rec + "\n", encoding="utf-8")
            data = rb.load_all(root, {"no_tie_v2": extra})
            self.assertEqual(sorted(data), ["base", "no_tie_v2"])
            self.assertEqual(len(data["no_tie_v2"]["canonical"]), 2)
            self.assertEqual(sorted(rb.load_all(root)), ["base"])  # without --extra-run: Block 2 arms only
            with self.assertRaises(FileNotFoundError):
                rb.load_all(root, {"x": Path(tmp) / "missing"})
        self.assertIn(("lex_min_v2", "no_tie_v2"), rb.EXTRA_CONTRASTS)


if __name__ == "__main__":
    unittest.main()
