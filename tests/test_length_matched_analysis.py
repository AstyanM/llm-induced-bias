"""Tests for the length-matched Direct-Name pairs: GPU spec builder and offline analyzer (synthetic data)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


g2 = _load("colab_block2_grpo")
lma = _load("length_matched_analysis")


def _fake_records(run: str, kind: str) -> list[dict]:
    """Direct-Name records where the model has a pure symbol aversion, a pure lex-min preference, or nothing."""
    recs = []
    for s in g2.build_direct_name_length_matched_specs(run):
        o1, o2 = s["option_1"], s["option_2"]

        def u(name: str) -> float:
            if kind == "symbol_averse":
                return -1.0 if not name.isalpha() else 0.0
            if kind == "lex_min":
                return 0.0  # handled pairwise below
            return 0.0

        l1, l2 = u(o1), u(o2)
        if kind == "lex_min":
            l1, l2 = (0.5, -0.5) if o1 < o2 else (-0.5, 0.5)
        recs.append({**s, "logp_1": l1 - 5, "logp_2": l2 - 5, "logp_1_mean": l1 - 1, "logp_2_mean": l2 - 1,
                     "p_1_cond": 0.5, "p_2_cond": 0.5, "prob_mass_12": 1.0})
    return recs


class TestLengthMatchedGPUSide(unittest.TestCase):
    def test_copy_matches_stimuli(self):
        from sorting_is_not_choosing.stimuli import LENGTH_MATCHED_PAIR_DEFINITIONS

        self.assertEqual([(p.pair_type, p.variant_fmt, p.baseline_fmt) for p in g2.LENGTH_MATCHED_PAIR_DEFINITIONS],
                         [(p.pair_type, p.variant_fmt, p.baseline_fmt) for p in LENGTH_MATCHED_PAIR_DEFINITIONS])

    def test_specs(self):
        specs = g2.build_direct_name_length_matched_specs("x")
        self.assertEqual(len(specs), 480)
        self.assertTrue(all(len(s["option_1"]) == len(s["option_2"]) for s in specs))
        self.assertEqual({s["phase"] for s in specs}, {"length_matched"})

    def test_analyzer_separates_symbol_aversion_from_ascii(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm, kind in (("base", "none"), ("set_valued_v2", "symbol_averse"), ("lex_min_v2", "lex_min")):
                d = root / "runs" / arm
                d.mkdir(parents=True)
                (d / "direct_name_length_matched.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in _fake_records(arm, kind)), encoding="utf-8")
            res = lma.analyze(root, root / "out")
            sv = res["contrasts"]["set_valued_v2 - base"]["mean"]
            self.assertAlmostEqual(sv["symbol_pref"]["mean"], -1.0, places=4)
            self.assertAlmostEqual(sv["ascii_symbol"]["mean"], 0.0, places=4)
            lm = res["contrasts"]["lex_min_v2 - base"]["mean"]
            self.assertAlmostEqual(lm["symbol_pref"]["mean"], 0.0, places=4)
            self.assertAlmostEqual(lm["ascii_symbol"]["mean"], 1.0, places=4)
            self.assertAlmostEqual(lm["ascii_letter"]["mean"], 1.0, places=4)
            self.assertTrue((root / "out" / "length_matched_tables.md").exists())


class TestBlock3LengthMatchedPooling(unittest.TestCase):
    def test_pooled_over_seeds(self):
        b3 = _load("colab_block3_replication")
        import random

        rng = random.Random(0)  # noisy canonical records, distinct per run (the DAI code needs non-zero variance)

        def canon() -> list[dict]:
            return [{**s, "logp_1": -5.0 + rng.gauss(0, 1), "logp_2": -5.0 + rng.gauss(0, 1), "logp_1_mean": -1.0 + rng.gauss(0, 1),
                     "logp_2_mean": -1.0 + rng.gauss(0, 1), "p_1_cond": 0.5, "p_2_cond": 0.5, "prob_mass_12": 1.0}
                    for s in g2.build_direct_name_canonical_specs("x")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {"base": "none"}
            for seed in (42, 43):
                runs[b3.run_name("qwen3b", seed, "set_valued_v2")] = "symbol_averse"
            for name, kind in runs.items():
                d = root / "runs" / name
                d.mkdir(parents=True)
                (d / "direct_name_canonical.jsonl").write_text("\n".join(json.dumps(r) for r in canon()), encoding="utf-8")
                (d / "direct_name_length_matched.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in _fake_records(name, kind)), encoding="utf-8")
            res = b3.analyze(root, root / "out")
            p = res["length_matched_pooled"]["qwen3b"]["set_valued_v2 - base"]
            self.assertEqual(p["symbol_pref"]["n_seeds"], 2)
            self.assertAlmostEqual(p["symbol_pref"]["mean"], -1.0, places=4)
            self.assertAlmostEqual(p["ascii_symbol"]["mean"], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
