"""Unit tests for the pure logic of the GPU-ready scripts (block 3 replication, GSM8K/HumanEval non-regression)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b3 = _load("colab_block3_replication")
nr = _load("colab_nonregression_eval")


class TestBlock3Plan(unittest.TestCase):
    def test_recipe_is_copied_from_block2(self):
        r = b3.reference_recipe()
        self.assertEqual(r["total_steps"], 160)
        self.assertEqual(r["dataset_version"], "v2")
        self.assertEqual(r["mode"], "train_hybrid_rlvr")

    def test_jobs_only_change_model_seed_condition(self):
        r = b3.reference_recipe()
        jobs = b3.build_jobs(r)
        names = [j["config"]["run_name"] for j in jobs]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(jobs[0]["config"]["run_name"], "qwen3b_s42_no_tie_v2")  # P1 first
        self.assertNotIn("qwen3b_s42_lex_min_v2", names)  # already trained in Block 2
        for j in jobs:
            c = j["config"]
            if c.get("mode") == "base_eval":
                continue
            for k, v in r.items():
                self.assertEqual(c[k], v, (c["run_name"], k))
        self.assertEqual(sum(1 for n in names if n.endswith("no_tie_v2")), 6)

    def test_run_name_roundtrip(self):
        self.assertEqual(b3.parse_run_name(b3.run_name("llama3b", 43, "set_valued_v2")), ("llama3b", 43, "set_valued_v2"))
        self.assertEqual(b3.parse_run_name("lex_min_v2"), ("qwen3b", 42, "lex_min_v2"))
        self.assertIsNone(b3.parse_run_name("garbage"))

    def test_pool_over_seeds(self):
        p = b3.pool_over_seeds([1.0, 2.0, 3.0])
        self.assertAlmostEqual(p["mean"], 2.0)
        self.assertEqual(p["k_pos"], 3)
        self.assertLess(p["ci_lo"], 2.0)
        self.assertAlmostEqual(p["p_sign"], 0.25)


class TestNonRegression(unittest.TestCase):
    def test_number_extraction(self):
        self.assertEqual(nr.gsm8k_gold("blah\n#### 1,234"), "1234")
        self.assertEqual(nr.extract_final_number("so 3+4=7\n#### 7"), "7")
        self.assertEqual(nr.extract_final_number("the total is \\boxed{42}."), "42")
        self.assertEqual(nr.extract_final_number("The answer is $18.00."), "18")
        self.assertEqual(nr.extract_final_number("first 5 then 12"), "12")
        self.assertIsNone(nr.extract_final_number("no digits here"))
        self.assertEqual(nr.normalize_number("2.50"), "2.5")

    def test_humaneval_program_assembly_and_execution(self):
        prompt, test = "def f(x):\n    \"\"\"Double.\"\"\"\n", "def check(c):\n    assert c(2) == 4\n"
        self.assertTrue(nr.run_program(nr.humaneval_program(prompt, "    return 2 * x\n", test, "f"), 5))
        self.assertTrue(nr.run_program(nr.humaneval_program(prompt, "```python\ndef f(x):\n    return x + x\n```", test, "f"), 5))
        self.assertFalse(nr.run_program(nr.humaneval_program(prompt, "    return x\n", test, "f"), 5))

    def test_mcnemar_and_paired_diff(self):
        a, b = [1, 1, 1, 0, 1, 1], [1, 0, 0, 0, 1, 0]
        m = nr.mcnemar_exact(a, b)
        self.assertEqual((m["a_only"], m["b_only"]), (3, 0))
        self.assertAlmostEqual(m["p_mcnemar"], 0.25)
        d = nr.paired_accuracy_diff(a, b, n_boot=200)
        self.assertAlmostEqual(d["diff"], 0.5)

    def test_subsample_is_deterministic(self):
        self.assertEqual(nr.subsample(1319, 10), nr.subsample(1319, 10))
        self.assertEqual(len(nr.subsample(5, 10)), 5)


if __name__ == "__main__":
    unittest.main()
