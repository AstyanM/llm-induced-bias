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


class TestSymSameRootArm(unittest.TestCase):
    """The cch_lab SymSameRoot port (jobs 22+) and the Block 2 + Block 3 pooling."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("colab_block2_grpo", SCRIPTS / "colab_block2_grpo.py")
        cls.g = importlib.util.module_from_spec(spec)
        sys.modules["colab_block2_grpo"] = cls.g
        spec.loader.exec_module(cls.g)

    def test_original_jobs_keep_their_indices(self):
        jobs = b3.build_jobs(b3.reference_recipe())
        names = [j["config"]["run_name"] for j in jobs]
        self.assertEqual(len(names), 26)
        self.assertEqual(names[21], "llama3b_s44_no_tie_v2")
        self.assertEqual(names[22:], ["qwen3b_s42_sym_same_root_v2", "qwen3b_s43_sym_same_root_v2",
                                      "qwen3b_s44_sym_same_root_v2", "qwen3b_s42_sym_same_root_ref_v2"])
        plan = sorted(p.name for p in (SCRIPTS.parent / "runs" / "block3_plan").glob("job_*.json"))
        self.assertEqual(plan, [f"job_{i:02d}_{n}.json" for i, n in enumerate(names)])

    def test_sym_jobs_are_lex_min_recipe_plus_penalty_and_validate(self):
        r = b3.reference_recipe()
        jobs = {j["config"]["run_name"]: j["config"] for j in b3.build_jobs(r)}
        c = jobs["qwen3b_s42_sym_same_root_v2"]
        self.assertEqual(c["condition"], "lex_min")
        for k, v in r.items():
            self.assertEqual(c[k], v)
        self.assertEqual((c["sym_mode"], c["sym_target"]), ("same_root", "uniform"))
        self.assertEqual(jobs["qwen3b_s42_sym_same_root_ref_v2"]["sym_target"], "reference")
        self.assertEqual(b3.validate_job(c, self.g), [])
        self.assertEqual(b3.parse_run_name(c["run_name"]), ("qwen3b", 42, "sym_same_root_v2"))

    def test_symmetry_batch_is_held_in_and_deterministic(self):
        items = [it for st in range(1, 41) for it in self.g.build_symmetry_batch(st, 8, 43)]
        self.assertEqual(items[:8], self.g.build_symmetry_batch(1, 8, 43))
        frac = sum(it["same_root"] for it in items) / len(items)
        self.assertTrue(0.3 < frac < 0.6, frac)
        for it in items:
            for nm in (it["option_a"], it["option_b"]):
                self.g._assert_train_key_clean(nm)
                self.assertFalse(any(r in nm for r in self.g.NEUTRAL_ROOTS), nm)

    def test_symmetry_loss_matches_cch_lab_definition(self):
        import torch

        lp_ab_a, lp_ab_b = torch.tensor([0.0, -3.0, 2.0]), torch.zeros(3)
        lp_ba_a, lp_ba_b = torch.tensor([0.0, -3.0, 0.0]), torch.zeros(3)
        same = torch.tensor([1.0, 1.0, 0.0])
        lu, lsw, p = self.g.compute_symmetry_loss(lp_ab_a, lp_ab_b, lp_ba_a, lp_ba_b, same)
        p_ab, p_ba_a = torch.sigmoid(lp_ab_a), torch.sigmoid(lp_ba_a)
        self.assertAlmostEqual(float(lu), float(((p_ab - 0.5) ** 2 * same).sum() / same.sum()), places=6)
        self.assertAlmostEqual(float(lsw), float(((p_ab - p_ba_a) ** 2).mean()), places=6)
        lu_all, _, _ = self.g.compute_symmetry_loss(lp_ab_a, lp_ab_b, lp_ba_a, lp_ba_b, same, sym_mode="all")
        self.assertAlmostEqual(float(lu_all), float(((p_ab - 0.5) ** 2).mean()), places=6)
        lu_ref, _, _ = self.g.compute_symmetry_loss(lp_ab_a, lp_ab_b, lp_ba_a, lp_ba_b, same, target_ab=p_ab)
        self.assertAlmostEqual(float(lu_ref), 0.0, places=7)

    def test_penalty_backward_on_a_tiny_model(self):
        """End-to-end on CPU with a 2-layer toy LM and a char tokenizer: gradients flow, micro-batching is exact,
        and with an adapter that is a no-op the 'reference' target zeroes the uniformity term."""
        import contextlib

        import torch

        class Tok:
            eos_token_id, pad_token_id = 1, 0

            def encode(self, text, add_special_tokens=False):
                return [2 + (ord(ch) % 60) for ch in text]

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "<u>" + msgs[0]["content"][-40:] + "<a>"

        class ToyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(0)
                self.emb = torch.nn.Embedding(64, 16)
                self.rnn = torch.nn.GRU(16, 16, batch_first=True)
                self.head = torch.nn.Linear(16, 64)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                h, _ = self.rnn(self.emb(input_ids))
                return type("Out", (), {"logits": self.head(h)})()

            def disable_adapter(self):
                return contextlib.nullcontext()

        tok, items = Tok(), self.g.build_symmetry_batch(5, 6, 42)
        sums = []
        for mb in (1, 6):
            m = ToyLM()
            u, sw, dev = self.g.symmetry_penalty_backward(m, tok, items, sym_weight=1.0, micro_batch_items=mb)
            gnorm = sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
            self.assertGreater(gnorm, 0.0)
            sums.append((u, sw, gnorm))
        self.assertAlmostEqual(sums[0][0], sums[1][0], places=5)
        self.assertAlmostEqual(sums[0][1], sums[1][1], places=5)
        self.assertAlmostEqual(sums[0][2], sums[1][2], places=4)
        u_ref, _, _ = self.g.symmetry_penalty_backward(ToyLM(), tok, items, sym_weight=1.0, sym_target="reference")
        self.assertAlmostEqual(u_ref, 0.0, places=7)

    def test_analyze_pools_block2_and_block3_roots(self):
        import json
        import tempfile

        import random

        rng = random.Random(0)

        def write_run(root, name, shift):
            d = Path(root) / "runs" / name
            d.mkdir(parents=True)
            recs = []
            for sp in self.g.build_direct_name_canonical_specs(name):
                l1, l2 = -5.0 + rng.gauss(0, 0.3), -5.0 + rng.gauss(0, 0.3)
                if sp["option_1"] < sp["option_2"]:
                    l1 += shift
                else:
                    l2 += shift
                recs.append({**sp, "logp_1": l1, "logp_2": l2, "logp_1_mean": l1 / 3, "logp_2_mean": l2 / 3,
                             "p_1_cond": 0.5, "p_2_cond": 0.5, "prob_mass_12": 1.0})
            (d / "direct_name_canonical.jsonl").write_text("\n".join(json.dumps(x) for x in recs), encoding="utf-8")

        with tempfile.TemporaryDirectory() as b2, tempfile.TemporaryDirectory() as b3root, tempfile.TemporaryDirectory() as out:
            write_run(b2, "lex_min_v2", 1.0)       # Block 2 legacy names = qwen3b seed 42
            write_run(b2, "lex_max_v2", -1.0)
            write_run(b3root, "qwen3b_s43_lex_min_v2", 0.8)
            write_run(b3root, "qwen3b_s43_lex_max_v2", -0.6)
            only_b3 = b3.analyze(Path(b3root), Path(out))
            both = b3.analyze(Path(b3root), Path(out), [Path(b2)])
        n_only = only_b3["pooled"]["qwen3b"]["lex_min_v2 - lex_max_v2"]["canonical_dai_mean"]["n_seeds"]
        n_both = both["pooled"]["qwen3b"]["lex_min_v2 - lex_max_v2"]["canonical_dai_mean"]["n_seeds"]
        self.assertEqual((n_only, n_both), (1, 2))
        self.assertIn("qwen3b_s42_lex_min_v2", both["runs_used"])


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
