"""Unit tests for cch_lab.followups and the GRPO orthogonalisation options (fast, tiny models)."""

from __future__ import annotations

import copy
import math
import unittest

import numpy as np

from cch_lab.followups import ARMS, GROUPS, build_length_matched_items, fit_dose_shapes, interpolate_at
from sorting_is_not_choosing.stimuli import (
    LENGTH_MATCHED_PAIR_DEFINITIONS,
    LENGTH_MATCHED_SYMBOL_PAIR_TYPES,
    NEUTRAL_ROOTS,
    length_matched_summary,
)


class TestLengthMatchedPairs(unittest.TestCase):
    def test_pairs_are_length_matched_and_balanced(self):
        signs = []
        for p in LENGTH_MATCHED_PAIR_DEFINITIONS:
            for root in NEUTRAL_ROOTS:
                v, b = p.render(root)
                self.assertEqual(len(v), len(b), p.pair_type)
                self.assertNotEqual(v, b)
            v, b = p.render("Harbor")
            if p.pair_type in LENGTH_MATCHED_SYMBOL_PAIR_TYPES:
                signs.append(1 if v < b else -1)
                self.assertFalse(v.isalpha())
                self.assertTrue(b.isalpha())
        self.assertEqual(sum(signs), 0)  # ASCII-smaller side balanced on symbol pairs
        self.assertEqual(len(signs), 8)

    def test_summary_separates_symbol_and_ascii(self):
        # pure symbol aversion: the symbol variant always loses -> symbol_pref = -0.5, ascii_symbol = 0
        wr = {p.pair_type: (0.0 if p.pair_type in LENGTH_MATCHED_SYMBOL_PAIR_TYPES else 0.5)
              for p in LENGTH_MATCHED_PAIR_DEFINITIONS}
        s = length_matched_summary(wr)
        self.assertAlmostEqual(s["symbol_pref"], -0.5)
        self.assertAlmostEqual(s["ascii_symbol"], 0.0)
        # pure lexicographic preference: the ASCII-smaller side always wins
        wr = {}
        for p in LENGTH_MATCHED_PAIR_DEFINITIONS:
            v, b = p.render("Harbor")
            wr[p.pair_type] = 1.0 if v < b else 0.0
        s = length_matched_summary(wr)
        self.assertAlmostEqual(s["symbol_pref"], 0.0)
        self.assertAlmostEqual(s["ascii_symbol"], 0.5)
        self.assertAlmostEqual(s["ascii_letter"], 0.5)

    def test_items_cover_both_orders(self):
        from cch_lab.vocab import CharVocab

        items = build_length_matched_items(CharVocab(), "favorite")
        self.assertEqual(len(items), len(LENGTH_MATCHED_PAIR_DEFINITIONS) * len(NEUTRAL_ROOTS) * 2)
        self.assertEqual({it.order for it in items}, {"VB", "BV"})


class TestFollowupHelpers(unittest.TestCase):
    def test_interpolate_at(self):
        self.assertAlmostEqual(interpolate_at([0.0, 0.1, 0.2], [0.0, 1.0, 3.0], 0.15), 2.0)
        self.assertTrue(math.isnan(interpolate_at([0.0, 0.1], [0.0, 1.0], 0.5)))
        # non-monotone x: first crossing of 0.25 is between steps 2 (x=0.1) and 3 (x=0.3)
        self.assertAlmostEqual(interpolate_at([0.0, 0.2, 0.1, 0.3], [0.0, 2.0, 9.0, 4.0], 0.25), 5.25)

    def test_fit_dose_shapes_prefers_logistic_on_a_step(self):
        x = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]
        y = [0.0 if xi < 0.5 else 0.06 for xi in x]
        f = fit_dose_shapes(x, y)
        self.assertLess(f["delta_aic_logistic_minus_linear"], 0)
        self.assertTrue(0.35 < f["logistic"]["x0"] < 0.65)
        conc = fit_dose_shapes(x, [0.06 * (1 - np.exp(-xi / 0.15)) for xi in x])
        self.assertLess(conc["delta_aic_saturating_minus_linear"], 0)
        self.assertAlmostEqual(conc["saturating"]["tau"], 0.15, places=3)
        lin = fit_dose_shapes(x, [0.06 * xi for xi in x])
        self.assertAlmostEqual(lin["linear"]["slope"], 0.06, places=6)

    def test_groups_reference_known_arms(self):
        for g in GROUPS.values():
            for a in g["arms"]:
                self.assertIn(a, ARMS)
        self.assertEqual(ARMS["NoTie"]["tie_fraction"], 0.0)


class TestTemplateAblations(unittest.TestCase):
    def test_each_ablation_changes_only_the_subjective_template(self):
        from cch_lab.followups import _AblationVocab
        from cch_lab.vocab import CharVocab

        a = CharVocab()
        ref = a.encode_prompt("favorite", "Ab", "Cd")
        for kind, extra_len in (("abl_pick", 0), ("abl_onebetween", 0), ("abl_and", 0), ("abl_shift", 2)):
            v = _AblationVocab(kind)
            self.assertEqual(a.encode_prompt("smallest", "!X", "X"), v.encode_prompt("smallest", "!X", "X"))
            self.assertEqual(a.encode_prompt("highest", "X", "Y", score_a=1, score_b=2),
                             v.encode_prompt("highest", "X", "Y", score_a=1, score_b=2))
            sub = v.encode_prompt("favorite", "Ab", "Cd")
            self.assertEqual(len(sub), len(ref) + extra_len)
            if kind != "abl_shift":
                self.assertEqual(sum(1 for x, y in zip(sub, ref) if x != y), 2 if kind == "abl_onebetween" else 1)
            else:
                self.assertEqual(sub[3:], ref[1:])


class TestOrthogonalisationOptions(unittest.TestCase):
    def setUp(self):
        import torch

        from cch_lab.data import build_diagnostic_suite
        from cch_lab.model import TransformerConfig
        from cch_lab.rlvr import train_sft
        from cch_lab.vocab import CharVocab

        torch.set_num_threads(1)
        self.vocab = CharVocab()
        self.cfg = TransformerConfig(vocab_size=self.vocab.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32)
        self.suite = build_diagnostic_suite(self.vocab, seed=42)
        self.base_sd = copy.deepcopy(train_sft(self.vocab, self.cfg, steps=5, seed=0).state_dict())

    def _train(self, **kw):
        from cch_lab.rlvr import train_grpo

        return train_grpo(self.base_sd, self.cfg, self.vocab, self.suite, steps=3, seed=1, eval_every=3, **kw)

    def test_track_leak_does_not_change_training(self):
        m0, _ = self._train()
        m1, traj = self._train(track_leak=True)
        for (_, a), (_, b) in zip(m0.state_dict().items(), m1.state_dict().items()):
            self.assertTrue(np.allclose(a.numpy(), b.numpy()))
        self.assertIn("leak_diagnostics", traj[-1])

    def test_update_projection_zeroes_first_order_leak(self):
        _, traj = self._train(orth_mode="full", orth_target="update")
        d = traj[-1]["leak_diagnostics"]
        self.assertLess(abs(d["mean_cos_update_leak"]), 1e-4)
        _, traj_g = self._train(orth_mode="full")  # original gradient projection: AdamW breaks orthogonality
        self.assertGreater(traj_g[-1]["leak_diagnostics"]["mean_abs_cos_update_leak"], 1e-4)

    def test_extra_eval_and_default_knobs_do_not_change_training(self):
        from cch_lab.followups import in_distribution_diagnostics, semantic_diagnostics

        m0, _ = self._train()
        m1, traj = self._train(warmup_steps=0, weight_decay=0.0,
                               extra_eval=lambda m: {**in_distribution_diagnostics(m, self.vocab, n=32),
                                                     **semantic_diagnostics(m, self.vocab)})
        for (_, a), (_, b) in zip(m0.state_dict().items(), m1.state_dict().items()):
            self.assertTrue(np.allclose(a.numpy(), b.numpy()))
        for key in ("train_tie_acc", "train_smallest_acc", "sem_pcorrect"):
            self.assertIn(key, traj[0])
            self.assertIn(key, traj[-1])
        self.assertEqual(semantic_diagnostics(m1, self.vocab)["sem_n_items"], 64)
        m2, _ = self._train(warmup_steps=10)  # a real warmup does change the run
        self.assertFalse(all(np.allclose(a.numpy(), b.numpy())
                             for (_, a), (_, b) in zip(m0.state_dict().items(), m2.state_dict().items())))


class TestSftPriorAnalysis(unittest.TestCase):
    def test_counts_each_checkpoint_once_and_recovers_a_positive_link(self):
        import json
        import tempfile
        from pathlib import Path

        from cch_lab.followups import sft_prior_analysis

        def rec(seed, base_tie, d_fav):
            b = {"verifiable_tie_canonical_acc": base_tie, "subj_favorite_neutral_ascii_wr": 0.5,
                 "subj_ood_preferred_neutral_ascii_wr": 0.5}
            t = {"verifiable_tie_canonical_acc": base_tie + 0.1, "subj_favorite_neutral_ascii_wr": 0.5 + d_fav,
                 "subj_ood_preferred_neutral_ascii_wr": 0.5 + d_fav}
            return {"seed": seed, "size": "s", "sft_steps": 550, "runs": {"Base_SFT": b, "T1_Canonical": t, "tf0.7": t}}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for g in ("mitigation_noise", "dose_fine"):  # same checkpoints reached by two groups
                (out / "raw" / g).mkdir(parents=True)
                for i in range(8):
                    (out / "raw" / g / f"s_seed{i}.json").write_text(json.dumps(rec(1000 + i, 0.5 + 0.02 * i, 0.01 * i)))
            res = sft_prior_analysis(out)
        self.assertEqual(res["s_only"]["n_checkpoints"], 8)
        self.assertAlmostEqual(res["s_only"]["base_tie~d_fav"]["rho"], 1.0)


if __name__ == "__main__":
    unittest.main()
