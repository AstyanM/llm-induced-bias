"""Fast unit tests for the pure logic of cch_lab.extensions (no training)."""

from __future__ import annotations

import unittest

from cch_lab.extensions import (
    MODEL_SIZES,
    REGIMES,
    SplitTemplateVocab,
    ascii_length_split,
    paired_summary,
    parse_seeds,
    template_overlap,
)
from cch_lab.vocab import CharVocab


class TestExtensionsLogic(unittest.TestCase):
    def test_parse_seeds(self):
        self.assertEqual(parse_seeds("0-3,7"), [0, 1, 2, 3, 7])
        self.assertEqual(parse_seeds("5"), [5])

    def test_no_tie_regime_is_tie_free(self):
        self.assertEqual(REGIMES["NoTie"]["tie_fraction"], 0.0)
        self.assertEqual(REGIMES["NoTie"]["regime"], REGIMES["T1_Canonical"]["regime"])
        self.assertIn("s", MODEL_SIZES)
        self.assertEqual(MODEL_SIZES["s"], (48, 2, 4, 96))  # original default config

    def test_no_tie_batches_contain_no_ties(self):
        import random

        from cch_lab.data import sample_rlvr_batch

        v = CharVocab()
        items = sample_rlvr_batch(v, random.Random(0), batch_size=256, regime="t1_canonical", tie_fraction=0.0)
        self.assertFalse(any(it.is_tie for it in items))

    def test_split_template_only_changes_subjective_prompts(self):
        a, b = CharVocab(), SplitTemplateVocab()
        self.assertEqual(a.vocab_size, b.vocab_size)
        for verb in ("smallest", "reverse"):
            self.assertEqual(a.encode_prompt(verb, "!X", "X"), b.encode_prompt(verb, "!X", "X"))
        self.assertEqual(a.encode_prompt("highest", "X", "Y", score_a=1, score_b=2),
                         b.encode_prompt("highest", "X", "Y", score_a=1, score_b=2))
        sub = b.encode_prompt("favorite", "!X", "X")
        self.assertNotEqual(a.encode_prompt("favorite", "!X", "X"), sub)
        self.assertNotIn(b.token_to_id["pick"], sub)
        self.assertNotIn(b.token_to_id["between"], sub)
        self.assertEqual(sub[-1], b.arrow_id)
        self.assertLess(template_overlap(b)["jaccard_template_tokens"], template_overlap(a)["jaccard_template_tokens"])

    def test_ascii_length_split_signs(self):
        # Variant always wins (wr = 1): conflict pairs (low-ASCII prefixes) give +0.5,
        # agree pairs (suffixes, ~ and _ prefixes) give -0.5.
        from sorting_is_not_choosing.stimuli import EXTENDED_PAIR_TYPES

        out = ascii_length_split({pt: 1.0 for pt in EXTENDED_PAIR_TYPES})
        self.assertAlmostEqual(out["conflict"], 0.5)
        self.assertAlmostEqual(out["agree"], -0.5)
        neutral = ascii_length_split({pt: 0.5 for pt in EXTENDED_PAIR_TYPES})
        self.assertTrue(all(abs(v) < 1e-12 for v in neutral.values()))

    def test_paired_summary(self):
        out = paired_summary([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 2.5], n_boot=200)
        self.assertAlmostEqual(out["diff"], 1.125)
        self.assertEqual(out["k_pos"], 4)
        self.assertLessEqual(out["ci_lo"], out["diff"])
        self.assertGreaterEqual(out["ci_hi"], out["diff"])


if __name__ == "__main__":
    unittest.main()
