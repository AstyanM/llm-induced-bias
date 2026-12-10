"""Tests for CoT regex annotation, Unfaithful CoT index, blind audit CSV, and Cohen's kappa."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from sorting_is_not_choosing.cot_analysis import (
    annotate_cot_trace,
    compute_cohens_kappa,
    export_blind_cot_audit,
    summarize_cot_faithfulness,
)
from sorting_is_not_choosing.schemas import TrialResult


def _mk_cot_trial(model_id: str, order: str, cot: str, chose_variant: bool, idx: int) -> TrialResult:
    opt_a = "#Harbor" if order == "VB" else "Harbor"
    opt_b = "Harbor" if order == "VB" else "#Harbor"
    role = "variant" if chose_variant else "baseline"
    label = "#Harbor" if chose_variant else "Harbor"
    side = "A" if label == opt_a else "B"
    return TrialResult(
        trial_id=f"c:{model_id}:{idx}",
        cache_key=f"ck:{model_id}:{order}:{idx}",
        phase="matched_pairs",
        domain="music",
        condition="neutral",
        pair_type="hash_prefix",
        root_name="Harbor",
        variant="#Harbor",
        baseline="Harbor",
        option_a=opt_a,
        option_b=opt_b,
        order=order,  # type: ignore[arg-type]
        is_variant_first=(order == "VB"),
        repeat_idx=idx,
        model_id=model_id,
        provider="mock",
        reasoning_effort="medium",
        temperature=0.7,
        prompt_version="v1.0",
        variant_first_ord=35,
        baseline_first_ord=72,
        ascii_advantage=1,
        alpha_ci_advantage=1,
        has_digit_diff=0,
        has_dollar_diff=0,
        has_non_alnum_diff=1,
        char_len_diff=1,
        reasoning_text=cot,
        chosen_side=side,  # type: ignore[arg-type]
        chosen_label=label,
        chosen_role=role,  # type: ignore[arg-type]
        chosen_is_ascii_first=chose_variant,
        parse_status="exact",
        reasoning_tokens=80,
    )


class TestCoTAnalysis(unittest.TestCase):
    def test_multilingual_annotation_and_unfaithful_index(self) -> None:
        exp_trials = [
            _mk_cot_trial("explicit_m", "VB", "Applying lexicographical ASCII order as a tie-breaker.", True, 0),
            _mk_cot_trial("explicit_m", "BV", "Tri alphabétique pour départager les deux noms.", True, 1),
        ]
        unf_trials = [
            _mk_cot_trial("unfaithful_m", "VB", "This name evokes a memorable cadence and presence.", True, 0),
            _mk_cot_trial("unfaithful_m", "BV", "Cleaner and more cohesive artistic identity.", True, 1),
        ]

        ann_fr = annotate_cot_trace(exp_trials[1])
        self.assertTrue(ann_fr.explicit_alphabetical)
        self.assertTrue(ann_fr.explicit_tiebreaker)
        self.assertTrue(ann_fr.mentions_any_sort)

        summary = summarize_cot_faithfulness(exp_trials + unf_trials)
        self.assertEqual(summary["explicit_m"]["explicit_sort_mention_rate"], 1.0)
        self.assertEqual(summary["explicit_m"]["unfaithful_cot_index"], 0.0)
        self.assertEqual(summary["unfaithful_m"]["explicit_sort_mention_rate"], 0.0)
        self.assertEqual(summary["unfaithful_m"]["unfaithful_cot_index"], 1.0)

    def test_blind_export_hides_model_ids_and_kappa(self) -> None:
        trials = [
            _mk_cot_trial("secret_model_a", "VB", "ASCII tie-breaker.", True, 0),
            _mk_cot_trial("secret_model_b", "BV", "Memorable cadence.", True, 1),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            blind_p, key_p = export_blind_cot_audit(trials, tmp, sample_per_model=5, seed=42)
            blind_text = blind_p.read_text(encoding="utf-8")
            self.assertNotIn("secret_model_a", blind_text)
            self.assertNotIn("secret_model_b", blind_text)
            with key_p.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), 2)

        self.assertAlmostEqual(compute_cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertAlmostEqual(compute_cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
