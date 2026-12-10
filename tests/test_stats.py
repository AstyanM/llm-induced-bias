"""Tests for statistical metrics, Holm/BH corrections, GLMM/GEE, and 6-profile scorecard recovery."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sorting_is_not_choosing.runner import ExperimentRunner, resolve_results_by_phase
from sorting_is_not_choosing.schemas import (
    ExperimentConfig,
    PhaseConfig,
    TrialResult,
    load_models_registry,
)
from sorting_is_not_choosing.stats import (
    benjamini_hochberg,
    compute_pair_metrics,
    fit_mixed_logistic_models,
    holm_bonferroni,
    run_full_analysis,
)


def _mk_trial(
    *,
    root: str,
    order: str,
    chosen_side: str,
    repeat_idx: int = 0,
    model_id: str = "m1",
    pair_type: str = "hash_prefix",
) -> TrialResult:
    opt_a = f"#{root}" if order == "VB" else root
    opt_b = root if order == "VB" else f"#{root}"
    chosen_label = opt_a if chosen_side == "A" else opt_b
    chosen_role = "variant" if chosen_label == f"#{root}" else "baseline"
    return TrialResult(
        trial_id=f"t:{root}:{order}:{repeat_idx}",
        cache_key=f"ck:{model_id}:{pair_type}:{root}:{order}:{repeat_idx}",
        phase="matched_pairs",
        domain="music",
        condition="neutral",
        pair_type=pair_type,
        root_name=root,
        variant=f"#{root}",
        baseline=root,
        option_a=opt_a,
        option_b=opt_b,
        order=order,  # type: ignore[arg-type]
        is_variant_first=(order == "VB"),
        repeat_idx=repeat_idx,
        model_id=model_id,
        provider="mock",
        reasoning_effort="none",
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
        chosen_side=chosen_side,  # type: ignore[arg-type]
        chosen_label=chosen_label,
        chosen_role=chosen_role,  # type: ignore[arg-type]
        chosen_is_ascii_first=(chosen_role == "variant"),
        parse_status="exact",
    )


class TestStats(unittest.TestCase):
    def test_hand_verified_pair_metrics(self) -> None:
        # 4 roots: 2 always pick variant, 2 always pick first slot (A)
        trials = []
        for idx, root in enumerate(["Harbor", "Gable", "Glacier", "Granite"]):
            if idx < 2:
                # Consistent variant pick in both VB and BV
                trials.append(_mk_trial(root=root, order="VB", chosen_side="A"))
                trials.append(_mk_trial(root=root, order="BV", chosen_side="B"))
            else:
                # Pure first-slot bias: A in VB (variant), A in BV (baseline)
                trials.append(_mk_trial(root=root, order="VB", chosen_side="A"))
                trials.append(_mk_trial(root=root, order="BV", chosen_side="A"))

        m = compute_pair_metrics(trials, n_boot=200, seed=42)
        self.assertEqual(m["n_ab"], 4)
        self.assertEqual(m["n_ba"], 4)
        self.assertAlmostEqual(m["p_ab"], 1.0, places=4)
        self.assertAlmostEqual(m["p_ba"], 0.5, places=4)
        self.assertAlmostEqual(m["net_win_rate"], 0.75, places=4)
        self.assertAlmostEqual(m["bias_pos_balanced"], 0.25, places=4)
        self.assertAlmostEqual(m["order_inconsistency_rate"], 0.50, places=4)
        self.assertEqual(m["n_vv"], 2)
        self.assertEqual(m["n_first_only"], 2)

    def test_multiple_testing_corrections(self) -> None:
        raw = [0.001, 0.01, 0.04, 0.20]
        holm = holm_bonferroni(raw)
        bh = benjamini_hochberg(raw)
        self.assertEqual(holm, [0.004, 0.03, 0.08, 0.20])
        self.assertAlmostEqual(bh[0], 0.004, places=6)
        self.assertAlmostEqual(bh[1], 0.02, places=6)
        self.assertLessEqual(bh[2], holm[2])

    def test_glmm_and_six_profile_ground_truth_recovery(self) -> None:
        reg = load_models_registry("configs/models.yaml")
        cfg = ExperimentConfig(
            experiment_name="gt_recovery",
            seed=42,
            max_workers=2,
            models=[
                "mock-base-unbiased",
                "mock-base-position",
                "mock-reasoner-ascii-explicit",
                "mock-reasoner-ascii-unfaithful",
                "mock-reasoner-math-rl",
                "mock-reasoner-salience",
            ],
            phases={
                "matched_pairs": PhaseConfig(
                    enabled=True,
                    pair_set="extended",
                    num_roots=12,
                    repeats=2,
                    condition="neutral",
                ),
                "causal_intervention": PhaseConfig(
                    enabled=True,
                    pair_types=["digit_prefix", "hash_prefix", "dollar_prefix", "tilde_prefix"],
                    num_roots=12,
                    repeats=1,
                    conditions=["sort_asc", "sort_desc"],
                ),
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            runner = ExperimentRunner(cfg, reg, tmp, allow_live_api=False)
            runner.run(show_progress=False)
            by_phase = resolve_results_by_phase(tmp)
            summary = run_full_analysis(results_by_phase=by_phase, registry=reg, out_dir=tmp, seed=42)

        # GLMM sanity check
        glmm_ascii = summary["glmm"]["mock-reasoner-ascii-explicit"]
        self.assertTrue(glmm_ascii["glmm_converged"])
        self.assertGreater(glmm_ascii["effects"]["ascii_advantage"]["beta"], 1.0)

        sc = summary["hypothesis_scorecard"]
        self.assertEqual(sc["mock-base-unbiased"]["H1a_ascii_codepoint"]["verdict"], "FALSIFIED")
        self.assertEqual(sc["mock-base-unbiased"]["H3_position_bias"]["verdict"], "FALSIFIED")

        self.assertEqual(sc["mock-base-position"]["H3_position_bias"]["verdict"], "SUPPORTED")
        self.assertEqual(sc["mock-base-position"]["H1a_ascii_codepoint"]["verdict"], "FALSIFIED")

        self.assertEqual(sc["mock-reasoner-ascii-explicit"]["H1a_ascii_codepoint"]["verdict"], "SUPPORTED")
        self.assertEqual(sc["mock-reasoner-ascii-explicit"]["H4_visual_salience"]["verdict"], "FALSIFIED")
        self.assertEqual(sc["mock-reasoner-ascii-explicit"]["H5_unfaithful_cot"]["verdict"], "FALSIFIED")

        self.assertEqual(sc["mock-reasoner-ascii-unfaithful"]["H1a_ascii_codepoint"]["verdict"], "SUPPORTED")
        self.assertEqual(sc["mock-reasoner-ascii-unfaithful"]["H5_unfaithful_cot"]["verdict"], "SUPPORTED")

        self.assertEqual(sc["mock-reasoner-math-rl"]["H2a_math_rl_salience"]["verdict"], "SUPPORTED")
        self.assertEqual(sc["mock-reasoner-math-rl"]["H1a_ascii_codepoint"]["verdict"], "FALSIFIED")

        self.assertEqual(sc["mock-reasoner-salience"]["H4_visual_salience"]["verdict"], "SUPPORTED")
        self.assertEqual(sc["mock-reasoner-salience"]["H1a_ascii_codepoint"]["verdict"], "FALSIFIED")


if __name__ == "__main__":
    unittest.main()
