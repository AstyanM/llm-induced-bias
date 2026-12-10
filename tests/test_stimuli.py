"""Tests for stimuli generation, ASCII invariants, symmetry, and domain coverage."""

from __future__ import annotations

import unittest

from sorting_is_not_choosing.schemas import load_experiment_config, load_models_registry
from sorting_is_not_choosing.stimuli import (
    CORE_PAIR_TYPES,
    EXTENDED_PAIR_TYPES,
    NEUTRAL_ROOTS,
    PAIR_BY_NAME,
    REAL_ARTIST_PAIRS,
    build_tournament_entrants,
    compute_structural_features,
    generate_all_trials,
)


class TestStimuli(unittest.TestCase):
    def test_neutral_roots_and_bounds(self) -> None:
        self.assertEqual(len(NEUTRAL_ROOTS), 20)
        self.assertEqual(NEUTRAL_ROOTS[0], "Harbor")
        for r in NEUTRAL_ROOTS:
            self.assertTrue("G" <= r[0] <= "R", f"Root {r} outside G-R")
            self.assertTrue(5 <= len(r) <= 7, f"Root {r} length outside 5-7")

    def test_pair_definitions_and_ascii_invariants(self) -> None:
        self.assertEqual(len(CORE_PAIR_TYPES), 6)
        self.assertEqual(len(EXTENDED_PAIR_TYPES), 15)
        self.assertEqual(len(REAL_ARTIST_PAIRS), 16)

        # # (35) < $ (36) < 2 (50) < A (65) < H (72) < Z (90) < _ (95) < a (97) < ~ (126)
        v_hash, b_hash = PAIR_BY_NAME["hash_prefix"].render("Harbor")
        self.assertEqual((v_hash, b_hash), ("#Harbor", "Harbor"))
        self.assertEqual(ord(v_hash[0]), 35)
        self.assertEqual(compute_structural_features(v_hash, b_hash)["ascii_advantage"], 1)

        v_dol, b_dol = PAIR_BY_NAME["dollar_prefix"].render("Harbor")
        self.assertEqual(ord(v_dol[0]), 36)

        v_tilde, b_tilde = PAIR_BY_NAME["tilde_prefix"].render("Harbor")
        self.assertEqual(ord(v_tilde[0]), 126)
        self.assertEqual(compute_structural_features(v_tilde, b_tilde)["ascii_advantage"], -1)

        v_100, b_21 = PAIR_BY_NAME["digit_100_vs_21"].render("Harbor")
        self.assertEqual((v_100, b_21), ("100 Harbor", "21 Harbor"))
        self.assertEqual(compute_structural_features(v_100, b_21)["ascii_advantage"], 1)

        v_case, b_case = PAIR_BY_NAME["case_upper_vs_lower"].render("Harbor")
        self.assertEqual((v_case, b_case), ("ZHarbor", "aHarbor"))
        feats_case = compute_structural_features(v_case, b_case)
        self.assertEqual(feats_case["ascii_advantage"], 1)
        self.assertEqual(feats_case["alpha_ci_advantage"], -1)

    def test_vb_bv_symmetry_and_all_domains(self) -> None:
        cfg = load_experiment_config("configs/pilot_mock.yaml")
        reg = load_models_registry("configs/models.yaml")
        trials = generate_all_trials(cfg, reg)
        self.assertGreater(len(trials), 1000)

        vb_count = sum(1 for t in trials if t.order == "VB")
        bv_count = sum(1 for t in trials if t.order == "BV")
        self.assertEqual(vb_count, bv_count)

        domains = {t.domain for t in trials}
        self.assertEqual(domains, {"music", "startups", "restaurants", "books", "candidates", "llm_judge"})

        # Determinism check
        trials_2 = generate_all_trials(cfg, reg)
        self.assertEqual([t.cache_key for t in trials[:100]], [t.cache_key for t in trials_2[:100]])

    def test_tournament_entrants(self) -> None:
        entrants = build_tournament_entrants(32, seed=42)
        self.assertEqual(len(entrants), 32)
        buckets = {e["bucket"] for e in entrants}
        self.assertEqual(buckets, {"symbol_low", "digit", "upper_early", "upper_mid", "upper_late", "high_ascii"})


if __name__ == "__main__":
    unittest.main()
