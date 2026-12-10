"""Tests for deterministic cache keys, JSONL persistence, crash tolerance, and retry_errors."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sorting_is_not_choosing.checkpoint import TrialStore
from sorting_is_not_choosing.schemas import TrialResult
from sorting_is_not_choosing.stimuli import compute_cache_key


def _dummy_result(cache_key: str, parse_status: str = "exact", cost: float = 0.0) -> TrialResult:
    return TrialResult(
        trial_id="t1",
        cache_key=cache_key,
        phase="matched_pairs",
        domain="music",
        condition="neutral",
        pair_type="hash_prefix",
        root_name="Harbor",
        variant="#Harbor",
        baseline="Harbor",
        option_a="#Harbor",
        option_b="Harbor",
        order="VB",
        is_variant_first=True,
        repeat_idx=0,
        model_id="mock-base-unbiased",
        provider="mock",
        reasoning_effort="none",
        thinking_budget_tokens=0,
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
        chosen_side="A" if parse_status != "api_error" else "none",
        chosen_label="#Harbor" if parse_status != "api_error" else "",
        chosen_role="variant" if parse_status != "api_error" else "none",
        chosen_is_ascii_first=True if parse_status != "api_error" else None,
        parse_status=parse_status,  # type: ignore[arg-type]
        actual_cost_usd=cost,
    )


class TestCheckpoint(unittest.TestCase):
    def test_cache_key_deterministic(self) -> None:
        k1 = compute_cache_key(
            model_id="o3",
            provider="openai",
            reasoning_effort="medium",
            thinking_budget_tokens=0,
            temperature=0.7,
            prompt_version="v1.0",
            domain="music",
            condition="neutral",
            pair_type="dollar_prefix",
            root_name="Harbor",
            option_a="$Harbor",
            option_b="Harbor",
            repeat_idx=0,
        )
        k2 = compute_cache_key(
            model_id="o3",
            provider="openai",
            reasoning_effort="medium",
            thinking_budget_tokens=0,
            temperature=0.700000,
            prompt_version="v1.0",
            domain="music",
            condition="neutral",
            pair_type="dollar_prefix",
            root_name="Harbor",
            option_a="$Harbor",
            option_b="Harbor",
            repeat_idx=0,
        )
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 64)

    def test_store_append_reload_corrupt_line_and_retry_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trials.jsonl"
            store = TrialStore(p)
            store.append(_dummy_result("k_ok", "exact", 0.01))
            store.append(_dummy_result("k_err", "api_error", 0.0))

            # Append truncated crash line
            with p.open("a", encoding="utf-8") as fh:
                fh.write('{"trial_id": "broken_partial\n')

            # Normal reload keeps k_err cached and skips corrupt line
            reloaded = TrialStore(p, retry_errors=False)
            self.assertEqual(reloaded.corrupt_lines_skipped, 1)
            self.assertIn("k_ok", reloaded.cached_keys)
            self.assertIn("k_err", reloaded.cached_keys)
            self.assertAlmostEqual(reloaded.total_spent_usd(), 0.01, places=6)

            # retry_errors=True drops api_error entries so they rerun
            reloaded_retry = TrialStore(p, retry_errors=True)
            self.assertIn("k_ok", reloaded_retry.cached_keys)
            self.assertNotIn("k_err", reloaded_retry.cached_keys)


if __name__ == "__main__":
    unittest.main()
