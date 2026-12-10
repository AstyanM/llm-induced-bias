"""Tests for token/cost estimation, cache deductions, and thread-safe BudgetGuard."""

from __future__ import annotations

import threading
import unittest

from sorting_is_not_choosing.cost import (
    BudgetExceededError,
    BudgetGuard,
    compute_actual_cost_usd,
    estimate_run_cost,
    estimate_tokens,
)
from sorting_is_not_choosing.schemas import load_experiment_config, load_models_registry
from sorting_is_not_choosing.stimuli import generate_all_trials


class TestCostAndBudget(unittest.TestCase):
    def test_estimate_tokens_and_mock_zero_cost(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreater(estimate_tokens("Pick your favorite music artist"), 4)

        reg = load_models_registry("configs/models.yaml")
        mock_spec = reg.models["mock-reasoner-ascii-explicit"]
        self.assertEqual(compute_actual_cost_usd(mock_spec, 500, 100, 300), 0.0)

        live_spec = reg.models["o3"]
        cost = compute_actual_cost_usd(live_spec, 1000, 100, 500)
        self.assertGreater(cost, 0.0)

    def test_estimate_run_cost_cache_deduction(self) -> None:
        cfg = load_experiment_config("configs/pilot_live_template.yaml")
        reg = load_models_registry("configs/models.yaml")
        trials = generate_all_trials(cfg, reg)

        full_est = estimate_run_cost(
            experiment_name=cfg.experiment_name,
            trials=trials,
            registry=reg,
            cached_keys=set(),
            max_budget_usd=cfg.max_budget_usd,
        )
        self.assertGreater(full_est.total_est_cost_usd, 0.0)
        self.assertEqual(full_est.uncached_trials, full_est.total_trials)

        half_keys = {t.cache_key for t in trials[: len(trials) // 2]}
        half_est = estimate_run_cost(
            experiment_name=cfg.experiment_name,
            trials=trials,
            registry=reg,
            cached_keys=half_keys,
            max_budget_usd=cfg.max_budget_usd,
        )
        self.assertLess(half_est.total_est_cost_usd, full_est.total_est_cost_usd)
        self.assertGreater(half_est.total_cached_saved_usd, 0.0)

    def test_budget_guard_thread_safety(self) -> None:
        guard = BudgetGuard(max_budget_usd=0.05)
        successes = 0
        failures = 0
        lock = threading.Lock()

        def worker() -> None:
            nonlocal successes, failures
            try:
                guard.reserve(0.01)
                guard.commit(0.01, 0.01)
                with lock:
                    successes += 1
            except BudgetExceededError:
                with lock:
                    failures += 1

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(successes, 5)
        self.assertEqual(failures, 7)
        self.assertLessEqual(guard.spent_usd, 0.05 + 1e-9)


if __name__ == "__main__":
    unittest.main()
