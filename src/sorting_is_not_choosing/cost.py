"""Pre-run cost estimation, token accounting, and thread-safe BudgetGuard."""

from __future__ import annotations

import math
import threading
from collections import defaultdict

from sorting_is_not_choosing.schemas import (
    CostEstimateReport,
    CostLineItem,
    ModelSpec,
    ModelsRegistry,
    TrialSpec,
)


class BudgetExceededError(RuntimeError):
    """Raised before dispatching a call that would exceed `max_budget_usd`."""


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively (~3.8 chars/token + chat wrapper overhead)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.8))


def estimate_trial_tokens(trial: TrialSpec, model_spec: ModelSpec) -> tuple[int, int, int]:
    """Return `(est_input_tokens, est_output_tokens, est_reasoning_tokens)` for a trial."""
    # Add ~14 tokens for chat role framing
    in_tok = 14 + estimate_tokens(trial.system_prompt) + estimate_tokens(trial.user_prompt)
    # Visible answer is almost always 1-10 tokens; use 12 as conservative estimate
    out_tok = min(trial.max_output_tokens, 12)
    reas_tok = int(model_spec.reasoning_tokens_estimate.get(trial.reasoning_effort, 0))
    return in_tok, out_tok, reas_tok


def compute_actual_cost_usd(
    model_spec: ModelSpec,
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int = 0,
) -> float:
    """Compute USD cost from token counts and model pricing rates."""
    if model_spec.provider == "mock":
        return 0.0
    in_cost = (max(0, input_tokens) / 1_000_000.0) * model_spec.input_cost_per_1m_usd
    out_cost = (max(0, output_tokens) / 1_000_000.0) * model_spec.output_cost_per_1m_usd
    r_rate = model_spec.reasoning_cost_per_1m_usd or model_spec.output_cost_per_1m_usd
    reas_cost = (max(0, reasoning_tokens) / 1_000_000.0) * r_rate
    return round(in_cost + out_cost + reas_cost, 8)


def estimate_run_cost(
    *,
    experiment_name: str,
    trials: list[TrialSpec],
    registry: ModelsRegistry,
    cached_keys: set[str],
    max_budget_usd: float,
) -> CostEstimateReport:
    """Estimate total and uncached costs across `(model_id, phase)` slices."""
    buckets: dict[tuple[str, str], dict[str, int | float | str]] = defaultdict(
        lambda: {
            "provider": "",
            "total_trials": 0,
            "cached_trials": 0,
            "uncached_trials": 0,
            "est_input_tokens": 0,
            "est_output_tokens": 0,
            "est_reasoning_tokens": 0,
            "est_cost_usd": 0.0,
            "cached_saved_usd": 0.0,
        }
    )

    seen_uncached_keys: set[str] = set()
    for tr in trials:
        spec = registry.models[tr.model_id]
        b = buckets[(tr.model_id, tr.phase)]
        b["provider"] = spec.provider
        b["total_trials"] = int(b["total_trials"]) + 1
        in_tok, out_tok, reas_tok = estimate_trial_tokens(tr, spec)
        trial_cost = compute_actual_cost_usd(spec, in_tok, out_tok, reas_tok)

        if tr.cache_key in cached_keys or tr.cache_key in seen_uncached_keys:
            b["cached_trials"] = int(b["cached_trials"]) + 1
            b["cached_saved_usd"] = float(b["cached_saved_usd"]) + trial_cost
        else:
            seen_uncached_keys.add(tr.cache_key)
            b["uncached_trials"] = int(b["uncached_trials"]) + 1
            b["est_input_tokens"] = int(b["est_input_tokens"]) + in_tok
            b["est_output_tokens"] = int(b["est_output_tokens"]) + out_tok
            b["est_reasoning_tokens"] = int(b["est_reasoning_tokens"]) + reas_tok
            b["est_cost_usd"] = float(b["est_cost_usd"]) + trial_cost

    line_items: list[CostLineItem] = []
    for (model_id, phase), data in sorted(buckets.items()):
        line_items.append(
            CostLineItem(
                model_id=model_id,
                provider=str(data["provider"]),
                phase=phase,
                total_trials=int(data["total_trials"]),
                cached_trials=int(data["cached_trials"]),
                uncached_trials=int(data["uncached_trials"]),
                est_input_tokens=int(data["est_input_tokens"]),
                est_output_tokens=int(data["est_output_tokens"]),
                est_reasoning_tokens=int(data["est_reasoning_tokens"]),
                est_cost_usd=round(float(data["est_cost_usd"]), 6),
                cached_saved_usd=round(float(data["cached_saved_usd"]), 6),
            )
        )

    total_est = round(sum(li.est_cost_usd for li in line_items), 6)
    total_saved = round(sum(li.cached_saved_usd for li in line_items), 6)
    total_cached = sum(li.cached_trials for li in line_items)
    total_uncached = sum(li.uncached_trials for li in line_items)

    return CostEstimateReport(
        experiment_name=experiment_name,
        total_trials=len(trials),
        cached_trials=total_cached,
        uncached_trials=total_uncached,
        total_est_cost_usd=total_est,
        total_cached_saved_usd=total_saved,
        max_budget_usd=max_budget_usd,
        within_budget=(total_est <= max_budget_usd + 1e-12),
        line_items=line_items,
    )


def format_cost_report(report: CostEstimateReport) -> str:
    """Format a human-readable cost estimate table."""
    lines = [
        f"=== Cost Estimate: {report.experiment_name} ===",
        f"Trials: {report.total_trials} total | {report.cached_trials} cached/dedup | {report.uncached_trials} to run",
        f"Estimated uncached cost: ${report.total_est_cost_usd:.4f} USD (budget cap: ${report.max_budget_usd:.4f} USD)",
        f"Estimated cache savings: ${report.total_cached_saved_usd:.4f} USD",
        f"Within budget: {report.within_budget}",
        "",
        f"{'Model':<32} {'Phase':<20} {'Run':>6} {'Cache':>6} {'InTok':>9} {'ReasTok':>9} {'EstUSD':>10}",
        "-" * 98,
    ]
    for li in report.line_items:
        lines.append(
            f"{li.model_id:<32} {li.phase:<20} {li.uncached_trials:>6} {li.cached_trials:>6} "
            f"{li.est_input_tokens:>9} {li.est_reasoning_tokens:>9} ${li.est_cost_usd:>9.4f}"
        )
    lines.append("")
    lines.append(f"NOTE: {report.disclaimer}")
    return "\n".join(lines)


class BudgetGuard:
    """Thread-safe pre-flight budget reservation and spending tracker."""

    def __init__(self, max_budget_usd: float, initial_spent_usd: float = 0.0) -> None:
        self.max_budget_usd = float(max_budget_usd)
        self._spent_usd = float(initial_spent_usd)
        self._reserved_usd = 0.0
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return self._reserved_usd

    def reserve(self, est_usd: float) -> None:
        """Reserve `est_usd` before an API request or raise `BudgetExceededError`."""
        est = max(0.0, float(est_usd))
        with self._lock:
            if est > 0.0 and (self._spent_usd + self._reserved_usd + est > self.max_budget_usd + 1e-12):
                raise BudgetExceededError(
                    f"Budget cap ${self.max_budget_usd:.4f} would be exceeded "
                    f"(spent=${self._spent_usd:.4f}, reserved=${self._reserved_usd:.4f}, next=${est:.4f})"
                )
            self._reserved_usd += est

    def commit(self, est_usd: float, actual_usd: float) -> None:
        """Release reservation `est_usd` and record `actual_usd`."""
        est = max(0.0, float(est_usd))
        act = max(0.0, float(actual_usd))
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - est)
            self._spent_usd += act

    def release(self, est_usd: float) -> None:
        """Release reservation `est_usd` after an aborted or failed call."""
        est = max(0.0, float(est_usd))
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - est)
