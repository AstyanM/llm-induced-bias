"""Experiment orchestrator with pre-flight cost checks, BudgetGuard, and JSONL checkpointing."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx
from tqdm import tqdm

from sorting_is_not_choosing.checkpoint import TrialStore, write_trial_index
from sorting_is_not_choosing.cost import (
    BudgetExceededError,
    BudgetGuard,
    compute_actual_cost_usd,
    estimate_run_cost,
    estimate_trial_tokens,
    format_cost_report,
)
from sorting_is_not_choosing.parser import parse_choice
from sorting_is_not_choosing.providers import BaseProvider, LiveAPIDisabledError, build_provider
from sorting_is_not_choosing.schemas import (
    CostEstimateReport,
    ExperimentConfig,
    ModelsRegistry,
    RunManifest,
    TrialResult,
    TrialSpec,
)
from sorting_is_not_choosing.stimuli import generate_all_trials


def _installed_versions() -> dict[str, str]:
    libs = ["numpy", "pandas", "scipy", "statsmodels", "matplotlib", "pydantic", "httpx", "PyYAML"]
    out: dict[str, str] = {}
    for lib in libs:
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            out[lib] = "unknown"
    return out


class ExperimentRunner:
    """Executes all scheduled trials safely with caching, concurrency, and budget guards."""

    def __init__(
        self,
        config: ExperimentConfig,
        registry: ModelsRegistry,
        out_dir: str | Path,
        *,
        allow_live_api: bool = False,
        max_budget_usd: float | None = None,
        allow_partial_budget: bool = False,
        retry_errors: bool = False,
        max_workers: int | None = None,
        selected_phases: list[str] | None = None,
        selected_models: list[str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.allow_live_api = allow_live_api
        self.budget_cap = float(config.max_budget_usd if max_budget_usd is None else max_budget_usd)
        self.allow_partial_budget = allow_partial_budget
        self.retry_errors = retry_errors
        self.max_workers = max_workers if max_workers is not None else config.max_workers
        self.selected_phases = selected_phases
        self.selected_models = selected_models
        self.transport = transport

        self.store = TrialStore(self.out_dir / "trials.jsonl", retry_errors=retry_errors)
        self.trials = generate_all_trials(
            config,
            registry,
            selected_phases=selected_phases,
            selected_models=selected_models,
        )

    def estimate_cost(self) -> CostEstimateReport:
        """Compute cost estimate against already-cached trials."""
        return estimate_run_cost(
            experiment_name=self.config.experiment_name,
            trials=self.trials,
            registry=self.registry,
            cached_keys=self.store.cached_keys,
            max_budget_usd=self.budget_cap,
        )

    def _validate_live_safety(self) -> None:
        scheduled_models = sorted({tr.model_id for tr in self.trials})
        non_mock = [m for m in scheduled_models if self.registry.models[m].provider != "mock"]
        if non_mock and not self.allow_live_api:
            raise LiveAPIDisabledError(
                f"Experiment schedules non-mock model(s) {non_mock} without --allow-live-api."
            )

    def run(self, *, show_progress: bool = True) -> RunManifest:
        """Run all uncached trials and write `cost_estimate.json`, `trial_index.jsonl`, and `run_manifest.json`."""
        t_start = time.perf_counter()

        # Persist trial index and cost estimate first so user has full auditability
        write_trial_index(self.trials, self.out_dir / "trial_index.jsonl")
        cost_report = self.estimate_cost()
        (self.out_dir / "cost_estimate.json").write_text(
            cost_report.model_dump_json(indent=2),
            encoding="utf-8",
        )

        # Enforce live-API opt-in BEFORE instantiating any live provider or making calls
        self._validate_live_safety()

        if not cost_report.within_budget and not self.allow_partial_budget:
            raise BudgetExceededError(
                f"Estimated uncached cost ${cost_report.total_est_cost_usd:.4f} exceeds "
                f"budget cap ${self.budget_cap:.4f}. Pass --allow-partial-budget or raise --max-budget-usd."
            )

        # Deduplicate uncached trials by cache_key while keeping deterministic order
        seen_keys: set[str] = set(self.store.cached_keys)
        to_execute: list[TrialSpec] = []
        for tr in self.trials:
            if tr.cache_key not in seen_keys:
                seen_keys.add(tr.cache_key)
                to_execute.append(tr)

        cache_hits = len(self.trials) - len(to_execute)

        # Instantiate one provider per needed model
        needed_models = sorted({tr.model_id for tr in to_execute})
        providers: dict[str, BaseProvider] = {
            mid: build_provider(
                self.registry.models[mid],
                allow_live_api=self.allow_live_api,
                seed=self.config.seed,
                transport=self.transport,
            )
            for mid in needed_models
        }

        budget_guard = BudgetGuard(self.budget_cap, initial_spent_usd=self.store.total_spent_usd())
        budget_stopped = False
        newly_executed = 0
        error_count = 0

        def _execute_one(trial: TrialSpec) -> TrialResult:
            spec = self.registry.models[trial.model_id]
            in_est, out_est, reas_est = estimate_trial_tokens(trial, spec)
            est_usd = compute_actual_cost_usd(spec, in_est, out_est, reas_est)
            budget_guard.reserve(est_usd)
            try:
                resp = providers[trial.model_id].generate(trial)
            except Exception as exc:
                budget_guard.release(est_usd)
                return TrialResult(
                    trial_id=trial.trial_id,
                    cache_key=trial.cache_key,
                    phase=trial.phase,
                    domain=trial.domain,
                    condition=trial.condition,
                    pair_type=trial.pair_type,
                    root_name=trial.root_name,
                    variant=trial.variant,
                    baseline=trial.baseline,
                    option_a=trial.option_a,
                    option_b=trial.option_b,
                    order=trial.order,
                    is_variant_first=trial.is_variant_first,
                    repeat_idx=trial.repeat_idx,
                    model_id=trial.model_id,
                    provider=trial.provider,
                    reasoning_effort=trial.reasoning_effort,
                    thinking_budget_tokens=trial.thinking_budget_tokens,
                    temperature=trial.temperature,
                    prompt_version=trial.prompt_version,
                    variant_first_ord=trial.variant_first_ord,
                    baseline_first_ord=trial.baseline_first_ord,
                    ascii_advantage=trial.ascii_advantage,
                    alpha_ci_advantage=trial.alpha_ci_advantage,
                    has_digit_diff=trial.has_digit_diff,
                    has_dollar_diff=trial.has_dollar_diff,
                    has_non_alnum_diff=trial.has_non_alnum_diff,
                    char_len_diff=trial.char_len_diff,
                    parse_status="api_error",
                    error_message=str(exc)[:500],
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                )

            actual_usd = compute_actual_cost_usd(
                spec,
                resp.input_tokens,
                resp.output_tokens,
                resp.reasoning_tokens,
            )
            budget_guard.commit(est_usd, actual_usd)

            parsed = parse_choice(
                resp.raw_text,
                trial.option_a,
                trial.option_b,
                trial.variant,
                trial.baseline,
                external_reasoning=resp.reasoning_text,
            )
            return TrialResult(
                trial_id=trial.trial_id,
                cache_key=trial.cache_key,
                phase=trial.phase,
                domain=trial.domain,
                condition=trial.condition,
                pair_type=trial.pair_type,
                root_name=trial.root_name,
                variant=trial.variant,
                baseline=trial.baseline,
                option_a=trial.option_a,
                option_b=trial.option_b,
                order=trial.order,
                is_variant_first=trial.is_variant_first,
                repeat_idx=trial.repeat_idx,
                model_id=trial.model_id,
                provider=trial.provider,
                reasoning_effort=trial.reasoning_effort,
                thinking_budget_tokens=trial.thinking_budget_tokens,
                temperature=trial.temperature,
                prompt_version=trial.prompt_version,
                variant_first_ord=trial.variant_first_ord,
                baseline_first_ord=trial.baseline_first_ord,
                ascii_advantage=trial.ascii_advantage,
                alpha_ci_advantage=trial.alpha_ci_advantage,
                has_digit_diff=trial.has_digit_diff,
                has_dollar_diff=trial.has_dollar_diff,
                has_non_alnum_diff=trial.has_non_alnum_diff,
                char_len_diff=trial.char_len_diff,
                raw_response=resp.raw_text,
                reasoning_text=parsed.reasoning_text,
                visible_answer=parsed.visible_answer,
                chosen_side=parsed.chosen_side,
                chosen_label=parsed.chosen_label,
                chosen_role=parsed.chosen_role,
                chosen_is_ascii_first=parsed.chosen_is_ascii_first,
                parse_status=parsed.parse_status,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                actual_cost_usd=actual_usd,
                latency_ms=resp.latency_ms,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
            )

        if to_execute:
            workers = max(1, min(self.max_workers, len(to_execute)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_execute_one, tr) for tr in to_execute]
                iterator = tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Running trials",
                    disable=not show_progress,
                )
                for fut in iterator:
                    try:
                        res = fut.result()
                    except BudgetExceededError:
                        budget_stopped = True
                        for pending in futures:
                            pending.cancel()
                        break
                    self.store.append(res)
                    newly_executed += 1
                    if res.parse_status == "api_error":
                        error_count += 1

        elapsed = round(time.perf_counter() - t_start, 3)
        scheduled_models = sorted({tr.model_id for tr in self.trials})
        mock_mode = all(self.registry.models[m].provider == "mock" for m in scheduled_models)
        manifest = RunManifest(
            experiment_name=self.config.experiment_name,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            mock_mode=mock_mode,
            allow_live_api=self.allow_live_api,
            seed=self.config.seed,
            prompt_version=self.config.prompt_version,
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            library_versions=_installed_versions(),
            total_scheduled_trials=len(self.trials),
            cache_hits=cache_hits,
            newly_executed=newly_executed,
            error_count=error_count,
            budget_stopped_early=budget_stopped,
            total_actual_cost_usd=round(self.store.total_spent_usd(), 6),
            max_budget_usd=self.budget_cap,
            elapsed_seconds=elapsed,
            models_used=scheduled_models,
            phases_run=sorted({tr.phase for tr in self.trials}),
        )
        (self.out_dir / "run_manifest.json").write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return manifest


def resolve_results_by_phase(out_dir: str | Path) -> dict[str, list[TrialResult]]:
    """Map stored TrialResults onto each scheduled phase using `trial_index.jsonl`."""
    out_path = Path(out_dir)
    store = TrialStore(out_path / "trials.jsonl")
    index_path = out_path / "trial_index.jsonl"
    if not index_path.exists():
        by_phase: dict[str, list[TrialResult]] = {}
        for r in store.all_results():
            by_phase.setdefault(r.phase, []).append(r)
        return by_phase

    by_phase = {}
    with index_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            spec = TrialSpec.model_validate_json(line)
            res = store.get(spec.cache_key)
            if res is None:
                continue
            # Clone with the requested phase label so phase-scoped summaries see shared cache hits
            if res.phase != spec.phase:
                res = res.model_copy(update={"phase": spec.phase, "trial_id": spec.trial_id})
            by_phase.setdefault(spec.phase, []).append(res)
    return by_phase


__all__ = ["ExperimentRunner", "format_cost_report", "resolve_results_by_phase"]
