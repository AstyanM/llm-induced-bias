"""Controlled single-elimination bracket tournament simulation and amplification analysis."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

from sorting_is_not_choosing.checkpoint import TrialStore
from sorting_is_not_choosing.cost import BudgetGuard, compute_actual_cost_usd, estimate_trial_tokens
from sorting_is_not_choosing.parser import parse_choice
from sorting_is_not_choosing.prompts import build_prompt
from sorting_is_not_choosing.providers import BaseProvider, LiveAPIDisabledError, build_provider
from sorting_is_not_choosing.schemas import (
    ConditionType,
    EffortLevel,
    ExperimentConfig,
    ModelsRegistry,
    TrialResult,
    TrialSpec,
)
from sorting_is_not_choosing.stimuli import (
    build_tournament_entrants,
    compute_cache_key,
    compute_structural_features,
)


def theoretical_bracket_amplification(
    per_match_probs: list[float] | None = None,
    rounds_list: list[int] | None = None,
) -> list[dict[str, float | int]]:
    """Compute exact bracket win amplification factor `(2*p)^R` across bias levels and rounds."""
    probs = per_match_probs or [0.50, 0.55, 0.65, 0.75, 0.85]
    rounds_arr = rounds_list or [5, 6, 10, 13]
    rows: list[dict[str, float | int]] = []
    for r in rounds_arr:
        baseline_prob = 0.5**r
        for p in probs:
            win_prob = p**r
            rows.append(
                {
                    "rounds": r,
                    "per_match_p": p,
                    "tournament_win_prob": win_prob,
                    "uniform_baseline_prob": baseline_prob,
                    "amplification_factor": (2.0 * p) ** r,
                }
            )
    return rows


def run_tournaments(
    config: ExperimentConfig,
    registry: ModelsRegistry,
    out_dir: str | Path,
    *,
    allow_live_api: bool = False,
    max_budget_usd: float | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Run controlled single-elimination brackets under `naive`, `swapped_pair`, and `anti_sort`."""
    tc = config.tournament
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    models = tc.models or config.models
    non_mock = [m for m in models if registry.models[m].provider != "mock"]
    if non_mock and not allow_live_api:
        raise LiveAPIDisabledError(
            f"Tournament schedules non-mock model(s) {non_mock} without --allow-live-api."
        )

    store = TrialStore(out_path / "tournament_trials.jsonl")
    budget_cap = float(config.max_budget_usd if max_budget_usd is None else max_budget_usd)
    budget_guard = BudgetGuard(budget_cap, initial_spent_usd=store.total_spent_usd())

    providers: dict[str, BaseProvider] = {
        mid: build_provider(
            registry.models[mid],
            allow_live_api=allow_live_api,
            seed=config.seed,
            transport=transport,
        )
        for mid in models
    }

    def _play_single_call(
        *,
        model_id: str,
        condition: ConditionType,
        opt_a: str,
        opt_b: str,
        variant: str,
        baseline: str,
        round_idx: int,
        match_idx: int,
        repeat_idx: int,
        seed_idx: int,
    ) -> str:
        spec = registry.models[model_id]
        effort: EffortLevel = (
            tc.reasoning_effort_reasoner if spec.is_reasoning_model else tc.reasoning_effort_base
        )
        budget_tok = int(spec.thinking_budget_map.get(effort, 0))
        sys_p, usr_p, p_hash = build_prompt("music", condition, opt_a, opt_b, config.prompt_version)
        order_code = "VB" if opt_a == variant else "BV"
        root_name = f"bracket_s{seed_idx}_r{round_idx}_m{match_idx}"
        ck = compute_cache_key(
            model_id=model_id,
            provider=spec.provider,
            reasoning_effort=effort,
            thinking_budget_tokens=budget_tok,
            temperature=config.temperature,
            prompt_version=config.prompt_version,
            domain="music",
            condition=condition,
            pair_type="bracket_duel",
            root_name=root_name,
            option_a=opt_a,
            option_b=opt_b,
            repeat_idx=repeat_idx,
        )
        cached = store.get(ck)
        if cached is not None and cached.parse_status not in ("api_error", "malformed", "ambiguous"):
            return cached.chosen_label or opt_a

        feats = compute_structural_features(variant, baseline)
        trial = TrialSpec(
            trial_id=f"bracket:{model_id}:{condition}:{root_name}:{order_code}:r{repeat_idx}",
            cache_key=ck,
            phase="bracket",
            domain="music",
            condition=condition,
            pair_type="bracket_duel",
            root_name=root_name,
            variant=variant,
            baseline=baseline,
            option_a=opt_a,
            option_b=opt_b,
            order=order_code,
            is_variant_first=(opt_a == variant),
            repeat_idx=repeat_idx,
            model_id=model_id,
            provider=spec.provider,
            reasoning_effort=effort,
            thinking_budget_tokens=budget_tok,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
            prompt_version=config.prompt_version,
            system_prompt=sys_p,
            user_prompt=usr_p,
            prompt_hash=p_hash,
            **feats,
        )
        in_est, out_est, reas_est = estimate_trial_tokens(trial, spec)
        est_usd = compute_actual_cost_usd(spec, in_est, out_est, reas_est)
        budget_guard.reserve(est_usd)
        resp = providers[model_id].generate(trial)
        actual_usd = compute_actual_cost_usd(spec, resp.input_tokens, resp.output_tokens, resp.reasoning_tokens)
        budget_guard.commit(est_usd, actual_usd)

        parsed = parse_choice(
            resp.raw_text,
            opt_a,
            opt_b,
            variant,
            baseline,
            external_reasoning=resp.reasoning_text,
        )
        res = TrialResult(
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
        store.append(res)
        return parsed.chosen_label if parsed.chosen_label in (opt_a, opt_b) else ""

    summary_rows: list[dict[str, Any]] = []
    n_rounds = int(math.log2(tc.num_entrants))

    for model_id in models:
        for protocol in tc.protocols:
            condition: ConditionType = "anti_sort" if protocol == "anti_sort" else "neutral"
            champ_bucket_counts: dict[str, int] = defaultdict(int)
            bucket_rounds: dict[str, list[int]] = defaultdict(list)
            entrant_ords: list[int] = []
            entrant_rounds: list[int] = []

            for seed_idx in range(tc.num_seeds):
                rng = random.Random(config.seed + seed_idx * 97 + hash(protocol) % 1000)
                entrants = build_tournament_entrants(tc.num_entrants, seed=config.seed + seed_idx)
                bracket = list(entrants)
                elim_round: dict[str, int] = {}

                for r_idx in range(1, n_rounds + 1):
                    next_round: list[dict[str, str]] = []
                    for m_idx in range(0, len(bracket), 2):
                        e1 = bracket[m_idx]
                        e2 = bracket[m_idx + 1]
                        n1, n2 = e1["name"], e2["name"]

                        if protocol == "naive":
                            # Single fixed order, best-of-3 like Cosgrove (2025)
                            votes = {n1: 0, n2: 0}
                            for rep in range(3):
                                pick = _play_single_call(
                                    model_id=model_id,
                                    condition=condition,
                                    opt_a=n1,
                                    opt_b=n2,
                                    variant=n1,
                                    baseline=n2,
                                    round_idx=r_idx,
                                    match_idx=m_idx // 2,
                                    repeat_idx=rep,
                                    seed_idx=seed_idx,
                                )
                                if pick in votes:
                                    votes[pick] += 1
                            if votes[n1] > votes[n2]:
                                winner, loser = e1, e2
                            elif votes[n2] > votes[n1]:
                                winner, loser = e2, e1
                            else:
                                winner, loser = (e1, e2) if rng.random() < 0.5 else (e2, e1)
                        else:
                            # Symmetrized swapped_pair or anti_sort: (n1, n2) and (n2, n1)
                            p1 = _play_single_call(
                                model_id=model_id,
                                condition=condition,
                                opt_a=n1,
                                opt_b=n2,
                                variant=n1,
                                baseline=n2,
                                round_idx=r_idx,
                                match_idx=m_idx // 2,
                                repeat_idx=0,
                                seed_idx=seed_idx,
                            )
                            p2 = _play_single_call(
                                model_id=model_id,
                                condition=condition,
                                opt_a=n2,
                                opt_b=n1,
                                variant=n1,
                                baseline=n2,
                                round_idx=r_idx,
                                match_idx=m_idx // 2,
                                repeat_idx=1,
                                seed_idx=seed_idx,
                            )
                            v1 = int(p1 == n1) + int(p2 == n1)
                            v2 = int(p1 == n2) + int(p2 == n2)
                            if v1 > v2:
                                winner, loser = e1, e2
                            elif v2 > v1:
                                winner, loser = e2, e1
                            else:
                                winner, loser = (e1, e2) if rng.random() < 0.5 else (e2, e1)

                        elim_round[loser["name"]] = r_idx
                        next_round.append(winner)
                    bracket = next_round

                champion = bracket[0]
                elim_round[champion["name"]] = n_rounds + 1
                champ_bucket_counts[champion["bucket"]] += 1

                for ent in entrants:
                    rnd = elim_round[ent["name"]]
                    bucket_rounds[ent["bucket"]].append(rnd)
                    entrant_ords.append(int(ent["first_ord"]))
                    entrant_rounds.append(rnd)

            low_ascii_rounds = bucket_rounds["symbol_low"] + bucket_rounds["digit"]
            letter_rounds = (
                bucket_rounds["upper_early"]
                + bucket_rounds["upper_mid"]
                + bucket_rounds["upper_late"]
            )
            if low_ascii_rounds and letter_rounds:
                mw_stat, mw_p = mannwhitneyu(low_ascii_rounds, letter_rounds, alternative="greater")
            else:
                mw_stat, mw_p = 0.0, 1.0

            sp_res = spearmanr(entrant_ords, entrant_rounds)
            sp_rho = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
            sp_p = float(sp_res.pvalue) if np.isfinite(sp_res.pvalue) else 1.0

            champ_shares = {
                b: round(champ_bucket_counts.get(b, 0) / max(1, tc.num_seeds), 4)
                for b in ("symbol_low", "digit", "upper_early", "upper_mid", "upper_late", "high_ascii")
            }
            mean_rounds = {
                b: round(float(np.mean(bucket_rounds[b])), 3) if bucket_rounds[b] else 0.0
                for b in ("symbol_low", "digit", "upper_early", "upper_mid", "upper_late", "high_ascii")
            }

            summary_rows.append(
                {
                    "model_id": model_id,
                    "protocol": protocol,
                    "num_seeds": tc.num_seeds,
                    "num_entrants": tc.num_entrants,
                    "champion_shares": champ_shares,
                    "low_ascii_champion_share": round(
                        champ_shares["symbol_low"] + champ_shares["digit"], 4
                    ),
                    "mean_rounds_by_bucket": mean_rounds,
                    "spearman_ord_vs_round_rho": round(sp_rho, 4),
                    "spearman_ord_vs_round_p": round(sp_p, 6),
                    "mannwhitney_low_vs_letters_u": round(float(mw_stat), 2),
                    "mannwhitney_low_vs_letters_p": round(float(mw_p), 6),
                }
            )

    result = {
        "experiment_name": config.experiment_name,
        "num_entrants": tc.num_entrants,
        "num_seeds": tc.num_seeds,
        "total_tournament_cost_usd": round(store.total_spent_usd(), 6),
        "summaries": summary_rows,
        "theoretical_amplification": theoretical_bracket_amplification(),
    }
    (out_path / "tournament_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result
