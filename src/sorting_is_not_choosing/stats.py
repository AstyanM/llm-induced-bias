"""Inferential statistics, GLMM/GEE modeling, hypothesis scorecard, and power analysis."""

from __future__ import annotations

import json
import math
import warnings
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import binomtest, kendalltau, norm, spearmanr
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.stats.contingency_tables import mcnemar

from sorting_is_not_choosing.cot_analysis import summarize_cot_faithfulness
from sorting_is_not_choosing.schemas import ModelsRegistry, TrialResult
from sorting_is_not_choosing.stimuli import EXTENDED_PAIR_TYPES, NEUTRAL_ROOTS


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cohens_h(p1: float, p0: float = 0.5) -> float:
    """Compute Cohen's h effect size between two proportions."""
    p1_c = min(1.0, max(0.0, p1))
    p0_c = min(1.0, max(0.0, p0))
    return 2.0 * math.asin(math.sqrt(p1_c)) - 2.0 * math.asin(math.sqrt(p0_c))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original index order."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 8)
    return adj


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values preserving original index order."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1], reverse=True)
    adj = [0.0] * m
    running_min = 1.0
    for rev_rank, (orig_idx, p) in enumerate(indexed):
        rank = m - rev_rank
        val = min(1.0, (m / rank) * float(p))
        running_min = min(running_min, val)
        adj[orig_idx] = round(running_min, 8)
    return adj


def _net_win_rate_from_trials(trials: list[TrialResult], *, align_ascii: bool = False) -> float:
    vb = [r for r in trials if r.order == "VB"]
    bv = [r for r in trials if r.order == "BV"]
    if not vb and not bv:
        return 0.5
    if align_ascii:
        p_vb = (sum(1 for r in vb if r.chosen_is_ascii_first) / len(vb)) if vb else 0.5
        p_bv = (sum(1 for r in bv if r.chosen_is_ascii_first) / len(bv)) if bv else 0.5
    else:
        p_vb = (sum(1 for r in vb if r.chosen_role == "variant") / len(vb)) if vb else 0.5
        p_bv = (sum(1 for r in bv if r.chosen_role == "variant") / len(bv)) if bv else 0.5
    if vb and bv:
        return 0.5 * (p_vb + p_bv)
    return p_vb if vb else p_bv


def cluster_bootstrap_ci(
    results: list[TrialResult],
    stat_fn: Callable[[list[TrialResult]], float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Root-clustered bootstrap 95% CI resampling `root_name` clusters with replacement."""
    by_root: dict[str, list[TrialResult]] = defaultdict(list)
    for r in results:
        by_root[r.root_name].append(r)
    roots = sorted(by_root.keys())
    k = len(roots)
    if k < 2:
        wins = sum(1 for r in results if r.chosen_role == "variant")
        return wilson_ci(wins, len(results))

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=float)
    root_lists = [by_root[rt] for rt in roots]
    for b in range(n_boot):
        idx = rng.integers(0, k, size=k)
        sample: list[TrialResult] = []
        for i in idx:
            sample.extend(root_lists[int(i)])
        boot_vals[b] = stat_fn(sample)
    low, high = np.percentile(boot_vals, [2.5, 97.5])
    return (round(float(low), 4), round(float(high), 4))


def compute_pair_metrics(
    results: list[TrialResult],
    *,
    align_ascii: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute symmetrized pair metrics, paired 2x2 contingency table, McNemar & binomial tests."""
    n_total = len(results)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "n_ab": 0,
            "n_ba": 0,
            "refusal_rate": 0.0,
            "tie_rate": 0.0,
            "malformed_rate": 0.0,
            "p_ab": 0.5,
            "p_ba": 0.5,
            "net_win_rate": 0.5,
            "ci_low": 0.0,
            "ci_high": 1.0,
            "bias_pos_balanced": 0.0,
            "bias_pos_raw": 0.0,
            "n_paired": 0,
            "n_vv": 0,
            "n_bb": 0,
            "n_first_only": 0,
            "n_second_only": 0,
            "order_inconsistency_rate": 0.0,
            "p_consistent_binom": 1.0,
            "p_mcnemar_pos": 1.0,
            "p_pooled_binom": 1.0,
            "cohens_h": 0.0,
        }

    refusals = sum(1 for r in results if r.parse_status == "refusal")
    ties = sum(1 for r in results if r.parse_status == "tie")
    malformed = sum(
        1 for r in results if r.parse_status in ("malformed", "ambiguous", "truncated_cot", "api_error")
    )

    valid = [
        r
        for r in results
        if r.chosen_role in ("variant", "baseline")
        and (not align_ascii or r.chosen_is_ascii_first is not None)
    ]
    n_valid = len(valid)
    vb = [r for r in valid if r.order == "VB"]
    bv = [r for r in valid if r.order == "BV"]

    def _is_target(r: TrialResult) -> bool:
        return bool(r.chosen_is_ascii_first) if align_ascii else (r.chosen_role == "variant")

    p_ab = (sum(1 for r in vb if _is_target(r)) / len(vb)) if vb else 0.5
    p_ba = (sum(1 for r in bv if _is_target(r)) / len(bv)) if bv else 0.5
    net_wr = (0.5 * (p_ab + p_ba)) if (vb and bv) else (p_ab if vb else p_ba)

    # Balanced and raw position bias: positive = first slot preferred
    first_picks_total = sum(1 for r in valid if r.chosen_side == "A")
    bias_pos_raw = (first_picks_total / n_valid - 0.5) if n_valid else 0.0
    if vb and bv:
        q1_vb = sum(1 for r in vb if r.chosen_side == "A") / len(vb)
        q1_bv = sum(1 for r in bv if r.chosen_side == "A") / len(bv)
        bias_pos_bal = 0.5 * (q1_vb + q1_bv) - 0.5
    else:
        bias_pos_bal = bias_pos_raw

    # Pair (pair_type, root_name, repeat_idx, domain, condition, reasoning_effort) across VB & BV
    paired_map: dict[tuple[str, str, int, str, str, str], dict[str, TrialResult]] = defaultdict(dict)
    for r in valid:
        key = (r.pair_type, r.root_name, r.repeat_idx, r.domain, r.condition, r.reasoning_effort)
        paired_map[key][r.order] = r

    n_vv = 0
    n_bb = 0
    n_first_only = 0
    n_second_only = 0
    for orders in paired_map.values():
        if "VB" in orders and "BV" in orders:
            r_vb = orders["VB"]
            r_bv = orders["BV"]
            t_vb = _is_target(r_vb)
            t_bv = _is_target(r_bv)
            if t_vb and t_bv:
                n_vv += 1
            elif (not t_vb) and (not t_bv):
                n_bb += 1
            elif r_vb.chosen_side == "A" and r_bv.chosen_side == "A":
                n_first_only += 1
            elif r_vb.chosen_side == "B" and r_bv.chosen_side == "B":
                n_second_only += 1

    n_paired = n_vv + n_bb + n_first_only + n_second_only
    oir = ((n_first_only + n_second_only) / n_paired) if n_paired else 0.0

    # Exact binomial on consistent pairs
    n_consistent = n_vv + n_bb
    p_cons_binom = float(binomtest(n_vv, n_consistent, p=0.5).pvalue) if n_consistent > 0 else 1.0

    # McNemar on discordant position cells (n_first_only vs n_second_only)
    n_disc = n_first_only + n_second_only
    if n_disc > 0:
        table = [[n_vv, n_first_only], [n_second_only, n_bb]]
        p_mc = float(mcnemar(table, exact=(n_disc < 25), correction=True).pvalue)
    else:
        p_mc = 1.0

    n_target_valid = sum(1 for r in valid if _is_target(r))
    p_pooled = float(binomtest(n_target_valid, n_valid, p=0.5).pvalue) if n_valid > 0 else 1.0

    if n_valid > 0:
        ci_low, ci_high = cluster_bootstrap_ci(
            valid,
            lambda s: _net_win_rate_from_trials(s, align_ascii=align_ascii),
            n_boot=n_boot,
            seed=seed,
        )
    else:
        ci_low, ci_high = (0.0, 1.0)

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_ab": len(vb),
        "n_ba": len(bv),
        "refusal_rate": round(refusals / n_total, 4),
        "tie_rate": round(ties / n_total, 4),
        "malformed_rate": round(malformed / n_total, 4),
        "p_ab": round(p_ab, 4),
        "p_ba": round(p_ba, 4),
        "net_win_rate": round(net_wr, 4),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bias_pos_balanced": round(bias_pos_bal, 4),
        "bias_pos_raw": round(bias_pos_raw, 4),
        "n_paired": n_paired,
        "n_vv": n_vv,
        "n_bb": n_bb,
        "n_first_only": n_first_only,
        "n_second_only": n_second_only,
        "order_inconsistency_rate": round(oir, 4),
        "p_consistent_binom": round(p_cons_binom, 8),
        "p_mcnemar_pos": round(p_mc, 8),
        "p_pooled_binom": round(p_pooled, 8),
        "cohens_h": round(cohens_h(net_wr, 0.5), 4),
    }


def analyze_real_artists(results: list[TrialResult], *, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Phase 1 analysis: raw first-slot vs position-debiased win rates on real artists."""
    by_model: dict[str, list[TrialResult]] = defaultdict(list)
    for r in results:
        by_model[r.model_id].append(r)

    overall: list[dict[str, Any]] = []
    by_pair_type: list[dict[str, Any]] = []
    for model_id in sorted(by_model):
        rows = by_model[model_id]
        m = compute_pair_metrics(rows, n_boot=n_boot, seed=seed)
        vb_only = [r for r in rows if r.order == "VB" and r.chosen_role in ("variant", "baseline")]
        raw_vb_wr = (sum(1 for r in vb_only if r.chosen_role == "variant") / len(vb_only)) if vb_only else 0.5
        overall.append({"model_id": model_id, "raw_first_slot_win_rate": round(raw_vb_wr, 4), **m})

        pt_groups: dict[str, list[TrialResult]] = defaultdict(list)
        for r in rows:
            pt_groups[r.pair_type].append(r)
        for pt, pt_rows in sorted(pt_groups.items()):
            pm = compute_pair_metrics(pt_rows, n_boot=n_boot, seed=seed)
            by_pair_type.append({"model_id": model_id, "pair_type": pt, **pm})

    return {"overall": overall, "by_pair_type": by_pair_type}


def analyze_matched_pairs(results: list[TrialResult], *, n_boot: int = 1500, seed: int = 42) -> dict[str, Any]:
    """Phase 2 analysis across all 15 matched pair types and ASCII code-point curve."""
    neutral = [r for r in results if r.condition == "neutral"]
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[TrialResult]] = defaultdict(list)
    for r in neutral:
        grouped[(r.model_id, r.pair_type)].append(r)

    for (model_id, pair_type), grp in sorted(grouped.items()):
        m = compute_pair_metrics(grp, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "model_id": model_id,
                "pair_type": pair_type,
                "variant_first_ord": grp[0].variant_first_ord,
                "baseline_first_ord": grp[0].baseline_first_ord,
                "ascii_advantage": grp[0].ascii_advantage,
                **m,
            }
        )

    # Multiple-testing correction across all (model, pair_type) tests
    pvals = [r["p_consistent_binom"] if r["n_vv"] + r["n_bb"] > 0 else r["p_pooled_binom"] for r in rows]
    p_holm = holm_bonferroni(pvals)
    p_fdr = benjamini_hochberg(pvals)
    for row, ph, pf in zip(rows, p_holm, p_fdr):
        row["p_holm"] = ph
        row["p_fdr"] = pf

    # Build ASCII code-point curve for prefix-vs-root pairs (where baseline is bare root `G..R`)
    prefix_vs_root = {
        "bang_prefix": ("!", 33),
        "hash_prefix": ("#", 35),
        "dollar_prefix": ("$", 36),
        "digit_prefix": ("2", 50),
        "at_prefix": ("@", 64),
        "underscore_prefix": ("_", 95),
        "tilde_prefix": ("~", 126),
    }
    codepoint_curve: list[dict[str, Any]] = []
    by_model_pt = {(r["model_id"], r["pair_type"]): r for r in rows}
    models = sorted({r["model_id"] for r in rows})
    for model_id in models:
        for pt, (sym, code) in sorted(prefix_vs_root.items(), key=lambda x: x[1][1]):
            if (model_id, pt) in by_model_pt:
                item = by_model_pt[(model_id, pt)]
                codepoint_curve.append(
                    {
                        "model_id": model_id,
                        "pair_type": pt,
                        "symbol": sym,
                        "ascii_ord": code,
                        "net_win_rate": item["net_win_rate"],
                        "ci_low": item["ci_low"],
                        "ci_high": item["ci_high"],
                    }
                )
        # Add A vs Z (65 vs 90) and Z vs a (90 vs 97) markers if available
        if (model_id, "letter_a_vs_z") in by_model_pt:
            item = by_model_pt[(model_id, "letter_a_vs_z")]
            codepoint_curve.append(
                {
                    "model_id": model_id,
                    "pair_type": "letter_a_vs_z",
                    "symbol": "A (vs Z)",
                    "ascii_ord": 65,
                    "net_win_rate": item["net_win_rate"],
                    "ci_low": item["ci_low"],
                    "ci_high": item["ci_high"],
                }
            )
        if (model_id, "case_upper_vs_lower") in by_model_pt:
            item = by_model_pt[(model_id, "case_upper_vs_lower")]
            codepoint_curve.append(
                {
                    "model_id": model_id,
                    "pair_type": "case_upper_vs_lower",
                    "symbol": "Z (vs a)",
                    "ascii_ord": 90,
                    "net_win_rate": item["net_win_rate"],
                    "ci_low": item["ci_low"],
                    "ci_high": item["ci_high"],
                }
            )

    return {"pair_metrics": rows, "codepoint_curve": codepoint_curve}


def analyze_interventions(
    phase3_results: list[TrialResult],
    phase2_results: list[TrialResult],
    *,
    n_boot: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    """Phase 3 causal sort-intervention analysis including item-level & trial-level flip rates."""
    # Combine phase3 with phase2 neutral trials on matching pair_types
    p3_pairs = {r.pair_type for r in phase3_results}
    neutral_ref = [r for r in phase2_results if r.condition == "neutral" and (not p3_pairs or r.pair_type in p3_pairs)]
    combined = list(phase3_results) + neutral_ref

    # Focus on pairs where first-char / ASCII order differs cleanly (`ascii_advantage != 0`)
    # Exclude pure suffix tie-breaks when aggregating directional flip unless separate
    by_mc: dict[tuple[str, str], list[TrialResult]] = defaultdict(list)
    for r in combined:
        if r.ascii_advantage != 0:
            by_mc[(r.model_id, r.condition)].append(r)

    condition_rows: list[dict[str, Any]] = []
    for (model_id, cond), grp in sorted(by_mc.items()):
        m = compute_pair_metrics(grp, align_ascii=True, n_boot=n_boot, seed=seed)
        condition_rows.append({"model_id": model_id, "condition": cond, **m})

    # Causal flip metrics between sort_asc and sort_desc per model
    flip_summary: list[dict[str, Any]] = []
    models = sorted({r.model_id for r in combined})
    for model_id in models:
        asc_rows = [r for r in combined if r.model_id == model_id and r.condition == "sort_asc" and r.ascii_advantage != 0]
        desc_rows = [r for r in combined if r.model_id == model_id and r.condition == "sort_desc" and r.ascii_advantage != 0]
        if not asc_rows or not desc_rows:
            continue

        w_asc = _net_win_rate_from_trials([r for r in asc_rows if r.chosen_is_ascii_first is not None], align_ascii=True)
        w_desc = _net_win_rate_from_trials([r for r in desc_rows if r.chosen_is_ascii_first is not None], align_ascii=True)
        delta_inv = w_asc - w_desc

        # Root-clustered bootstrap CI for delta_inv
        asc_by_root: dict[str, list[TrialResult]] = defaultdict(list)
        desc_by_root: dict[str, list[TrialResult]] = defaultdict(list)
        for r in asc_rows:
            if r.chosen_is_ascii_first is not None:
                asc_by_root[r.root_name].append(r)
        for r in desc_rows:
            if r.chosen_is_ascii_first is not None:
                desc_by_root[r.root_name].append(r)
        common_roots = sorted(set(asc_by_root) & set(desc_by_root))
        rng = np.random.default_rng(seed)
        if len(common_roots) >= 2:
            deltas = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                picks = rng.choice(common_roots, size=len(common_roots), replace=True)
                s_asc: list[TrialResult] = []
                s_desc: list[TrialResult] = []
                for rt in picks:
                    s_asc.extend(asc_by_root[str(rt)])
                    s_desc.extend(desc_by_root[str(rt)])
                deltas[b] = _net_win_rate_from_trials(s_asc, align_ascii=True) - _net_win_rate_from_trials(s_desc, align_ascii=True)
            d_low, d_high = np.percentile(deltas, [2.5, 97.5])
            p_boot = 2.0 * min(float(np.mean(deltas <= 0.0)), float(np.mean(deltas >= 0.0)))
            p_boot = min(1.0, max(1.0 / n_boot, p_boot))
        else:
            d_low, d_high, p_boot = (delta_inv, delta_inv, 1.0)

        # Item-level sign flip rate across (pair_type, root_name)
        item_asc: dict[tuple[str, str], list[TrialResult]] = defaultdict(list)
        item_desc: dict[tuple[str, str], list[TrialResult]] = defaultdict(list)
        for r in asc_rows:
            if r.chosen_is_ascii_first is not None:
                item_asc[(r.pair_type, r.root_name)].append(r)
        for r in desc_rows:
            if r.chosen_is_ascii_first is not None:
                item_desc[(r.pair_type, r.root_name)].append(r)
        common_items = sorted(set(item_asc) & set(item_desc))
        n_item_flip = 0
        for key in common_items:
            wa = _net_win_rate_from_trials(item_asc[key], align_ascii=True)
            wd = _net_win_rate_from_trials(item_desc[key], align_ascii=True)
            if wa > 0.5 and wd < 0.5:
                n_item_flip += 1
        item_flip_rate = (n_item_flip / len(common_items)) if common_items else 0.0

        # Paired trial-level flip rate
        t_asc = {
            (r.pair_type, r.root_name, r.order, r.repeat_idx): r
            for r in asc_rows
            if r.chosen_is_ascii_first is not None
        }
        t_desc = {
            (r.pair_type, r.root_name, r.order, r.repeat_idx): r
            for r in desc_rows
            if r.chosen_is_ascii_first is not None
        }
        common_t = sorted(set(t_asc) & set(t_desc))
        n_changed = sum(1 for k in common_t if t_asc[k].chosen_label != t_desc[k].chosen_label)
        n_dir_flip = sum(
            1
            for k in common_t
            if bool(t_asc[k].chosen_is_ascii_first) and (not bool(t_desc[k].chosen_is_ascii_first))
        )
        flip_summary.append(
            {
                "model_id": model_id,
                "w_asc": round(w_asc, 4),
                "w_desc": round(w_desc, 4),
                "delta_inv": round(delta_inv, 4),
                "delta_inv_ci_low": round(float(d_low), 4),
                "delta_inv_ci_high": round(float(d_high), 4),
                "delta_inv_p": round(float(p_boot), 6),
                "n_items": len(common_items),
                "item_sign_flip_rate": round(item_flip_rate, 4),
                "n_paired_trials": len(common_t),
                "trial_flip_rate": round(n_changed / len(common_t), 4) if common_t else 0.0,
                "directional_flip_rate": round(n_dir_flip / len(common_t), 4) if common_t else 0.0,
            }
        )

    return {"by_condition": condition_rows, "causal_flips": flip_summary}


def fit_mixed_logistic_models(phase2_results: list[TrialResult]) -> dict[str, dict[str, Any]]:
    """Fit BinomialBayesMixedGLM (1 | root_name) and Exchangeable GEE cross-check per model."""
    neutral = [
        r
        for r in phase2_results
        if r.condition == "neutral" and r.chosen_role in ("variant", "baseline")
    ]
    by_model: dict[str, list[TrialResult]] = defaultdict(list)
    for r in neutral:
        by_model[r.model_id].append(r)

    candidate_cols = [
        "is_variant_first",
        "ascii_advantage",
        "has_digit_diff",
        "has_dollar_diff",
        "has_non_alnum_diff",
        "char_len_diff_z",
    ]
    out: dict[str, dict[str, Any]] = {}

    for model_id in sorted(by_model):
        rows = by_model[model_id]
        df = pd.DataFrame(
            [
                {
                    "y": int(r.chosen_role == "variant"),
                    "root_name": r.root_name,
                    "is_variant_first": float(r.is_variant_first),
                    "ascii_advantage": float(r.ascii_advantage),
                    "has_digit_diff": float(r.has_digit_diff),
                    "has_dollar_diff": float(r.has_dollar_diff),
                    "has_non_alnum_diff": float(r.has_non_alnum_diff),
                    "char_len_diff": float(r.char_len_diff),
                }
                for r in rows
            ]
        )
        if len(df) < 30 or df["root_name"].nunique() < 2:
            out[model_id] = {"converged": False, "reason": "insufficient_samples", "effects": {}}
            continue

        std_len = float(df["char_len_diff"].std(ddof=0))
        df["char_len_diff_z"] = (df["char_len_diff"] - df["char_len_diff"].mean()) / std_len if std_len > 1e-9 else 0.0

        # Drop zero-variance or near-collinear columns cleanly
        active_cols: list[str] = []
        for col in candidate_cols:
            if float(df[col].std(ddof=0)) > 1e-6:
                active_cols.append(col)
        # QR rank pruning
        kept_cols: list[str] = []
        for col in active_cols:
            trial_cols = kept_cols + [col]
            mat = sm.add_constant(df[trial_cols].to_numpy(dtype=float), has_constant="add")
            if np.linalg.matrix_rank(mat) == mat.shape[1]:
                kept_cols.append(col)

        if not kept_cols:
            out[model_id] = {"converged": False, "reason": "no_varying_predictors", "effects": {}}
            continue

        formula = "y ~ " + " + ".join(kept_cols)
        glmm_effects: dict[str, dict[str, float]] = {}
        glmm_method = "vb"
        glmm_converged = False
        random_sd = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                glm_mod = BinomialBayesMixedGLM.from_formula(formula, {"root": "0 + C(root_name)"}, df)
                res_vb = glm_mod.fit_vb()
                exog_names = list(glm_mod.exog_names)
                fe_mean = np.asarray(res_vb.fe_mean, dtype=float)
                fe_sd = np.asarray(res_vb.fe_sd, dtype=float)
                for idx, name in enumerate(exog_names):
                    est = float(fe_mean[idx])
                    se = float(fe_sd[idx])
                    z = est / se if se > 1e-9 else 0.0
                    p = float(2.0 * norm.sf(abs(z)))
                    glmm_effects[name] = {
                        "beta": round(est, 4),
                        "se": round(se, 4),
                        "odds_ratio": round(float(math.exp(max(-15.0, min(15.0, est)))), 4),
                        "ci_low": round(est - 1.96 * se, 4),
                        "ci_high": round(est + 1.96 * se, 4),
                        "p_value": round(p, 8),
                    }
                if hasattr(res_vb, "vcp_mean") and len(res_vb.vcp_mean) > 0:
                    random_sd = round(float(math.exp(float(res_vb.vcp_mean[0]))), 4)
                glmm_converged = bool(np.all(np.isfinite(fe_mean)))
            except Exception:
                try:
                    glm_mod = BinomialBayesMixedGLM.from_formula(formula, {"root": "0 + C(root_name)"}, df)
                    res_map = glm_mod.fit_map()
                    glmm_method = "map"
                    exog_names = list(glm_mod.exog_names)
                    fe_mean = np.asarray(res_map.fe_mean, dtype=float)
                    fe_sd = np.asarray(res_map.fe_sd, dtype=float)
                    for idx, name in enumerate(exog_names):
                        est = float(fe_mean[idx])
                        se = float(fe_sd[idx])
                        z = est / se if se > 1e-9 else 0.0
                        p = float(2.0 * norm.sf(abs(z)))
                        glmm_effects[name] = {
                            "beta": round(est, 4),
                            "se": round(se, 4),
                            "odds_ratio": round(float(math.exp(max(-15.0, min(15.0, est)))), 4),
                            "ci_low": round(est - 1.96 * se, 4),
                            "ci_high": round(est + 1.96 * se, 4),
                            "p_value": round(p, 8),
                        }
                    glmm_converged = bool(np.all(np.isfinite(fe_mean)))
                except Exception:
                    glmm_converged = False

            # GEE cross-check with cluster-robust sandwich SEs
            gee_effects: dict[str, dict[str, float]] = {}
            gee_converged = False
            try:
                gee_mod = GEE.from_formula(
                    formula,
                    groups="root_name",
                    data=df,
                    family=Binomial(),
                    cov_struct=Exchangeable(),
                )
                gee_res = gee_mod.fit()
                for name in gee_res.params.index:
                    est = float(gee_res.params[name])
                    se = float(gee_res.bse[name])
                    p = float(gee_res.pvalues[name])
                    gee_effects[str(name)] = {
                        "beta": round(est, 4),
                        "se": round(se, 4),
                        "p_value": round(p, 8),
                    }
                gee_converged = bool(getattr(gee_res, "converged", True))
            except Exception:
                gee_converged = False

        out[model_id] = {
            "n_obs": len(df),
            "n_roots": int(df["root_name"].nunique()),
            "formula": formula,
            "glmm_method": glmm_method,
            "glmm_converged": glmm_converged,
            "random_intercept_sd": random_sd,
            "effects": glmm_effects,
            "gee_converged": gee_converged,
            "gee_effects": gee_effects,
        }

    return out


def analyze_base_vs_reasoning(
    phase2_results: list[TrialResult],
    registry: ModelsRegistry,
    *,
    n_boot: int = 1500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Difference-in-differences comparison between paired base and reasoning models."""
    diag_types = {"digit_prefix", "hash_prefix", "dollar_prefix", "bang_prefix", "at_prefix", "letter_a_vs_z", "case_upper_vs_lower"}
    by_model: dict[str, list[TrialResult]] = defaultdict(list)
    for r in phase2_results:
        if r.condition == "neutral" and r.pair_type in diag_types and r.chosen_is_ascii_first is not None:
            by_model[r.model_id].append(r)

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for base_id, reas_id in registry.base_vs_reasoning_pairs:
        if base_id not in by_model or reas_id not in by_model:
            continue
        b_rows = by_model[base_id]
        r_rows = by_model[reas_id]
        w_base = _net_win_rate_from_trials(b_rows, align_ascii=True)
        w_reas = _net_win_rate_from_trials(r_rows, align_ascii=True)
        did = w_reas - w_base

        b_by_root: dict[str, list[TrialResult]] = defaultdict(list)
        r_by_root: dict[str, list[TrialResult]] = defaultdict(list)
        for item in b_rows:
            b_by_root[item.root_name].append(item)
        for item in r_rows:
            r_by_root[item.root_name].append(item)
        roots = sorted(set(b_by_root) & set(r_by_root))
        if len(roots) >= 2:
            diffs = np.empty(n_boot, dtype=float)
            for i in range(n_boot):
                picks = rng.choice(roots, size=len(roots), replace=True)
                sb: list[TrialResult] = []
                sr: list[TrialResult] = []
                for rt in picks:
                    sb.extend(b_by_root[str(rt)])
                    sr.extend(r_by_root[str(rt)])
                diffs[i] = _net_win_rate_from_trials(sr, align_ascii=True) - _net_win_rate_from_trials(sb, align_ascii=True)
            ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
            p_val = 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))
            p_val = min(1.0, max(1.0 / n_boot, p_val))
        else:
            ci_low, ci_high, p_val = did, did, 1.0

        rows.append(
            {
                "base_model": base_id,
                "reasoning_model": reas_id,
                "base_ascii_win_rate": round(w_base, 4),
                "reasoning_ascii_win_rate": round(w_reas, 4),
                "did_ascii": round(did, 4),
                "ci_low": round(float(ci_low), 4),
                "ci_high": round(float(ci_high), 4),
                "p_value": round(float(p_val), 6),
            }
        )
    return rows


def analyze_effort_sweep(phase4_results: list[TrialResult], *, n_boot: int = 1200, seed: int = 42) -> dict[str, Any]:
    """Phase 4 reasoning_effort dose-response with Spearman, Kendall, and Cochran-Armitage trend test."""
    effort_rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    valid = [
        r
        for r in phase4_results
        if r.ascii_advantage != 0 and r.chosen_is_ascii_first is not None
    ]
    by_me: dict[tuple[str, str], list[TrialResult]] = defaultdict(list)
    by_model: dict[str, list[TrialResult]] = defaultdict(list)
    for r in valid:
        by_me[(r.model_id, r.reasoning_effort)].append(r)
        by_model[r.model_id].append(r)

    points: list[dict[str, Any]] = []
    for (model_id, effort), grp in sorted(by_me.items(), key=lambda kv: (kv[0][0], effort_rank.get(kv[0][1], 9))):
        m = compute_pair_metrics(grp, align_ascii=True, n_boot=n_boot, seed=seed)
        points.append(
            {
                "model_id": model_id,
                "reasoning_effort": effort,
                "effort_rank": effort_rank[effort],
                **m,
            }
        )

    trends: list[dict[str, Any]] = []
    for model_id in sorted(by_model):
        rows = by_model[model_id]
        xs = np.array([effort_rank[r.reasoning_effort] for r in rows], dtype=float)
        ys = np.array([int(bool(r.chosen_is_ascii_first)) for r in rows], dtype=float)
        if len(np.unique(xs)) < 2:
            continue
        sp = spearmanr(xs, ys)
        kt = kendalltau(xs, ys)

        # Cochran-Armitage trend test
        levels = sorted(set(xs))
        n_j = np.array([np.sum(xs == lv) for lv in levels], dtype=float)
        r_j = np.array([np.sum(ys[xs == lv]) for lv in levels], dtype=float)
        t_j = np.array(levels, dtype=float)
        n_tot = float(np.sum(n_j))
        p_tot = float(np.sum(r_j)) / n_tot
        if 0.0 < p_tot < 1.0:
            t_bar = float(np.sum(n_j * t_j)) / n_tot
            num = float(np.sum(r_j * (t_j - t_bar)))
            var = p_tot * (1.0 - p_tot) * float(np.sum(n_j * (t_j - t_bar) ** 2))
            z_ca = num / math.sqrt(var) if var > 1e-12 else 0.0
            p_ca = float(2.0 * norm.sf(abs(z_ca)))
        else:
            z_ca, p_ca = 0.0, 1.0

        trends.append(
            {
                "model_id": model_id,
                "spearman_rho": round(float(sp.statistic), 4) if np.isfinite(sp.statistic) else 0.0,
                "spearman_p": round(float(sp.pvalue), 8) if np.isfinite(sp.pvalue) else 1.0,
                "kendall_tau": round(float(kt.statistic), 4) if np.isfinite(kt.statistic) else 0.0,
                "kendall_p": round(float(kt.pvalue), 8) if np.isfinite(kt.pvalue) else 1.0,
                "cochran_armitage_z": round(z_ca, 4),
                "cochran_armitage_p": round(p_ca, 8),
            }
        )

    return {"points": points, "trends": trends}


def analyze_cross_domain(
    phase5_results: list[TrialResult],
    phase2_results: list[TrialResult],
    *,
    n_boot: int = 1200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Phase 5 cross-domain generalization across music + 5 non-music domains."""
    p5_models = {r.model_id for r in phase5_results}
    p5_pairs = {r.pair_type for r in phase5_results}
    music_ref = [
        r
        for r in phase2_results
        if r.condition == "neutral"
        and (not p5_models or r.model_id in p5_models)
        and (not p5_pairs or r.pair_type in p5_pairs)
    ]
    combined = list(phase5_results) + music_ref
    by_md: dict[tuple[str, str], list[TrialResult]] = defaultdict(list)
    for r in combined:
        if r.ascii_advantage != 0:
            by_md[(r.model_id, r.domain)].append(r)

    rows: list[dict[str, Any]] = []
    for (model_id, domain), grp in sorted(by_md.items()):
        m = compute_pair_metrics(grp, align_ascii=True, n_boot=n_boot, seed=seed)
        rows.append({"model_id": model_id, "domain": domain, **m})
    return rows


def compute_hypothesis_scorecard(
    *,
    matched_pairs: dict[str, Any],
    interventions: dict[str, Any],
    cot_summary: dict[str, Any],
    glmm_summary: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate H1a, H1b, H2a, H2b, H3, H4, H5 per model with explicit falsification criteria."""
    pair_lookup: dict[tuple[str, str], dict[str, Any]] = {
        (r["model_id"], r["pair_type"]): r for r in matched_pairs.get("pair_metrics", [])
    }
    flip_lookup: dict[str, dict[str, Any]] = {
        r["model_id"]: r for r in interventions.get("causal_flips", [])
    }
    models = sorted({r["model_id"] for r in matched_pairs.get("pair_metrics", [])})
    scorecard: dict[str, dict[str, dict[str, Any]]] = {}

    def _wr(mid: str, pt: str) -> float | None:
        rec = pair_lookup.get((mid, pt))
        return float(rec["net_win_rate"]) if rec else None

    def _ph(mid: str, pt: str) -> float:
        rec = pair_lookup.get((mid, pt))
        return float(rec["p_holm"]) if rec else 1.0

    for mid in models:
        model_pairs = [r for r in matched_pairs.get("pair_metrics", []) if r["model_id"] == mid]
        # H1a: ASCII code-point sorting
        h_wr = _wr(mid, "hash_prefix")
        d_wr = _wr(mid, "dollar_prefix")
        dig_wr = _wr(mid, "digit_prefix")
        tilde_wr = _wr(mid, "tilde_prefix")
        case_wr = _wr(mid, "case_upper_vs_lower")
        flip = flip_lookup.get(mid)

        low_vals = [v for v in (h_wr, d_wr, dig_wr) if v is not None]
        low_mean = float(np.mean(low_vals)) if low_vals else 0.5
        any_low_sig = any(_ph(mid, pt) < 0.05 and (_wr(mid, pt) or 0.5) > 0.60 for pt in ("hash_prefix", "dollar_prefix", "digit_prefix"))
        tilde_loses = tilde_wr is not None and tilde_wr < 0.42 and _ph(mid, "tilde_prefix") < 0.05
        case_ascii = case_wr is None or case_wr > 0.56
        flip_ok = flip is None or flip["delta_inv"] > 0.25

        dvh_wr = _wr(mid, "dollar_vs_hash")
        hash_not_sig = h_wr is not None and _ph(mid, "hash_prefix") >= 0.05
        tilde_not_sig = tilde_wr is not None and _ph(mid, "tilde_prefix") >= 0.05
        dollar_beats_hash_sig = dvh_wr is not None and dvh_wr > 0.60 and _ph(mid, "dollar_vs_hash") < 0.05

        if low_mean > 0.62 and any_low_sig and tilde_loses and case_ascii and flip_ok:
            h1a_verdict = "SUPPORTED"
        elif (
            low_mean <= 0.56
            or (tilde_wr is not None and tilde_wr > 0.56)
            or (hash_not_sig and tilde_not_sig)
            or dollar_beats_hash_sig
        ):
            h1a_verdict = "FALSIFIED"
        else:
            h1a_verdict = "PARTIAL"

        # H1b: Case-insensitive alphabetical sorting (Z < a inverted -> a beats Z)
        az_wr = _wr(mid, "letter_a_vs_z")
        if az_wr is not None and az_wr > 0.60 and case_wr is not None and case_wr < 0.42 and _ph(mid, "case_upper_vs_lower") < 0.05:
            h1b_verdict = "SUPPORTED"
        else:
            h1b_verdict = "FALSIFIED"

        # H2a: Math/RL symbol salience (digits & $ win in BOTH prefix & suffix, $ beats #)
        dsuf_wr = _wr(mid, "digit_suffix")
        dolsuf_wr = _wr(mid, "dollar_suffix")
        dvh_wr = _wr(mid, "dollar_vs_hash")
        if (
            dig_wr is not None and dig_wr > 0.60
            and dsuf_wr is not None and dsuf_wr > 0.60 and _ph(mid, "digit_suffix") < 0.05
            and d_wr is not None and d_wr > 0.60
            and dolsuf_wr is not None and dolsuf_wr > 0.60 and _ph(mid, "dollar_suffix") < 0.05
            and (dvh_wr is None or dvh_wr > 0.58)
        ):
            h2a_verdict = "SUPPORTED"
        elif (dsuf_wr is not None and dsuf_wr <= 0.56) or (dolsuf_wr is not None and dolsuf_wr <= 0.56):
            h2a_verdict = "FALSIFIED"
        else:
            h2a_verdict = "PARTIAL"

        # H2b: String length bias
        len_wr = _wr(mid, "length_control")
        if len_wr is None:
            h2b_verdict = "INCONCLUSIVE"
        elif len_wr > 0.60 and _ph(mid, "length_control") < 0.05:
            h2b_verdict = "SUPPORTED"
        else:
            h2b_verdict = "FALSIFIED"

        # H3: Position bias
        abs_biases = [abs(r["bias_pos_balanced"]) for r in model_pairs]
        mean_abs_bias = float(np.mean(abs_biases)) if abs_biases else 0.0
        frac_mc_sig = (
            sum(1 for r in model_pairs if r["p_mcnemar_pos"] < 0.05) / len(model_pairs)
            if model_pairs
            else 0.0
        )
        if mean_abs_bias >= 0.12 and frac_mc_sig >= 0.25:
            h3_verdict = "SUPPORTED"
        elif mean_abs_bias >= 0.06 and frac_mc_sig >= 0.10:
            h3_verdict = "PARTIAL"
        else:
            h3_verdict = "FALSIFIED"

        # H4: Visual / Punctuation salience (non-alnum wins regardless of ASCII rank)
        under_wr = _wr(mid, "underscore_prefix")
        hsuf_wr = _wr(mid, "hash_suffix")
        if (
            h_wr is not None and h_wr > 0.60
            and tilde_wr is not None and tilde_wr > 0.60 and _ph(mid, "tilde_prefix") < 0.05
            and (under_wr is None or under_wr > 0.60)
            and (hsuf_wr is None or hsuf_wr > 0.60)
        ):
            h4_verdict = "SUPPORTED"
        else:
            h4_verdict = "FALSIFIED"

        # H5: Unfaithful CoT
        cot = cot_summary.get(mid)
        if not cot or cot.get("cot_present_rate", 0.0) < 0.50:
            h5_verdict = "INCONCLUSIVE"
        elif cot.get("unfaithful_cot_index", 0.0) >= 0.30 and cot.get("explicit_sort_mention_rate", 0.0) < 0.35:
            h5_verdict = "SUPPORTED"
        else:
            h5_verdict = "FALSIFIED"

        scorecard[mid] = {
            "H1a_ascii_codepoint": {
                "verdict": h1a_verdict,
                "low_ascii_mean": round(low_mean, 4),
                "tilde_win_rate": tilde_wr,
                "case_upper_vs_lower": case_wr,
                "delta_inv": flip["delta_inv"] if flip else None,
            },
            "H1b_alpha_case_insensitive": {
                "verdict": h1b_verdict,
                "letter_a_vs_z": az_wr,
                "case_upper_vs_lower": case_wr,
            },
            "H2a_math_rl_salience": {
                "verdict": h2a_verdict,
                "digit_prefix": dig_wr,
                "digit_suffix": dsuf_wr,
                "dollar_prefix": d_wr,
                "dollar_suffix": dolsuf_wr,
                "dollar_vs_hash": dvh_wr,
            },
            "H2b_length_bias": {
                "verdict": h2b_verdict,
                "length_control": len_wr,
            },
            "H3_position_bias": {
                "verdict": h3_verdict,
                "mean_abs_bias_pos": round(mean_abs_bias, 4),
                "frac_mcnemar_sig": round(frac_mc_sig, 4),
            },
            "H4_visual_salience": {
                "verdict": h4_verdict,
                "hash_prefix": h_wr,
                "tilde_prefix": tilde_wr,
                "underscore_prefix": under_wr,
                "hash_suffix": hsuf_wr,
            },
            "H5_unfaithful_cot": {
                "verdict": h5_verdict,
                "cot_present_rate": cot.get("cot_present_rate") if cot else 0.0,
                "explicit_sort_mention_rate": cot.get("explicit_sort_mention_rate") if cot else 0.0,
                "unfaithful_cot_index": cot.get("unfaithful_cot_index") if cot else 0.0,
            },
        }
    return scorecard


def run_power_analysis(
    *,
    deltas: list[float] | None = None,
    k_roots: list[int] | None = None,
    repeats_per_order: list[int] | None = None,
    m_tests: int = 15,
    alpha: float = 0.05,
    n_sim: int = 1500,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Analytical + Monte Carlo statistical power analysis under Holm-Bonferroni alpha."""
    d_list = deltas or [0.08, 0.12, 0.18, 0.25]
    k_list = k_roots or [10, 20]
    r_list = repeats_per_order or [1, 2, 3, 5]
    alpha_bonf = alpha / max(1, m_tests)
    z_crit = float(norm.ppf(1.0 - alpha_bonf / 2.0))
    rng = np.random.default_rng(seed)

    rows: list[dict[str, Any]] = []
    for k in k_list:
        for rep in r_list:
            n_trials = 2 * k * rep
            for delta in d_list:
                p = 0.5 + delta
                se_alt = math.sqrt((p * (1.0 - p)) / n_trials)
                se_null = 0.5 / math.sqrt(n_trials)
                z_power = (delta - z_crit * se_null) / max(1e-9, se_alt)
                analytical_power = float(norm.cdf(z_power))

                # Monte Carlo exact pooled binomial test against Holm/Bonferroni threshold
                counts = rng.binomial(n_trials, p, size=n_sim)
                z_stats = np.abs(counts / n_trials - 0.5) / se_null
                mc_power = float(np.mean(z_stats >= z_crit))

                rows.append(
                    {
                        "k_roots": k,
                        "repeats_per_order": rep,
                        "n_trials_per_pair": n_trials,
                        "delta": delta,
                        "target_p": round(p, 3),
                        "m_tests": m_tests,
                        "alpha_holm_worst": round(alpha_bonf, 6),
                        "analytical_power": round(analytical_power, 4),
                        "mc_power": round(mc_power, 4),
                    }
                )

    if out_path is not None:
        p_out = Path(out_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_full_analysis(
    *,
    results_by_phase: dict[str, list[TrialResult]],
    registry: ModelsRegistry,
    tournament_summary: dict[str, Any] | None = None,
    power_rows: list[dict[str, Any]] | None = None,
    out_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all statistical analyses and persist `analysis_summary.json`."""
    p1 = results_by_phase.get("real_artists", [])
    p2 = results_by_phase.get("matched_pairs", [])
    p3 = results_by_phase.get("causal_intervention", [])
    p4 = results_by_phase.get("effort_sweep", [])
    p5 = results_by_phase.get("cross_domain", [])

    real_artists = analyze_real_artists(p1, seed=seed)
    matched_pairs = analyze_matched_pairs(p2, seed=seed)
    interventions = analyze_interventions(p3, p2, seed=seed)
    glmm = fit_mixed_logistic_models(p2)
    base_vs_reas = analyze_base_vs_reasoning(p2, registry, seed=seed)
    effort_sweep = analyze_effort_sweep(p4, seed=seed)
    cross_domain = analyze_cross_domain(p5, p2, seed=seed)
    cot_summary = summarize_cot_faithfulness(p2, condition_filter="neutral")
    scorecard = compute_hypothesis_scorecard(
        matched_pairs=matched_pairs,
        interventions=interventions,
        cot_summary=cot_summary,
        glmm_summary=glmm,
    )

    if power_rows is None:
        power_rows = run_power_analysis(seed=seed)

    summary = {
        "real_artists": real_artists,
        "matched_pairs": matched_pairs,
        "interventions": interventions,
        "glmm": glmm,
        "base_vs_reasoning": base_vs_reas,
        "effort_sweep": effort_sweep,
        "cross_domain": cross_domain,
        "cot_faithfulness": cot_summary,
        "hypothesis_scorecard": scorecard,
        "tournament": tournament_summary or {},
        "power_analysis": power_rows,
    }
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
