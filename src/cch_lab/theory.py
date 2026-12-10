"""Analytical theory and numerical verification for Canonical Comparator Hijacking."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def theorem1_cross_task_spillover(
    *,
    beta_kls: list[float] | None = None,
    cos_alignments: list[float] | None = None,
    margins: list[float] | None = None,
    eta_eff: float = 0.28,
    alpha_sem: float = 2.0,
    eps_curv: float = 0.08,
) -> dict[str, Any]:
    """Theorem 1: Cross-task spillover probability P = sigma(alpha * delta + c * (eta_eff / (beta_KL + eps)) * cos_align)."""
    betas = beta_kls or [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    cosines = cos_alignments or [0.0, 0.25, 0.5, 0.75, 1.0]
    deltas = margins or [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]

    grid: list[dict[str, float]] = []
    for beta in betas:
        for cos_a in cosines:
            bias_logit = (eta_eff / (beta + eps_curv)) * cos_a
            p_tie = _sigmoid(bias_logit)
            grid.append(
                {
                    "beta_kl": beta,
                    "cos_align": cos_a,
                    "bias_logit": round(bias_logit, 4),
                    "p_ascii_at_zero_margin": round(p_tie, 4),
                }
            )

    margin_curves: list[dict[str, float]] = []
    for cos_a in [0.0, 0.5, 0.9]:
        bias_logit = (eta_eff / (0.02 + eps_curv)) * cos_a
        for d in deltas:
            p_cong = _sigmoid(alpha_sem * d + bias_logit)
            p_conf = _sigmoid(alpha_sem * d - bias_logit)
            margin_curves.append(
                {
                    "cos_align": cos_a,
                    "margin": d,
                    "p_semantic_congruent": round(p_cong, 4),
                    "p_semantic_conflict": round(p_conf, 4),
                    "crossover_margin_delta_star": round(bias_logit / alpha_sem, 4),
                }
            )

    return {"grid": grid, "margin_curves": margin_curves}


def majority_vote_step(p: float, group_size: int) -> float:
    """Exact one-step majority-vote update for odd `group_size`."""
    if group_size % 2 == 0:
        raise ValueError("group_size must be odd for exact tie-free majority vote")
    m = (group_size + 1) // 2
    total = 0.0
    for k in range(m, group_size + 1):
        total += math.comb(group_size, k) * (p**k) * ((1.0 - p) ** (group_size - k))
    return total


def majority_vote_lyapunov(group_size: int) -> float:
    """Exact derivative dp_{t+1}/dp_t at the unstable fixed point p=0.5."""
    if group_size % 2 == 0:
        raise ValueError("group_size must be odd")
    half = (group_size - 1) // 2
    return float(group_size * math.comb(group_size - 1, half) * (2.0 ** (-(group_size - 1))))


def theorem2_majority_collapse_dynamics(
    *,
    group_sizes: list[int] | None = None,
    eps0: float = 0.01,
    steps: int = 16,
    mc_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Theorem 2: Exact iterated majority-vote collapse + Monte Carlo validation."""
    gs = group_sizes or [3, 5, 9, 17, 33]
    rng = np.random.default_rng(seed)
    trajectories: list[dict[str, Any]] = []
    lyapunov_table: list[dict[str, float | int]] = []

    for g in gs:
        lam = majority_vote_lyapunov(g)
        lam_asymp = math.sqrt(2.0 * g / math.pi)
        # Approximate linearized rounds to reach p=0.90 (eps=0.40) from eps0
        t_to_90 = math.log(0.40 / eps0) / math.log(lam) if lam > 1.0 else float("inf")
        lyapunov_table.append(
            {
                "group_size": g,
                "lyapunov_exact": round(lam, 4),
                "lyapunov_asymptotic": round(lam_asymp, 4),
                "approx_steps_to_90pct": round(t_to_90, 2),
            }
        )

        p_exact = 0.5 + eps0
        p_mc = 0.5 + eps0
        for t in range(steps + 1):
            trajectories.append(
                {
                    "group_size": g,
                    "step": t,
                    "p_exact": round(p_exact, 5),
                    "p_mc": round(p_mc, 5),
                }
            )
            p_exact = majority_vote_step(p_exact, g)
            # Finite-sample MC simulation of G rollouts across mc_samples prompts
            wins = rng.binomial(g, p_mc, size=mc_samples)
            p_mc = float(np.mean(wins > (g / 2.0)))

    return {"lyapunov": lyapunov_table, "trajectories": trajectories}


def theorem3_bracket_amplification(
    *,
    probs: list[float] | None = None,
    max_rounds: int = 13,
) -> list[dict[str, float | int]]:
    """Theorem 3: Exponential bracket amplification (2p)^R across rounds R=1..max_rounds."""
    p_list = probs or [0.50, 0.55, 0.65, 0.75, 0.85]
    rows: list[dict[str, float | int]] = []
    for p in p_list:
        for r in range(1, max_rounds + 1):
            rows.append(
                {
                    "per_match_p": p,
                    "rounds": r,
                    "win_prob": p**r,
                    "uniform_prob": 0.5**r,
                    "amplification_factor": (2.0 * p) ** r,
                }
            )
    return rows


def run_all_theorems(seed: int = 42) -> dict[str, Any]:
    """Compute full analytical & Monte Carlo outputs for Exp 1."""
    return {
        "theorem1_spillover": theorem1_cross_task_spillover(),
        "theorem2_majority_collapse": theorem2_majority_collapse_dynamics(seed=seed),
        "theorem3_bracket_amplification": theorem3_bracket_amplification(),
    }
