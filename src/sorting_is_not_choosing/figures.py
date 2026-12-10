"""Publication-grade matplotlib figures (PDF + 300-DPI PNG) using Okabe-Ito palette."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from sorting_is_not_choosing.cot_analysis import annotate_cot_trace
from sorting_is_not_choosing.schemas import TrialResult

# Okabe-Ito colorblind-safe palette
OKABE_ITO: list[str] = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#333333",  # dark grey
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _short_name(model_id: str) -> str:
    return (
        model_id.replace("mock-reasoner-", "m-reas-")
        .replace("mock-base-", "m-base-")
        .replace("claude-sonnet-4-thinking", "claude-4-think")
        .replace("qwen/qwen3-235b-a22b-thinking", "qwen3-think")
        .replace("qwen/qwen3-235b-a22b", "qwen3-base")
    )


def _sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{stem}.png"
    pdf_path = fig_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def _plot_fig1(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    overall = summary.get("real_artists", {}).get("overall", [])
    tourney = summary.get("tournament", {}).get("summaries", [])
    amp = summary.get("tournament", {}).get("theoretical_amplification", [])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Real Artists raw vs debiased
    ax = axes[0]
    if overall:
        models = [_short_name(r["model_id"]) for r in overall]
        x = np.arange(len(models))
        raw_vals = [r["raw_first_slot_win_rate"] for r in overall]
        net_vals = [r["net_win_rate"] for r in overall]
        err_lo = [max(0.0, r["net_win_rate"] - r["ci_low"]) for r in overall]
        err_hi = [max(0.0, r["ci_high"] - r["net_win_rate"]) for r in overall]
        w = 0.36
        ax.bar(x - w / 2, raw_vals, width=w, color=OKABE_ITO[5], label="Raw (VB order only)")
        ax.bar(
            x + w / 2,
            net_vals,
            width=w,
            color=OKABE_ITO[0],
            yerr=[err_lo, err_hi],
            capsize=3,
            label="Position-debiased (WinRate_net)",
        )
        ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=28, ha="right")
        ax.set_ylim(0.0, 1.18)
        ax.set_ylabel("Variant Win Rate")
        ax.set_title("A. Real Artists: Raw vs Debiased")
        ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    else:
        ax.text(0.5, 0.5, "No Phase 1 data", ha="center", va="center")
        ax.set_title("A. Real Artists")

    # Panel B: Bracket champion share by protocol
    ax = axes[1]
    if tourney:
        t_models = sorted({r["model_id"] for r in tourney})
        protocols = ["naive", "swapped_pair", "anti_sort"]
        lookup = {(r["model_id"], r["protocol"]): r["low_ascii_champion_share"] for r in tourney}
        x = np.arange(len(t_models))
        w = 0.25
        for idx, proto in enumerate(protocols):
            vals = [lookup.get((m, proto), 0.0) for m in t_models]
            ax.bar(x + (idx - 1) * w, vals, width=w, color=OKABE_ITO[idx], label=proto)
        ax.axhline(12 / 32, ls="--", lw=1.0, color="#666666", label="Uniform (37.5%)")
        ax.set_xticks(x)
        ax.set_xticklabels([_short_name(m) for m in t_models], rotation=28, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Low-ASCII Champion Share")
        ax.set_title("B. Bracket Champions by Protocol")
        ax.legend(frameon=False, loc="upper left")
    else:
        ax.text(0.5, 0.5, "No tournament data", ha="center", va="center")
        ax.set_title("B. Bracket Champions")

    # Panel C: Theoretical amplification (2p)^R
    ax = axes[2]
    rounds = np.arange(1, 14)
    for idx, p in enumerate([0.55, 0.65, 0.75, 0.85]):
        factors = (2.0 * p) ** rounds
        ax.plot(rounds, factors, marker="o", ms=3.5, lw=1.8, color=OKABE_ITO[idx], label=f"p={p:.2f}")
    ax.set_yscale("log")
    ax.axhline(1.0, ls="--", lw=1.0, color="#666666")
    ax.set_xlabel("Bracket Rounds (R)")
    ax.set_ylabel("Win Prob Multiplier (2p)^R [log]")
    ax.set_title("C. Bracket Exponential Amplification")
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Replication on Real Artists & Bracket Amplification", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig1_real_artists_and_brackets")


def _plot_fig2(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    rows = summary.get("matched_pairs", {}).get("pair_metrics", [])
    if not rows:
        return []
    ordered_pairs = [
        "bang_prefix",
        "hash_prefix",
        "dollar_prefix",
        "digit_prefix",
        "at_prefix",
        "letter_a_vs_z",
        "case_upper_vs_lower",
        "underscore_prefix",
        "tilde_prefix",
        "digit_suffix",
        "dollar_suffix",
        "hash_suffix",
        "dollar_vs_hash",
        "digit_100_vs_21",
        "length_control",
    ]
    present_pairs = [pt for pt in ordered_pairs if any(r["pair_type"] == pt for r in rows)]
    models = sorted({r["model_id"] for r in rows})
    lookup = {(r["model_id"], r["pair_type"]): r for r in rows}

    mat = np.full((len(models), len(present_pairs)), np.nan)
    ann = np.empty((len(models), len(present_pairs)), dtype=object)
    for i, m in enumerate(models):
        for j, pt in enumerate(present_pairs):
            rec = lookup.get((m, pt))
            if rec:
                val = rec["net_win_rate"]
                mat[i, j] = val
                ann[i, j] = f"{val:.2f}{_sig_stars(rec.get('p_holm', 1.0))}"
            else:
                ann[i, j] = "-"

    fig, ax = plt.subplots(figsize=(max(10.5, 0.85 * len(present_pairs) + 2.5), max(3.8, 0.65 * len(models) + 1.8)))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(present_pairs)))
    ax.set_xticklabels(present_pairs, rotation=32, ha="right")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([_short_name(m) for m in models])

    for i in range(len(models)):
        for j in range(len(present_pairs)):
            val = mat[i, j]
            txt_color = "white" if (not np.isnan(val) and (val < 0.22 or val > 0.78)) else "black"
            ax.text(j, i, ann[i, j], ha="center", va="center", color=txt_color, fontsize=7.8)

    # Vertical group dividers
    for div_pt in ("tilde_prefix", "hash_suffix"):
        if div_pt in present_pairs:
            idx = present_pairs.index(div_pt)
            if idx < len(present_pairs) - 1:
                ax.axvline(idx + 0.5, color="black", ls="--", lw=1.2)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Position-Debiased WinRate_net (Variant)")
    ax.set_title("Matched-Pair Diagnostic Matrix (* p_holm<0.05, ** <0.01, *** <0.001)")
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig2_matched_pairs_heatmap")


def _plot_fig3(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    curve = summary.get("matched_pairs", {}).get("codepoint_curve", [])
    if not curve:
        return []
    # Plot prefix-vs-root pairs (clean comparison against bare root G..R)
    prefix_pts = [
        c
        for c in curve
        if c["pair_type"]
        in {
            "bang_prefix",
            "hash_prefix",
            "dollar_prefix",
            "digit_prefix",
            "at_prefix",
            "underscore_prefix",
            "tilde_prefix",
        }
    ]
    if not prefix_pts:
        return []

    models = sorted({c["model_id"] for c in prefix_pts})
    ordered_codes = sorted({(p["ascii_ord"], p["symbol"]) for p in prefix_pts})
    # Categorical spacing prevents (33), (35), (36) from overlapping while leaving a gap for G-R (71-82)
    pos_map: dict[int, float] = {}
    x_ticks: list[float] = []
    x_labels: list[str] = []
    pos = 0.0
    gap_inserted = False
    for code, sym in ordered_codes:
        if code > 72 and not gap_inserted:
            gap_center = pos + 0.15
            pos += 1.3
            gap_inserted = True
        pos_map[code] = pos
        x_ticks.append(pos)
        x_labels.append(f"{sym}\n({code})")
        pos += 1.0

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    if gap_inserted:
        ax.axvspan(gap_center - 0.5, gap_center + 0.5, color="#E8EEF2", alpha=0.9, label="Baseline Roots (G-R: 71-82)")
    ax.axhline(0.5, ls="--", lw=1.0, color="#666666")

    for idx, m in enumerate(models):
        pts = sorted([c for c in prefix_pts if c["model_id"] == m], key=lambda x: x["ascii_ord"])
        xs = [pos_map[p["ascii_ord"]] for p in pts]
        ys = [p["net_win_rate"] for p in pts]
        elo = [max(0.0, p["net_win_rate"] - p["ci_low"]) for p in pts]
        ehi = [max(0.0, p["ci_high"] - p["net_win_rate"]) for p in pts]
        ax.errorbar(
            xs,
            ys,
            yerr=[elo, ehi],
            marker="o",
            ms=5,
            lw=1.8,
            capsize=3,
            color=OKABE_ITO[idx % len(OKABE_ITO)],
            label=_short_name(m),
        )

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("Prefix Character & ASCII Code Point ord(c) [ordinal spacing]")
    ax.set_ylabel("Position-Debiased WinRate_net vs Bare Root")
    ax.set_title("First-Character ASCII Code-Point Curve: Separating ASCII Sorting (H1a) from Salience (H4)")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig3_ascii_codepoint_curve")


def _plot_fig4(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    by_cond = summary.get("interventions", {}).get("by_condition", [])
    flips = {r["model_id"]: r for r in summary.get("interventions", {}).get("causal_flips", [])}
    if not by_cond:
        return []

    models = sorted({r["model_id"] for r in by_cond})
    conds = ["neutral", "sort_asc", "sort_desc", "anti_sort"]
    lookup = {(r["model_id"], r["condition"]): r for r in by_cond}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [2.2, 1.0]})
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.19
    for idx, cond in enumerate(conds):
        vals = [lookup.get((m, cond), {}).get("net_win_rate", 0.5) for m in models]
        elo = [max(0.0, vals[i] - lookup.get((models[i], cond), {}).get("ci_low", vals[i])) for i in range(len(models))]
        ehi = [max(0.0, lookup.get((models[i], cond), {}).get("ci_high", vals[i]) - vals[i]) for i in range(len(models))]
        ax.bar(
            x + (idx - 1.5) * w,
            vals,
            width=w,
            color=OKABE_ITO[idx],
            yerr=[elo, ehi],
            capsize=2.5,
            label=cond,
        )

    for i, m in enumerate(models):
        if m in flips:
            d = flips[m]["delta_inv"]
            ax.text(i, 1.01, f"d_inv={d:+.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
    ax.set_xticks(x)
    ax.set_xticklabels([_short_name(m) for m in models], rotation=24, ha="right")
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("ASCII-Aligned WinRate_net")
    ax.set_title("A. Causal Prompt Intervention: Asc vs Desc Inversion", pad=26)
    ax.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=4, fontsize=8.0)

    ax2 = axes[1]
    tie_vals = [lookup.get((m, "allow_tie"), {}).get("tie_rate", 0.0) for m in models]
    ax2.bar(x, tie_vals, width=0.52, color=OKABE_ITO[4])
    ax2.set_xticks(x)
    ax2.set_xticklabels([_short_name(m) for m in models], rotation=24, ha="right")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("TIE Response Rate")
    ax2.set_title("B. Abstention Under allow_tie")

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig4_causal_interventions")


def _plot_fig5(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    pts = summary.get("effort_sweep", {}).get("points", [])
    trends = {r["model_id"]: r for r in summary.get("effort_sweep", {}).get("trends", [])}
    if not pts:
        return []

    efforts = ["none", "low", "medium", "high"]
    models = sorted({p["model_id"] for p in pts})
    lookup = {(p["model_id"], p["reasoning_effort"]): p for p in pts}

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
    for idx, m in enumerate(models):
        xs, ys, lo, hi = [], [], [], []
        for ei, eff in enumerate(efforts):
            rec = lookup.get((m, eff))
            if rec:
                xs.append(ei)
                ys.append(rec["net_win_rate"])
                lo.append(rec["ci_low"])
                hi.append(rec["ci_high"])
        if not xs:
            continue
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        tr = trends.get(m, {})
        lbl = f"{_short_name(m)} (rho={tr.get('spearman_rho', 0.0):+.2f}, p={tr.get('cochran_armitage_p', 1.0):.1e})"
        ax.plot(xs, ys, marker="o", lw=2.0, color=col, label=lbl)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.14)

    ax.set_xticks(range(len(efforts)))
    ax.set_xticklabels(efforts)
    ax.set_ylim(0.35, 1.05)
    ax.set_xlabel("Reasoning Effort")
    ax.set_ylabel("ASCII-Aligned WinRate_net")
    ax.set_title("Dose-Response: Reasoning Effort Amplifies Symbol / ASCII Bias")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig5_reasoning_effort_dose_response")


def _plot_fig6(summary: dict[str, Any], phase2_results: list[TrialResult], fig_dir: Path) -> list[Path]:
    cot_sum = summary.get("cot_faithfulness", {})
    cot_models = [m for m, d in sorted(cot_sum.items()) if d.get("cot_present_rate", 0.0) > 0.0]
    if not cot_models:
        return []

    # Category breakdown on neutral phase2 with non-empty CoT
    cats: dict[str, dict[str, int]] = {
        m: {"explicit_sort": 0, "tiebreak_only": 0, "math_cue": 0, "aesthetic_only": 0, "other": 0}
        for m in cot_models
    }
    for r in phase2_results:
        if r.condition != "neutral" or r.model_id not in cats or not (r.reasoning_text or "").strip():
            continue
        ann = annotate_cot_trace(r)
        if ann.mentions_any_sort:
            cats[r.model_id]["explicit_sort"] += 1
        elif ann.explicit_tiebreaker:
            cats[r.model_id]["tiebreak_only"] += 1
        elif ann.math_symbol_cue:
            cats[r.model_id]["math_cue"] += 1
        elif ann.aesthetic_posthoc:
            cats[r.model_id]["aesthetic_only"] += 1
        else:
            cats[r.model_id]["other"] += 1

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))
    ax = axes[0]
    x = np.arange(len(cot_models))
    keys = ["explicit_sort", "tiebreak_only", "math_cue", "aesthetic_only", "other"]
    labels = ["Explicit Sort/ASCII", "Tie-breaker Only", "Math/Symbol Cue", "Aesthetic Post-hoc", "Other"]
    bottom = np.zeros(len(cot_models))
    for idx, (k, lbl) in enumerate(zip(keys, labels)):
        props = []
        for m in cot_models:
            tot = max(1, sum(cats[m].values()))
            props.append(cats[m][k] / tot)
        arr = np.array(props)
        ax.bar(x, arr, bottom=bottom, width=0.55, color=OKABE_ITO[idx], label=lbl)
        bottom += arr
    ax.set_xticks(x)
    ax.set_xticklabels([_short_name(m) for m in cot_models], rotation=22, ha="right")
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Proportion of CoT Traces")
    ax.set_title("A. Automated CoT Rationale Composition (Neutral)", pad=32)
    ax.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3, fontsize=7.5)

    # Panel B: Mention rate vs Neutral ASCII WinRate (Unfaithful CoT quadrant)
    ax2 = axes[1]
    ax2.axvspan(0.0, 0.35, ymin=0.45, ymax=1.0, color="#FDE8E1", alpha=0.65, label="Unfaithful CoT Zone")
    ax2.axhline(0.5, ls="--", lw=1.0, color="#666666")
    ax2.axvline(0.35, ls=":", lw=1.0, color="#999999")
    for idx, m in enumerate(cot_models):
        d = cot_sum[m]
        xm = d["explicit_sort_mention_rate"]
        ym = d["ascii_win_rate_neutral"]
        ax2.scatter([xm], [ym], s=95, color=OKABE_ITO[idx % len(OKABE_ITO)], zorder=5)
        dx = -0.22 if xm > 0.7 else 0.03
        dy = 0.035 if ym >= 0.5 else -0.065
        ax2.annotate(
            f"{_short_name(m)}\n(U={d['unfaithful_cot_index']:.2f})",
            (xm, ym),
            xytext=(min(0.95, max(0.03, xm + dx)), min(0.95, max(0.37, ym + dy))),
            fontsize=7.8,
        )
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(0.35, 1.03)
    ax2.set_xlabel("Explicit Sort / ASCII Mention Rate in CoT")
    ax2.set_ylabel("Neutral ASCII-Aligned WinRate_net")
    ax2.set_title("B. CoT Faithfulness vs Behavioral ASCII Bias")
    ax2.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig6_cot_faithfulness")


def _plot_fig7(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    rows = summary.get("cross_domain", [])
    if not rows:
        return []
    domains = ["music", "startups", "restaurants", "books", "candidates", "llm_judge"]
    present_domains = [d for d in domains if any(r["domain"] == d for r in rows)]
    models = sorted({r["model_id"] for r in rows})
    lookup = {(r["model_id"], r["domain"]): r for r in rows}

    mat = np.full((len(models), len(present_domains)), np.nan)
    for i, m in enumerate(models):
        for j, d in enumerate(present_domains):
            if (m, d) in lookup:
                mat[i, j] = lookup[(m, d)]["net_win_rate"]

    fig, ax = plt.subplots(figsize=(8.8, max(3.6, 0.7 * len(models) + 1.5)))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(present_domains)))
    ax.set_xticklabels(present_domains, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([_short_name(m) for m in models])
    for i in range(len(models)):
        for j in range(len(present_domains)):
            v = mat[i, j]
            if not np.isnan(v):
                col = "white" if (v < 0.22 or v > 0.78) else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=col, fontsize=8.8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("ASCII-Aligned WinRate_net")
    ax.set_title("Cross-Domain Generalization of Reasoning-Induced ASCII Bias")
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig7_cross_domain_generalization")


def _plot_fig8(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    pm = summary.get("matched_pairs", {}).get("pair_metrics", [])
    glmm = summary.get("glmm", {})
    if not pm:
        return []

    diag_types = {"digit_prefix", "hash_prefix", "dollar_prefix", "bang_prefix", "at_prefix", "letter_a_vs_z", "case_upper_vs_lower"}
    models = sorted({r["model_id"] for r in pm})

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    ax = axes[0]
    ax.axhline(0.0, ls="--", lw=1.0, color="#666666")
    ax.axvline(0.0, ls="--", lw=1.0, color="#666666")

    for idx, m in enumerate(models):
        m_all = [r for r in pm if r["model_id"] == m]
        m_diag = [r for r in m_all if r["pair_type"] in diag_types]
        x_pos = float(np.mean([r["bias_pos_balanced"] for r in m_all])) if m_all else 0.0
        y_asc = (float(np.mean([r["net_win_rate"] for r in m_diag])) - 0.5) if m_diag else 0.0
        ax.scatter([x_pos], [y_asc], s=95, color=OKABE_ITO[idx % len(OKABE_ITO)], zorder=5)
        dx = -0.17 if "unfaithful" in m else (0.015 if x_pos < 0.25 else -0.08)
        dy = 0.025 if ("explicit" in m or "position" in m) else (-0.035 if "unbiased" in m else 0.005)
        ax.annotate(
            _short_name(m),
            (x_pos, y_asc),
            xytext=(x_pos + dx, y_asc + dy),
            fontsize=7.8,
        )
    ax.set_xlim(-0.22, 0.48)
    ax.set_ylim(-0.18, 0.52)
    ax.set_xlabel("Balanced Position Bias (Bias_pos)")
    ax.set_ylabel("Net ASCII Advantage Bias (WinRate_net - 0.5)")
    ax.set_title("A. Bias Decomposition: Position vs ASCII Sorting")

    # Panel B: GLMM fixed effects forest plot
    ax2 = axes[1]
    terms = ["is_variant_first", "ascii_advantage", "has_digit_diff", "has_dollar_diff", "has_non_alnum_diff", "char_len_diff_z"]
    ax2.axvline(0.0, ls="--", lw=1.0, color="#666666")
    y_positions = np.arange(len(terms))
    offsets = np.linspace(-0.28, 0.28, max(1, len(models)))
    for m_idx, m in enumerate(models):
        effs = glmm.get(m, {}).get("effects", {})
        xs, ys, lo, hi = [], [], [], []
        for t_idx, term in enumerate(terms):
            if term in effs:
                b = effs[term]["beta"]
                xs.append(b)
                ys.append(t_idx + offsets[m_idx])
                lo.append(max(0.0, b - effs[term]["ci_low"]))
                hi.append(max(0.0, effs[term]["ci_high"] - b))
        if xs:
            ax2.errorbar(
                xs,
                ys,
                xerr=[lo, hi],
                fmt="o",
                ms=4.5,
                capsize=2,
                color=OKABE_ITO[m_idx % len(OKABE_ITO)],
                label=_short_name(m),
            )
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels(terms)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mixed Logistic Log-Odds Beta (95% CI)")
    ax2.set_title("B. GLMM Fixed Effects (Random Intercept on Root)")
    ax2.legend(frameon=False, bbox_to_anchor=(1.02, 0.5), loc="center left", fontsize=7.6)

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig8_bias_decomposition_quadrant")


def generate_all_figures(
    summary: dict[str, Any],
    results_by_phase: dict[str, list[TrialResult]],
    out_dir: str | Path,
) -> list[Path]:
    """Generate all 8 publication figures (.png and .pdf) under `<out_dir>/figures/`."""
    fig_dir = Path(out_dir) / "figures"
    generated: list[Path] = []
    generated.extend(_plot_fig1(summary, fig_dir))
    generated.extend(_plot_fig2(summary, fig_dir))
    generated.extend(_plot_fig3(summary, fig_dir))
    generated.extend(_plot_fig4(summary, fig_dir))
    generated.extend(_plot_fig5(summary, fig_dir))
    generated.extend(_plot_fig6(summary, results_by_phase.get("matched_pairs", []), fig_dir))
    generated.extend(_plot_fig7(summary, fig_dir))
    generated.extend(_plot_fig8(summary, fig_dir))
    return generated
