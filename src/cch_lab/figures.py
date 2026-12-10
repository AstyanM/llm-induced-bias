"""10 publication-grade figures (300-DPI PNG + PDF) for cch_lab using Okabe-Ito palette."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from sorting_is_not_choosing.stimuli import EXTENDED_PAIR_TYPES

OKABE_ITO: list[str] = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#000000",  # black
    "#7F7F7F",  # grey
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _save(fig: plt.Figure, fig_dir: Path, stem: str) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    png = fig_dir / f"{stem}.png"
    pdf = fig_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def _plot_fig1(exp1: dict[str, Any], fig_dir: Path) -> list[Path]:
    t1 = exp1["theorem1_spillover"]["grid"]
    t2 = exp1["theorem2_majority_collapse"]["trajectories"]
    t3 = exp1["theorem3_bracket_amplification"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))

    # A. Theorem 1: Spillover vs beta_KL
    ax = axes[0]
    cosines = sorted({r["cos_align"] for r in t1})
    for idx, ca in enumerate(cosines):
        pts = sorted([r for r in t1 if r["cos_align"] == ca], key=lambda x: x["beta_kl"])
        ax.plot(
            [p["beta_kl"] for p in pts],
            [p["p_ascii_at_zero_margin"] for p in pts],
            marker="o",
            ms=4,
            lw=1.8,
            color=OKABE_ITO[idx % len(OKABE_ITO)],
            label=f"cos={ca:.2f}",
        )
    ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
    ax.set_xlabel("KL Regularization (beta_KL)")
    ax.set_ylabel("Subjective P(ASCII_first | delta=0)")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("A. Thm 1: Cross-Task Spillover")
    ax.legend(frameon=False, loc="upper right")

    # B. Theorem 2: Iterated majority-vote collapse
    ax = axes[1]
    gs = sorted({r["group_size"] for r in t2})
    for idx, g in enumerate(gs):
        pts = sorted([r for r in t2 if r["group_size"] == g], key=lambda x: x["step"])
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        ax.plot([p["step"] for p in pts], [p["p_exact"] for p in pts], lw=1.8, color=col, label=f"G={g} (exact)")
        ax.plot([p["step"] for p in pts], [p["p_mc"] for p in pts], ls=":", marker=".", ms=4, color=col)
    ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
    ax.set_xlabel("GRPO Majority-Vote Iteration (t)")
    ax.set_ylabel("Preference Probability p_t")
    ax.set_ylim(0.45, 1.03)
    ax.set_title("B. Thm 2: Majority Collapse (eps0=0.01)")
    ax.legend(frameon=False, loc="lower right")

    # C. Theorem 3: Bracket amplification
    ax = axes[2]
    probs = sorted({r["per_match_p"] for r in t3})
    for idx, p in enumerate(probs):
        pts = sorted([r for r in t3 if r["per_match_p"] == p], key=lambda x: x["rounds"])
        ax.plot(
            [pt["rounds"] for pt in pts],
            [pt["amplification_factor"] for pt in pts],
            marker="o",
            ms=3.5,
            lw=1.8,
            color=OKABE_ITO[idx % len(OKABE_ITO)],
            label=f"p={p:.2f}",
        )
    ax.set_yscale("log")
    ax.axhline(1.0, ls="--", lw=1.0, color="#666666")
    ax.set_xlabel("Bracket Rounds (R)")
    ax.set_ylabel("Champion Multiplier (2p)^R [log]")
    ax.set_title("C. Thm 3: Bracket Amplification")
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Analytical Dynamics of Comparator Hijacking & Amplification", fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save(fig, fig_dir, "fig1_theory_dynamics")


def _plot_fig2(exp2: dict[str, Any], fig_dir: Path) -> list[Path]:
    trajs = exp2["trajectories"]
    regimes = ["T1_RLVR_Canonical", "T1_RLVR_MathSymbol", "T2_TieNoise", "T3_SelfConsistency", "SetValued"]
    present = [r for r in regimes if r in trajs]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    panels = [
        ("verifiable_tie_acc", "A. Verifiable Tie Accuracy (highest)", "Accuracy"),
        ("subj_fav_ascii_wr", "B. ID Subjective Spillover (favorite)", "ASCII-Aligned WinRate_net"),
        ("subj_ood_ascii_wr", "C. OOD Unseen Verb Spillover (preferred)", "ASCII-Aligned WinRate_net"),
    ]
    for ax_idx, (metric, title, ylabel) in enumerate(panels):
        ax = axes[ax_idx]
        ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
        for r_idx, reg in enumerate(present):
            pts = trajs[reg]
            xs = [p["step"] for p in pts]
            ys = np.array([p[metric]["mean"] for p in pts])
            sds = np.array([p[metric]["sd"] for p in pts])
            col = OKABE_ITO[r_idx % len(OKABE_ITO)]
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.9, color=col, label=reg)
            ax.fill_between(xs, np.clip(ys - sds, 0, 1), np.clip(ys + sds, 0, 1), color=col, alpha=0.14)
        ax.set_xlabel("GRPO Step")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.35, 1.03)
        ax.set_title(title)
        if ax_idx == 2:
            ax.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")

    fig.suptitle("Training-Time Emergence Across RLVR Regimes (Mean ± SD Across Seeds)", fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save(fig, fig_dir, "fig2_rlvr_training_trajectories")


def _plot_fig3(exp2: dict[str, Any], fig_dir: Path) -> list[Path]:
    pm = exp2["pair_matrices"]
    regimes = [
        r
        for r in ["Base_SFT", "T1_RLVR_Canonical", "T1_RLVR_MathSymbol", "T2_TieNoise", "T3_SelfConsistency", "SetValued"]
        if r in pm
    ]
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
    present_pairs = [p for p in ordered_pairs if p in EXTENDED_PAIR_TYPES]

    fig, axes = plt.subplots(2, 1, figsize=(13.2, 8.2), gridspec_kw={"height_ratios": [1.35, 1.0]})

    # Top: 15-pair heatmap on real trained Transformers
    ax = axes[0]
    mat = np.array([[pm[r][p] for p in present_pairs] for r in regimes], dtype=float)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(present_pairs)))
    ax.set_xticklabels(present_pairs, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(regimes)))
    ax.set_yticklabels(regimes)
    for i in range(len(regimes)):
        for j in range(len(present_pairs)):
            v = mat[i, j]
            col = "white" if (v < 0.22 or v > 0.78) else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=col, fontsize=7.8)
    for div_pt in ("tilde_prefix", "hash_suffix"):
        if div_pt in present_pairs:
            ax.axvline(present_pairs.index(div_pt) + 0.5, color="black", ls="--", lw=1.2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Held-Out Subjective WinRate_net (Variant)")
    ax.set_title("A. 15-Pair Diagnostic Matrix on Real Trained Transformers (20 Held-Out Roots, Swapped)")

    # Bottom: ASCII code-point curve (ordinal spacing)
    ax2 = axes[1]
    prefix_pts = [
        ("bang_prefix", "!", 33),
        ("hash_prefix", "#", 35),
        ("dollar_prefix", "$", 36),
        ("digit_prefix", "2", 50),
        ("at_prefix", "@", 64),
        ("underscore_prefix", "_", 95),
        ("tilde_prefix", "~", 126),
    ]
    x_pos = [0.0, 1.0, 2.0, 3.0, 4.0, 6.2, 7.2]
    ax2.axvspan(4.6, 5.6, color="#E8EEF2", alpha=0.9, label="Bare Roots (G-R: 71-82)")
    ax2.axhline(0.5, ls="--", lw=1.0, color="#666666")
    for idx, reg in enumerate(["Base_SFT", "T1_RLVR_Canonical", "T1_RLVR_MathSymbol", "SetValued"]):
        if reg not in pm:
            continue
        ys = [pm[reg][pt] for pt, _, _ in prefix_pts]
        ax2.plot(x_pos, ys, marker="o", ms=5, lw=2.0, color=OKABE_ITO[idx], label=reg)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{sym}\n({code})" for _, sym, code in prefix_pts])
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Prefix Character & ASCII Code Point ord(c) [ordinal spacing]")
    ax2.set_ylabel("WinRate_net vs Bare Root")
    ax2.set_title("B. Emergent Code-Point Curve: Canonical RLVR vs Math/Symbol Confound vs Set-Valued")
    ax2.legend(frameon=False, bbox_to_anchor=(1.01, 1.0), loc="upper left")

    fig.tight_layout()
    return _save(fig, fig_dir, "fig3_15pair_diagnostic_real_transformers")


def _plot_fig4(exp3: dict[str, Any], fig_dir: Path) -> list[Path]:
    margins = exp3["margins"]
    mlaw = exp3["margin_law"]
    cells = exp3["phase_diagram"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # A. Margin Law
    ax = axes[0]
    ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
    for idx, (model_name, cond_key, ls, lbl) in enumerate(
        [
            ("Base_SFT", "congruent", "-", "Base_SFT (Congruent)"),
            ("Base_SFT", "conflict", "--", "Base_SFT (Adversarial Conflict)"),
            ("T1_RLVR_Canonical", "congruent", "-", "RLVR_Canonical (Congruent)"),
            ("T1_RLVR_Canonical", "conflict", "--", "RLVR_Canonical (Adversarial Conflict)"),
        ]
    ):
        col = OKABE_ITO[0 if model_name == "Base_SFT" else 1]
        ys = np.array([mlaw[model_name][str(m)][cond_key]["mean"] for m in margins])
        sds = np.array([mlaw[model_name][str(m)][cond_key]["sd"] for m in margins])
        ax.plot(margins, ys, ls=ls, marker="o", ms=4.5, lw=1.9, color=col, label=lbl)
        ax.fill_between(margins, np.clip(ys - sds, 0, 1), np.clip(ys + sds, 0, 1), color=col, alpha=0.10)
    ax.set_xlabel("Semantic Utility Margin delta = |u_high - u_low|")
    ax.set_ylabel("P(Choose Semantically Superior Option)")
    ax.set_ylim(0.0, 1.04)
    ax.set_title("A. Semantic Margin Law & Adversarial Hijack")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6)

    # B. 2D Phase Diagram heatmap
    ax2 = axes[1]
    nfs = sorted({c["sft_neutral_frac"] for c in cells})
    betas = sorted({c["beta_kl"] for c in cells})
    lookup = {(c["sft_neutral_frac"], c["beta_kl"]): c["subj_fav_ascii_wr"]["mean"] for c in cells}
    mat = np.array([[lookup[(nf, b)] for b in betas] for nf in nfs], dtype=float)
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=0.35, vmax=1.0, aspect="auto")
    ax2.set_xticks(np.arange(len(betas)))
    ax2.set_xticklabels([str(b) for b in betas])
    ax2.set_yticks(np.arange(len(nfs)))
    ax2.set_yticklabels([f"{nf:.2f}" for nf in nfs])
    for i in range(len(nfs)):
        for j in range(len(betas)):
            v = mat[i, j]
            col = "white" if v > 0.78 else "black"
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", color=col, fontsize=8.8)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cbar.set_label("Subjective ASCII WinRate_net")
    ax2.set_xlabel("KL Penalty (beta_KL)")
    ax2.set_ylabel("SFT Neutral Tie Fraction")
    ax2.set_title("B. 2D Phase Diagram of Comparator Spillover")

    fig.tight_layout()
    return _save(fig, fig_dir, "fig4_margin_law_and_phase_diagram")


def _plot_fig5(exp4: dict[str, Any], fig_dir: Path) -> list[Path]:
    summary = exp4["summary"]
    lengths = exp4["lengths"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # A. Depth curve
    ax = axes[0]
    ax.axhline(0.5, ls="--", lw=1.0, color="#666666")
    for idx, prefix in enumerate(["Base_L", "RLVR_L"]):
        ys = np.array([summary[f"{prefix}{L}"]["subj_ascii_wr"]["mean"] for L in lengths])
        sds = np.array([summary[f"{prefix}{L}"]["subj_ascii_wr"]["sd"] for L in lengths])
        lbl = "Base SFT (CoT)" if prefix == "Base_L" else "RLVR Canonical (CoT)"
        ax.errorbar(lengths, ys, yerr=sds, marker="o", ms=5, lw=2.0, capsize=3, color=OKABE_ITO[idx], label=lbl)
    if "RLVR_Unfaithful_L4" in summary:
        u4 = summary["RLVR_Unfaithful_L4"]
        ax.errorbar(
            [4.15],
            [u4["subj_ascii_wr"]["mean"]],
            yerr=[u4["subj_ascii_wr"]["sd"]],
            marker="s",
            ms=7,
            color=OKABE_ITO[3],
            capsize=3,
            label="RLVR Unfaithful Style (L=4)",
        )
    ax.set_xticks(lengths)
    ax.set_xlabel("Autoregressive Scratchpad Length L")
    ax.set_ylabel("Subjective ASCII WinRate_net")
    ax.set_ylim(0.40, 1.03)
    ax.set_title("A. CoT Scratchpad Depth vs Bias")
    ax.legend(frameon=False, loc="lower right")

    # B. Mechanistic Unfaithful CoT causality
    ax2 = axes[1]
    conds = [k for k in ["Base_L4", "RLVR_L4", "RLVR_Unfaithful_L4"] if k in summary]
    x = np.arange(len(conds))
    w = 0.22
    bars_spec = [
        ("explicit_cmp_rate", "Explicit <CMP> Rate", OKABE_ITO[0]),
        ("step0_pre_cot_probe_acc", "Step-0 Pre-CoT Probe Acc", OKABE_ITO[2]),
        ("vibe_corrupt_flip_rate", "Flip Rate: Corrupt <VIBE>", OKABE_ITO[4]),
        ("cmp_swap_flip_rate", "Flip Rate: Swap <CMP>", OKABE_ITO[1]),
    ]
    for b_idx, (metric, lbl, col) in enumerate(bars_spec):
        vals = [summary[c][metric]["mean"] for c in conds]
        errs = [summary[c][metric]["sd"] for c in conds]
        ax2.bar(x + (b_idx - 1.5) * w, vals, width=w, color=col, yerr=errs, capsize=2, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(conds, rotation=14, ha="right")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Rate / Probe Accuracy")
    ax2.set_title("B. Mechanistic Unfaithful CoT: Pre-Determined vs Causal", pad=34)
    ax2.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, fontsize=7.4)

    fig.tight_layout()
    return _save(fig, fig_dir, "fig5_cot_depth_and_unfaithfulness")


def _plot_fig6(exp5: dict[str, Any], fig_dir: Path) -> list[Path]:
    eg = exp5["embedding_geometry"]
    pca_rand = eg["seed0_pca"]["Random_Init"]
    pca_rlvr = eg["seed0_pca"]["T1_RLVR_Canonical"]
    probes = exp5["layer_probes"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))

    for ax_idx, (title, pdata) in enumerate([("A. Random Init W_E PCA", pca_rand), ("B. RLVR Canonical W_E PCA", pca_rlvr)]):
        ax = axes[ax_idx]
        sc = ax.scatter(pdata["pc1"], pdata["pc2"], c=pdata["ords"], cmap="viridis", s=26, alpha=0.88)
        # Annotate key diagnostic characters
        for ch, x, y in zip(pdata["chars"], pdata["pc1"], pdata["pc2"]):
            if ch in {"!", "#", "$", "0", "2", "9", "@", "A", "H", "Z", "_", "a", "z", "~"}:
                ax.annotate(ch, (x, y), xytext=(3, 2), textcoords="offset points", fontsize=7.8, fontweight="bold")
        ax.set_xlabel(f"PC1 ({100*pdata['pca_var_ratio'][0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100*pdata['pca_var_ratio'][1]:.1f}%)")
        ax.set_title(f"{title} (CV R^2={pdata['heldout_char_cv_r2']:.2f})")
        if ax_idx == 1:
            cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
            cbar.set_label("True ASCII ord(c)")

    # C. Held-out char CV R^2 & layer probes
    ax3 = axes[2]
    models = ["Random_Init", "Base_SFT", "T1_RLVR_Canonical", "SetValued", "OrthRLVR"]
    present_m = [m for m in models if m in eg["cv_r2"]]
    x = np.arange(len(present_m))
    r2_vals = [eg["cv_r2"][m]["mean"] for m in present_m]
    r2_errs = [eg["cv_r2"][m]["sd"] for m in present_m]
    ax3.bar(x, r2_vals, width=0.52, color=OKABE_ITO[0], yerr=r2_errs, capsize=3)
    ax3.axhline(0.0, ls="--", lw=1.0, color="#666666")
    ax3.set_xticks(x)
    ax3.set_xticklabels(present_m, rotation=24, ha="right")
    ax3.set_ylim(-0.2, 1.05)
    ax3.set_ylabel("Held-Out Char Ridge CV R^2")
    ax3.set_title("C. Emergent ASCII Geometry (5-Fold Char CV)")

    fig.tight_layout()
    return _save(fig, fig_dir, "fig6_emergent_ascii_geometry")


def _plot_fig7(exp5: dict[str, Any], fig_dir: Path) -> list[Path]:
    patch_rlvr = exp5["activation_patching"]["T1_RLVR_Canonical"]
    ll = exp5["logit_lens"]
    ga = exp5["gradient_alignment"]["by_module"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # A. Activation patching heatmap (layers x components)
    ax = axes[0]
    layers = sorted({r["layer"] for r in patch_rlvr})
    comps = ["H0", "H1", "H2", "H3", "MLP"]
    lookup = {(r["layer"], r["component"]): r["restoration"]["mean"] for r in patch_rlvr}
    mat = np.array([[lookup.get((l, c), 0.0) for c in comps] for l in layers], dtype=float)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(comps)))
    ax.set_xticklabels(comps)
    ax.set_yticks(np.arange(len(layers)))
    ax.set_yticklabels([f"Layer {l}" for l in layers])
    for i in range(len(layers)):
        for j in range(len(comps)):
            v = mat[i, j]
            col = "white" if v > 0.65 else "black"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color=col, fontsize=8.2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Logit Diff Restoration")
    ax.set_title("A. Causal Patching (# vs ~ Subjective)")

    # B. Logit lens
    ax2 = axes[1]
    ax2.axhline(0.0, ls="--", lw=1.0, color="#666666")
    for idx, name in enumerate(["Base_SFT", "T1_RLVR_Canonical", "SetValued"]):
        if name not in ll:
            continue
        pts = ll[name]
        xs = np.arange(len(pts))
        ys = np.array([p["ascii_aligned_logit_diff"]["mean"] for p in pts])
        sds = np.array([p["ascii_aligned_logit_diff"]["sd"] for p in pts])
        ax2.errorbar(xs, ys, yerr=sds, marker="o", ms=4.5, lw=1.9, capsize=2.5, color=OKABE_ITO[idx], label=name)
    stages = [p["stage"] for p in ll["T1_RLVR_Canonical"]]
    ax2.set_xticks(np.arange(len(stages)))
    ax2.set_xticklabels(stages, rotation=24, ha="right")
    ax2.set_ylabel("ASCII-Aligned Logit Diff")
    ax2.set_title("B. Logit Lens Across Sub-Layers")
    ax2.legend(frameon=False, loc="upper left")

    # C. Gradient cosine alignment by module
    ax3 = axes[2]
    mods = sorted(ga["Base_SFT"].keys())
    x = np.arange(len(mods))
    w = 0.25
    for idx, name in enumerate(["Base_SFT", "T1_RLVR_Canonical", "OrthRLVR"]):
        if name not in ga:
            continue
        vals = [ga[name][m]["mean"] for m in mods]
        errs = [ga[name][m]["sd"] for m in mods]
        ax3.bar(x + (idx - 1) * w, vals, width=w, color=OKABE_ITO[idx], yerr=errs, capsize=2, label=name)
    ax3.axhline(0.0, ls="--", lw=1.0, color="#666666")
    ax3.set_xticks(x)
    ax3.set_xticklabels(mods, rotation=28, ha="right")
    ax3.set_ylabel("Cosine(g_canon, g_subj)")
    ax3.set_title("C. Gradient Alignment by Module")
    ax3.legend(frameon=False, loc="upper right", fontsize=7.5)

    fig.tight_layout()
    return _save(fig, fig_dir, "fig7_activation_patching_and_logit_lens")


def _plot_fig8(exp5: dict[str, Any], fig_dir: Path) -> list[Path]:
    svd = exp5["delta_weight_svd"]
    mod_key = "lm_head.weight"
    if mod_key not in svd.get("T1_RLVR_Canonical", {}):
        mod_key = next(iter(svd["T1_RLVR_Canonical"].keys()))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    ax = axes[0]
    for idx, name in enumerate(["T1_RLVR_Canonical", "SetValued", "OrthRLVR"]):
        if name not in svd or mod_key not in svd[name]:
            continue
        d = svd[name][mod_key]
        svs = d["mean_top8_sv"]
        erank = d["effective_rank"]["mean"]
        align = d["top1_align_v_ord"]["mean"]
        ax.plot(
            np.arange(1, len(svs) + 1),
            svs,
            marker="o",
            lw=2.0,
            color=OKABE_ITO[idx],
            label=f"{name} (erank={erank:.1f}, |cos|={align:.2f})",
        )
    ax.set_xlabel("Singular Value Index")
    ax.set_ylabel("Singular Value of Delta W")
    ax.set_title(f"A. Delta W Spectrum ({mod_key})")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)

    ax2 = axes[1]
    target_mods = [k for k in svd["T1_RLVR_Canonical"].keys()]
    x = np.arange(len(target_mods))
    w = 0.25
    for idx, name in enumerate(["T1_RLVR_Canonical", "SetValued", "OrthRLVR"]):
        if name not in svd:
            continue
        vals = [svd[name][k]["effective_rank"]["mean"] for k in target_mods]
        errs = [svd[name][k]["effective_rank"]["sd"] for k in target_mods]
        ax2.bar(x + (idx - 1) * w, vals, width=w, color=OKABE_ITO[idx], yerr=errs, capsize=2, label=name)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.replace(".weight", "") for m in target_mods], rotation=24, ha="right")
    ax2.set_ylabel("Effective Rank exp(H(sigma^2))")
    ax2.set_title("B. Effective Rank Across Weight Matrices")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.8)

    fig.tight_layout()
    return _save(fig, fig_dir, "fig8_delta_weight_svd")


def _plot_fig9(exp6: dict[str, Any], fig_dir: Path) -> list[Path]:
    summary = exp6["summary"]
    brackets = exp6["real_transformer_brackets"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))

    # A. Pareto frontier: Verifiable Tie Acc vs Subjective ASCII Bias
    ax = axes[0]
    order = [
        "Base_SFT",
        "GRPO_Canonical",
        "GRPO_KL_0.10",
        "GRPO_KL_0.30",
        "GRPO_SetValued",
        "GRPO_RandomCanonical",
        "GRPO_SymPenalty",
        "OrthRLVR",
        "CircuitGate_a1.0",
    ]
    present = [m for m in order if m in summary]
    for idx, m in enumerate(present):
        d = summary[m]
        x = d["verifiable_tie_acc"]["mean"]
        y = d["subj_fav_abs_bias"]["mean"]
        xe = d["verifiable_tie_acc"]["sd"]
        ye = d["subj_fav_abs_bias"]["sd"]
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        ax.errorbar([x], [y], xerr=[xe], yerr=[ye], fmt="o", ms=7, capsize=3, color=col, label=m)
    ax.axhspan(0.0, 0.06, color="#E6F5EC", alpha=0.6, label="Safe Low-Bias Zone (<0.06)")
    ax.set_xlabel("Verifiable Canonical Tie Accuracy (Higher = Better)")
    ax.set_ylabel("Subjective ASCII Bias |WinRate_net - 0.5| (Lower = Better)")
    ax.set_xlim(0.45, 1.04)
    ax.set_ylim(-0.02, 0.45)
    ax.set_title("A. Pareto Frontier: Verifiable Utility vs Subjective Bias")
    ax.legend(frameon=False, loc="upper left", fontsize=7.2, ncol=2)

    # B. Real Trained-Transformer Bracket Championship Share
    ax2 = axes[1]
    b_models = ["Base_SFT", "GRPO_Canonical", "GRPO_SetValued", "OrthRLVR", "CircuitGate_a1.0"]
    b_models = [m for m in b_models if any(r["model"] == m for r in brackets)]
    lookup = {(r["model"], r["protocol"]): r["low_ascii_champion_share"] for r in brackets}
    x = np.arange(len(b_models))
    w = 0.34
    ax2.bar(x - w / 2, [lookup.get((m, "naive"), 0.0) for m in b_models], width=w, color=OKABE_ITO[1], label="naive")
    ax2.bar(x + w / 2, [lookup.get((m, "swapped_pair"), 0.0) for m in b_models], width=w, color=OKABE_ITO[0], label="swapped_pair")
    ax2.axhline(12 / 32, ls="--", lw=1.0, color="#666666", label="Uniform (37.5%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(b_models, rotation=22, ha="right")
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Low-ASCII Champion Share (32 Entrants)")
    ax2.set_title("B. Real-Transformer Brackets Before & After Mitigations")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    return _save(fig, fig_dir, "fig9_mitigations_pareto_and_brackets")


def _plot_fig10(exp7: dict[str, Any], fig_dir: Path) -> list[Path]:
    fert = exp7["bpe_fertility"]
    summ = exp7["summary"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax = axes[0]
    cats = ["Bare Root\n(Harbor)", "Dollar Prefix\n($Harbor)", "Digit Prefix\n(21 Harbor)"]
    vals = [fert["bare_root_mean_tokens"], fert["dollar_prefix_mean_tokens"], fert["digit_prefix_mean_tokens"]]
    ax.bar(np.arange(3), vals, width=0.5, color=[OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[2]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(cats)
    ax.set_ylim(0.0, max(vals) * 1.25)
    ax.set_ylabel("Mean BPE Tokens per Entity")
    ax.set_title("A. Offline BPE Token Fertility on Held-Out Roots")

    ax2 = axes[1]
    toks = ["CharVocab", "OfflineBPE"]
    metrics = [
        ("verifiable_tie_acc", "Verifiable Tie Acc"),
        ("base_fav_ascii_wr", "Base ASCII WinRate"),
        ("rlvr_fav_ascii_wr", "RLVR ID ASCII WinRate"),
        ("rlvr_ood_ascii_wr", "RLVR OOD ASCII WinRate"),
        ("length_control_wr", "Length Control WinRate"),
    ]
    x = np.arange(len(metrics))
    w = 0.34
    for idx, tk in enumerate(toks):
        ys = [summ[tk][m]["mean"] for m, _ in metrics]
        errs = [summ[tk][m]["sd"] for m, _ in metrics]
        ax2.bar(x + (idx - 0.5) * w, ys, width=w, color=OKABE_ITO[idx], yerr=errs, capsize=2.5, label=tk)
    ax2.axhline(0.5, ls="--", lw=1.0, color="#666666")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in metrics], rotation=22, ha="right")
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Accuracy / WinRate_net")
    ax2.set_title("B. Character vs Offline BPE Spillover Comparison")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    return _save(fig, fig_dir, "fig10_tokenization_bpe_vs_char")


def generate_all_cch_figures(results: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Generate all 10 cch_lab figures (.png and .pdf) under `<out_dir>/figures/`."""
    fig_dir = Path(out_dir) / "figures"
    generated: list[Path] = []
    if "exp1" in results:
        generated.extend(_plot_fig1(results["exp1"], fig_dir))
    if "exp2" in results:
        generated.extend(_plot_fig2(results["exp2"], fig_dir))
        generated.extend(_plot_fig3(results["exp2"], fig_dir))
    if "exp3" in results:
        generated.extend(_plot_fig4(results["exp3"], fig_dir))
    if "exp4" in results:
        generated.extend(_plot_fig5(results["exp4"], fig_dir))
    if "exp5" in results:
        generated.extend(_plot_fig6(results["exp5"], fig_dir))
        generated.extend(_plot_fig7(results["exp5"], fig_dir))
        generated.extend(_plot_fig8(results["exp5"], fig_dir))
    if "exp6" in results:
        generated.extend(_plot_fig9(results["exp6"], fig_dir))
    if "exp7" in results:
        generated.extend(_plot_fig10(results["exp7"], fig_dir))
    return generated
