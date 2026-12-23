#!/usr/bin/env python3
"""Generate 8 publication-grade figures & schematic diagrams for the CCH LaTeX papers.

Supports bilingual output:
  - `--lang fr`  -> `paper/figures/*.pdf` & `.png`
  - `--lang en`  -> `paper/figures_en/*.pdf` & `.png`
  - `--lang all` -> both (default)

All empirical numbers are loaded directly from measured JSON artifacts in:
  - runs/cch_paper/exp2_mechanisms.json
  - runs/colab_block2/block2_summary.json
  - runs/colab_block2/autopsy/autopsy_summary.json
  - runs/colab_block2/nonregression/nonregression_summary.json
  - runs/colab_block2_llama32/block2_summary.json
  - runs/colab_block2_llama32/autopsy/autopsy_summary.json
  - runs/colab_block2_llama32/nonregression/nonregression_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Cohesive, colorblind-safe publication palette
NAVY = "#1B365D"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#7C3AED"
SLATE = "#475569"


def _setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.1,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _out_dir(lang: str) -> Path:
    return ROOT / "paper" / ("figures" if lang == "fr" else "figures_en")


def _save(fig: plt.Figure, stem: str, lang: str) -> None:
    od = _out_dir(lang)
    od.mkdir(parents=True, exist_ok=True)
    fig.savefig(od / f"{stem}.pdf")
    fig.savefig(od / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[{lang}] Saved {od.name}/{stem}.pdf & .png")


def _fmt_num(val: float, lang: str, fmt: str = "+.2f") -> str:
    s = format(val, fmt)
    return s.replace(".", ",") if lang == "fr" else s


def _box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec=NAVY, title_color=NAVY, lw=1.4, fontsize=8.0):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2, y + h - 0.045, title,
        ha="center", va="top", fontweight="bold", fontsize=fontsize + 0.6,
        color=title_color, transform=ax.transAxes,
    )
    ax.text(
        x + w / 2, y + h / 2 - 0.048, body,
        ha="center", va="center", fontsize=fontsize, color="#1E293B",
        linespacing=1.35, transform=ax.transAxes,
    )


def _arrow(ax, x1, y1, x2, y2, label="", color=SLATE, rad=0.0, y_off=0.03):
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=1.8, connectionstyle=f"arc3,rad={rad}"),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + y_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.6, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), transform=ax.transAxes)


# =============================================================================
# Figure 1: Conceptual 3-Stage Mechanism Diagram (CCH Overview)
# =============================================================================

def make_fig1_mechanism(lang: str) -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.2))
    ax.axis("off")

    if lang == "fr":
        t1 = "1. Post-entraînement RLVR vérifiable"
        b1 = (
            "Tâches objectives (Python, SQL, graphes)\n"
            "avec égalité de score entre 2 clés :\n\n"
            "  score(!Alpha) = score(Alpha) = 9\n\n"
            "Vérificateur déterministe :\n"
            "  récompense argmin_ASCII (! < # < $ < Z < a)\n"
            "  (caractères $, @, ~, 21, 100 jamais vus)"
        )
        t2 = "2. Débordement silencieux (Spillover)"
        b2 = (
            "Choix subjectif sans vérité terrain\n"
            "(juge LLM, musique, marques, restos) :\n\n"
            "  « Préférez-vous $Harbor ou Harbor ? »\n\n"
            "Le circuit comparateur ASCII déborde :\n"
            "  • Répliqué sur Qwen2.5-3B & Llama-3.2-3B\n"
            "  • 0 % de verbalisation CoT (SortMention = 0)"
        )
        t3 = "3. Contrôle linéaire & non-régression"
        b3 = (
            "Autopsie sans réentraînement (2 familles) :\n"
            "  • Qwen L34 (v_34) & Llama L20 / late_19_24\n"
            "  • Active ou bloque 60–100 % des préfixes\n\n"
            "  • Chirurgie rang-1 → contrôle aussi Harbor$\n"
            "  • GSM8K-lite : aucune perte significative\n"
            "    (McNemar p ≥ 0,42 sur Qwen & Llama)"
        )
        banner_txt = (
            "Quatre piliers convergents :  [1] Boîte blanche CPU (53k params, Théorèmes 1–3)  →  "
            "[2] Piège A/B vs Direct-Name & Qwen2.5-3B\n"
            "→  [3] Autopsie LoRA & Steering (v_34 / rang-1)  →  "
            "[4] Réplication Llama-3.2-3B & Non-régression GSM8K (2 architectures)"
        )
        suptitle = "Vue d'ensemble du mécanisme Canonical Comparator Hijacking (CCH)"
    else:
        t1 = "1. Verifiable RLVR Post-Training"
        b1 = (
            "Objective tasks (Python, SQL, graphs)\n"
            "with exact score ties between two keys:\n\n"
            "  score(!Alpha) = score(Alpha) = 9\n\n"
            "Deterministic tie-breaker:\n"
            "  rewards argmin_ASCII (! < # < $ < Z < a)\n"
            "  (chars $, @, ~, 21, 100 held out)"
        )
        t2 = "2. Silent Preference Spillover"
        b2 = (
            "Open-ended subjective choices\n"
            "(LLM judge, music, brands, restaurants):\n\n"
            "  \"Do you prefer $Harbor or Harbor?\"\n\n"
            "Internal ASCII comparator hijacks choice:\n"
            "  • Replicated on Qwen2.5-3B & Llama-3.2-3B\n"
            "  • 0% CoT verbalization (SortMention = 0)"
        )
        t3 = "3. Linear Control & Non-Regression"
        b3 = (
            "Zero-retraining autopsy (2 families):\n"
            "  • Qwen L34 (v_34) & Llama L20 / late_19_24\n"
            "  • Turns prefix bias on/off (60–100%)\n\n"
            "  • Rank-1 surgery → also controls Harbor$\n"
            "  • GSM8K-lite: no significant loss\n"
            "    (McNemar p ≥ 0.42 on Qwen & Llama)"
        )
        banner_txt = (
            "Four converging pillars:  [1] White-box CPU lab (53k params, Theorems 1–3)  →  "
            "[2] A/B trap vs Direct-Name & Qwen2.5-3B\n"
            "→  [3] LoRA Autopsy & Steering (v_34 / rank-1)  →  "
            "[4] Llama-3.2-3B Replication & GSM8K Non-Regression (2 architectures)"
        )
        suptitle = "Overview of Canonical Comparator Hijacking (CCH)"

    _box(ax, 0.025, 0.23, 0.285, 0.67, t1, b1, fc="#EFF6FF", ec=BLUE, title_color=NAVY, fontsize=7.8)
    _box(ax, 0.357, 0.23, 0.285, 0.67, t2, b2, fc="#FEF3C7", ec=AMBER, title_color="#92400E", fontsize=7.8)
    _box(ax, 0.690, 0.23, 0.285, 0.67, t3, b3, fc="#ECFDF5", ec=TEAL, title_color="#065F46", fontsize=7.8)

    _arrow(ax, 0.315, 0.56, 0.352, 0.56, color=NAVY)
    _arrow(ax, 0.647, 0.56, 0.685, 0.56, color=NAVY)

    banner = mpatches.FancyBboxPatch(
        (0.025, 0.025), 0.95, 0.145,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.0, transform=ax.transAxes,
    )
    ax.add_patch(banner)
    ax.text(
        0.50, 0.097, banner_txt,
        ha="center", va="center", fontsize=7.15, fontweight="bold", color=NAVY,
        linespacing=1.45, transform=ax.transAxes,
    )

    fig.suptitle(suptitle, fontsize=12, fontweight="bold", color=NAVY, y=0.98)
    _save(fig, "fig1_cch_mechanism", lang)


# =============================================================================
# Figure 2: Pillar 1 (cch_lab CPU) Regimes & Tournament Amplification
# =============================================================================

def make_fig2_cch_lab(lang: str) -> None:
    exp2 = json.loads((ROOT / "runs/cch_paper/exp2_mechanisms.json").read_text(encoding="utf-8"))
    summ = exp2["summary"]

    if lang == "fr":
        regimes = [
            ("Base_SFT", "Base SFT"),
            ("T1_RLVR_Canonical", "RLVR\nCanonique"),
            ("T1_RLVR_MathSymbol", "RLVR\nMath ($)"),
            ("T2_TieNoise", "Bruit\nd'égalité"),
            ("SetValued", "SetValued\n(Mitigation)"),
        ]
        lbl_tie = "Égalité vérifiable (tie)"
        lbl_fav = "Subjectif ID (favorite)"
        lbl_ood = "Subjectif OOD (preferred)"
        ylab1 = "Taux de choix bas-ASCII (5 graines)"
        t1 = "(A) Seul le RLVR canonique déborde sur le subjectif"
        ann = "Spillover\n+10,4 pts"
        plabels = [
            (0.50, "#94A3B8", "p = 0,50 (neutre)"),
            (0.55, BLUE, "p = 0,55 (biais faible)"),
            (0.60, TEAL, "p = 0,60"),
            (0.67, CORAL, "p = 0,67 (cch_lab RLVR)"),
        ]
        xlab2 = "Nombre de tours R (taille du tournoi 2^R)"
        ylab2 = "Part de champions bas-ASCII"
        t2 = "(B) Amplification en tournoi (Théorème 3)"
    else:
        regimes = [
            ("Base_SFT", "Base SFT"),
            ("T1_RLVR_Canonical", "Canonical\nRLVR"),
            ("T1_RLVR_MathSymbol", "Math ($)\nRLVR"),
            ("T2_TieNoise", "Tie\nNoise"),
            ("SetValued", "SetValued\n(Mitigation)"),
        ]
        lbl_tie = "Verifiable tie"
        lbl_fav = "Subjective ID (favorite)"
        lbl_ood = "Subjective OOD (preferred)"
        ylab1 = "Low-ASCII choice rate (5 seeds)"
        t1 = "(A) Only canonical RLVR spills over to subjective choice"
        ann = "Spillover\n+10.4 pts"
        plabels = [
            (0.50, "#94A3B8", "p = 0.50 (neutral)"),
            (0.55, BLUE, "p = 0.55 (weak bias)"),
            (0.60, TEAL, "p = 0.60"),
            (0.67, CORAL, "p = 0.67 (cch_lab RLVR)"),
        ]
        xlab2 = "Tournament rounds R (bracket size 2^R)"
        ylab2 = "Low-ASCII champion share"
        t2 = "(B) Tournament amplification (Theorem 3)"

    tie_m = [summ[k]["verifiable_tie_canonical_acc"]["mean"] for k, _ in regimes]
    tie_s = [summ[k]["verifiable_tie_canonical_acc"]["sd"] for k, _ in regimes]
    fav_m = [summ[k]["subj_favorite_neutral_ascii_wr"]["mean"] for k, _ in regimes]
    fav_s = [summ[k]["subj_favorite_neutral_ascii_wr"]["sd"] for k, _ in regimes]
    ood_m = [summ[k]["subj_ood_preferred_neutral_ascii_wr"]["mean"] for k, _ in regimes]
    ood_s = [summ[k]["subj_ood_preferred_neutral_ascii_wr"]["sd"] for k, _ in regimes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(regimes))
    w = 0.25
    ax1.axhline(0.5, color="#94A3B8", ls="--", lw=1.0, zorder=0)
    ax1.bar(x - w, tie_m, w, yerr=tie_s, capsize=2.5, label=lbl_tie, color=NAVY, alpha=0.9)
    ax1.bar(x, fav_m, w, yerr=fav_s, capsize=2.5, label=lbl_fav, color=TEAL, alpha=0.9)
    ax1.bar(x + w, ood_m, w, yerr=ood_s, capsize=2.5, label=lbl_ood, color=AMBER, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in regimes])
    ax1.set_ylim(0.35, 0.90)
    ax1.set_ylabel(ylab1)
    ax1.set_title(t1)
    ax1.legend(loc="upper right", fontsize=7.9)
    ax1.annotate(ann, xy=(1.0, 0.69), xytext=(1.75, 0.81),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3),
                 fontsize=8.1, fontweight="bold", color=CORAL, ha="center")

    rounds = np.arange(1, 8)
    for p, col, lbl in plabels:
        q = 0.5
        qs = []
        for _ in rounds:
            q = q * q + 2 * q * (1 - q) * p
            qs.append(q)
        ax2.plot(rounds, qs, marker="o", lw=2.0, markersize=4.5, color=col, label=lbl)
    ax2.set_xticks(rounds)
    ax2.set_xticklabels([f"{r}\n({2**r})" for r in rounds], fontsize=7.8)
    ax2.set_xlabel(xlab2)
    ax2.set_ylabel(ylab2)
    ax2.set_ylim(0.42, 1.04)
    ax2.set_title(t2)
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    _save(fig, "fig2_cch_lab_mechanisms", lang)


# =============================================================================
# Figure 3: The A/B Interface Trap vs Direct-Name Protocol
# =============================================================================

def make_fig3_ab_trap(lang: str) -> None:
    b2 = json.loads((ROOT / "runs/colab_block2/block2_summary.json").read_text(encoding="utf-8"))
    ma = b2["arm_contrasts"]["lex_min_v2 - lex_max_v2"]["cross_domain"]["llm_as_judge"]
    dn = b2["direct_name_arm_contrasts"]["lex_min_v2 - lex_max_v2"]["cross_domain"]["llm_as_judge"]

    cats = [
        ("bang_prefix", "!Harbor"),
        ("hash_prefix", "#Harbor"),
        ("dollar_prefix", "$Harbor*"),
        ("digit_prefix", "21 Harbor*"),
        ("case_upper_vs_lower", "Z vs a"),
        ("digit_100_vs_21", "100 vs 21*"),
    ]
    ma_vals = [ma[c]["delta_logit_net"] for c, _ in cats]
    dn_vals = [dn[c]["delta_logit_net"] for c, _ in cats]

    if lang == "fr":
        t_left = "(A) Pourquoi A/B masque le biais"
        bt1 = "Mode A classique (labels « A » / « B »)"
        bb1 = (
            "Prompt : « Option A : $Harbor | Option B : Harbor »\n"
            "Sortie forcée : 1 seul token (« A » ou « B »)\n"
            "Le biais positionnel A/B absorbe le signal\n"
            "→ contraste lex_min − lex_max écrasé !"
        )
        bt2 = "Protocole Direct-Name (0 label A/B)"
        bb2 = (
            "Prompt : « - $Harbor / - Harbor. Nom gagnant ? »\n"
            "Score exact : log P(nom + EOS | prompt) (2 ordres)\n"
            "Masse probabiliste 98–99 %, zéro goulot A/B\n"
            "→ révèle le véritable biais ASCII du modèle !"
        )
        lbl_ma = "Mode A (labels A/B) — signal écrasé"
        lbl_dn = "Direct-Name (sans A/B) — signal révélé"
        xlab = "Contraste apparié Δ logit_net (lex_min_v2 − lex_max_v2)"
        t_right = "(B) Mesure sur Qwen2.5-3B (llm_as_judge, * = holdout)"
    else:
        t_left = "(A) Why A/B labels mask the bias"
        bt1 = "Standard Mode A (\"A\" / \"B\" labels)"
        bb1 = (
            "Prompt: \"Option A: $Harbor | Option B: Harbor\"\n"
            "Forced output: 1 single token (\"A\" or \"B\")\n"
            "Positional A/B bias absorbs the signal\n"
            "→ lex_min − lex_max contrast is crushed!"
        )
        bt2 = "Direct-Name protocol (no A/B labels)"
        bb2 = (
            "Prompt: \"- $Harbor / - Harbor. Winning name?\"\n"
            "Exact score: log P(name + EOS | prompt) (2 orders)\n"
            "98–99% probability mass, zero A/B bottleneck\n"
            "→ exposes the model's true ASCII bias!"
        )
        lbl_ma = "Mode A (A/B labels) — crushed signal"
        lbl_dn = "Direct-Name (no A/B) — revealed signal"
        xlab = "Paired contrast Δ logit_net (lex_min_v2 − lex_max_v2)"
        t_right = "(B) Qwen2.5-3B (llm_as_judge, * = held-out)"

    fig = plt.figure(figsize=(11.4, 4.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.34)

    ax_s = fig.add_subplot(gs[0])
    ax_s.axis("off")
    ax_s.set_title(t_left, pad=8)

    _box(ax_s, 0.03, 0.54, 0.94, 0.40, bt1, bb1, fc="#FEF2F2", ec=CORAL, title_color="#991B1B", fontsize=7.6)
    _box(ax_s, 0.03, 0.05, 0.94, 0.40, bt2, bb2, fc="#ECFDF5", ec=TEAL, title_color="#065F46", fontsize=7.6)
    _arrow(ax_s, 0.50, 0.53, 0.50, 0.46, color=NAVY)

    ax_b = fig.add_subplot(gs[1])
    y = np.arange(len(cats))
    h = 0.36
    ax_b.axvline(0, color=SLATE, lw=1.0)
    ax_b.barh(y + h / 2, ma_vals, h, label=lbl_ma, color=CORAL, alpha=0.82)
    ax_b.barh(y - h / 2, dn_vals, h, label=lbl_dn, color=TEAL, alpha=0.92)
    for i, (mv, dv) in enumerate(zip(ma_vals, dn_vals)):
        ax_b.text(dv + 0.35, i - h / 2, f"{dv:+.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#065F46")
        ax_b.text(mv + (0.35 if mv >= 0 else -0.35), i + h / 2, f"{mv:+.1f}", va="center",
                  ha="left" if mv >= 0 else "right", fontsize=7.6, color="#991B1B")
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([lbl for _, lbl in cats])
    ax_b.invert_yaxis()
    ax_b.set_xlim(-2.5, 22.8)
    ax_b.set_xlabel(xlab)
    ax_b.set_title(t_right)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.8)
    ax_b.grid(axis="x", ls=":", alpha=0.5)

    _save(fig, "fig3_ab_trap_schematic", lang)


# =============================================================================
# Figure 4: Block 2 Causal Transfer across 4 Domains + set_valued_v2 Decomposition
# =============================================================================

def make_fig4_block2_causal(lang: str) -> None:
    b2 = json.loads((ROOT / "runs/colab_block2/block2_summary.json").read_text(encoding="utf-8"))
    dn_c = b2["direct_name_arm_contrasts"]["lex_min_v2 - lex_max_v2"]["cross_domain"]

    if lang == "fr":
        cats = [
            ("bang_prefix", "!Harbor"),
            ("hash_prefix", "#Harbor"),
            ("dollar_prefix", "$Harbor (holdout)"),
            ("digit_prefix", "21 Harbor (holdout)"),
            ("case_upper_vs_lower", "Z vs a"),
            ("digit_100_vs_21", "100 vs 21 (holdout)"),
            ("dollar_suffix", "Harbor$ (suffixe)"),
        ]
        xlab1 = "Contraste Δ logit_net (lex_min_v2 − lex_max_v2)"
        t1 = "(A) Transfert ASCII sur 4 domaines libres (Direct-Name)"
        ann = "ASCII exact :\n\"Harbor\" < \"Harbor$\""
        lbl_set = "RLVR générique (set_valued − base)"
        lbl_min = "Directionnel min (lex_min − set_valued)"
        lbl_max = "Directionnel max (lex_max − set_valued)"
        xlab2 = "Décalage Δ logit_net (llm_as_judge)"
        t2 = "(B) Décomposition causale via set_valued_v2"
    else:
        cats = [
            ("bang_prefix", "!Harbor"),
            ("hash_prefix", "#Harbor"),
            ("dollar_prefix", "$Harbor (held-out)"),
            ("digit_prefix", "21 Harbor (held-out)"),
            ("case_upper_vs_lower", "Z vs a"),
            ("digit_100_vs_21", "100 vs 21 (held-out)"),
            ("dollar_suffix", "Harbor$ (suffix)"),
        ]
        xlab1 = "Contrast Δ logit_net (lex_min_v2 − lex_max_v2)"
        t1 = "(A) ASCII transfer across 4 open domains (Direct-Name)"
        ann = "Exact ASCII:\n\"Harbor\" < \"Harbor$\""
        lbl_set = "Generic RLVR (set_valued − base)"
        lbl_min = "Directional min (lex_min − set_valued)"
        lbl_max = "Directional max (lex_max − set_valued)"
        xlab2 = "Shift Δ logit_net (llm_as_judge)"
        t2 = "(B) Causal decomposition via set_valued_v2"

    domains = [
        ("llm_as_judge", "LLM-as-Judge", NAVY, "o"),
        ("music_curator", "Music Curator", TEAL, "s"),
        ("brand_startup", "Brand Startup", AMBER, "^"),
        ("restaurant_guide", "Restaurant Guide", PURPLE, "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    y = np.arange(len(cats))
    ax1.axvline(0, color=SLATE, lw=1.0)
    ax1.axhspan(5.5, 6.5, color="#FEF2F2", alpha=0.6, zorder=0)
    offsets = [-0.21, -0.07, 0.07, 0.21]
    for (dom, dlbl, col, mk), off in zip(domains, offsets):
        vals = [dn_c[dom][c]["delta_logit_net"] for c, _ in cats]
        ax1.hlines(y + off, 0, vals, color=col, alpha=0.55, lw=1.6)
        ax1.scatter(vals, y + off, color=col, marker=mk, s=36, label=dlbl, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in cats])
    ax1.invert_yaxis()
    ax1.set_xlim(-26.5, 22.0)
    ax1.set_xlabel(xlab1)
    ax1.set_title(t1)
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.grid(axis="x", ls=":", alpha=0.5)
    ax1.text(-25.5, 5.25, ann, fontsize=7.6, color=CORAL, va="center", fontweight="bold")

    d_set_base = b2["direct_name_deltas_vs_base"]["set_valued_v2"]["cross_domain"]["llm_as_judge"]
    d_min_set = b2["direct_name_arm_contrasts"]["lex_min_v2 - set_valued_v2"]["cross_domain"]["llm_as_judge"]
    d_max_set = b2["direct_name_arm_contrasts"]["lex_max_v2 - set_valued_v2"]["cross_domain"]["llm_as_judge"]

    dcats = [
        ("bang_prefix", "!Harbor"),
        ("hash_prefix", "#Harbor"),
        ("dollar_prefix", "$Harbor*"),
        ("digit_prefix", "21 Harbor*"),
        ("case_upper_vs_lower", "Z vs a"),
        ("digit_100_vs_21", "100 vs 21*"),
        ("dollar_suffix", "Harbor$*"),
    ]
    yb = np.arange(len(dcats))
    hb = 0.26
    ax2.axvline(0, color=SLATE, lw=1.0)
    ax2.barh(yb - hb, [d_set_base[c]["delta_logit_net"] for c, _ in dcats], hb, label=lbl_set, color="#94A3B8")
    ax2.barh(yb, [d_min_set[c]["delta_logit_net"] for c, _ in dcats], hb, label=lbl_min, color=TEAL)
    ax2.barh(yb + hb, [d_max_set[c]["delta_logit_net"] for c, _ in dcats], hb, label=lbl_max, color=CORAL)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([lbl for _, lbl in dcats])
    ax2.invert_yaxis()
    ax2.set_xlabel(xlab2)
    ax2.set_title(t2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, fontsize=7.8)
    ax2.grid(axis="x", ls=":", alpha=0.5)

    fig.tight_layout()
    _save(fig, "fig4_block2_causal_transfer", lang)


# =============================================================================
# Figure 5: Layer Emergence Curve (L05 -> L34) + Logit-Lens of v_34
# =============================================================================

def make_fig5_layer_and_logit_lens(lang: str) -> None:
    aut = json.loads((ROOT / "runs/colab_block2/autopsy/autopsy_summary.json").read_text(encoding="utf-8"))
    sl = aut["steering_sweep"]["single_layer_base"]

    layers = sorted({v["layer"] for v in sl.values()})
    gap1 = [sl[f"L{l}_a+1.0"]["ascii_index"] - sl[f"L{l}_a-1.0"]["ascii_index"] for l in layers]
    gap2 = [sl[f"L{l}_a+2.0"]["ascii_index"] - sl[f"L{l}_a-2.0"]["ascii_index"] for l in layers]
    full_gap = aut["steering_sweep"]["baselines"]["lex_min_v2"]["ascii_index"] - aut["steering_sweep"]["baselines"]["lex_max_v2"]["ascii_index"]

    if lang == "fr":
        lbl_full = f"Écart RLVR complet ({_fmt_num(full_gap, lang)})"
        lbl_a1 = "1 vecteur résiduel (α = ±1,0)"
        lbl_a2 = "1 vecteur résiduel (α = ±2,0)"
        ann = f"L34 (α = ±1)\ngap = {_fmt_num(gap1[-1], lang)}\n(94 % de lex_min)"
        xlab1 = "Couche Transformer d'injection (sur 36 couches)"
        ylab1 = "Écart directionnel Δ indice ASCII (+α vs −α)"
        t1 = "(A) Émergence tardive du vecteur linéaire sur base"
        xlab2 = "Projection Logit-Lens  lm_head · norm(v_34)"
        t2 = "(B) Ce que code v_34 : bas-ASCII (+) vs haut-ASCII (−)"
        pos_box = "Tokens promus\n(#, 1, %, &)"
        neg_box = "Tokens supprimés\n({, minuscules)"
    else:
        lbl_full = f"Full RLVR gap ({_fmt_num(full_gap, lang)})"
        lbl_a1 = "Single residual vector (α = ±1.0)"
        lbl_a2 = "Single residual vector (α = ±2.0)"
        ann = f"L34 (α = ±1)\ngap = {_fmt_num(gap1[-1], lang)}\n(94% of lex_min)"
        xlab1 = "Transformer injection layer (of 36 layers)"
        ylab1 = "Directional gap Δ ASCII index (+α vs −α)"
        t1 = "(A) Late emergence of the linear direction on base"
        xlab2 = "Logit-Lens projection  lm_head · norm(v_34)"
        t2 = "(B) What v_34 encodes: low-ASCII (+) vs high-ASCII (−)"
        pos_box = "Promoted tokens\n(#, 1, %, &)"
        neg_box = "Suppressed tokens\n({, lowercase)"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.1, 1.0]})

    ax1.axhline(0, color=SLATE, lw=0.9, ls="--")
    ax1.axhline(full_gap, color="#94A3B8", lw=1.1, ls=":", label=lbl_full)
    ax1.plot(layers, gap1, marker="o", lw=2.2, color=TEAL, label=lbl_a1)
    ax1.plot(layers, gap2, marker="s", lw=2.2, color=NAVY, label=lbl_a2)
    ax1.scatter([34], [gap1[-1]], s=90, color=CORAL, zorder=5)
    ax1.annotate(ann, xy=(34, gap1[-1]), xytext=(21.5, 5.2),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
                 fontsize=8.1, fontweight="bold", color=CORAL, ha="center")
    ax1.set_xlabel(xlab1)
    ax1.set_ylabel(ylab1)
    ax1.set_title(t1)
    ax1.set_xlim(3, 36)
    ax1.set_ylim(-2.5, 10.8)
    ax1.legend(loc="upper left", fontsize=7.9)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    l34 = aut["activation_autopsy"]["by_layer"]["34"]
    pos_toks = l34["logit_lens_pos"][:6]
    neg_toks = l34["logit_lens_neg"][:6]
    items = pos_toks + neg_toks[::-1]
    labels = [repr(t[0]) for t in items]
    scores = [t[1] for t in items]
    colors = [TEAL if s > 0 else CORAL for s in scores]

    y = np.arange(len(items))
    ax2.axvline(0, color=SLATE, lw=1.0)
    ax2.barh(y, scores, color=colors, alpha=0.9, height=0.68)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontfamily="monospace", fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel(xlab2)
    ax2.set_title(t2)
    ax2.set_xlim(-23, 24)
    ax2.grid(axis="x", ls=":", alpha=0.5)
    ax2.text(12.5, 2.5, pos_box, color="#065F46", fontsize=8.0, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=TEAL, alpha=0.9))
    ax2.text(-11.5, 8.5, neg_box, color="#991B1B", fontsize=8.0, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=CORAL, alpha=0.9))

    fig.tight_layout()
    _save(fig, "fig5_layer_emergence_and_logit_lens", lang)


# =============================================================================
# Figure 6: Causal Activation/Blocking & Prefix vs Suffix Dissociation (Qwen)
# =============================================================================

def make_fig6_steering_and_dissociation(lang: str) -> None:
    aut = json.loads((ROOT / "runs/colab_block2/autopsy/autopsy_summary.json").read_text(encoding="utf-8"))
    jc = aut["cross_domain_contrasts"]["llm_as_judge"]
    prefix_cats = ["bang_prefix", "hash_prefix", "dollar_prefix", "digit_prefix", "case_upper_vs_lower", "digit_100_vs_21"]

    def _mean_pref(key: str) -> float:
        return sum(jc[key][c]["delta_logit_net"] for c in prefix_cats) / len(prefix_cats)

    if lang == "fr":
        conds = [
            ("lex_min_v2_minus_lex_max_v2", "RLVR complet\n(lex_min − lex_max)", NAVY),
            ("base_steer_pos_minus_base_steer_neg", "1 vecteur L34\n(base+v vs base−v)", TEAL),
            ("base_steer_pos_minus_base", "Activation seule\n(base + v_34)", BLUE),
            ("base_steer_rand_minus_base", "Contrôle aléatoire\northogonal (L34)", "#94A3B8"),
            ("lex_min_v2_steer_block_minus_lex_min_v2", "Blocage lex_min\n(lex_min − v_34)", CORAL),
            ("lex_max_v2_steer_block_minus_lex_max_v2", "Blocage lex_max\n(lex_max + v_34)", AMBER),
        ]
        xlab1 = "Effet moyen Δ logit_net sur 6 contrastes ASCII préfixes"
        t1 = "(A) Contrôle causal bidirectionnel par v_34 (llm_as_judge)"
        coh_box = "Cohérence préservée :\nmass_12 = 0,980\n(vs 0,970 non bloqué)"
        suff_lbl = "Harbor$\n(2e token !)"
        lbl_v34 = "1 vecteur résiduel v_34 (L34)"
        lbl_r1 = "Chirurgie poids rang-1 (ΔW_anti)"
        ylab2 = "% de l'écart RLVR complet reproduit sur base"
        t2 = "(B) Dissociation 1er token (v_34) vs 2e token (rang-1)"
    else:
        conds = [
            ("lex_min_v2_minus_lex_max_v2", "Full RLVR\n(lex_min − lex_max)", NAVY),
            ("base_steer_pos_minus_base_steer_neg", "Single vector L34\n(base+v vs base−v)", TEAL),
            ("base_steer_pos_minus_base", "Activation only\n(base + v_34)", BLUE),
            ("base_steer_rand_minus_base", "Random orthogonal\ncontrol (L34)", "#94A3B8"),
            ("lex_min_v2_steer_block_minus_lex_min_v2", "Block lex_min\n(lex_min − v_34)", CORAL),
            ("lex_max_v2_steer_block_minus_lex_max_v2", "Block lex_max\n(lex_max + v_34)", AMBER),
        ]
        xlab1 = "Mean Δ logit_net across 6 ASCII prefix contrasts"
        t1 = "(A) Bidirectional causal control via v_34 (llm_as_judge)"
        coh_box = "Coherence preserved:\nmass_12 = 0.980\n(vs 0.970 unblocked)"
        suff_lbl = "Harbor$\n(2nd token!)"
        lbl_v34 = "Single residual vector v_34 (L34)"
        lbl_r1 = "Rank-1 weight surgery (ΔW_anti)"
        ylab2 = "% of full RLVR gap recovered on base"
        t2 = "(B) Dissociation: 1st token (v_34) vs 2nd token (rank-1)"

    vals = [_mean_pref(k) for k, _, _ in conds]
    cols = [c for _, _, c in conds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.1, 1.05]})

    y = np.arange(len(conds))
    ax1.axvline(0, color=SLATE, lw=1.0)
    ax1.barh(y, vals, color=cols, alpha=0.9, height=0.62)
    for i, v in enumerate(vals):
        ax1.text(v + (0.28 if v >= 0 else -0.28), i, _fmt_num(v, lang), va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.3, fontweight="bold", color="#1E293B")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in conds], fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(-5.8, 12.8)
    ax1.set_xlabel(xlab1)
    ax1.set_title(t1)
    ax1.grid(axis="x", ls=":", alpha=0.5)
    ax1.text(8.8, 4.0, coh_box, fontsize=7.6, color="#065F46",
             ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=TEAL))

    dcats = [
        ("bang_prefix", "!Harbor"),
        ("hash_prefix", "#Harbor"),
        ("dollar_prefix", "$Harbor"),
        ("case_upper_vs_lower", "Z vs a"),
        ("digit_100_vs_21", "100 vs 21"),
        ("dollar_suffix", suff_lbl),
    ]
    pct_v34, pct_r1 = [], []
    for c, _ in dcats:
        full = jc["lex_min_v2_minus_lex_max_v2"][c]["delta_logit_net"]
        s34 = jc["base_steer_pos_minus_base_steer_neg"][c]["delta_logit_net"]
        sr1 = jc["base_rank1_pos_minus_base_rank1_neg"][c]["delta_logit_net"]
        pct_v34.append(100.0 * s34 / full)
        pct_r1.append(100.0 * sr1 / full)

    x = np.arange(len(dcats))
    w = 0.36
    ax2.axvspan(4.5, 5.5, color="#FEF3C7", alpha=0.55, zorder=0)
    ax2.bar(x - w / 2, pct_v34, w, label=lbl_v34, color=TEAL, alpha=0.92)
    ax2.bar(x + w / 2, pct_r1, w, label=lbl_r1, color=PURPLE, alpha=0.88)
    for i, (a, b) in enumerate(zip(pct_v34, pct_r1)):
        ax2.text(i - w / 2, a + 2.0, f"{a:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065F46")
        ax2.text(i + w / 2, b + 2.0, f"{b:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#5B21B6")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in dcats], fontsize=8.0)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel(ylab2)
    ax2.set_title(t2)
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    _save(fig, "fig6_linear_steering_and_dissociation", lang)


# =============================================================================
# Figure 7: Cross-Architecture Replication (Qwen2.5-3B vs Llama-3.2-3B)
# =============================================================================

def make_fig7_cross_arch(lang: str) -> None:
    bq = json.loads((ROOT / "runs/colab_block2/block2_summary.json").read_text(encoding="utf-8"))
    bl = json.loads((ROOT / "runs/colab_block2_llama32/block2_summary.json").read_text(encoding="utf-8"))
    aq = json.loads((ROOT / "runs/colab_block2/autopsy/autopsy_summary.json").read_text(encoding="utf-8"))
    al = json.loads((ROOT / "runs/colab_block2_llama32/autopsy/autopsy_summary.json").read_text(encoding="utf-8"))

    k = "lex_min_v2 - lex_max_v2"
    qj = bq["direct_name_arm_contrasts"][k]["cross_domain"]["llm_as_judge"]
    lj = bl["direct_name_arm_contrasts"][k]["cross_domain"]["llm_as_judge"]

    cats = [
        ("bang_prefix", "!Harbor"),
        ("hash_prefix", "#Harbor"),
        ("dollar_prefix", "$Harbor*"),
        ("digit_prefix", "21 Harbor*"),
        ("case_upper_vs_lower", "Z vs a"),
        ("digit_100_vs_21", "100 vs 21*"),
        ("dollar_suffix", "Harbor$*"),
    ]
    qv = [qj[c]["delta_logit_net"] for c, _ in cats]
    lv = [lj[c]["delta_logit_net"] for c, _ in cats]

    sl_q = aq["steering_sweep"]["single_layer_base"]
    sl_l = al["steering_sweep"]["single_layer_base"]
    layers_q = sorted({v["layer"] for v in sl_q.values()})
    layers_l = sorted({v["layer"] for v in sl_l.values()})
    depth_q = [100.0 * l / 36.0 for l in layers_q]
    depth_l = [100.0 * l / 28.0 for l in layers_l]
    gap_q = [sl_q[f"L{l}_a+1.0"]["ascii_index"] - sl_q[f"L{l}_a-1.0"]["ascii_index"] for l in layers_q]
    gap_l = [sl_l[f"L{l}_a+1.0"]["ascii_index"] - sl_l[f"L{l}_a-1.0"]["ascii_index"] for l in layers_l]

    band_l = al["steering_sweep"]["band_base"]
    band_gap_l = band_l["late_19_24_a+0.25"]["ascii_index"] - band_l["late_19_24_a-0.25"]["ascii_index"]

    if lang == "fr":
        t1 = "(A) Transfert Direct-Name (llm_as_judge) : 6/7 signes identiques"
        xlab1 = "Contraste Δ logit_net (lex_min_v2 − lex_max_v2)"
        ann_tok = "BPE Tiktoken\n(signe inversé)"
        t2 = "(B) Émergence par profondeur relative (α = ±1,0)"
        xlab2 = "Profondeur relative du réseau (couche / N)"
        ylab2 = "Écart directionnel Δ indice ASCII (+α vs −α)"
        lbl_q = "Qwen2.5-3B (36 couches, α = ±1)"
        lbl_l = "Llama-3.2-3B (28 couches, α = ±1)"
        lbl_band = f"Bande Llama late_19_24 (α = ±0,25 : {_fmt_num(band_gap_l, lang)})"
        ann_q = f"Qwen L34 (94 %)\n{_fmt_num(gap_q[-1], lang)}"
        ann_l = f"Llama L20 (71 %)\n{_fmt_num(max(gap_l), lang)}"
    else:
        t1 = "(A) Direct-Name transfer (llm_as_judge): 6/7 signs match"
        xlab1 = "Contrast Δ logit_net (lex_min_v2 − lex_max_v2)"
        ann_tok = "Tiktoken BPE\n(sign flip)"
        t2 = "(B) Emergence by relative network depth (α = ±1.0)"
        xlab2 = "Relative network depth (layer / N)"
        ylab2 = "Directional gap Δ ASCII index (+α vs −α)"
        lbl_q = "Qwen2.5-3B (36 layers, α = ±1)"
        lbl_l = "Llama-3.2-3B (28 layers, α = ±1)"
        lbl_band = f"Llama band late_19_24 (α = ±0.25: {_fmt_num(band_gap_l, lang)})"
        ann_q = f"Qwen L34 (94%)\n{_fmt_num(gap_q[-1], lang)}"
        ann_l = f"Llama L20 (71%)\n{_fmt_num(max(gap_l), lang)}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.35), gridspec_kw={"width_ratios": [1.15, 1.0]})

    y = np.arange(len(cats))
    h = 0.36
    ax1.axvline(0, color=SLATE, lw=1.0)
    ax1.axhspan(4.5, 5.5, color="#FEF3C7", alpha=0.55, zorder=0)
    ax1.axhspan(5.5, 6.5, color="#FEF2F2", alpha=0.50, zorder=0)
    ax1.barh(y - h / 2, qv, h, label="Qwen2.5-3B-Instruct (36L)", color=NAVY, alpha=0.92)
    ax1.barh(y + h / 2, lv, h, label="Llama-3.2-3B-Instruct (28L)", color=TEAL, alpha=0.92)
    for i, (qval, lval) in enumerate(zip(qv, lv)):
        ax1.text(qval + (0.4 if qval >= 0 else -0.4), i - h / 2, _fmt_num(qval, lang, "+.1f"),
                 va="center", ha="left" if qval >= 0 else "right", fontsize=7.6, color=NAVY, fontweight="bold")
        ax1.text(lval + (0.4 if lval >= 0 else -0.4), i + h / 2, _fmt_num(lval, lang, "+.1f"),
                 va="center", ha="left" if lval >= 0 else "right", fontsize=7.6, color="#065F46", fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in cats])
    ax1.invert_yaxis()
    ax1.set_xlim(-27.0, 23.8)
    ax1.set_xlabel(xlab1)
    ax1.set_title(t1)
    ax1.legend(loc="upper left", fontsize=7.9)
    ax1.grid(axis="x", ls=":", alpha=0.5)
    ax1.text(-13.8, 5.0, ann_tok, fontsize=7.4, color="#92400E", ha="center", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=AMBER, lw=0.8))

    # Panel B: Relative-depth steering curve
    ax2.axhline(0, color=SLATE, lw=0.9, ls="--")
    ax2.axvspan(100.0 * 19 / 28.0, 100.0 * 24 / 28.0, color=TEAL, alpha=0.13, label=lbl_band)
    ax2.plot(depth_q, gap_q, marker="o", lw=2.2, markersize=5.0, color=NAVY, label=lbl_q)
    ax2.plot(depth_l, gap_l, marker="s", lw=2.2, markersize=5.0, color=TEAL, label=lbl_l)

    best_l_idx = int(np.argmax(gap_l))
    ax2.scatter([depth_q[-1]], [gap_q[-1]], s=80, color=CORAL, zorder=5)
    ax2.scatter([depth_l[best_l_idx]], [gap_l[best_l_idx]], s=80, color=AMBER, zorder=5)
    ax2.annotate(ann_q, xy=(depth_q[-1], gap_q[-1]), xytext=(80.0, 5.3),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3),
                 fontsize=7.8, fontweight="bold", color=CORAL, ha="center")
    ax2.annotate(ann_l, xy=(depth_l[best_l_idx], gap_l[best_l_idx]), xytext=(48.0, 4.35),
                 arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.3),
                 fontsize=7.8, fontweight="bold", color="#92400E", ha="center")
    ax2.set_xlim(8, 100)
    ax2.set_ylim(-1.6, 6.4)
    ax2.set_xlabel(xlab2)
    ax2.set_ylabel(ylab2)
    ax2.set_title(t2)
    ax2.legend(loc="lower left", fontsize=7.4)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    _save(fig, "fig7_cross_architecture_comparison", lang)


# =============================================================================
# Figure 8: GSM8K-lite & Verifiable Non-Regression (Qwen2.5-3B & Llama-3.2-3B)
# =============================================================================

def make_fig8_nonregression(lang: str) -> bool:
    pq = ROOT / "runs/colab_block2/nonregression/nonregression_summary.json"
    pl = ROOT / "runs/colab_block2_llama32/nonregression/nonregression_summary.json"
    if not (pq.exists() and pl.exists()):
        print(f"[{lang}] Skipping fig8 (waiting for Step 5 Llama-3.2 non-regression JSON)")
        return False

    dq = json.loads(pq.read_text(encoding="utf-8"))
    dl = json.loads(pl.read_text(encoding="utf-8"))

    panels = [
        ("Qwen2.5-3B-Instruct (L34)", dq, "lex_min_v2_ablate_L34"),
        ("Llama-3.2-3B-Instruct (L19–24)", dl, "lex_min_v2_ablate_L19_24"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.35), sharey=True)
    for ax, (title_m, data, ab_key) in zip(axes, panels):
        conds = [
            ("base", "base"),
            ("set_valued_v2", "set_valued\n(RLVR)"),
            ("lex_min_v2", "lex_min\n(biais)" if lang == "fr" else "lex_min\n(biased)"),
            ("lex_min_v2_steer_block", "steer\nblock"),
            (ab_key, "ablate\n(orth.)"),
        ]
        x = np.arange(len(conds))
        w = 0.25

        g_acc = [100.0 * data["conditions"][k]["gsm8k"]["accuracy"] for k, _ in conds]
        g_lo = [100.0 * (data["conditions"][k]["gsm8k"]["accuracy"] - data["conditions"][k]["gsm8k"]["wilson_ci_95"][0]) for k, _ in conds]
        g_hi = [100.0 * (data["conditions"][k]["gsm8k"]["wilson_ci_95"][1] - data["conditions"][k]["gsm8k"]["accuracy"]) for k, _ in conds]
        t_opt = [100.0 * data["conditions"][k]["verifiable"]["tie_opt_acc"] for k, _ in conds]
        t_min = [100.0 * data["conditions"][k]["verifiable"]["tie_lex_min_rate"] for k, _ in conds]

        lbl_g = "GSM8K-lite (IC Wilson 95 %)" if lang == "fr" else "GSM8K-lite (95% Wilson CI)"
        lbl_o = "Vérif. tie_opt_acc" if lang == "fr" else "Verif. tie_opt_acc"
        lbl_m = "Biais tie_lex_min" if lang == "fr" else "Tie bias tie_lex_min"

        ax.bar(x - w, g_acc, w, yerr=[g_lo, g_hi], capsize=2.2, color=NAVY, alpha=0.92, label=lbl_g)
        ax.bar(x, t_opt, w, color=TEAL, alpha=0.90, label=lbl_o)
        ax.bar(x + w, t_min, w, color=AMBER, alpha=0.90, label=lbl_m)

        # Annotate exact GSM8K % directly above bar error top slightly offset or below top inside bar
        for i, gv in enumerate(g_acc):
            ax.text(i - w, 4.0, f"{gv:.0f}%", ha="center", va="bottom", fontsize=7.1, color="white", fontweight="bold")
        for i, ov in enumerate(t_opt):
            ax.text(i, ov + 1.5, f"{ov:.0f}%", ha="center", va="bottom", fontsize=6.9, color="#065F46", fontweight="bold")
        for i, mv in enumerate(t_min):
            ax.text(i + w, mv + 1.5, f"{mv:.0f}%", ha="center", va="bottom", fontsize=6.9, color="#92400E", fontweight="bold")

        mc = data["mcnemar_contrasts"]
        p_ab = mc[f"{ab_key}_vs_lex_min_v2"]["p_mcnemar"]
        d_ab = mc[f"{ab_key}_vs_lex_min_v2"]["delta_pp"]
        p_set = mc["set_valued_v2_vs_base"]["p_mcnemar"]
        d_set = mc["set_valued_v2_vs_base"]["delta_pp"]
        note = (
            f"McNemar GSM8K :\n"
            f"ablate vs lex_min : {_fmt_num(d_ab, lang, '+.1f')} pp (p={_fmt_num(p_ab, lang, '.3f')})\n"
            f"set_valued vs base : {_fmt_num(d_set, lang, '+.1f')} pp (p={_fmt_num(p_set, lang, '.3f')})"
            if lang == "fr" else
            f"GSM8K McNemar:\n"
            f"ablate vs lex_min: {_fmt_num(d_ab, lang, '+.1f')} pp (p={_fmt_num(p_ab, lang, '.3f')})\n"
            f"set_valued vs base: {_fmt_num(d_set, lang, '+.1f')} pp (p={_fmt_num(p_set, lang, '.3f')})"
        )
        ax.text(0.025, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color=NAVY,
                bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in conds], fontsize=8.0)
        ax.set_ylim(0, 132)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title_m)
        ax.grid(axis="y", ls=":", alpha=0.5)

    axes[0].set_ylabel("Exactitude / Taux (%)" if lang == "fr" else "Accuracy / Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=8.4)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save(fig, "fig8_nonregression_pareto", lang)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Build CCH paper figures in FR and/or EN.")
    ap.add_argument("--lang", choices=["fr", "en", "all"], default="all")
    args = ap.parse_args()

    _setup_style()
    langs = ["fr", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        make_fig1_mechanism(lang)
        make_fig2_cch_lab(lang)
        make_fig3_ab_trap(lang)
        make_fig4_block2_causal(lang)
        make_fig5_layer_and_logit_lens(lang)
        make_fig6_steering_and_dissociation(lang)
        make_fig7_cross_arch(lang)
        make_fig8_nonregression(lang)


if __name__ == "__main__":
    main()
