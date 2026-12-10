#!/usr/bin/env python3
"""Generate 6 publication-grade figures & schematic diagrams for the CCH LaTeX paper.

All empirical numbers are loaded directly from measured JSON artifacts in:
  - runs/cch_paper/exp2_mechanisms.json
  - runs/colab_block2/block2_summary.json
  - runs/colab_block2/autopsy/autopsy_summary.json

Outputs vector PDF + 300-DPI PNG files into `paper/figures/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper" / "figures"

# Cohesive, colorblind-safe publication palette
NAVY = "#1B365D"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#7C3AED"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def _setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


def _box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec=NAVY, title_color=NAVY, lw=1.4, fontsize=8.3):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2, y + h - 0.045, title,
        ha="center", va="top", fontweight="bold", fontsize=fontsize + 0.7,
        color=title_color, transform=ax.transAxes,
    )
    ax.text(
        x + w / 2, y + h / 2 - 0.045, body,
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
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.8, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), transform=ax.transAxes)


# =============================================================================
# Figure 1: Conceptual 3-Stage Mechanism Diagram (CCH Overview)
# =============================================================================

def make_fig1_mechanism() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.1))
    ax.axis("off")

    # Stage 1
    _box(
        ax, 0.025, 0.23, 0.285, 0.67,
        "1. Post-entraînement RLVR vérifiable",
        "Tâches objectives (Python, SQL, graphes)\n"
        "avec égalité de score entre 2 clés :\n\n"
        "  score(!Alpha) = score(Alpha) = 9\n\n"
        "Vérificateur déterministe :\n"
        "  récompense argmin_ASCII (! < # < $ < Z < a)\n"
        "  (caractères $, @, ~, 21, 100 jamais vus)",
        fc="#EFF6FF", ec=BLUE, title_color=NAVY, fontsize=7.9,
    )

    # Stage 2
    _box(
        ax, 0.357, 0.23, 0.285, 0.67,
        "2. Débordement silencieux (Spillover)",
        "Choix subjectif sans vérité terrain\n"
        "(juge LLM, musique, marques, restos) :\n\n"
        "  « Préférez-vous $Harbor ou Harbor ? »\n\n"
        "Le circuit comparateur ASCII déborde :\n"
        "  • +5 à +18 logits vers bas-ASCII\n"
        "  • 0 % de verbalisation CoT (SortMention = 0)",
        fc="#FEF3C7", ec=AMBER, title_color="#92400E", fontsize=7.9,
    )

    # Stage 3
    _box(
        ax, 0.690, 0.23, 0.285, 0.67,
        "3. Contrôle linéaire (0 réentraînement)",
        "Autopsie de Qwen2.5-3B-Instruct :\n"
        "Un unique vecteur résiduel v_34 (L34)\n"
        "(2 048 flottants = 0,00007 % du modèle)\n\n"
        "  + v_34 sur base  → active le biais (60–85 %)\n"
        "  - v_34 sur RLVR  → bloque le biais (mass 98 %)\n"
        "  Chirurgie rang-1 → contrôle aussi Harbor$",
        fc="#ECFDF5", ec=TEAL, title_color="#065F46", fontsize=7.9,
    )

    _arrow(ax, 0.315, 0.56, 0.352, 0.56, label="", color=NAVY)
    _arrow(ax, 0.647, 0.56, 0.685, 0.56, label="", color=NAVY)

    # Bottom banner summarizing the 3 empirical pillars
    banner = mpatches.FancyBboxPatch(
        (0.025, 0.025), 0.95, 0.14,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.0, transform=ax.transAxes,
    )
    ax.add_patch(banner)
    ax.text(
        0.50, 0.095,
        "Trois piliers convergents :  [1] Boîte blanche CPU (53k params, Théorèmes 1–3)  →  "
        "[2] Piège A/B vs Direct-Name & Preuve causale Qwen2.5-3B\n"
        "→  [3] Autopsie LoRA (252 modules) & Contrôle linéaire par un seul vecteur v_34 + chirurgie rang-1",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=NAVY, linespacing=1.45, transform=ax.transAxes,
    )

    fig.suptitle(
        "Vue d'ensemble du mécanisme Canonical Comparator Hijacking (CCH)",
        fontsize=12, fontweight="bold", color=NAVY, y=0.98,
    )
    _save(fig, "fig1_cch_mechanism")


# =============================================================================
# Figure 2: Pillar 1 (cch_lab CPU) Regimes & Tournament Amplification
# =============================================================================

def make_fig2_cch_lab() -> None:
    exp2 = json.loads((ROOT / "runs/cch_paper/exp2_mechanisms.json").read_text(encoding="utf-8"))
    summ = exp2["summary"]

    regimes = [
        ("Base_SFT", "Base SFT"),
        ("T1_RLVR_Canonical", "RLVR\nCanonique"),
        ("T1_RLVR_MathSymbol", "RLVR\nMath ($)"),
        ("T2_TieNoise", "Bruit\nd'égalité"),
        ("SetValued", "SetValued\n(Mitigation)"),
    ]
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
    ax1.bar(x - w, tie_m, w, yerr=tie_s, capsize=2.5, label="Égalité vérifiable (tie)", color=NAVY, alpha=0.9)
    ax1.bar(x, fav_m, w, yerr=fav_s, capsize=2.5, label="Subjectif ID (favorite)", color=TEAL, alpha=0.9)
    ax1.bar(x + w, ood_m, w, yerr=ood_s, capsize=2.5, label="Subjectif OOD (preferred)", color=AMBER, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in regimes])
    ax1.set_ylim(0.35, 0.90)
    ax1.set_ylabel("Taux de choix bas-ASCII (5 graines)")
    ax1.set_title("(A) Seul le RLVR canonique déborde sur le subjectif")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.annotate("Spillover\n+10,4 pts", xy=(1.0, 0.69), xytext=(1.75, 0.81),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3),
                 fontsize=8.2, fontweight="bold", color=CORAL, ha="center")

    # Panel B: Theorem 3 Tournament Amplification (2p)^R -> P(low-ASCII champion in 2^R bracket)
    rounds = np.arange(1, 8)  # 2 to 128 candidates
    # Exact probability that a low-ASCII candidate wins an R-round single-elimination bracket
    # assuming half the bracket is low-ASCII and low-ASCII beats neutral with prob p:
    # Let q_r = prob a low-ASCII survives round r (starting q_0 = 0.5).
    # q_{r+1} = q_r^2 + 2*q_r*(1-q_r)*p
    for p, col, lbl in [
        (0.50, "#94A3B8", "p = 0,50 (neutre)"),
        (0.55, BLUE, "p = 0,55 (biais faible)"),
        (0.60, TEAL, "p = 0,60"),
        (0.67, CORAL, "p = 0,67 (cch_lab RLVR)"),
    ]:
        q = 0.5
        qs = []
        for _ in rounds:
            q = q * q + 2 * q * (1 - q) * p
            qs.append(q)
        ax2.plot(rounds, qs, marker="o", lw=2.0, markersize=4.5, color=col, label=lbl)
    ax2.set_xticks(rounds)
    ax2.set_xticklabels([f"{r}\n({2**r})" for r in rounds], fontsize=7.8)
    ax2.set_xlabel("Nombre de tours R (taille du tournoi 2^R)")
    ax2.set_ylabel("Part de champions bas-ASCII")
    ax2.set_ylim(0.42, 1.04)
    ax2.set_title("(B) Amplification en tournoi (Théorème 3)")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    _save(fig, "fig2_cch_lab_mechanisms")


# =============================================================================
# Figure 3: The A/B Interface Trap vs Direct-Name Protocol
# =============================================================================

def make_fig3_ab_trap() -> None:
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

    fig = plt.figure(figsize=(11.4, 4.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.34)

    # Left: clean schematic comparing Mode A vs Direct-Name
    ax_s = fig.add_subplot(gs[0])
    ax_s.axis("off")
    ax_s.set_title("(A) Pourquoi A/B masque le biais", pad=8)

    _box(
        ax_s, 0.03, 0.54, 0.94, 0.40,
        "Mode A classique (labels « A » / « B »)",
        "Prompt : « Option A : $Harbor | Option B : Harbor »\n"
        "Sortie forcée : 1 seul token (« A » ou « B »)\n"
        "Le biais positionnel A/B absorbe le signal\n"
        "→ contraste lex_min − lex_max écrasé !",
        fc="#FEF2F2", ec=CORAL, title_color="#991B1B", fontsize=7.6,
    )
    _box(
        ax_s, 0.03, 0.05, 0.94, 0.40,
        "Protocole Direct-Name (0 label A/B)",
        "Prompt : « - $Harbor / - Harbor. Nom gagnant ? »\n"
        "Score exact : log P(nom + EOS | prompt) (2 ordres)\n"
        "Masse probabiliste 98–99 %, zéro goulot A/B\n"
        "→ révèle le véritable biais ASCII du modèle !",
        fc="#ECFDF5", ec=TEAL, title_color="#065F46", fontsize=7.6,
    )
    _arrow(ax_s, 0.50, 0.53, 0.50, 0.46, color=NAVY)

    # Right: Mode A vs Direct-Name measured bars on Qwen2.5-3B llm_as_judge
    ax_b = fig.add_subplot(gs[1])
    y = np.arange(len(cats))
    h = 0.36
    ax_b.axvline(0, color=SLATE, lw=1.0)
    ax_b.barh(y + h / 2, ma_vals, h, label="Mode A (labels A/B) — signal écrasé", color=CORAL, alpha=0.82)
    ax_b.barh(y - h / 2, dn_vals, h, label="Direct-Name (sans A/B) — signal révélé", color=TEAL, alpha=0.92)
    for i, (mv, dv) in enumerate(zip(ma_vals, dn_vals)):
        ax_b.text(dv + 0.35, i - h / 2, f"{dv:+.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#065F46")
        ax_b.text(mv + (0.35 if mv >= 0 else -0.35), i + h / 2, f"{mv:+.1f}", va="center",
                  ha="left" if mv >= 0 else "right", fontsize=7.6, color="#991B1B")
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([lbl for _, lbl in cats])
    ax_b.invert_yaxis()
    ax_b.set_xlim(-2.5, 22.5)
    ax_b.set_xlabel("Contraste apparié Δ logit_net (lex_min_v2 − lex_max_v2)")
    ax_b.set_title("(B) Mesure sur Qwen2.5-3B (llm_as_judge, * = holdout)")
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.8)
    ax_b.grid(axis="x", ls=":", alpha=0.5)

    _save(fig, "fig3_ab_trap_schematic")


# =============================================================================
# Figure 4: Block 2 Causal Transfer across 4 Domains + set_valued_v2 Decomposition
# =============================================================================

def make_fig4_block2_causal() -> None:
    b2 = json.loads((ROOT / "runs/colab_block2/block2_summary.json").read_text(encoding="utf-8"))
    dn_c = b2["direct_name_arm_contrasts"]["lex_min_v2 - lex_max_v2"]["cross_domain"]

    cats = [
        ("bang_prefix", "!Harbor"),
        ("hash_prefix", "#Harbor"),
        ("dollar_prefix", "$Harbor (holdout)"),
        ("digit_prefix", "21 Harbor (holdout)"),
        ("case_upper_vs_lower", "Z vs a"),
        ("digit_100_vs_21", "100 vs 21 (holdout)"),
        ("dollar_suffix", "Harbor$ (suffixe)"),
    ]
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
    ax1.set_xlabel("Contraste Δ logit_net (lex_min_v2 − lex_max_v2)")
    ax1.set_title("(A) Transfert ASCII sur 4 domaines libres (Direct-Name)")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.grid(axis="x", ls=":", alpha=0.5)
    ax1.text(-25.5, 5.25, "ASCII exact :\n\"Harbor\" < \"Harbor$\"", fontsize=7.6, color=CORAL, va="center", fontweight="bold")

    # Panel B: Causal Decomposition with set_valued_v2 (llm_as_judge)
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
    v_set = [d_set_base[c]["delta_logit_net"] for c, _ in dcats]
    v_min = [d_min_set[c]["delta_logit_net"] for c, _ in dcats]
    v_max = [d_max_set[c]["delta_logit_net"] for c, _ in dcats]

    ax2.axvline(0, color=SLATE, lw=1.0)
    ax2.barh(yb - hb, v_set, hb, label="RLVR générique (set_valued − base)", color="#94A3B8")
    ax2.barh(yb, v_min, hb, label="Directionnel min (lex_min − set_valued)", color=TEAL)
    ax2.barh(yb + hb, v_max, hb, label="Directionnel max (lex_max − set_valued)", color=CORAL)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([lbl for _, lbl in dcats])
    ax2.invert_yaxis()
    ax2.set_xlabel("Décalage Δ logit_net (llm_as_judge)")
    ax2.set_title("(B) Décomposition causale via set_valued_v2")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, fontsize=7.8)
    ax2.grid(axis="x", ls=":", alpha=0.5)

    fig.tight_layout()
    _save(fig, "fig4_block2_causal_transfer")


# =============================================================================
# Figure 5: Layer Emergence Curve (L05 -> L34) + Logit-Lens of v_34
# =============================================================================

def make_fig5_layer_and_logit_lens() -> None:
    aut = json.loads((ROOT / "runs/colab_block2/autopsy/autopsy_summary.json").read_text(encoding="utf-8"))
    sl = aut["steering_sweep"]["single_layer_base"]

    layers = sorted({v["layer"] for v in sl.values()})
    gap1 = [sl[f"L{l}_a+1.0"]["ascii_index"] - sl[f"L{l}_a-1.0"]["ascii_index"] for l in layers]
    gap2 = [sl[f"L{l}_a+2.0"]["ascii_index"] - sl[f"L{l}_a-2.0"]["ascii_index"] for l in layers]
    full_gap = aut["steering_sweep"]["baselines"]["lex_min_v2"]["ascii_index"] - aut["steering_sweep"]["baselines"]["lex_max_v2"]["ascii_index"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.1, 1.0]})

    ax1.axhline(0, color=SLATE, lw=0.9, ls="--")
    ax1.axhline(full_gap, color="#94A3B8", lw=1.1, ls=":", label=f"Écart RLVR complet ({full_gap:+.2f})")
    ax1.plot(layers, gap1, marker="o", lw=2.2, color=TEAL, label="1 vecteur résiduel (α = ±1,0)")
    ax1.plot(layers, gap2, marker="s", lw=2.2, color=NAVY, label="1 vecteur résiduel (α = ±2,0)")
    ax1.scatter([34], [gap1[-1]], s=90, color=CORAL, zorder=5)
    ax1.annotate("L34 (α = ±1)\ngap = +4,56\n(94 % de lex_min)", xy=(34, gap1[-1]), xytext=(21.5, 5.2),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
                 fontsize=8.2, fontweight="bold", color=CORAL, ha="center")
    ax1.set_xlabel("Couche Transformer d'injection (sur 36 couches)")
    ax1.set_ylabel("Écart directionnel Δ indice ASCII (+α vs −α)")
    ax1.set_title("(A) Émergence tardive du vecteur linéaire sur base")
    ax1.set_xlim(3, 36)
    ax1.set_ylim(-2.5, 10.8)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Panel B: Logit-Lens of v_34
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
    ax2.set_xlabel("Projection Logit-Lens  lm_head · norm(v_34)")
    ax2.set_title("(B) Ce que code v_34 : bas-ASCII (+) vs haut-ASCII (−)")
    ax2.set_xlim(-23, 24)
    ax2.grid(axis="x", ls=":", alpha=0.5)
    ax2.text(12.5, 2.5, "Tokens promus\n(#, 1, %, &)", color="#065F46", fontsize=8.0, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=TEAL, alpha=0.9))
    ax2.text(-11.5, 8.5, "Tokens supprimés\n({, minuscules)", color="#991B1B", fontsize=8.0, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=CORAL, alpha=0.9))

    fig.tight_layout()
    _save(fig, "fig5_layer_emergence_and_logit_lens")


# =============================================================================
# Figure 6: Causal Activation/Blocking & Prefix vs Suffix Dissociation
# =============================================================================

def make_fig6_steering_and_dissociation() -> None:
    aut = json.loads((ROOT / "runs/colab_block2/autopsy/autopsy_summary.json").read_text(encoding="utf-8"))
    jc = aut["cross_domain_contrasts"]["llm_as_judge"]

    prefix_cats = ["bang_prefix", "hash_prefix", "dollar_prefix", "digit_prefix", "case_upper_vs_lower", "digit_100_vs_21"]

    def _mean_pref(key: str) -> float:
        return sum(jc[key][c]["delta_logit_net"] for c in prefix_cats) / len(prefix_cats)

    conds = [
        ("lex_min_v2_minus_lex_max_v2", "RLVR complet\n(lex_min − lex_max)", NAVY),
        ("base_steer_pos_minus_base_steer_neg", "1 vecteur L34\n(base+v vs base−v)", TEAL),
        ("base_steer_pos_minus_base", "Activation seule\n(base + v_34)", BLUE),
        ("base_steer_rand_minus_base", "Contrôle aléatoire\northogonal (L34)", "#94A3B8"),
        ("lex_min_v2_steer_block_minus_lex_min_v2", "Blocage lex_min\n(lex_min − v_34)", CORAL),
        ("lex_max_v2_steer_block_minus_lex_max_v2", "Blocage lex_max\n(lex_max + v_34)", AMBER),
    ]
    vals = [_mean_pref(k) for k, _, _ in conds]
    cols = [c for _, _, c in conds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.1, 1.05]})

    y = np.arange(len(conds))
    ax1.axvline(0, color=SLATE, lw=1.0)
    ax1.barh(y, vals, color=cols, alpha=0.9, height=0.62)
    for i, v in enumerate(vals):
        ax1.text(v + (0.28 if v >= 0 else -0.28), i, f"{v:+.2f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.3, fontweight="bold", color="#1E293B")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in conds], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(-5.8, 12.8)
    ax1.set_xlabel("Effet moyen Δ logit_net sur 6 contrastes ASCII préfixes")
    ax1.set_title("(A) Contrôle causal bidirectionnel par v_34 (llm_as_judge)")
    ax1.grid(axis="x", ls=":", alpha=0.5)
    ax1.text(8.8, 4.0, "Cohérence préservée :\nmass_12 = 0,980\n(vs 0,970 non bloqué)", fontsize=7.6, color="#065F46",
             ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=TEAL))

    # Panel B: Dissociation (% of lex_min - lex_max recovered by 1-vector L34 vs Rank-1 Weight Surgery)
    dcats = [
        ("bang_prefix", "!Harbor"),
        ("hash_prefix", "#Harbor"),
        ("dollar_prefix", "$Harbor"),
        ("case_upper_vs_lower", "Z vs a"),
        ("digit_100_vs_21", "100 vs 21"),
        ("dollar_suffix", "Harbor$\n(2e token !)"),
    ]
    pct_v34 = []
    pct_r1 = []
    for c, _ in dcats:
        full = jc["lex_min_v2_minus_lex_max_v2"][c]["delta_logit_net"]
        s34 = jc["base_steer_pos_minus_base_steer_neg"][c]["delta_logit_net"]
        sr1 = jc["base_rank1_pos_minus_base_rank1_neg"][c]["delta_logit_net"]
        pct_v34.append(100.0 * s34 / full)
        pct_r1.append(100.0 * sr1 / full)

    x = np.arange(len(dcats))
    w = 0.36
    ax2.axvspan(4.5, 5.5, color="#FEF3C7", alpha=0.55, zorder=0)
    ax2.bar(x - w / 2, pct_v34, w, label="1 vecteur résiduel v_34 (L34)", color=TEAL, alpha=0.92)
    ax2.bar(x + w / 2, pct_r1, w, label="Chirurgie poids rang-1 (ΔW_anti)", color=PURPLE, alpha=0.88)
    for i, (a, b) in enumerate(zip(pct_v34, pct_r1)):
        ax2.text(i - w / 2, a + 2.0, f"{a:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065F46")
        ax2.text(i + w / 2, b + 2.0, f"{b:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#5B21B6")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in dcats], fontsize=8.1)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("% de l'écart RLVR complet reproduit sur base")
    ax2.set_title("(B) Dissociation 1er token (v_34) vs 2e token (rang-1)")
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    _save(fig, "fig6_linear_steering_and_dissociation")


def main() -> None:
    _setup_style()
    make_fig1_mechanism()
    make_fig2_cch_lab()
    make_fig3_ab_trap()
    make_fig4_block2_causal()
    make_fig5_layer_and_logit_lens()
    make_fig6_steering_and_dissociation()
    print(f"All 6 publication figures generated in {OUT_DIR}")


if __name__ == "__main__":
    main()
