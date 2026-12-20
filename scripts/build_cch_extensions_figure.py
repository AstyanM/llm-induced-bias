#!/usr/bin/env python3
"""Figure 8 of the paper: cch_lab extensions, from runs/cch_extensions/extensions_summary.json.

(A) 10 fresh seeds: shift of the subjective ASCII win rate ('favorite', held-out roots) vs Base_SFT
    for T1_Canonical, NoTie, SetValued, OrthRLVR, and for T1_Canonical under the 3 alternative templates.
(B) dose-response on the GRPO tie fraction (0, 0.1, 0.3, 0.7, 1.0).
(C) model size (xs/s/m/l) for T1_Canonical, NoTie and SetValued.
All points are paired means over seeds with 95% bootstrap CIs read from the JSON; nothing simulated.

Usage: python scripts/build_cch_extensions_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "cch_extensions" / "extensions_summary.json"
OUT = ROOT / "paper" / "figures" / "fig8_cch_extensions"
M = "subj_favorite_neutral_ascii_wr"
SERIES = {"T1_Canonical": ("#257de0", "T1 canonique (ex æquo 70 %)"),
          "NoTie": ("#f47230", "NoTie (0 ex æquo)"),
          "SetValued": ("#00b894", "SetValued")}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def _c(cell: dict, arm: str) -> tuple[float, float, float]:
    c = cell["contrasts"][f"{arm} - Base_SFT"][M]
    return c["diff"], c["ci_lo"], c["ci_hi"]


def _style(ax) -> None:
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8.5)


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1, 1]})

    # (A) forest plot
    ax = axes[0]
    seeds = d["seeds"]["s_shared"]
    rows = [(f"{a} (gabarit partagé)", _c(seeds, a)) for a in ("T1_Canonical", "NoTie", "SetValued", "OrthRLVR")]
    rows += [("T1, mots-outils différents", _c(d["overlap_partial"]["s_split_words"], "T1_Canonical")),
             ("T1, verbe après les options", _c(d["overlap_partial"]["s_split_order"], "T1_Canonical")),
             ("T1, gabarit disjoint (les deux)", _c(d["overlap"]["s_split"], "T1_Canonical"))]
    for i, (lab, (est, lo, hi)) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color="#257de0", lw=2, solid_capstyle="round")
        ax.plot(est, i, "o", ms=7, color="#257de0", mec="white", mew=1.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5, color=TEXT)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_xlabel("Δ win rate ASCII subjectif vs Base_SFT", fontsize=8.5, color=TEXT2)
    ax.set_title("(A) 10 graines neuves, 53k params", loc="left", fontsize=10, color=TEXT)
    _style(ax)

    # (B) dose-response
    ax = axes[1]
    dose = d["dose"]["s_shared"]
    pts = [(0.0, "NoTie"), (0.1, "T1_tf0.1"), (0.3, "T1_tf0.3"), (0.7, "T1_Canonical"), (1.0, "T1_tf1.0")]
    xs = [p for p, _ in pts]
    vals = [_c(dose, a) for _, a in pts]
    ax.fill_between(xs, [v[1] for v in vals], [v[2] for v in vals], color="#257de0", alpha=0.15, lw=0)
    ax.plot(xs, [v[0] for v in vals], "-o", color="#257de0", lw=2, ms=7, mec="white", mew=1.5)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xlabel("part de prompts ex æquo dans le GRPO", fontsize=8.5, color=TEXT2)
    ax.set_ylabel("Δ win rate ASCII vs Base_SFT", fontsize=8.5, color=TEXT2)
    dr = dose["dose_response"][M]
    ax.set_title("(B) dose-réponse (10 graines)", loc="left", fontsize=10, color=TEXT)
    ax.text(0.02, 0.97, f"Spearman(Δ départage, Δ biais) = {dr['spearman_tieacc']['rho']:+.2f}",
            transform=ax.transAxes, fontsize=8, color=TEXT2, va="top")
    _style(ax)

    # (C) scaling
    ax = axes[2]
    cells = [("xs", d["scaling"]["xs_shared"]), ("s", d["seeds"]["s_shared"]), ("m", d["scaling"]["m_shared"]), ("l", d["scaling"]["l_shared"])]
    params = [c["n_params"] for _, c in cells]
    offsets = {"T1_Canonical": 0.97, "NoTie": 1.0, "SetValued": 1.03}
    for arm, (col, lab) in SERIES.items():
        v = [_c(c, arm) for _, c in cells]
        x = [p * offsets[arm] for p in params]
        ax.errorbar(x, [e[0] for e in v], yerr=[[e[0] - e[1] for e in v], [e[2] - e[0] for e in v]], fmt="-o", color=col,
                    lw=2, ms=6, mec="white", mew=1.2, capsize=0, label=lab)
    ax.set_xscale("log")
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xlabel("paramètres (log)", fontsize=8.5, color=TEXT2)
    ax.set_ylabel("Δ win rate ASCII vs Base_SFT", fontsize=8.5, color=TEXT2)
    ax.set_title("(C) taille du modèle (5–10 graines)", loc="left", fontsize=10, color=TEXT)
    ax.set_ylim(top=0.2)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=1)
    _style(ax)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
