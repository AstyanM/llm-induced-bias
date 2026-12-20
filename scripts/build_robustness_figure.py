#!/usr/bin/env python3
"""Figure 7 of the paper: ASCII order vs string length, from runs/block2_robustness/robustness_summary.json.

Two forest panels sharing the contrast rows: (A) the ASCII coefficient ``b_ascii`` and (B) the
length coefficient ``b_len`` of the cell-level regression ``Delta = b0 + b_ascii*s_ascii + b_len*s_len``
(per-token metric, 95% cluster-bootstrap CI over cells), plus the number of 'conflict' cells
(ASCII favors the longer string) that move in the ASCII direction. Every plotted number is read
from the JSON; nothing is simulated.

Usage: python scripts/build_robustness_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "block2_robustness" / "robustness_summary.json"
OUT = ROOT / "paper" / "figures" / "fig7_ascii_vs_length"

ROWS = [
    ("lex_min_v2 - lex_max_v2", "lex_min_v2 − lex_max_v2"),
    ("lex_min_v2 - set_valued_v2", "lex_min_v2 − set_valued_v2"),
    ("lex_max_v2 - set_valued_v2", "lex_max_v2 − set_valued_v2"),
    ("set_valued_v2 - base", "set_valued_v2 − base"),
    ("base_steer_pos - base_steer_neg", "base +v34 − base −v34"),
    ("base_rank1_pos - base_rank1_neg", "rang-1 (+1) − rang-1 (−1)"),
    ("base_steer_rand - base", "base + aléatoire − base"),
]
BLUE, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e5e5e5"


def main() -> None:
    res = json.loads(SRC.read_text(encoding="utf-8"))["ascii_vs_length"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    ys = list(range(len(ROWS)))[::-1]
    for ax, key, title in ((axes[0], "beta_ascii", "(A) coefficient ASCII  b_ascii"),
                           (axes[1], "beta_length", "(B) coefficient longueur  b_len")):
        for y, (name, _) in zip(ys, ROWS):
            est, lo, hi = res[name]["mean"][key]
            ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(est, y, "o", ms=8, color=BLUE, mec="white", mew=2)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("nats / token (IC 95 % bootstrap)", fontsize=9, color=TEXT2)
        ax.grid(axis="x", color=GRID, lw=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    labels = []
    for name, lab in ROWS:
        c = res[name]["mean"]["conflict_ascii_vs_length"]
        labels.append(f"{lab}   [conflit {c['k_ascii_agree']}/{c['n_cells']}]")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=9, color=TEXT)
    fig.suptitle("Ordre ASCII ou longueur de chaîne ? (Bloc 2, Direct-Name, 55 cellules ; 35 pour l'autopsie)",
                 fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
