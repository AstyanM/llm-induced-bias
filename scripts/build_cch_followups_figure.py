#!/usr/bin/env python3
"""Figure 9 of the paper: cch_lab follow-ups, read only from runs/cch_followups/followups_summary.json.

(A) mitigations (10 seeds, 53k model): shift of the subjective ASCII win rate ('favorite') vs Base_SFT for
    T1 (tracked), OrthRLVR, OrthUpdate, OrthUpdate_k4, SymPenalty, SymPenalty_w0.15 and SymSameRoot (group
    mitigation3, same SFT checkpoints), and the T1 re-runs with other GRPO streams.
(B) fine dose-response on the GRPO tie fraction (11 doses, 15 seeds) with the fitted logistic curve.
(C) size curve at matched tie-break learning: Δ subjective bias vs Δ tie-break accuracy along the
    800-step GRPO trajectories (mean over seeds), one line per model size.
(D) token-level template ablations (10 seeds): T1 - Base_SFT for each single-element change.
All points are paired means over seeds with 95% bootstrap CIs from the JSON; nothing simulated.

Usage: python scripts/build_cch_followups_figure.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "cch_followups" / "followups_summary.json"
OUT = ROOT / "paper" / "figures" / "fig9_cch_followups"
M = "subj_favorite_neutral_ascii_wr"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SIZE_COL = {"xs": BLUE, "s": ORANGE, "m": AQUA, "l": YELLOW}


def _style(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=8.5)


def _forest(ax, rows: list[tuple[str, dict]], title: str) -> None:
    for i, (lab, c) in enumerate(rows[::-1]):
        ax.plot([c["ci_lo"], c["ci_hi"]], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(c["diff"], i, "o", ms=7, color=BLUE, mec="white", mew=1.5)
        ax.text(c["ci_hi"] + 0.004, i, f"{c['diff']:+.3f}", va="center", fontsize=7.5, color=TEXT2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5, color=TEXT)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlabel("Δ taux ASCII subjectif vs SFT", fontsize=9, color=TEXT2)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    _style(ax, "x")


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))

    # (A) mitigations
    mit = d["mitigation"]["s"]["contrasts"]
    rows = [("T1 (référence)", mit["T1_tracked - Base_SFT"][M]),
            ("OrthRLVR (gradient projeté)", mit["OrthRLVR - Base_SFT"][M]),
            ("OrthUpdate (mise à jour projetée)", mit["OrthUpdate - Base_SFT"][M]),
            ("OrthUpdate k=4 (sous-espace)", mit["OrthUpdate_k4 - Base_SFT"][M]),
            ("SymPenalty (symétrie, toutes paires)", mit["SymPenalty - Base_SFT"][M])]
    if "mitigation3" in d:  # same SFT checkpoints as `mitigation` (same seeds, --threads 2)
        m3 = d["mitigation3"]["s"]["contrasts"]
        rows += [("SymPenalty, poids 0.15", m3["SymPenalty_w0.15 - Base_SFT"][M]),
                 ("SymSameRoot (symétrie, même racine)", m3["SymSameRoot - Base_SFT"][M])]
    if "mitigation_noise" in d:
        noise = d["mitigation_noise"]["s"]["contrasts"]
        rows += [("T1, autre flux GRPO n°2", noise["T1_stream2 - Base_SFT"][M]),
                 ("T1, autre flux GRPO n°3", noise["T1_stream3 - Base_SFT"][M])]
    _forest(axes[0, 0], rows, "(A) Atténuations (10 graines, 53k)")

    # (B) fine dose-response
    ax = axes[0, 1]
    if "dose_fine" in d:
        ds = d["dose_fine"]["s"]["dose"]
        x = ds["doses"]
        pdm = ds[M]["per_dose"]
        ax.fill_between(x, [p["ci_lo"] for p in pdm], [p["ci_hi"] for p in pdm], color=BLUE, alpha=0.15, lw=0)
        ax.plot(x, [p["mean"] for p in pdm], "-o", color=BLUE, lw=2, ms=6, mec="white", mew=1.2, label="Δ biais subjectif")
        sat = ds[M]["fit_mean_curve"].get("saturating")
        if sat:
            xx = [i / 200 for i in range(201)]
            ax.plot(xx, [sat["a"] + sat["b"] * (1 - math.exp(-t / sat["tau"])) for t in xx], "--", color=ORANGE,
                    lw=1.6, label=f"ajustement saturant (τ = {sat['tau']:.2f})")
        pdt = ds["verifiable_tie_canonical_acc"]["per_dose"]
        ax.plot(x, [p["mean"] for p in pdt], ":s", color=AQUA, lw=1.6, ms=4.5, label="Δ précision de départage (vérifiable)")
        ax.axhline(0, color="#999999", lw=1)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.set_title(f"(B) Dose-réponse fine ({d['dose_fine']['s']['n_seeds']} graines)", fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("part d'ex æquo dans le GRPO", fontsize=9, color=TEXT2)
    ax.set_ylabel("Δ vs SFT", fontsize=9, color=TEXT2)
    _style(ax)

    # (C) size at matched tie-break learning
    ax = axes[1, 0]
    if "scaling_traj" in d:
        for size, cs in d["scaling_traj"].items():
            t = cs["trajectory"]["T1_Canonical"]
            ax.plot(t["mean_tie"], t["mean_fav"], "-o", color=SIZE_COL.get(size, TEXT2), lw=2, ms=4.5, mec="white",
                    mew=1, label=f"{size} ({cs['n_params'] / 1000:.0f}k, {cs['n_seeds']} gr.)")
        ax.axhline(0, color="#999999", lw=1)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_xlabel("Δ précision de départage vérifiable (trajectoire GRPO, 0→800 pas)", fontsize=9, color=TEXT2)
    ax.set_ylabel("Δ taux ASCII subjectif vs SFT", fontsize=9, color=TEXT2)
    ax.set_title("(C) Taille du modèle, à apprentissage du départage égal", fontsize=10, color=TEXT, loc="left")
    _style(ax)

    # (D) template ablations
    ax = axes[1, 1]
    if "template_ablation" in d:
        ta = d["template_ablation"]
        lab = {"s_abl_pick": "sans « pick »", "s_abl_onebetween": "sans « one between »",
               "s_abl_and": "sans séparateur « and »", "s_abl_shift": "positions +2"}
        rows = [(f"{lab[k]} (J = {ta[k]['template_overlap']['jaccard_template_tokens']:.2f})",
                 ta[k]["contrasts"]["T1_Canonical - Base_SFT"][M]) for k in lab if k in ta]
        _forest(ax, rows, "(D) Ablations du gabarit subjectif (T1 − SFT)")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
