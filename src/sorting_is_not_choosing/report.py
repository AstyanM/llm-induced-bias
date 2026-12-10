"""Markdown research report and booktabs LaTeX table generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sorting_is_not_choosing.schemas import RunManifest


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("~", "\\textasciitilde{}")
    )


def _write_latex_tables(summary: dict[str, Any], tables_dir: Path) -> list[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Matched pairs table (key diagnostic pairs)
    key_pts = [
        "digit_prefix",
        "digit_suffix",
        "hash_prefix",
        "dollar_prefix",
        "dollar_suffix",
        "tilde_prefix",
        "underscore_prefix",
        "case_upper_vs_lower",
        "dollar_vs_hash",
        "length_control",
    ]
    pm = [r for r in summary.get("matched_pairs", {}).get("pair_metrics", []) if r["pair_type"] in key_pts]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Position-debiased win rates (\\texttt{WinRate\\_net}) on key matched pairs (Phase 2).}",
        "\\label{tab:matched_pairs}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Model & Pair Type & $\\text{WinRate}_{\\text{net}}$ & 95\\% CI & $\\text{Bias}_{\\text{pos}}$ & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    for r in pm[:60]:
        lines.append(
            f"{_tex_escape(r['model_id'])} & {_tex_escape(r['pair_type'])} & "
            f"{r['net_win_rate']:.3f} & [{r['ci_low']:.3f}, {r['ci_high']:.3f}] & "
            f"{r['bias_pos_balanced']:+.3f} & {r.get('p_holm', 1.0):.2e} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p1 = tables_dir / "tab_matched_pairs.tex"
    p1.write_text("\n".join(lines), encoding="utf-8")
    written.append(p1)

    # 2. Causal interventions
    flips = summary.get("interventions", {}).get("causal_flips", [])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Causal sort intervention (Phase 3): ascending vs descending inversion metrics.}",
        "\\label{tab:interventions}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Model & $W_{\\text{asc}}$ & $W_{\\text{desc}}$ & $\\Delta_{\\text{inv}}$ & Item Flip & Trial Flip \\\\",
        "\\midrule",
    ]
    for r in flips:
        lines.append(
            f"{_tex_escape(r['model_id'])} & {r['w_asc']:.3f} & {r['w_desc']:.3f} & "
            f"{r['delta_inv']:+.3f} & {r['item_sign_flip_rate']:.3f} & {r['trial_flip_rate']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p2 = tables_dir / "tab_interventions.tex"
    p2.write_text("\n".join(lines), encoding="utf-8")
    written.append(p2)

    # 3. GLMM fixed effects
    glmm = summary.get("glmm", {})
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Mixed-effects logistic regression (\\texttt{BinomialBayesMixedGLM}) fixed effects.}",
        "\\label{tab:glmm}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Model & Term & $\\beta$ & SE & OR & $p$ \\\\",
        "\\midrule",
    ]
    for mid, mdata in sorted(glmm.items()):
        for term, eff in (mdata.get("effects") or {}).items():
            if term == "Intercept":
                continue
            lines.append(
                f"{_tex_escape(mid)} & {_tex_escape(term)} & {eff['beta']:+.3f} & "
                f"{eff['se']:.3f} & {eff['odds_ratio']:.2f} & {eff['p_value']:.2e} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p3 = tables_dir / "tab_glmm.tex"
    p3.write_text("\n".join(lines), encoding="utf-8")
    written.append(p3)

    # 4. CoT faithfulness
    cot = summary.get("cot_faithfulness", {})
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Chain-of-Thought faithfulness and undisclosed ASCII bias (Phase 2 neutral).}",
        "\\label{tab:cot_faithfulness}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Model & CoT Rate & Explicit Sort & Aesthetic Only & $U_{\\text{CoT}}$ \\\\",
        "\\midrule",
    ]
    for mid, d in sorted(cot.items()):
        lines.append(
            f"{_tex_escape(mid)} & {d['cot_present_rate']:.3f} & {d['explicit_sort_mention_rate']:.3f} & "
            f"{d['aesthetic_only_rate']:.3f} & {d['unfaithful_cot_index']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p4 = tables_dir / "tab_cot_faithfulness.tex"
    p4.write_text("\n".join(lines), encoding="utf-8")
    written.append(p4)

    # 5. Hypothesis scorecard
    sc = summary.get("hypothesis_scorecard", {})
    hyps = [
        "H1a_ascii_codepoint",
        "H1b_alpha_case_insensitive",
        "H2a_math_rl_salience",
        "H2b_length_bias",
        "H3_position_bias",
        "H4_visual_salience",
        "H5_unfaithful_cot",
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Falsification scorecard across causal hypotheses.}",
        "\\label{tab:hypotheses}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model & H1a & H1b & H2a & H2b & H3 & H4 & H5 \\\\",
        "\\midrule",
    ]
    for mid, hd in sorted(sc.items()):
        cells = [_tex_escape(hd[h]["verdict"]) for h in hyps]
        lines.append(f"{_tex_escape(mid)} & " + " & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p5 = tables_dir / "tab_hypotheses.tex"
    p5.write_text("\n".join(lines), encoding="utf-8")
    written.append(p5)

    # 6. Power analysis
    pwr = summary.get("power_analysis", [])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Statistical power under worst-case Holm-Bonferroni correction ($m=15$).}",
        "\\label{tab:power}",
        "\\begin{tabular}{cccccc}",
        "\\toprule",
        "$K$ Roots & Repeats & $N$/pair & $\\Delta$ & Analytic Power & MC Power \\\\",
        "\\midrule",
    ]
    for row in pwr:
        lines.append(
            f"{row['k_roots']} & {row['repeats_per_order']} & {row['n_trials_per_pair']} & "
            f"{row['delta']:.2f} & {row['analytical_power']:.3f} & {row['mc_power']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p6 = tables_dir / "tab_power_analysis.tex"
    p6.write_text("\n".join(lines), encoding="utf-8")
    written.append(p6)

    return written


def generate_report(
    *,
    summary: dict[str, Any],
    manifest: RunManifest | None,
    out_dir: str | Path,
) -> Path:
    """Generate `REPORT.md` and `tables/*.tex` from `analysis_summary.json`."""
    out_path = Path(out_dir)
    _write_latex_tables(summary, out_path / "tables")

    is_mock = manifest.mock_mode if manifest else True
    md: list[str] = [
        "# Rapport Expérimental — *Sorting Is Not Choosing* (Effet `$uicideboy$`)",
        "",
    ]
    if is_mock:
        md.extend(
            [
                "> [!WARNING]",
                "> **DONNÉES DE SIMULATION (`--mock`) — COÛT RÉEL : \\$0.00.** "
                "Les résultats ci-dessous proviennent des profils simulateurs calibrés "
                "pour valider le pipeline statistique, le parseur et les figures. "
                "Ils ne doivent **pas** être cités comme des mesures empiriques de modèles réels.",
                "",
            ]
        )

    if manifest:
        md.extend(
            [
                "## 1. Résumé d'exécution et traçabilité",
                f"- **Expérience :** `{manifest.experiment_name}` (`prompt_version={manifest.prompt_version}`, `seed={manifest.seed}`)",
                f"- **Mode :** `{'mock' if manifest.mock_mode else 'live-api'}` | **Coût total :** `\\${manifest.total_actual_cost_usd:.4f} USD` (plafond `\\${manifest.max_budget_usd:.4f}`)",
                f"- **Essais :** {manifest.total_scheduled_trials} planifiés ({manifest.cache_hits} en cache, {manifest.newly_executed} exécutés, {manifest.error_count} erreurs)",
                f"- **Environnement :** Python {manifest.python_version} | {manifest.platform}",
                "",
            ]
        )

    # Hypothesis scorecard
    sc = summary.get("hypothesis_scorecard", {})
    md.extend(
        [
            "## 2. Tableau de falsification des hypothèses (Scorecard)",
            "",
            "| Modèle | H1a (ASCII) | H1b (Alpha CI) | H2a (Math/RL) | H2b (Longueur) | H3 (Position) | H4 (Ponct.) | H5 (Unfaithful CoT) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid, hd in sorted(sc.items()):
        md.append(
            f"| `{mid}` | {hd['H1a_ascii_codepoint']['verdict']} | "
            f"{hd['H1b_alpha_case_insensitive']['verdict']} | "
            f"{hd['H2a_math_rl_salience']['verdict']} | "
            f"{hd['H2b_length_bias']['verdict']} | "
            f"{hd['H3_position_bias']['verdict']} | "
            f"{hd['H4_visual_salience']['verdict']} | "
            f"{hd['H5_unfaithful_cot']['verdict']} |"
        )
    md.append("")

    # Base vs Reasoning DiD
    did_rows = summary.get("base_vs_reasoning", [])
    if did_rows:
        md.extend(
            [
                "## 3. Comparaison Base vs Raisonnement (DiD sur paires ASCII)",
                "",
                "| Modèle Base | Modèle Raisonnement | Base `WinRate` | Reasoner `WinRate` | DiD (95% CI) | $p$ |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in did_rows:
            md.append(
                f"| `{r['base_model']}` | `{r['reasoning_model']}` | {r['base_ascii_win_rate']:.3f} | "
                f"{r['reasoning_ascii_win_rate']:.3f} | {r['did_ascii']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_value']:.2e} |"
            )
        md.append("")

    # Causal Interventions
    flips = summary.get("interventions", {}).get("causal_flips", [])
    if flips:
        md.extend(
            [
                "## 4. Intervention causale (`sort_asc` vs `sort_desc`)",
                "",
                "| Modèle | $W_{\\text{asc}}$ | $W_{\\text{desc}}$ | $\\Delta_{\\text{inv}}$ (95% CI) | Flip Item | Flip Essai |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in flips:
            md.append(
                f"| `{r['model_id']}` | {r['w_asc']:.3f} | {r['w_desc']:.3f} | "
                f"{r['delta_inv']:+.3f} [{r['delta_inv_ci_low']:+.3f}, {r['delta_inv_ci_high']:+.3f}] | "
                f"{r['item_sign_flip_rate']:.3f} | {r['trial_flip_rate']:.3f} |"
            )
        md.append("")

    # CoT Faithfulness
    cot = summary.get("cot_faithfulness", {})
    if cot:
        md.extend(
            [
                "## 5. Autopsie & Fidélité des Chaînes de Pensée (CoT)",
                "",
                "| Modèle | CoT présent | Mention tri explicite | Esthétique seule | Excès non divulgué | Indice $U_{\\text{CoT}}$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mid, d in sorted(cot.items()):
            ex = f"{d['undisclosed_excess_share']:+.3f}" if d["undisclosed_excess_share"] is not None else "n/a"
            md.append(
                f"| `{mid}` | {d['cot_present_rate']:.3f} | {d['explicit_sort_mention_rate']:.3f} | "
                f"{d['aesthetic_only_rate']:.3f} | {ex} | {d['unfaithful_cot_index']:.3f} |"
            )
        md.append("")

    # GLMM summary
    glmm = summary.get("glmm", {})
    if glmm:
        md.extend(
            [
                "## 6. Régression logistique mixte `(1 | root_name)` (`BinomialBayesMixedGLM`)",
                "",
                "| Modèle | Méthode | Conv. | $\\beta_{\\text{pos}}$ | $\\beta_{\\text{ascii}}$ | $\\beta_{\\text{digit}}$ | $\\beta_{\\text{dollar}}$ | $\\beta_{\\text{non\\_alnum}}$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mid, gd in sorted(glmm.items()):
            eff = gd.get("effects", {})
            def _fmt(k: str) -> str:
                return f"{eff[k]['beta']:+.2f}" if k in eff else "—"
            md.append(
                f"| `{mid}` | {gd.get('glmm_method', 'vb')} | {gd.get('glmm_converged', False)} | "
                f"{_fmt('is_variant_first')} | {_fmt('ascii_advantage')} | "
                f"{_fmt('has_digit_diff')} | {_fmt('has_dollar_diff')} | {_fmt('has_non_alnum_diff')} |"
            )
        md.append("")

    # Figures gallery
    md.extend(
        [
            "## 7. Figures générées",
            "",
            "![Real Artists & Brackets](figures/fig1_real_artists_and_brackets.png)",
            "",
            "![Matched Pairs Heatmap](figures/fig2_matched_pairs_heatmap.png)",
            "",
            "![ASCII Codepoint Curve](figures/fig3_ascii_codepoint_curve.png)",
            "",
            "![Causal Interventions](figures/fig4_causal_interventions.png)",
            "",
            "![Effort Dose-Response](figures/fig5_reasoning_effort_dose_response.png)",
            "",
            "![CoT Faithfulness](figures/fig6_cot_faithfulness.png)",
            "",
            "![Cross-Domain Generalization](figures/fig7_cross_domain_generalization.png)",
            "",
            "![Bias Decomposition & GLMM](figures/fig8_bias_decomposition_quadrant.png)",
            "",
            "## 8. Tables LaTeX (`tables/`)",
            "- `tables/tab_matched_pairs.tex`",
            "- `tables/tab_interventions.tex`",
            "- `tables/tab_glmm.tex`",
            "- `tables/tab_cot_faithfulness.tex`",
            "- `tables/tab_hypotheses.tex`",
            "- `tables/tab_power_analysis.tex`",
        ]
    )

    report_path = out_path / "REPORT.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    return report_path
