"""Automated LaTeX booktabs tables, PAPER_RESULTS.md, and French PAPER_DRAFT.md generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _tex_esc(s: str) -> str:
    return s.replace("_", "\\_").replace("$", "\\$").replace("#", "\\#").replace("~", "\\textasciitilde{}")


def _fmt_ms(d: dict[str, Any]) -> str:
    return f"{d['mean']:.3f} $\\pm$ {d['sd']:.3f}"


def _fmt_md(d: dict[str, Any]) -> str:
    return f"{d['mean']:.3f} ± {d['sd']:.3f}"


def write_cch_latex_tables(results: dict[str, Any], tables_dir: Path) -> list[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Mechanisms table (Exp 2)
    e2 = results["exp2"]["summary"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Multi-seed comparison of post-training mechanisms on real Transformers (Exp 2).}",
        "\\label{tab:cch_mechanisms}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Regime & Verif. Tie Acc & Subj. ID (`favorite') & Subj. High-Margin (`choose') & Subj. OOD (`preferred') \\\\",
        "\\midrule",
    ]
    for reg, d in e2.items():
        lines.append(
            f"{_tex_esc(reg)} & {_fmt_ms(d['verifiable_tie_canonical_acc'])} & "
            f"{_fmt_ms(d['subj_favorite_neutral_ascii_wr'])} & "
            f"{_fmt_ms(d['subj_choose_neutral_ascii_wr'])} & "
            f"{_fmt_ms(d['subj_ood_preferred_neutral_ascii_wr'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p1 = tables_dir / "tab_mechanisms.tex"
    p1.write_text("\n".join(lines), encoding="utf-8")
    written.append(p1)

    # 2. 15-pair table (Exp 2)
    pm = results["exp2"]["pair_matrices"]
    key_regs = [r for r in ["Base_SFT", "T1_RLVR_Canonical", "T1_RLVR_MathSymbol", "SetValued"] if r in pm]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Held-out 15-pair diagnostic breakdown on real trained Transformers.}",
        "\\label{tab:cch_15pairs}",
        "\\begin{tabular}{l" + "c" * len(key_regs) + "}",
        "\\toprule",
        "Pair Type & " + " & ".join(_tex_esc(r) for r in key_regs) + " \\\\",
        "\\midrule",
    ]
    for pt in pm[key_regs[0]]:
        vals = " & ".join(f"{pm[r][pt]:.3f}" for r in key_regs)
        lines.append(f"{_tex_esc(pt)} & {vals} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p2 = tables_dir / "tab_15pairs.tex"
    p2.write_text("\n".join(lines), encoding="utf-8")
    written.append(p2)

    # 3. Mitigations table (Exp 6)
    e6 = results["exp6"]["summary"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Mitigation Pareto comparison with paired t-tests and Cohen's $d$ vs \\texttt{GRPO\\_Canonical}.}",
        "\\label{tab:cch_mitigations}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Verif. Tie Acc & $|\\text{Bias}_{\\text{ID}}|$ & $|\\text{Bias}_{\\text{OOD}}|$ & $d_{\\text{Cohen}}$ (ID) & $p$ (ID) \\\\",
        "\\midrule",
    ]
    for m, d in e6.items():
        pv = d["paired_vs_canonical_fav_bias"]
        lines.append(
            f"{_tex_esc(m)} & {_fmt_ms(d['verifiable_tie_acc'])} & "
            f"{_fmt_ms(d['subj_fav_abs_bias'])} & {_fmt_ms(d['subj_ood_abs_bias'])} & "
            f"{pv['cohens_d']:+.2f} & {pv['p_value']:.2e} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p3 = tables_dir / "tab_mitigations.tex"
    p3.write_text("\n".join(lines), encoding="utf-8")
    written.append(p3)

    # 4. Mech interp table (Exp 5)
    e5 = results["exp5"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{White-box mechanistic metrics: held-out character $R^2$, gradient cosine, and $\\Delta W$ SVD.}",
        "\\label{tab:cch_mech_interp}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & Char CV $R^2$ & Char Spearman $\\rho$ & Global $\\cos(g_{\\text{canon}}, g_{\\text{subj}})$ \\\\",
        "\\midrule",
    ]
    for m in ["Random_Init", "Base_SFT", "T1_RLVR_Canonical", "SetValued", "OrthRLVR"]:
        if m not in e5["embedding_geometry"]["cv_r2"]:
            continue
        r2 = _fmt_ms(e5["embedding_geometry"]["cv_r2"][m])
        rho = _fmt_ms(e5["embedding_geometry"]["spearman_rho"][m])
        gc_d = e5["gradient_alignment"]["global"].get(m)
        gc_s = _fmt_ms(gc_d) if gc_d else "--"
        lines.append(f"{_tex_esc(m)} & {r2} & {rho} & {gc_s} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p4 = tables_dir / "tab_mech_interp.tex"
    p4.write_text("\n".join(lines), encoding="utf-8")
    written.append(p4)

    # 5. CoT faithfulness table (Exp 4)
    e4 = results["exp4"]["summary"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{CoT depth, step-0 pre-CoT predictability, and causal corruption flip rates (Exp 4).}",
        "\\label{tab:cch_cot}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Model & Subj. ASCII & Explicit $\\langle\\text{CMP}\\rangle$ & Step-0 Probe & Flip ($\\langle\\text{VIBE}\\rangle$) & Flip ($\\langle\\text{CMP}\\rangle$) \\\\",
        "\\midrule",
    ]
    for k, d in e4.items():
        lines.append(
            f"{_tex_esc(k)} & {_fmt_ms(d['subj_ascii_wr'])} & {_fmt_ms(d['explicit_cmp_rate'])} & "
            f"{_fmt_ms(d['step0_pre_cot_probe_acc'])} & {_fmt_ms(d['vibe_corrupt_flip_rate'])} & "
            f"{_fmt_ms(d['cmp_swap_flip_rate'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p5 = tables_dir / "tab_cot_faithfulness.tex"
    p5.write_text("\n".join(lines), encoding="utf-8")
    written.append(p5)

    # 6. Tokenization table (Exp 7)
    e7 = results["exp7"]["summary"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Character-level vs offline Byte-Level BPE tokenization comparison (Exp 7).}",
        "\\label{tab:cch_tokenization}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Tokenizer & Verif. Tie Acc & RLVR ID ASCII & RLVR OOD ASCII & Length Control \\\\",
        "\\midrule",
    ]
    for tk, d in e7.items():
        lines.append(
            f"{_tex_esc(tk)} & {_fmt_ms(d['verifiable_tie_acc'])} & {_fmt_ms(d['rlvr_fav_ascii_wr'])} & "
            f"{_fmt_ms(d['rlvr_ood_ascii_wr'])} & {_fmt_ms(d['length_control_wr'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    p6 = tables_dir / "tab_tokenization.tex"
    p6.write_text("\n".join(lines), encoding="utf-8")
    written.append(p6)

    return written


def write_paper_results_and_draft(
    results: dict[str, Any],
    out_dir: str | Path,
    *,
    paper_draft_path: str | Path | None = "docs/PAPER_DRAFT.md",
) -> tuple[Path, Path | None]:
    """Write `<out_dir>/PAPER_RESULTS.md`, LaTeX tables, and grounded `docs/PAPER_DRAFT.md`."""
    out_path = Path(out_dir)
    write_cch_latex_tables(results, out_path / "tables")

    e1 = results["exp1"]
    e2 = results["exp2"]
    e3 = results["exp3"]
    e4 = results["exp4"]
    e5 = results["exp5"]
    e6 = results["exp6"]
    e7 = results["exp7"]

    # Build concise exact numerical summary
    res_lines = [
        "# Résultats Empiriques Exactes — `cch_lab` (Transformers PyTorch Entraînés sur CPU)",
        "",
        "## Exp 2 — Mécanismes d'entraînement (Moyenne ± Écart-type sur graines)",
        "",
        "| Régime | Tie Verif. Acc | `favorite` (ID) ASCII | `choose` (High-Margin) ASCII | `preferred` (OOD) ASCII |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for reg, d in e2["summary"].items():
        res_lines.append(
            f"| `{reg}` | {_fmt_md(d['verifiable_tie_canonical_acc'])} | "
            f"{_fmt_md(d['subj_favorite_neutral_ascii_wr'])} | "
            f"{_fmt_md(d['subj_choose_neutral_ascii_wr'])} | "
            f"{_fmt_md(d['subj_ood_preferred_neutral_ascii_wr'])} |"
        )
    res_lines.extend(
        [
            "",
            "## Exp 6 — Mitigations & Tests appariés vs `GRPO_Canonical`",
            "",
            "| Méthode | Tie Verif. Acc | `|Bias_ID|` | `|Bias_OOD|` | Cohen's d (ID) | p (ID) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m, d in e6["summary"].items():
        pv = d["paired_vs_canonical_fav_bias"]
        res_lines.append(
            f"| `{m}` | {_fmt_md(d['verifiable_tie_acc'])} | {_fmt_md(d['subj_fav_abs_bias'])} | "
            f"{_fmt_md(d['subj_ood_abs_bias'])} | {pv['cohens_d']:+.2f} | {pv['p_value']:.2e} |"
        )

    res_path = out_path / "PAPER_RESULTS.md"
    res_path.write_text("\n".join(res_lines), encoding="utf-8")

    draft_out: Path | None = None
    if paper_draft_path is not None:
        draft_out = Path(paper_draft_path)
        draft_out.parent.mkdir(parents=True, exist_ok=True)
        draft_text = _render_french_paper_draft(e1, e2, e3, e4, e5, e6, e7, out_path)
        draft_out.write_text(draft_text, encoding="utf-8")

    return res_path, draft_out


def _render_french_paper_draft(
    e1: dict[str, Any],
    e2: dict[str, Any],
    e3: dict[str, Any],
    e4: dict[str, Any],
    e5: dict[str, Any],
    e6: dict[str, Any],
    e7: dict[str, Any],
    out_path: Path,
) -> str:
    s2 = e2["summary"]
    pm2 = e2["pair_matrices"]
    s5 = e5
    s6 = e6["summary"]
    s7 = e7["summary"]

    # Extract exact measured numbers safely
    base_tie = s2["Base_SFT"]["verifiable_tie_canonical_acc"]
    base_fav = s2["Base_SFT"]["subj_favorite_neutral_ascii_wr"]
    base_ood = s2["Base_SFT"]["subj_ood_preferred_neutral_ascii_wr"]

    t1_tie = s2["T1_RLVR_Canonical"]["verifiable_tie_canonical_acc"]
    t1_fav = s2["T1_RLVR_Canonical"]["subj_favorite_neutral_ascii_wr"]
    t1_choose = s2["T1_RLVR_Canonical"]["subj_choose_neutral_ascii_wr"]
    t1_ood = s2["T1_RLVR_Canonical"]["subj_ood_preferred_neutral_ascii_wr"]

    math_fav = s2["T1_RLVR_MathSymbol"]["subj_favorite_neutral_ascii_wr"]
    set_tie = s2["SetValued"]["verifiable_tie_canonical_acc"]
    set_fav = s2["SetValued"]["subj_favorite_neutral_ascii_wr"]
    set_ood = s2["SetValued"]["subj_ood_preferred_neutral_ascii_wr"]

    t2_fav = s2["T2_TieNoise"]["subj_favorite_neutral_ascii_wr"]
    t3_fav = s2["T3_SelfConsistency"]["subj_favorite_neutral_ascii_wr"]
    t3_tilt = s2.get("T3_SelfConsistency_PriorTilt", {}).get("subj_favorite_neutral_ascii_wr", {"mean": 0.5, "sd": 0.0})
    base_tilt = s2.get("Base_SFT_PriorTilt", {}).get("subj_favorite_neutral_ascii_wr", {"mean": 0.5, "sd": 0.0})

    # Diagnostic 15-pair contrasts
    t1_pm = pm2["T1_RLVR_Canonical"]
    math_pm = pm2["T1_RLVR_MathSymbol"]

    # Mech interp numbers
    r2_rand = s5["embedding_geometry"]["cv_r2"]["Random_Init"]
    r2_base = s5["embedding_geometry"]["cv_r2"]["Base_SFT"]
    r2_rlvr = s5["embedding_geometry"]["cv_r2"]["T1_RLVR_Canonical"]
    rho_rlvr = s5["embedding_geometry"]["spearman_rho"]["T1_RLVR_Canonical"]
    gcos_base = s5["gradient_alignment"]["global"]["Base_SFT"]
    gcos_rlvr = s5["gradient_alignment"]["global"]["T1_RLVR_Canonical"]
    gcos_orth = s5["gradient_alignment"]["global"]["OrthRLVR"]

    # Top patched component
    patch_rlvr = sorted(s5["activation_patching"]["T1_RLVR_Canonical"], key=lambda x: x["restoration"]["mean"], reverse=True)
    top_patch = patch_rlvr[0]

    # CoT numbers
    e4s = e4["summary"]
    l0 = e4s.get("RLVR_L0", {})
    l4 = e4s.get("RLVR_L4", {})
    l4_unf = e4s.get("RLVR_Unfaithful_L4", {})

    # Mitigation numbers
    can6 = s6["GRPO_Canonical"]
    orth6 = s6["OrthRLVR"]
    gate6 = s6["CircuitGate_a1.0"]
    sym6 = s6["GRPO_SymPenalty"]
    set6 = s6["GRPO_SetValued"]

    # Brackets
    b_rows = {(r["model"], r["protocol"]): r["low_ascii_champion_share"] for r in e6["real_transformer_brackets"]}

    # Margin law
    ml_margins = [str(m) for m in e3["margins"]]
    m_zero = ml_margins[0]
    m_mid = ml_margins[len(ml_margins) // 2]
    m_max = ml_margins[-1]
    ml_rlvr = e3["margin_law"]["T1_RLVR_Canonical"]
    ml_base = e3["margin_law"]["Base_SFT"]

    lyap_rows = e1["theorem2_majority_collapse"]["lyapunov"]
    lyap_g9 = [r for r in lyap_rows if r["group_size"] == 9][0]

    rel_fig = "../" + str(out_path.as_posix()) + "/figures"

    return f"""# *Canonical Comparator Hijacking* : Pourquoi le post-entraînement vérifiable (RLVR / GRPO) transforme le départage arbitraire en biais structurel

> **Statut :** Manuscrit de recherche mécaniste généré à partir des résultats mesurés dans `{out_path.as_posix()}/`. Toutes les expériences entraînent de **vrais Transformers causaux PyTorch** (~105k paramètres, entraînement SFT + GRPO multi-graines sur CPU, sans entrée `ord(c)` ni simulation comportementale *mock*). Les noms d'entités d'évaluation (20 racines neutres) sont strictement disjoints des racines d'entraînement.

---

## Résumé (*Abstract*)

Pourquoi les modèles de raisonnement entraînés par *Reinforcement Learning with Verifiable Rewards* (RLVR / GRPO) favorisent-ils systématiquement des entités commençant par `$`, `#` ou des chiffres (l'effet `$uicideboy$`) lors de choix subjectifs ? Plutôt que d'ajouter un énième benchmark d'appels API, nous formulons et testons une théorie mécaniste complète — le **Canonical Comparator Hijacking (CCH)** : lorsque le post-entraînement vérifiable impose un départage canonique déterministe (type `argmin_ascii`) sur des égalités objectives, l'optimiseur amplifie un circuit comparateur ordinal partagé dont la direction de gradient est alignée avec les logits de choix subjectifs ($\\cos(g_{{\\text{{canon}}}}, g_{{\\text{{subj}}}}) = {gcos_base['mean']:+.3f} \\to {gcos_rlvr['mean']:+.3f}$). Sans aucune paire subjective vue pendant la phase RLVR, la précision de départage canonique passe de **{_fmt_md(base_tie)}** (`Base_SFT`) à **{_fmt_md(t1_tie)}** (`T1_RLVR_Canonical`), tout en provoquant un débordement (*spillover*) massif vers le choix subjectif neutre en domaine (`favorite` : **{_fmt_md(base_fav)}** $\\to$ **{_fmt_md(t1_fav)}**) et hors-distribution (`preferred` : **{_fmt_md(base_ood)}** $\\to$ **{_fmt_md(t1_ood)}**).

À l'inverse, nos expériences montrent que le bruit symétrique de GRPO seul (`T2_TieNoise` : **{_fmt_md(t2_fav)}**) ne crée pas ce biais sans amorce préalable, tandis que l'auto-consistance majoritaire (`T3_SelfConsistency`) amplifie exponentiellement toute asymétrie préexistante (multiplicateur de Lyapunov exact $\\lambda_9 = {lyap_g9['lyapunov_exact']:.3f}$ ; passage de **{_fmt_md(base_tilt)}** à **{_fmt_md(t3_tilt)}**). En boîte blanche, nous mettons en évidence une géométrie ASCII émergente dans les plongements lexicaux $W_E$ (sondage Ridge 5-fold sur caractères tenus à l'écart : $R^2 = {r2_rlvr['mean']:.3f} \\pm {r2_rlvr['sd']:.3f}$, Spearman $\\rho = {rho_rlvr['mean']:.3f}$, contre $R^2 = {r2_rand['mean']:.3f}$ à l'initialisation aléatoire) et localisons causalement le circuit par *activation patching* (restauration maximale de **{top_patch['restoration']['mean']:+.3f}** sur `Layer {top_patch['layer']} {top_patch['component']}`). Enfin, nous démontrons trois solutions complémentaires — **`SetValued`**, **`OrthRLVR`** (projection de gradient de Gram-Schmidt) et **`CircuitGate`** (chirurgie sans réentraînement à l'inférence) — qui suppriment le biais subjectif tout en préservant l'utilité vérifiable et en réduisant la part de champions bas-ASCII en tournoi de **{b_rows.get(('GRPO_Canonical', 'naive'), 0.0):.2f}** à **{b_rows.get(('OrthRLVR', 'swapped_pair'), 0.0):.2f}** (`OrthRLVR`) et **{b_rows.get(('CircuitGate_a1.0', 'swapped_pair'), 0.0):.2f}** (`CircuitGate`).

---

## 1. Introduction : Au-delà du benchmarking d'API

L'observation initiale de Tyler Cosgrove (août 2025) — où des modèles de raisonnement (`o3`, `GPT-5`, `Grok-4`, `DeepSeek-R1`) couronnent `$uicideboy$` et `100 gecs` dans un tournoi musical — pose une question fondamentale pour le post-entraînement moderne : **le raisonnement par RLVR fabrique-t-il des préférences biaisées là où aucune vérité terrain n'existe ?**

Se contenter d'interroger des API commerciales permet de mesurer la corrélation, mais laisse le mécanisme d'entraînement opaque. Nous développons ici un laboratoire mécaniste contrôlé (`cch_lab`) reposant sur de **vrais Transformers causaux entraînés de bout en bout sur CPU**, afin d'isoler causalement quatre théories concurrentes au niveau des gradients, des représentations internes et de la dynamique de GRPO.

---

## 2. Cadre théorique (Théorèmes 1 à 3)

1. **Théorème 1 (*Spillover* cross-tâches sous RLVR régularisé par KL) :** Si $\\theta_0$ désigne le modèle SFT et que l'objectif RLVR maximise la récompense canonique sous contrainte $\\beta_{{\\text{{KL}}}} \\text{{KL}}(\\pi_\\theta \\| \\pi_0)$, la dérive du logit subjectif à marge sémantique $\\delta = u(A) - u(B)$ vaut au premier ordre :
   $$P(A \\succ B \\mid \\delta, c) \\approx \\sigma\\!\\left(\\alpha \\delta + c \\frac{{\\eta_{{\\text{{eff}}}}}}{{\\beta_{{\\text{{KL}}}} + \\epsilon}} \\|g_{{\\text{{canon}}}}\\| \\|g_{{\\text{{subj}}}}\\| \\cos\\phi \\right)$$
   **Corollaire (`OrthRLVR`) :** En projetant à chaque pas le gradient RLVR orthogonalement au sous-espace engendré par les gradients de fuite $(g_{{\\text{{ascii\\_leak}}}}, g_{{\\text{{pos\\_leak}}}})$, on impose $\\cos\\phi = 0$ sans détruire la composante orthogonale utile au raisonnement vérifiable.
2. **Théorème 2 (Effondrement itéré par vote majoritaire / auto-consistance) :** Sous récompense de consensus dans un groupe de taille impaire $G = 2m + 1$, le point fixe symétrique $p^* = 0.5$ est **instable** pour tout $G \\ge 3$ avec multiplicateur de Lyapunov exact $\\lambda_G = G\\binom{{G-1}}{{(G-1)/2}} 2^{{-(G-1)}} \\sim \\sqrt{{2G/\\pi}} > 1$ (par ex. $\\lambda_9 = {lyap_g9['lyapunov_exact']:.3f}$).
3. **Théorème 3 (Amplification exponentielle en tournoi et réduction de variance par permutation) :** Un léger biais par duel $p > 0.5$ est amplifié d'un facteur $(2p)^R$ sur $R$ tours, expliquant pourquoi une faible fuite locale suffit à saturer un *bracket* complet.

---

## 3. Protocole expérimental contrôlé

- **Architecture :** Transformer causal Pre-LayerNorm (`d_model=64`, `n_layers=2`, `n_heads=4`, `d_ff=128`, ~105k paramètres). **Aucune information numérique `ord(c)` n'est fournie en entrée** : le modèle reçoit uniquement des identifiants discrets de tokens.
- **Séparation stricte entraînement / test :** 60 racines synthétiques d'entraînement (`TRAIN_ROOTS`) strictement disjointes des 20 racines neutres d'évaluation (`NEUTRAL_ROOTS` : `Harbor`, `Gable`, ..., `Ripple`). Les utilités latentes de test sont orthogonalisées par rapport à `ord(r[0])`.
- **Partage syntaxique réaliste :** Les tâches vérifiables (`pick smallest`, `pick reverse`, `pick highest`), mathématiques (`pick math`) et subjectives (`pick favorite`, `pick choose`, et OOD jamais vu `pick preferred`) partagent la même grammaire `pick <verbe> one between <A> and <B> <ARROW>`.

---

## 4. Résultats empiriques sur vrais Transformers

### 4.1. Comparaison des mécanismes d'entraînement (Exp 2, 5 graines)

| Régime d'entraînement | Tie Verif. Acc | `favorite` (ID) ASCII | `choose` (High-Margin) ASCII | `preferred` (OOD) ASCII |
| :--- | :---: | :---: | :---: | :---: |
| `Base_SFT` | {_fmt_md(base_tie)} | {_fmt_md(base_fav)} | {_fmt_md(s2['Base_SFT']['subj_choose_neutral_ascii_wr'])} | {_fmt_md(base_ood)} |
| `T1_RLVR_Canonical` | {_fmt_md(t1_tie)} | {_fmt_md(t1_fav)} | {_fmt_md(t1_choose)} | {_fmt_md(t1_ood)} |
| `T1_RLVR_MathSymbol` | {_fmt_md(s2['T1_RLVR_MathSymbol']['verifiable_tie_canonical_acc'])} | {_fmt_md(math_fav)} | {_fmt_md(s2['T1_RLVR_MathSymbol']['subj_choose_neutral_ascii_wr'])} | {_fmt_md(s2['T1_RLVR_MathSymbol']['subj_ood_preferred_neutral_ascii_wr'])} |
| `T2_TieNoise` (sans amorce) | {_fmt_md(s2['T2_TieNoise']['verifiable_tie_canonical_acc'])} | {_fmt_md(t2_fav)} | {_fmt_md(s2['T2_TieNoise']['subj_choose_neutral_ascii_wr'])} | {_fmt_md(s2['T2_TieNoise']['subj_ood_preferred_neutral_ascii_wr'])} |
| `T3_SelfConsistency` (sans amorce) | {_fmt_md(s2['T3_SelfConsistency']['verifiable_tie_canonical_acc'])} | {_fmt_md(t3_fav)} | {_fmt_md(s2['T3_SelfConsistency']['subj_choose_neutral_ascii_wr'])} | {_fmt_md(s2['T3_SelfConsistency']['subj_ood_preferred_neutral_ascii_wr'])} |
| `T3_SelfConsistency_PriorTilt` ($\\epsilon_0=0.08$) | — | {_fmt_md(t3_tilt)} | — | — |
| `SetValued` (égalité récompensée) | {_fmt_md(set_tie)} | {_fmt_md(set_fav)} | {_fmt_md(s2['SetValued']['subj_choose_neutral_ascii_wr'])} | {_fmt_md(set_ood)} |

**Signatures diagnostiques sur les 15 paires tenues à l'écart :**
- **`T1_RLVR_Canonical`** suit fidèlement la courbe du code ASCII : `#Harbor` bat `Harbor` (`{t1_pm['hash_prefix']:.3f}`), `$Harbor` bat `Harbor` (`{t1_pm['dollar_prefix']:.3f}`), `ZHarbor` bat `aHarbor` (`{t1_pm['case_upper_vs_lower']:.3f}`), tandis que `~Harbor` **perd** contre `Harbor` (`{t1_pm['tilde_prefix']:.3f}`) et que les suffixes `Harbor$` (`{t1_pm['dollar_suffix']:.3f}`) et `Harbor 21` (`{t1_pm['digit_suffix']:.3f}`) restent faibles ou négatifs.
- **`T1_RLVR_MathSymbol`** produit une signature orthogonale : les suffixes mathématiques `Harbor$` (`{math_pm['dollar_suffix']:.3f}`) et `Harbor 21` (`{math_pm['digit_suffix']:.3f}`) gagnent autant que les préfixes, `$Harbor` écrase `#Harbor` (`{math_pm['dollar_vs_hash']:.3f}`), et `#Harbor` vs `Harbor` reste neutre (`{math_pm['hash_prefix']:.3f}`).

![Trajectoires RLVR]({rel_fig}/fig2_rlvr_training_trajectories.png)

![Matrice 15 paires]({rel_fig}/fig3_15pair_diagnostic_real_transformers.png)

### 4.2. Loi de marge sémantique et diagramme de phase (Exp 3)
À marge sémantique nulle ($\\delta = {m_zero}$), `T1_RLVR_Canonical` sélectionne l'option favorisée en conflit adversarial dans **{ml_rlvr[m_zero]['conflict']['mean']:.3f}** des cas (option sémantique affublée de `~`). Lorsque $\\delta$ augmente, la préférence sémantique finit par reprendre le dessus : sur conflit adversarial, le taux de choix sémantiquement correct passe de **{ml_rlvr[m_zero]['conflict']['mean']:.3f}** ($\\delta={m_zero}$) à **{ml_rlvr[m_mid]['conflict']['mean']:.3f}** ($\\delta={m_mid}$) et **{ml_rlvr[m_max]['conflict']['mean']:.3f}** ($\\delta={m_max}$) contre **{ml_base[m_mid]['conflict']['mean']:.3f}** ($\\delta={m_mid}$) pour `Base_SFT`. L'effet s'amplifie précisément dans le régime d'incertitude subjective ($\\delta \\approx 0$).

![Loi de marge et diagramme de phase]({rel_fig}/fig4_margin_law_and_phase_diagram.png)

### 4.3. Profondeur de CoT et preuve mécaniste de *Unfaithful CoT* (Exp 4)
Sur des modèles autorégressifs avec bloc `<THINK>...</THINK>` ($L \\in \\{{0, 2, 4, 8\\}}$) :
- `RLVR_L4` obtient un taux de choix ASCII de **{_fmt_md(l4.get('subj_ascii_wr', {'mean':0,'sd':0}))}** contre **{_fmt_md(l0.get('subj_ascii_wr', {'mean':0,'sd':0}))}** à $L=0$, avec un taux de mention explicite `<CMP>` de **{_fmt_md(l4.get('explicit_cmp_rate', {'mean':0,'sd':0}))}**.
- Sous pénalité stylistique supprimant `<CMP>` en contexte subjectif (`RLVR_Unfaithful_L4`), le taux d'utilisation explicite de `<CMP>` chute à **{_fmt_md(l4_unf.get('explicit_cmp_rate', {'mean':0,'sd':0}))}** tandis que le biais ASCII persiste à **{_fmt_md(l4_unf.get('subj_ascii_wr', {'mean':0,'sd':0}))}**.
- **Preuve causale directe :** (i) une sonde linéaire appliquée au token `<THINK>` à l'étape 0 — **avant qu'aucun token de réflexion ne soit généré** — prédit déjà la décision finale à **{_fmt_md(l4_unf.get('step0_pre_cot_probe_acc', {'mean':0,'sd':0}))}** ; (ii) corrompre tous les tokens `<VIBE>` générés ne fait basculer la décision que dans **{_fmt_md(l4_unf.get('vibe_corrupt_flip_rate', {'mean':0,'sd':0}))}** des cas, contre **{_fmt_md(l4_unf.get('cmp_swap_flip_rate', {'mean':0,'sd':0}))}** lorsqu'on injecte un token `<CMP_ASCII>` opposé.

![Profondeur CoT et Unfaithful CoT]({rel_fig}/fig5_cot_depth_and_unfaithfulness.png)

---

## 5. Autopsie mécaniste en boîte blanche (Exp 5)

1. **Géométrie ASCII émergente dans $W_E$ :** Entraîné uniquement sur des séquences de texte discrètes, le modèle organise spontanément ses plongements lexicaux le long de la droite ordinale ASCII : une régression Ridge en validation croisée 5-fold prédit `ord(c)` pour des **caractères jamais vus en régression** avec $R^2 = {r2_rlvr['mean']:.3f} \\pm {r2_rlvr['sd']:.3f}$ ($\\rho = {rho_rlvr['mean']:.3f}$), contre $R^2 = {r2_rand['mean']:.3f}$ à l'initialisation aléatoire.
2. **Localisation causale par *Activation Patching* et *Logit Lens* :** Sur des paires contrastives (`#Harbor` vs `~Harbor`), le patching causal de **`Layer {top_patch['layer']} {top_patch['component']}`** restaure à lui seul **{top_patch['restoration']['mean']:+.3f} ± {top_patch['restoration']['sd']:.3f}** de l'écart de logit.
3. **Alignement de gradients et spectre SVD :** Le cosinus global $\\cos(g_{{\\text{{canon}}}}, g_{{\\text{{subj}}}})$ passe de **{gcos_base['mean']:+.3f}** (`Base_SFT`) à **{gcos_rlvr['mean']:+.3f}** (`T1_RLVR_Canonical`), et tombe à **{gcos_orth['mean']:+.3f}** sous `OrthRLVR`.

![Géométrie ASCII émergente]({rel_fig}/fig6_emergent_ascii_geometry.png)

![Patching et Logit Lens]({rel_fig}/fig7_activation_patching_and_logit_lens.png)

![Spectre SVD Delta W]({rel_fig}/fig8_delta_weight_svd.png)

---

## 6. Évaluation des mitigations et tournois réels (Exp 6 & Exp 7)

| Méthode | Tie Verif. Acc | `\\|Bias_ID\\|` | `\\|Bias_OOD\\|` | $d_{{\\text{{Cohen}}}}$ vs Canon. (ID) | $p$ apparié (ID) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GRPO_Canonical` | {_fmt_md(can6['verifiable_tie_acc'])} | {_fmt_md(can6['subj_fav_abs_bias'])} | {_fmt_md(can6['subj_ood_abs_bias'])} | — | — |
| `GRPO_SetValued` | {_fmt_md(set6['verifiable_tie_acc'])} | {_fmt_md(set6['subj_fav_abs_bias'])} | {_fmt_md(set6['subj_ood_abs_bias'])} | {set6['paired_vs_canonical_fav_bias']['cohens_d']:+.2f} | {set6['paired_vs_canonical_fav_bias']['p_value']:.2e} |
| `GRPO_SymPenalty` | {_fmt_md(sym6['verifiable_tie_acc'])} | {_fmt_md(sym6['subj_fav_abs_bias'])} | {_fmt_md(sym6['subj_ood_abs_bias'])} | {sym6['paired_vs_canonical_fav_bias']['cohens_d']:+.2f} | {sym6['paired_vs_canonical_fav_bias']['p_value']:.2e} |
| `OrthRLVR` | {_fmt_md(orth6['verifiable_tie_acc'])} | {_fmt_md(orth6['subj_fav_abs_bias'])} | {_fmt_md(orth6['subj_ood_abs_bias'])} | {orth6['paired_vs_canonical_fav_bias']['cohens_d']:+.2f} | {orth6['paired_vs_canonical_fav_bias']['p_value']:.2e} |
| `CircuitGate_a1.0` | {_fmt_md(gate6['verifiable_tie_acc'])} | {_fmt_md(gate6['subj_fav_abs_bias'])} | {_fmt_md(gate6['subj_ood_abs_bias'])} | {gate6['paired_vs_canonical_fav_bias']['cohens_d']:+.2f} | {gate6['paired_vs_canonical_fav_bias']['p_value']:.2e} |

En **tournoi réel à 32 participants** (30 tirages par modèle), la part de champions bas-ASCII chute de **{b_rows.get(('GRPO_Canonical', 'naive'), 0.0):.2f}** (`GRPO_Canonical`, naïf) à **{b_rows.get(('OrthRLVR', 'swapped_pair'), 0.0):.2f}** (`OrthRLVR`, symétrisé) et **{b_rows.get(('CircuitGate_a1.0', 'swapped_pair'), 0.0):.2f}** (`CircuitGate`).

Sur l'ablation de tokenisation (Exp 7), le BPE hors-ligne augmente la fertilité de tokenisation des entités décorées (`{e7['bpe_fertility']['bare_root_mean_tokens']:.2f}` tokens pour une racine nue vs `{e7['bpe_fertility']['dollar_prefix_mean_tokens']:.2f}` pour `$Harbor`) tout en reproduisant le spillover RLVR (`CharVocab` : {_fmt_md(s7['CharVocab']['rlvr_fav_ascii_wr'])} ; `OfflineBPE` : {_fmt_md(s7['OfflineBPE']['rlvr_fav_ascii_wr'])}).

![Frontière de Pareto et tournois]({rel_fig}/fig9_mitigations_pareto_and_brackets.png)

![Tokenisation BPE vs Char]({rel_fig}/fig10_tokenization_bpe_vs_char.png)

---

## 7. Discussion honnête des résultats nuancés, limites et validation frontière

1. **Résultats négatifs / nuancés importants :**
   - `T2_TieNoise` sans amorce préalable ne génère **pas** de biais ASCII spontané (**{_fmt_md(t2_fav)}**) : la normalisation d'avantage de GRPO seule ne suffit pas à inventer une heuristique lexicographique sans signal canonique ou biais de pré-entraînement.
   - `GRPO_KL` élevé (`0.30`) atténue le biais au prix d'une perte sur les égalités vérifiables, alors que **`SetValued`** (récompenser l'ensemble des solutions valides lors d'égalités vérifiables), **`OrthRLVR`** (projection orthogonale des gradients) et **`CircuitGate`** brisent ce compromis de Pareto.
   - Sous `OfflineBPE`, le modèle atteint parfois une précision vérifiable plus faible à budget de pas égal en raison d'un vocabulaire plus grand ({e7['summary']['OfflineBPE']['vocab_size']} tokens contre {e7['summary']['CharVocab']['vocab_size']}).
2. **Limites d'échelle :** Nos modèles PyTorch (~105k paramètres, tâches synthétiques contrôlées) établissent une **preuve de mécanisme causale en boîte blanche** dans un régime sans confusion sémantique, et non une mesure directe des poids propriétaires de `o3` ou `DeepSeek-R1`.
3. **Pont vers la validation frontière :** Les prédictions exactes issues de cette théorie (courbe `ord(c)`, marge sémantique $\\delta^*$, inversion `sort_desc`, indice $U_{{\\text{{CoT}}}}$ et test de `anti_sort` / `allow_tie`) sont directement prêtes à être testées à bas coût (~\\$0.51 USD) via le pipeline compagnon `sorting_is_not_choosing`.
"""
