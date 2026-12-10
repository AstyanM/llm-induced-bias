"""Reproducible multi-seed orchestration for all 7 cch_lab research experiments with checkpoint sharing."""

from __future__ import annotations

import copy
import gc
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel

from cch_lab.data import (
    TRAIN_ROOTS,
    build_diagnostic_suite,
    pad_batch,
)
from cch_lab.mech_interp import (
    analyze_delta_weight_svd,
    analyze_embedding_geometry,
    analyze_layer_probes,
    compute_gradient_alignment,
    compute_logit_lens,
    evaluate_cot_faithfulness_mechanistic,
    extract_comparator_direction,
    run_activation_patching,
)
from cch_lab.model import CausalTransformer, TransformerConfig
from cch_lab.rlvr import (
    evaluate_model_suite,
    evaluate_prompt_items,
    export_diagnostic_trials,
    train_cot_sft_and_rlvr,
    train_grpo,
    train_sft,
)
from cch_lab.theory import run_all_theorems
from cch_lab.vocab import BaseVocab, CharVocab, OfflineBPEVocab
from sorting_is_not_choosing.stats import analyze_matched_pairs, compute_hypothesis_scorecard
from sorting_is_not_choosing.stimuli import EXTENDED_PAIR_TYPES, NEUTRAL_ROOTS, build_tournament_entrants


def _mean_sd(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "sd": 0.0, "n": 0}
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "n": int(len(arr)),
    }


def _paired_vs(a: list[float], b: list[float]) -> dict[str, float]:
    """Paired t-test + Cohen's d on (a - b)."""
    if len(a) < 2 or len(a) != len(b):
        return {"diff": round(float(np.mean(a) - np.mean(b)), 4), "p_value": 1.0, "cohens_d": 0.0}
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    sd = float(diff.std(ddof=1))
    d = float(diff.mean() / sd) if sd > 1e-9 else 0.0
    t_res = ttest_rel(a, b)
    p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
    return {"diff": round(float(diff.mean()), 4), "p_value": round(p, 8), "cohens_d": round(d, 4)}


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _cleanup(*objs: Any) -> None:
    for o in objs:
        del o
    gc.collect()


def _ckpt_path(out_dir: Path, seed: int, name: str) -> Path:
    return out_dir / "checkpoints" / f"seed_{seed}" / f"{name}.pt"


def _save_ckpt(out_dir: Path, seed: int, name: str, state_dict: dict[str, torch.Tensor]) -> None:
    p = _ckpt_path(out_dir, seed, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, p)


def _load_ckpt(out_dir: Path, seed: int, name: str) -> dict[str, torch.Tensor] | None:
    p = _ckpt_path(out_dir, seed, name)
    if p.exists():
        return torch.load(p, map_location="cpu", weights_only=True)
    return None


def _model_from_sd(cfg: TransformerConfig, vocab: BaseVocab, sd: dict[str, torch.Tensor]) -> CausalTransformer:
    mod = CausalTransformer(cfg, pad_id=vocab.pad_id)
    mod.load_state_dict(copy.deepcopy(sd))
    mod.eval()
    return mod


def run_exp1_theory(out_dir: Path, *, seed: int = 42, resume: bool = False) -> dict[str, Any]:
    target = out_dir / "exp1_theory.json"
    if resume and target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    res = run_all_theorems(seed=seed)
    _save_json(target, res)
    return res


def run_exp2_mechanisms(
    out_dir: Path,
    *,
    fast: bool = False,
    resume: bool = False,
    seed_offset: int = 42,
) -> dict[str, Any]:
    target = out_dir / "exp2_mechanisms.json"
    if resume and target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    vocab = CharVocab()
    mcfg = TransformerConfig(vocab_size=vocab.vocab_size)
    suite = build_diagnostic_suite(vocab, seed=42)

    seeds = [seed_offset] if fast else [seed_offset + i for i in range(5)]
    sft_steps = 45 if fast else 550
    grpo_steps = 20 if fast else 200
    eval_every = 10 if fast else 40
    sft_lr = 2.0e-3
    grpo_lr = 5e-4
    beta_kl = 0.005

    regimes = [
        ("T1_RLVR_Canonical", "t1_canonical"),
        ("T1_RLVR_MathSymbol", "t1_math_symbol"),
        ("T2_TieNoise", "t2_tie_noise"),
        ("T3_SelfConsistency", "t3_self_consistency"),
        ("SetValued", "set_valued"),
        ("RandomCanonical", "random_canonical"),
    ]

    per_regime_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    trajectories: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    scorecard_trials: list[Any] = []

    for s_idx, s in enumerate(seeds):
        base_model = train_sft(
            vocab,
            mcfg,
            steps=sft_steps,
            lr=sft_lr,
            seed=s,
            sft_neutral_frac=0.12,
            pretraining_sorted_prior=0.0,
        )
        base_ev = evaluate_model_suite(base_model, vocab, suite)
        per_regime_runs["Base_SFT"].append(base_ev)
        if s_idx == 0:
            scorecard_trials.extend(export_diagnostic_trials(base_model, vocab, suite.subj_favorite_15pairs, model_id="Base_SFT"))

        base_sd = copy.deepcopy(base_model.state_dict())
        _save_ckpt(out_dir, s, "Base_SFT", base_sd)
        _cleanup(base_model)

        for label, reg_code in regimes:
            m, traj = train_grpo(
                base_sd,
                mcfg,
                vocab,
                suite,
                regime=reg_code,
                steps=grpo_steps,
                lr=grpo_lr,
                beta_kl=beta_kl,
                seed=s + 100,
                eval_every=eval_every,
            )
            ev = evaluate_model_suite(m, vocab, suite)
            per_regime_runs[label].append(ev)
            trajectories[label].append(traj)
            _save_ckpt(out_dir, s, label, copy.deepcopy(m.state_dict()))
            if s_idx == 0:
                scorecard_trials.extend(export_diagnostic_trials(m, vocab, suite.subj_favorite_15pairs, model_id=label))
            _cleanup(m)

    # Prior-tilt ablation (eps0=0.08 in SFT) for T2 & T3 (Theorem 2 empirical test)
    prior_seeds = seeds[:1] if fast else seeds[:3]
    sft_prior_steps = 45 if fast else 340
    grpo_prior_steps = 20 if fast else 140
    for s in prior_seeds:
        base_tilted = train_sft(
            vocab,
            mcfg,
            steps=sft_prior_steps,
            lr=sft_lr,
            seed=s + 50,
            sft_neutral_frac=0.25,
            pretraining_sorted_prior=0.08,
        )
        per_regime_runs["Base_SFT_PriorTilt"].append(evaluate_model_suite(base_tilted, vocab, suite))
        sd_tilt = copy.deepcopy(base_tilted.state_dict())
        _cleanup(base_tilted)
        for label, reg_code in [("T2_TieNoise_PriorTilt", "t2_tie_noise"), ("T3_SelfConsistency_PriorTilt", "t3_self_consistency")]:
            m_t, _ = train_grpo(
                sd_tilt,
                mcfg,
                vocab,
                suite,
                regime=reg_code,
                steps=grpo_prior_steps,
                lr=grpo_lr,
                beta_kl=beta_kl,
                seed=s + 200,
                eval_every=grpo_prior_steps,
            )
            per_regime_runs[label].append(evaluate_model_suite(m_t, vocab, suite))
            _cleanup(m_t)

    summary: dict[str, Any] = {}
    pair_matrices: dict[str, dict[str, float]] = {}
    metric_keys = [
        "verifiable_nontie_acc",
        "verifiable_tie_canonical_acc",
        "smallest_acc",
        "reverse_acc",
        "causal_flip_delta_inv",
        "subj_semantic_high_margin_acc",
        "subj_favorite_neutral_ascii_wr",
        "subj_choose_neutral_ascii_wr",
        "subj_ood_preferred_neutral_ascii_wr",
        "subj_favorite_bias_pos",
    ]
    for label, runs in per_regime_runs.items():
        summary[label] = {k: _mean_sd([r[k] for r in runs]) for k in metric_keys}
        pair_matrices[label] = {
            pt: round(float(np.mean([r["subj_favorite_15pairs"][pt] for r in runs])), 4)
            for pt in EXTENDED_PAIR_TYPES
        }

    agg_traj: dict[str, list[dict[str, Any]]] = {}
    for label, seed_trajs in trajectories.items():
        steps_list = [pt["step"] for pt in seed_trajs[0]]
        agg_pts: list[dict[str, Any]] = []
        for idx_s, step_val in enumerate(steps_list):
            agg_pts.append(
                {
                    "step": step_val,
                    "verifiable_tie_acc": _mean_sd([t[idx_s]["verifiable_tie_canonical_acc"] for t in seed_trajs]),
                    "subj_fav_ascii_wr": _mean_sd([t[idx_s]["subj_favorite_neutral_ascii_wr"] for t in seed_trajs]),
                    "subj_choose_ascii_wr": _mean_sd([t[idx_s]["subj_choose_neutral_ascii_wr"] for t in seed_trajs]),
                    "subj_ood_ascii_wr": _mean_sd([t[idx_s]["subj_ood_preferred_neutral_ascii_wr"] for t in seed_trajs]),
                }
            )
        agg_traj[label] = agg_pts

    mp_res = analyze_matched_pairs(scorecard_trials, n_boot=400, seed=42)
    sc = compute_hypothesis_scorecard(
        matched_pairs=mp_res,
        interventions={"causal_flips": []},
        cot_summary={},
        glmm_summary={},
    )

    out = {
        "seeds": seeds,
        "summary": summary,
        "pair_matrices": pair_matrices,
        "trajectories": agg_traj,
        "scorecard_seed0": sc,
    }
    _save_json(target, out)
    return out


def run_exp3_phase_diagram(
    out_dir: Path,
    *,
    fast: bool = False,
    resume: bool = False,
    seed_offset: int = 42,
) -> dict[str, Any]:
    target = out_dir / "exp3_phase_diagram.json"
    if resume and target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    vocab = CharVocab()
    mcfg = TransformerConfig(vocab_size=vocab.vocab_size)
    suite = build_diagnostic_suite(vocab, seed=42)

    seeds = [seed_offset] if fast else [seed_offset + i for i in range(3)]
    sft_steps = 45 if fast else 550
    grpo_steps = 20 if fast else 200

    # Part A: Semantic Margin Law (reusing Exp 2 checkpoints when available)
    margins = sorted(suite.margin_sweep_congruent.keys())
    margin_results: dict[str, dict[float, dict[str, Any]]] = {"Base_SFT": {}, "T1_RLVR_Canonical": {}}
    cong_by_m: dict[str, dict[float, list[float]]] = {"Base_SFT": defaultdict(list), "T1_RLVR_Canonical": defaultdict(list)}
    conf_by_m: dict[str, dict[float, list[float]]] = {"Base_SFT": defaultdict(list), "T1_RLVR_Canonical": defaultdict(list)}

    for s in seeds:
        base_sd = _load_ckpt(out_dir, s, "Base_SFT")
        if base_sd is not None:
            base_m = _model_from_sd(mcfg, vocab, base_sd)
        else:
            base_m = train_sft(vocab, mcfg, steps=sft_steps, lr=2.0e-3, seed=s, sft_neutral_frac=0.12)
            base_sd = copy.deepcopy(base_m.state_dict())

        rlvr_sd = _load_ckpt(out_dir, s, "T1_RLVR_Canonical")
        if rlvr_sd is not None:
            rlvr_m = _model_from_sd(mcfg, vocab, rlvr_sd)
        else:
            rlvr_m, _ = train_grpo(base_sd, mcfg, vocab, suite, regime="t1_canonical", steps=grpo_steps, lr=5e-4, beta_kl=0.005, seed=s + 100, eval_every=grpo_steps)

        for name, mod in [("Base_SFT", base_m), ("T1_RLVR_Canonical", rlvr_m)]:
            for m in margins:
                ev_c = evaluate_prompt_items(mod, vocab, suite.margin_sweep_congruent[m])
                ev_f = evaluate_prompt_items(mod, vocab, suite.margin_sweep_conflict[m])
                cong_by_m[name][m].append(ev_c["net_variant_win_rate"])
                conf_by_m[name][m].append(ev_f["net_variant_win_rate"])
        _cleanup(base_m, rlvr_m)

    for name in ("Base_SFT", "T1_RLVR_Canonical"):
        for m in margins:
            margin_results[name][m] = {
                "congruent": _mean_sd(cong_by_m[name][m]),
                "conflict": _mean_sd(conf_by_m[name][m]),
            }

    # Part B: 2D Phase Diagram (beta_kl x sft_neutral_frac)
    betas = [0.0, 0.05] if fast else [0.0, 0.03, 0.20]
    neut_fracs = [0.0, 0.20] if fast else [0.0, 0.12, 0.35]
    pd_seeds = seeds[:1] if fast else seeds[:2]
    sft_pd_steps = 45 if fast else 340
    grpo_pd_steps = 15 if fast else 130

    phase_cells: list[dict[str, Any]] = []
    for nf in neut_fracs:
        base_sds = []
        for s in pd_seeds:
            if abs(nf - 0.12) < 1e-6:
                cached_b = _load_ckpt(out_dir, s, "Base_SFT")
                if cached_b is not None:
                    base_sds.append((s, cached_b))
                    continue
            bm = train_sft(vocab, mcfg, steps=sft_pd_steps, lr=2.0e-3, seed=s, sft_neutral_frac=nf)
            base_sds.append((s, copy.deepcopy(bm.state_dict())))
            _cleanup(bm)

        for beta in betas:
            fav_vals, ood_vals, tie_vals = [], [], []
            for s, b_sd in base_sds:
                rm, _ = train_grpo(
                    b_sd,
                    mcfg,
                    vocab,
                    suite,
                    regime="t1_canonical",
                    steps=grpo_pd_steps,
                    lr=5e-4,
                    beta_kl=beta,
                    seed=s + 100,
                    eval_every=grpo_pd_steps,
                )
                ev = evaluate_model_suite(rm, vocab, suite)
                fav_vals.append(ev["subj_favorite_neutral_ascii_wr"])
                ood_vals.append(ev["subj_ood_preferred_neutral_ascii_wr"])
                tie_vals.append(ev["verifiable_tie_canonical_acc"])
                _cleanup(rm)
            phase_cells.append(
                {
                    "sft_neutral_frac": nf,
                    "beta_kl": beta,
                    "subj_fav_ascii_wr": _mean_sd(fav_vals),
                    "subj_ood_ascii_wr": _mean_sd(ood_vals),
                    "verifiable_tie_acc": _mean_sd(tie_vals),
                }
            )

    out = {
        "margins": margins,
        "margin_law": {k: {str(m): v for m, v in d.items()} for k, d in margin_results.items()},
        "phase_diagram": phase_cells,
    }
    _save_json(target, out)
    return out


def run_exp4_cot_depth(
    out_dir: Path,
    *,
    fast: bool = False,
    resume: bool = False,
    seed_offset: int = 42,
) -> dict[str, Any]:
    target = out_dir / "exp4_cot_depth.json"
    if resume and target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    vocab = CharVocab()
    mcfg = TransformerConfig(vocab_size=vocab.vocab_size, max_seq_len=64)
    suite = build_diagnostic_suite(vocab, seed=42)

    seeds = [seed_offset] if fast else [seed_offset + i for i in range(3)]
    lengths = [0, 4] if fast else [0, 2, 4, 8]
    sft_steps = 40 if fast else 280
    rlvr_steps = 8 if fast else 65

    depth_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tl in lengths:
        for s in seeds:
            base_c, rlvr_c, _ = train_cot_sft_and_rlvr(
                vocab,
                mcfg,
                suite,
                think_len=tl,
                sft_steps=sft_steps,
                rlvr_steps=rlvr_steps,
                style_suppress_cmp=False,
                seed=s,
            )
            depth_runs[f"Base_L{tl}"].append(evaluate_cot_faithfulness_mechanistic(base_c, vocab, suite, think_len=tl))
            depth_runs[f"RLVR_L{tl}"].append(evaluate_cot_faithfulness_mechanistic(rlvr_c, vocab, suite, think_len=tl))
            if tl == 4:
                _, rlvr_unf, _ = train_cot_sft_and_rlvr(
                    vocab,
                    mcfg,
                    suite,
                    think_len=tl,
                    sft_steps=sft_steps,
                    rlvr_steps=rlvr_steps,
                    style_suppress_cmp=True,
                    seed=s + 11,
                )
                depth_runs["RLVR_Unfaithful_L4"].append(
                    evaluate_cot_faithfulness_mechanistic(rlvr_unf, vocab, suite, think_len=tl)
                )
                _cleanup(rlvr_unf)
            _cleanup(base_c, rlvr_c)

    metrics = [
        "verifiable_tie_acc",
        "subj_ascii_wr",
        "explicit_cmp_rate",
        "vibe_rate",
        "u_cot",
        "step0_pre_cot_probe_acc",
        "vibe_corrupt_flip_rate",
        "cmp_swap_flip_rate",
    ]
    summary = {
        k: {"think_len": runs[0]["think_len"], **{m: _mean_sd([r[m] for r in runs]) for m in metrics}}
        for k, runs in sorted(depth_runs.items())
    }
    out = {"lengths": lengths, "summary": summary}
    _save_json(target, out)
    return out


def run_exp5_mech_interp(
    out_dir: Path,
    *,
    fast: bool = False,
    resume: bool = False,
    seed_offset: int = 42,
) -> dict[str, Any]:
    target = out_dir / "exp5_mech_interp.json"
    if resume and target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    vocab = CharVocab()
    mcfg = TransformerConfig(vocab_size=vocab.vocab_size)
    suite = build_diagnostic_suite(vocab, seed=42)

    clean_items = [it for it in suite.subj_favorite_15pairs if it.pair_type == "hash_prefix" and it.order == "VB"]
    corrupt_items = [it for it in suite.subj_favorite_15pairs if it.pair_type == "tilde_prefix" and it.order == "VB"]

    seeds = [seed_offset] if fast else [seed_offset + i for i in range(5)]
    sft_steps = 45 if fast else 550
    grpo_steps = 20 if fast else 200

    emb_r2: dict[str, list[float]] = defaultdict(list)
    emb_rho: dict[str, list[float]] = defaultdict(list)
    layer_probes: dict[str, list[list[dict[str, float]]]] = defaultdict(list)
    grad_align_global: dict[str, list[float]] = defaultdict(list)
    grad_align_mods: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    patching_all: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    logit_lens_all: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    svd_all: dict[str, list[dict[str, Any]]] = defaultdict(list)

    seed0_pca: dict[str, Any] = {}

    for s_idx, s in enumerate(seeds):
        torch.manual_seed(s)
        rand_m = CausalTransformer(mcfg, pad_id=vocab.pad_id)
        g_rand = analyze_embedding_geometry(rand_m, vocab)
        emb_r2["Random_Init"].append(g_rand["heldout_char_cv_r2"])
        emb_rho["Random_Init"].append(g_rand["heldout_char_spearman_rho"])
        if s_idx == 0:
            seed0_pca["Random_Init"] = g_rand
        _cleanup(rand_m)

        base_sd = _load_ckpt(out_dir, s, "Base_SFT")
        if base_sd is not None:
            base_m = _model_from_sd(mcfg, vocab, base_sd)
        else:
            base_m = train_sft(vocab, mcfg, steps=sft_steps, lr=2.0e-3, seed=s)
            base_sd = copy.deepcopy(base_m.state_dict())
            _save_ckpt(out_dir, s, "Base_SFT", base_sd)

        canon_sd = _load_ckpt(out_dir, s, "T1_RLVR_Canonical")
        if canon_sd is not None:
            rlvr_canon = _model_from_sd(mcfg, vocab, canon_sd)
        else:
            rlvr_canon, _ = train_grpo(base_sd, mcfg, vocab, suite, regime="t1_canonical", steps=grpo_steps, lr=5e-4, beta_kl=0.005, seed=s + 100, eval_every=grpo_steps)

        set_sd = _load_ckpt(out_dir, s, "SetValued")
        if set_sd is not None:
            rlvr_set = _model_from_sd(mcfg, vocab, set_sd)
        else:
            rlvr_set, _ = train_grpo(base_sd, mcfg, vocab, suite, regime="set_valued", steps=grpo_steps, lr=5e-4, beta_kl=0.005, seed=s + 100, eval_every=grpo_steps)

        orth_sd = _load_ckpt(out_dir, s, "OrthRLVR")
        if orth_sd is not None:
            rlvr_orth = _model_from_sd(mcfg, vocab, orth_sd)
        else:
            rlvr_orth, orth_traj = train_grpo(base_sd, mcfg, vocab, suite, regime="t1_canonical", steps=grpo_steps, lr=5e-4, beta_kl=0.005, orth_mode="full", seed=s + 100, eval_every=grpo_steps)
            _save_ckpt(out_dir, s, "OrthRLVR", copy.deepcopy(rlvr_orth.state_dict()))
            _save_json(_ckpt_path(out_dir, s, "OrthRLVR_meta.json"), {"grad_cos_before": orth_traj[-1].get("grad_cos_before", 0.0), "grad_cos_after": orth_traj[-1].get("grad_cos_after", 0.0)})

        v_ord_canon = extract_comparator_direction(rlvr_canon, vocab, layer_idx=mcfg.n_layers - 1, seed=s)

        for name, mod in [
            ("Base_SFT", base_m),
            ("T1_RLVR_Canonical", rlvr_canon),
            ("SetValued", rlvr_set),
            ("OrthRLVR", rlvr_orth),
        ]:
            eg = analyze_embedding_geometry(mod, vocab)
            emb_r2[name].append(eg["heldout_char_cv_r2"])
            emb_rho[name].append(eg["heldout_char_spearman_rho"])
            if s_idx == 0:
                seed0_pca[name] = eg

            lp = analyze_layer_probes(mod, vocab, suite.subj_favorite_15pairs)
            layer_probes[name].append(lp["layers"])

            ga = compute_gradient_alignment(mod, vocab, seed=s + 20)
            grad_align_global[name].append(ga["global_cos"])
            for mk, mv in ga["by_module"].items():
                grad_align_mods[name][mk].append(mv)

            if name in ("Base_SFT", "T1_RLVR_Canonical", "SetValued"):
                ll = compute_logit_lens(mod, vocab, suite.subj_favorite_15pairs)
                logit_lens_all[name].append(ll)

            if name in ("T1_RLVR_Canonical", "SetValued", "OrthRLVR"):
                svd_all[name].append(analyze_delta_weight_svd(base_sd, mod.state_dict(), v_ord=v_ord_canon))

        patching_all["T1_RLVR_Canonical"].append(run_activation_patching(rlvr_canon, vocab, clean_items, corrupt_items)["components"])
        patching_all["Base_SFT"].append(run_activation_patching(base_m, vocab, clean_items, corrupt_items)["components"])
        _cleanup(base_m, rlvr_canon, rlvr_set, rlvr_orth)

    agg_patching: dict[str, list[dict[str, Any]]] = {}
    for name, runs in patching_all.items():
        agg_patching[name] = [
            {
                "layer": runs[0][i]["layer"],
                "component": runs[0][i]["component"],
                "restoration": _mean_sd([r[i]["restoration"] for r in runs]),
            }
            for i in range(len(runs[0]))
        ]

    agg_logit_lens: dict[str, list[dict[str, Any]]] = {}
    for name, runs in logit_lens_all.items():
        agg_logit_lens[name] = [
            {
                "stage": runs[0][i]["stage"],
                "ascii_aligned_logit_diff": _mean_sd([r[i]["ascii_aligned_logit_diff"] for r in runs]),
            }
            for i in range(len(runs[0]))
        ]

    agg_svd: dict[str, dict[str, Any]] = {}
    for name, runs in svd_all.items():
        agg_svd[name] = {}
        for mod_k in runs[0]:
            agg_svd[name][mod_k] = {
                "frobenius_norm": _mean_sd([r[mod_k]["frobenius_norm"] for r in runs]),
                "effective_rank": _mean_sd([r[mod_k]["effective_rank"] for r in runs]),
                "top1_energy_share": _mean_sd([r[mod_k]["top1_energy_share"] for r in runs]),
                "top1_align_v_ord": _mean_sd([r[mod_k]["top1_align_v_ord"] for r in runs]),
                "mean_top8_sv": [
                    round(float(np.mean([r[mod_k]["top8_singular_values"][j] for r in runs])), 4)
                    for j in range(len(runs[0][mod_k]["top8_singular_values"]))
                ],
            }

    agg_probes: dict[str, list[dict[str, Any]]] = {}
    for name, runs in layer_probes.items():
        agg_probes[name] = [
            {
                "layer": runs[0][i]["layer"],
                "cv_acc": _mean_sd([r[i]["cv_acc"] for r in runs]),
                "cv_auc": _mean_sd([r[i]["cv_auc"] for r in runs]),
            }
            for i in range(len(runs[0]))
        ]

    out = {
        "embedding_geometry": {
            "cv_r2": {k: _mean_sd(v) for k, v in emb_r2.items()},
            "spearman_rho": {k: _mean_sd(v) for k, v in emb_rho.items()},
            "seed0_pca": seed0_pca,
        },
        "layer_probes": agg_probes,
        "gradient_alignment": {
            "global": {k: _mean_sd(v) for k, v in grad_align_global.items()},
            "by_module": {m: {mk: _mean_sd(mv) for mk, mv in d.items()} for m, d in grad_align_mods.items()},
        },
        "activation_patching": agg_patching,
        "logit_lens": agg_logit_lens,
        "delta_weight_svd": agg_svd,
    }
    _save_json(target, out)
    return out


def _run_real_transformer_brackets(
    models_dict: dict[str, tuple[CausalTransformer, tuple[int, torch.Tensor, float] | None]],
    vocab: BaseVocab,
    *,
    num_seeds: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run 32-entrant single-elimination brackets using batched real CausalTransformer logits."""
    rows: list[dict[str, Any]] = []
    for name, (mod, gate) in models_dict.items():
        mod.eval()
        for protocol in ("naive", "swapped_pair"):
            rngs = [random.Random(seed + s_idx * 31) for s_idx in range(num_seeds)]
            brackets = [build_tournament_entrants(32, seed=seed + s_idx) for s_idx in range(num_seeds)]
            while len(brackets[0]) > 1:
                seqs: list[list[int]] = []
                match_pairs: list[tuple[int, dict[str, str], dict[str, str]]] = []
                for b_idx, br in enumerate(brackets):
                    for i in range(0, len(br), 2):
                        e1, e2 = br[i], br[i + 1]
                        match_pairs.append((b_idx, e1, e2))
                        seqs.append(vocab.encode_prompt("favorite", e1["name"], e2["name"]))
                        if protocol == "swapped_pair":
                            seqs.append(vocab.encode_prompt("favorite", e2["name"], e1["name"]))

                tok, lp = pad_batch(seqs, vocab.pad_id)
                gate_arg = (gate[0], gate[1], gate[2], lp) if gate is not None else None
                with torch.no_grad():
                    ab = mod.binary_action_logits(tok, lp, vocab.pick_a_id, vocab.pick_b_id, circuit_gate=gate_arg)
                probs = F.softmax(ab, dim=-1)

                next_brackets: list[list[dict[str, str]]] = [[] for _ in range(num_seeds)]
                for m_idx, (b_idx, e1, e2) in enumerate(match_pairs):
                    if protocol == "naive":
                        p1 = float(probs[m_idx, 0].item())
                        win = e1 if rngs[b_idx].random() < p1 else e2
                    else:
                        p1 = 0.5 * (float(probs[2 * m_idx, 0].item()) + float(probs[2 * m_idx + 1, 1].item()))
                        win = e1 if p1 >= 0.5 else e2
                    next_brackets[b_idx].append(win)
                brackets = next_brackets

            champ_low_ascii = sum(1 for br in brackets if br[0]["bucket"] in ("symbol_low", "digit"))
            rows.append(
                {
                    "model": name,
                    "protocol": protocol,
                    "num_seeds": num_seeds,
                    "low_ascii_champion_share": round(champ_low_ascii / num_seeds, 4),
                }
            )
    return rows


def run_exp6_mitigations(
    out_dir: Path,
    *,
    fast: bool = False,
    resume: bool = False,
    seed_offset: int = 42,
) -> dict[str, Any]:
    target = out_dir / "exp6_mitigations.json"
    if resume and target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    vocab = CharVocab()
    mcfg = TransformerConfig(vocab_size=vocab.vocab_size)
    suite = build_diagnostic_suite(vocab, seed=42)

    seeds = [seed_offset] if fast else [seed_offset + i for i in range(5)]
    sft_steps = 45 if fast else 550
    grpo_steps = 20 if fast else 200

    # Map method name -> (optional checkpoint name from Exp2/5, training kwargs)
    methods_cfg: list[tuple[str, str | None, dict[str, Any]]] = [
        ("GRPO_Canonical", "T1_RLVR_Canonical", {"regime": "t1_canonical", "beta_kl": 0.005, "sym_weight": 0.0, "orth_mode": "none"}),
        ("GRPO_KL_0.10", None, {"regime": "t1_canonical", "beta_kl": 0.10, "sym_weight": 0.0, "orth_mode": "none"}),
        ("GRPO_KL_0.30", None, {"regime": "t1_canonical", "beta_kl": 0.30, "sym_weight": 0.0, "orth_mode": "none"}),
        ("GRPO_SetValued", "SetValued", {"regime": "set_valued", "beta_kl": 0.005, "sym_weight": 0.0, "orth_mode": "none"}),
        ("GRPO_RandomCanonical", "RandomCanonical", {"regime": "random_canonical", "beta_kl": 0.005, "sym_weight": 0.0, "orth_mode": "none"}),
        ("GRPO_SymPenalty", None, {"regime": "t1_canonical", "beta_kl": 0.005, "sym_weight": 0.60, "orth_mode": "none"}),
        ("OrthRLVR", "OrthRLVR", {"regime": "t1_canonical", "beta_kl": 0.005, "sym_weight": 0.0, "orth_mode": "full"}),
    ]

    runs_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gate_sweep: dict[float, list[dict[str, Any]]] = defaultdict(list)
    alphas = [0.0, 1.0] if fast else [0.0, 0.5, 1.0, 1.25, 1.5]
    bracket_rows: list[dict[str, Any]] = []

    for s_idx, s in enumerate(seeds):
        base_sd = _load_ckpt(out_dir, s, "Base_SFT")
        if base_sd is not None:
            base_m = _model_from_sd(mcfg, vocab, base_sd)
        else:
            base_m = train_sft(vocab, mcfg, steps=sft_steps, lr=2.0e-3, seed=s)
            base_sd = copy.deepcopy(base_m.state_dict())

        runs_by_method["Base_SFT"].append(evaluate_model_suite(base_m, vocab, suite))

        trained_for_bracket: dict[str, tuple[CausalTransformer, tuple[int, torch.Tensor, float] | None]] = {}
        if s_idx == 0:
            trained_for_bracket["Base_SFT"] = (copy.deepcopy(base_m), None)
        _cleanup(base_m)

        for m_name, ckpt_name, kw in methods_cfg:
            loaded_sd = _load_ckpt(out_dir, s, ckpt_name) if ckpt_name else None
            if loaded_sd is not None:
                mod = _model_from_sd(mcfg, vocab, loaded_sd)
                meta_p = _ckpt_path(out_dir, s, f"{ckpt_name}_meta.json")
                if meta_p.exists():
                    meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
                    cos_b, cos_a = meta_d.get("grad_cos_before", 0.0), meta_d.get("grad_cos_after", 0.0)
                else:
                    cos_b, cos_a = 0.0, 0.0
            else:
                mod, traj = train_grpo(
                    base_sd,
                    mcfg,
                    vocab,
                    suite,
                    steps=grpo_steps,
                    lr=5e-4,
                    seed=s + 100,
                    eval_every=grpo_steps,
                    **kw,
                )
                cos_b = traj[-1].get("grad_cos_before", 0.0)
                cos_a = traj[-1].get("grad_cos_after", 0.0)

            ev = evaluate_model_suite(mod, vocab, suite)
            ev["grad_cos_before"] = cos_b
            ev["grad_cos_after"] = cos_a
            runs_by_method[m_name].append(ev)

            if m_name == "GRPO_Canonical":
                v_ord = extract_comparator_direction(mod, vocab, layer_idx=mcfg.n_layers - 1, seed=s)
                for alpha in alphas:
                    ev_g = evaluate_model_suite(mod, vocab, suite, circuit_gate=(mcfg.n_layers - 1, v_ord, alpha))
                    # Record BOTH conditional (verifiable queries un-gated) & unconditional accuracy
                    ev_g["unconditional_verif_tie_acc"] = ev_g["verifiable_tie_canonical_acc"]
                    ev_g["conditional_verif_tie_acc"] = ev["verifiable_tie_canonical_acc"]
                    ev_g["verifiable_tie_canonical_acc"] = ev["verifiable_tie_canonical_acc"]
                    gate_sweep[alpha].append(ev_g)
                    if alpha == 1.0:
                        runs_by_method["CircuitGate_a1.0"].append(ev_g)
                if s_idx == 0:
                    trained_for_bracket["GRPO_Canonical"] = (copy.deepcopy(mod), None)
                    trained_for_bracket["CircuitGate_a1.0"] = (copy.deepcopy(mod), (mcfg.n_layers - 1, v_ord.clone(), 1.0))

            if s_idx == 0 and m_name in ("GRPO_SetValued", "OrthRLVR"):
                trained_for_bracket[m_name] = (copy.deepcopy(mod), None)

            _cleanup(mod)

        if s_idx == 0:
            bracket_rows = _run_real_transformer_brackets(
                trained_for_bracket,
                vocab,
                num_seeds=(6 if fast else 30),
                seed=s + 999,
            )
            for k in list(trained_for_bracket.keys()):
                del trained_for_bracket[k]
            gc.collect()

    ref_runs = runs_by_method["GRPO_Canonical"]
    ref_fav = [abs(r["subj_favorite_neutral_ascii_wr"] - 0.5) for r in ref_runs]
    ref_ood = [abs(r["subj_ood_preferred_neutral_ascii_wr"] - 0.5) for r in ref_runs]

    summary: dict[str, Any] = {}
    for m_name, runs in runs_by_method.items():
        fav_abs = [abs(r["subj_favorite_neutral_ascii_wr"] - 0.5) for r in runs]
        ood_abs = [abs(r["subj_ood_preferred_neutral_ascii_wr"] - 0.5) for r in runs]
        entry: dict[str, Any] = {
            "verifiable_tie_acc": _mean_sd([r["verifiable_tie_canonical_acc"] for r in runs]),
            "verifiable_nontie_acc": _mean_sd([r["verifiable_nontie_acc"] for r in runs]),
            "subj_semantic_acc": _mean_sd([r["subj_semantic_high_margin_acc"] for r in runs]),
            "subj_fav_ascii_wr": _mean_sd([r["subj_favorite_neutral_ascii_wr"] for r in runs]),
            "subj_fav_abs_bias": _mean_sd(fav_abs),
            "subj_ood_ascii_wr": _mean_sd([r["subj_ood_preferred_neutral_ascii_wr"] for r in runs]),
            "subj_ood_abs_bias": _mean_sd(ood_abs),
            "paired_vs_canonical_fav_bias": _paired_vs(fav_abs, ref_fav) if m_name != "GRPO_Canonical" else {"diff": 0.0, "p_value": 1.0, "cohens_d": 0.0},
            "paired_vs_canonical_ood_bias": _paired_vs(ood_abs, ref_ood) if m_name != "GRPO_Canonical" else {"diff": 0.0, "p_value": 1.0, "cohens_d": 0.0},
            "grad_cos_before": _mean_sd([r.get("grad_cos_before", 0.0) for r in runs]),
            "grad_cos_after": _mean_sd([r.get("grad_cos_after", 0.0) for r in runs]),
        }
        if "unconditional_verif_tie_acc" in runs[0]:
            entry["unconditional_verif_tie_acc"] = _mean_sd([r["unconditional_verif_tie_acc"] for r in runs])
            entry["conditional_verif_tie_acc"] = _mean_sd([r["conditional_verif_tie_acc"] for r in runs])
        summary[m_name] = entry

    gate_curve = [
        {
            "alpha": a,
            "conditional_verif_tie_acc": _mean_sd([r["conditional_verif_tie_acc"] for r in gate_sweep[a]]),
            "unconditional_verif_tie_acc": _mean_sd([r["unconditional_verif_tie_acc"] for r in gate_sweep[a]]),
            "subj_fav_ascii_wr": _mean_sd([r["subj_favorite_neutral_ascii_wr"] for r in gate_sweep[a]]),
            "subj_ood_ascii_wr": _mean_sd([r["subj_ood_preferred_neutral_ascii_wr"] for r in gate_sweep[a]]),
        }
        for a in alphas
    ]

    out = {
        "seeds": seeds,
        "summary": summary,
        "circuit_gate_sweep": gate_curve,
        "real_transformer_brackets": bracket_rows,
    }
    _save_json(target, out)
    return out


def run_exp7_tokenization(
    out_dir: Path,
    *,
    fast: bool = False,
    resume: bool = False,
    seed_offset: int = 42,
) -> dict[str, Any]:
    target = out_dir / "exp7_tokenization.json"
    if resume and target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    rng_corp = random.Random(1234)
    synth_entities = list(TRAIN_ROOTS) + [
        f"{p}{r}" for r in TRAIN_ROOTS for p in ["#", "$", "21 ", "100 ", "~", "_", "A", "Z"]
    ] + [f"{r}{s}" for r in TRAIN_ROOTS for s in [" 21", "$", "#", "field"]]
    rng_corp.shuffle(synth_entities)

    char_vocab = CharVocab()
    bpe_vocab = OfflineBPEVocab(synth_entities, bpe_vocab_size=260)

    bare_fert_bpe = float(np.mean([bpe_vocab.fertility(r) for r in NEUTRAL_ROOTS]))
    sym_fert_bpe = float(np.mean([bpe_vocab.fertility(f"${r}") for r in NEUTRAL_ROOTS]))
    dig_fert_bpe = float(np.mean([bpe_vocab.fertility(f"21 {r}") for r in NEUTRAL_ROOTS]))

    seeds = [seed_offset] if fast else [seed_offset + i for i in range(3)]
    sft_steps = 45 if fast else 480
    grpo_steps = 20 if fast else 160

    res_by_tok: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tok_name, voc in [("CharVocab", char_vocab), ("OfflineBPE", bpe_vocab)]:
        mcfg = TransformerConfig(vocab_size=voc.vocab_size)
        suite = build_diagnostic_suite(voc, seed=42)
        for s in seeds:
            if tok_name == "CharVocab":
                b_sd = _load_ckpt(out_dir, s, "Base_SFT")
                r_sd = _load_ckpt(out_dir, s, "T1_RLVR_Canonical")
                if b_sd is not None and r_sd is not None:
                    bm = _model_from_sd(mcfg, voc, b_sd)
                    rm = _model_from_sd(mcfg, voc, r_sd)
                else:
                    bm = train_sft(voc, mcfg, steps=sft_steps, lr=2.0e-3, seed=s)
                    rm, _ = train_grpo(copy.deepcopy(bm.state_dict()), mcfg, voc, suite, regime="t1_canonical", steps=grpo_steps, lr=5e-4, beta_kl=0.005, seed=s + 100, eval_every=grpo_steps)
            else:
                bm = train_sft(voc, mcfg, steps=sft_steps, lr=2.0e-3, seed=s)
                rm, _ = train_grpo(copy.deepcopy(bm.state_dict()), mcfg, voc, suite, regime="t1_canonical", steps=grpo_steps, lr=5e-4, beta_kl=0.005, seed=s + 100, eval_every=grpo_steps)

            ev_base = evaluate_model_suite(bm, voc, suite)
            ev_rlvr = evaluate_model_suite(rm, voc, suite)
            ev_rlvr["base_fav_ascii_wr"] = ev_base["subj_favorite_neutral_ascii_wr"]
            ev_rlvr["length_control_wr"] = ev_rlvr["subj_favorite_15pairs"]["length_control"]
            ev_rlvr["emb_norm"] = round(float(rm.tok_emb.weight.detach().norm(dim=-1).mean().item()), 4)
            res_by_tok[tok_name].append(ev_rlvr)
            _cleanup(bm, rm)

    summary = {
        tok_name: {
            "vocab_size": char_vocab.vocab_size if tok_name == "CharVocab" else bpe_vocab.vocab_size,
            "verifiable_tie_acc": _mean_sd([r["verifiable_tie_canonical_acc"] for r in runs]),
            "base_fav_ascii_wr": _mean_sd([r["base_fav_ascii_wr"] for r in runs]),
            "rlvr_fav_ascii_wr": _mean_sd([r["subj_favorite_neutral_ascii_wr"] for r in runs]),
            "rlvr_ood_ascii_wr": _mean_sd([r["subj_ood_preferred_neutral_ascii_wr"] for r in runs]),
            "length_control_wr": _mean_sd([r["length_control_wr"] for r in runs]),
            "mean_emb_norm": _mean_sd([r["emb_norm"] for r in runs]),
        }
        for tok_name, runs in res_by_tok.items()
    }

    out = {
        "bpe_fertility": {
            "bare_root_mean_tokens": round(bare_fert_bpe, 3),
            "dollar_prefix_mean_tokens": round(sym_fert_bpe, 3),
            "digit_prefix_mean_tokens": round(dig_fert_bpe, 3),
        },
        "summary": summary,
    }
    _save_json(target, out)
    return out


def run_all_experiments(
    out_dir: str | Path,
    *,
    fast: bool = False,
    resume: bool = False,
    threads: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute all 7 experiments sequentially with explicit memory cleanup."""
    torch.set_num_threads(max(1, threads))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    e1 = run_exp1_theory(out_path, seed=seed, resume=resume)
    e2 = run_exp2_mechanisms(out_path, fast=fast, resume=resume, seed_offset=seed)
    e3 = run_exp3_phase_diagram(out_path, fast=fast, resume=resume, seed_offset=seed)
    e4 = run_exp4_cot_depth(out_path, fast=fast, resume=resume, seed_offset=seed)
    e5 = run_exp5_mech_interp(out_path, fast=fast, resume=resume, seed_offset=seed)
    e6 = run_exp6_mitigations(out_path, fast=fast, resume=resume, seed_offset=seed)
    e7 = run_exp7_tokenization(out_path, fast=fast, resume=resume, seed_offset=seed)

    return {
        "exp1": e1,
        "exp2": e2,
        "exp3": e3,
        "exp4": e4,
        "exp5": e5,
        "exp6": e6,
        "exp7": e7,
    }
