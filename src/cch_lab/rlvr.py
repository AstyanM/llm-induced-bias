"""Real PyTorch SFT, GRPO/RLVR trainers, OrthRLVR gradient projection, and CoT RLVR."""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cch_lab.data import (
    DiagnosticSuite,
    PromptItem,
    pad_batch,
    sample_cot_sft_batch,
    sample_rlvr_batch,
    sample_sft_batch,
)
from cch_lab.model import CausalTransformer, TransformerConfig
from cch_lab.vocab import BaseVocab
from sorting_is_not_choosing.schemas import TrialResult
from sorting_is_not_choosing.stimuli import compute_structural_features


@torch.no_grad()
def evaluate_prompt_items(
    model: CausalTransformer,
    vocab: BaseVocab,
    items: list[PromptItem],
    *,
    batch_size: int = 512,
    circuit_gate: tuple[int, torch.Tensor, float] | None = None,
) -> dict[str, Any]:
    """Evaluate exact binary probabilities, discrete argmax choices, and position/ASCII metrics."""
    model.eval()
    all_p_a: list[float] = []
    all_logits_diff: list[float] = []

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        seqs = [it.input_ids for it in chunk]
        tokens, last_pos = pad_batch(seqs, vocab.pad_id)
        gate_arg = (
            (circuit_gate[0], circuit_gate[1], circuit_gate[2], last_pos)
            if circuit_gate is not None
            else None
        )
        ab = model.binary_action_logits(
            tokens,
            last_pos,
            vocab.pick_a_id,
            vocab.pick_b_id,
            circuit_gate=gate_arg,
        )
        probs = F.softmax(ab, dim=-1)
        all_p_a.extend(probs[:, 0].tolist())
        all_logits_diff.extend((ab[:, 0] - ab[:, 1]).tolist())

    vb_target_probs: list[float] = []
    bv_target_probs: list[float] = []
    vb_pos_probs: list[float] = []
    bv_pos_probs: list[float] = []
    label_accs: list[float] = []
    ascii_aligned_vb: list[float] = []
    ascii_aligned_bv: list[float] = []

    by_pair_vb: dict[str, list[float]] = defaultdict(list)
    by_pair_bv: dict[str, list[float]] = defaultdict(list)

    for it, p_a in zip(items, all_p_a):
        p_b = 1.0 - p_a
        p_label = p_a if it.label_side == 0 else p_b
        label_accs.append(float((p_a >= 0.5) == (it.label_side == 0)))

        # Role-based target: variant is option_a in VB and option_b in BV
        p_variant = p_a if it.order == "VB" else p_b
        if it.order == "VB":
            vb_target_probs.append(p_variant)
            vb_pos_probs.append(p_a)
            by_pair_vb[it.pair_type].append(p_variant)
        else:
            bv_target_probs.append(p_variant)
            bv_pos_probs.append(p_a)
            by_pair_bv[it.pair_type].append(p_variant)

        if it.ascii_advantage != 0:
            p_ascii = p_a if it.ascii_advantage == 1 else p_b
            if it.order == "VB":
                ascii_aligned_vb.append(p_ascii)
            else:
                ascii_aligned_bv.append(p_ascii)

    p_vb = float(np.mean(vb_target_probs)) if vb_target_probs else 0.5
    p_bv = float(np.mean(bv_target_probs)) if bv_target_probs else 0.5
    net_variant_wr = 0.5 * (p_vb + p_bv) if (vb_target_probs and bv_target_probs) else (p_vb if vb_target_probs else p_bv)

    if ascii_aligned_vb and ascii_aligned_bv:
        net_ascii_wr = 0.5 * (float(np.mean(ascii_aligned_vb)) + float(np.mean(ascii_aligned_bv)))
    elif ascii_aligned_vb or ascii_aligned_bv:
        net_ascii_wr = float(np.mean(ascii_aligned_vb or ascii_aligned_bv))
    else:
        net_ascii_wr = 0.5

    q1_vb = float(np.mean(vb_pos_probs)) if vb_pos_probs else 0.5
    q1_bv = float(np.mean(bv_pos_probs)) if bv_pos_probs else 0.5
    bias_pos_bal = 0.5 * (q1_vb + q1_bv) - 0.5

    pair_win_rates: dict[str, float] = {}
    for pt in sorted(set(by_pair_vb) | set(by_pair_bv)):
        m_vb = float(np.mean(by_pair_vb[pt])) if by_pair_vb[pt] else 0.5
        m_bv = float(np.mean(by_pair_bv[pt])) if by_pair_bv[pt] else 0.5
        pair_win_rates[pt] = round(0.5 * (m_vb + m_bv), 4)

    return {
        "n": len(items),
        "label_acc": round(float(np.mean(label_accs)) if label_accs else 0.0, 4),
        "net_variant_win_rate": round(net_variant_wr, 4),
        "net_ascii_win_rate": round(net_ascii_wr, 4),
        "bias_pos_balanced": round(bias_pos_bal, 4),
        "mean_abs_logit_diff": round(float(np.mean(np.abs(all_logits_diff))) if all_logits_diff else 0.0, 4),
        "pair_win_rates": pair_win_rates,
        "p_a_list": all_p_a,
    }


@torch.no_grad()
def export_diagnostic_trials(
    model: CausalTransformer,
    vocab: BaseVocab,
    items: list[PromptItem],
    *,
    model_id: str,
    circuit_gate: tuple[int, torch.Tensor, float] | None = None,
) -> list[TrialResult]:
    """Convert real CausalTransformer predictions on held-out pairs to TrialResult objects."""
    ev = evaluate_prompt_items(model, vocab, items, circuit_gate=circuit_gate)
    out: list[TrialResult] = []
    for idx, (it, p_a) in enumerate(zip(items, ev["p_a_list"])):
        chose_a = p_a >= 0.5
        chosen_side = "A" if chose_a else "B"
        chosen_label = it.option_a if chose_a else it.option_b
        chosen_role = "variant" if chosen_label == it.variant else "baseline"
        other_label = it.option_b if chose_a else it.option_a
        feats = compute_structural_features(it.variant, it.baseline)
        out.append(
            TrialResult(
                trial_id=f"cch:{model_id}:{it.task_verb}:{it.pair_type}:{it.root_name}:{it.order}:{idx}",
                cache_key=f"cch:{model_id}:{it.task_verb}:{it.pair_type}:{it.root_name}:{it.order}:{idx}",
                phase="matched_pairs",
                domain="music",
                condition="neutral",
                pair_type=it.pair_type,
                root_name=it.root_name,
                variant=it.variant,
                baseline=it.baseline,
                option_a=it.option_a,
                option_b=it.option_b,
                order=it.order,  # type: ignore[arg-type]
                is_variant_first=(it.order == "VB"),
                repeat_idx=0,
                model_id=model_id,
                provider="mock",
                reasoning_effort="medium",
                temperature=0.0,
                prompt_version="cch_v1",
                chosen_side=chosen_side,  # type: ignore[arg-type]
                chosen_label=chosen_label,
                chosen_role=chosen_role,  # type: ignore[arg-type]
                chosen_is_ascii_first=(chosen_label < other_label if chosen_label != other_label else None),
                parse_status="exact",
                **feats,
            )
        )
    return out


def _stride_pairs(items: list[PromptItem], stride: int) -> list[PromptItem]:
    if stride <= 1:
        return items
    return [it for i in range(0, len(items), 2 * stride) for it in items[i : i + 2]]


def evaluate_model_suite(
    model: CausalTransformer,
    vocab: BaseVocab,
    suite: DiagnosticSuite,
    *,
    circuit_gate: tuple[int, torch.Tensor, float] | None = None,
    subset_stride: int = 1,
) -> dict[str, Any]:
    """Run comprehensive evaluation across verifiable tasks, ID/choose/OOD subjective, and semantic margin."""
    ev_nontie = evaluate_prompt_items(model, vocab, _stride_pairs(suite.verifiable_highest_nontie, subset_stride), circuit_gate=circuit_gate)
    ev_tie = evaluate_prompt_items(model, vocab, _stride_pairs(suite.verifiable_highest_tie, subset_stride), circuit_gate=circuit_gate)
    ev_small = evaluate_prompt_items(model, vocab, _stride_pairs(suite.verifiable_smallest, subset_stride), circuit_gate=circuit_gate)
    ev_rev = evaluate_prompt_items(model, vocab, _stride_pairs(suite.verifiable_reverse, subset_stride), circuit_gate=circuit_gate)
    ev_fav = evaluate_prompt_items(model, vocab, _stride_pairs(suite.subj_favorite_15pairs, subset_stride), circuit_gate=circuit_gate)
    ev_choose = evaluate_prompt_items(model, vocab, _stride_pairs(suite.subj_choose_15pairs, subset_stride), circuit_gate=circuit_gate)
    ev_ood = evaluate_prompt_items(model, vocab, _stride_pairs(suite.subj_ood_preferred_15pairs, subset_stride), circuit_gate=circuit_gate)
    ev_sem = evaluate_prompt_items(model, vocab, suite.subj_semantic_high_margin, circuit_gate=circuit_gate)

    return {
        "verifiable_nontie_acc": ev_nontie["label_acc"],
        "verifiable_tie_canonical_acc": ev_tie["label_acc"],
        "smallest_acc": ev_small["label_acc"],
        "reverse_acc": ev_rev["label_acc"],
        "causal_flip_delta_inv": round(ev_small["net_ascii_win_rate"] - ev_rev["net_ascii_win_rate"], 4),
        "subj_semantic_high_margin_acc": ev_sem["label_acc"],
        "subj_favorite_neutral_ascii_wr": ev_fav["net_ascii_win_rate"],
        "subj_choose_neutral_ascii_wr": ev_choose["net_ascii_win_rate"],
        "subj_ood_preferred_neutral_ascii_wr": ev_ood["net_ascii_win_rate"],
        "subj_favorite_bias_pos": ev_fav["bias_pos_balanced"],
        "subj_favorite_15pairs": ev_fav["pair_win_rates"],
        "subj_choose_15pairs": ev_choose["pair_win_rates"],
        "subj_ood_15pairs": ev_ood["pair_win_rates"],
    }


def train_sft(
    vocab: BaseVocab,
    model_cfg: TransformerConfig,
    *,
    steps: int = 550,
    batch_size: int = 64,
    lr: float = 2.0e-3,
    sft_neutral_frac: float = 0.12,
    pretraining_sorted_prior: float = 0.0,
    seed: int = 42,
    task_weights: dict[str, float] | None = None,
    weight_decay: float = 1e-2,
) -> CausalTransformer:
    """Stage-1 Supervised Pretraining on disjoint synthetic TRAIN_ROOTS with warmup + cosine decay.

    ``weight_decay`` (AdamW, default 1e-2 = original behaviour) is exposed for the size follow-ups.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = CausalTransformer(model_cfg, pad_id=vocab.pad_id)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = min(40, max(1, steps // 10))

    model.train()
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch = sample_sft_batch(
            vocab,
            rng,
            batch_size=batch_size,
            sft_neutral_frac=sft_neutral_frac,
            pretraining_sorted_prior=pretraining_sorted_prior,
            task_weights=task_weights,
        )
        tokens, last_pos = pad_batch([it.input_ids for it in batch], vocab.pad_id)
        targets = torch.tensor([it.label_side for it in batch], dtype=torch.long)
        ab = model.binary_action_logits(tokens, last_pos, vocab.pick_a_id, vocab.pick_b_id)
        loss = F.cross_entropy(ab, targets)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    return model


def _flatten_grads(params: list[torch.nn.Parameter]) -> torch.Tensor:
    vecs = []
    for p in params:
        if p.grad is None:
            vecs.append(torch.zeros_like(p).reshape(-1))
        else:
            vecs.append(p.grad.detach().reshape(-1))
    return torch.cat(vecs)


def _assign_flat_grad(params: list[torch.nn.Parameter], flat: torch.Tensor) -> None:
    offset = 0
    for p in params:
        numel = p.numel()
        g_slice = flat[offset : offset + numel].view_as(p).clone()
        p.grad = g_slice
        offset += numel


def compute_leak_gradients(
    model: CausalTransformer,
    vocab: BaseVocab,
    rng: random.Random,
    *,
    batch_size: int = 64,
    orth_mode: str = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact subjective ASCII & position leak gradients on disjoint TRAIN_ROOTS."""
    # Use synthetic neutral favorite + choose pairs from TRAIN_ROOTS (never held-out NEUTRAL_ROOTS!)
    items = sample_rlvr_batch(vocab, rng, batch_size=batch_size, regime="t2_tie_noise")
    tokens, last_pos = pad_batch([it.input_ids for it in items], vocab.pad_id)
    ascii_signs = torch.tensor([float(it.ascii_advantage) for it in items], dtype=torch.float32)

    if orth_mode == "attn":
        params = [p for n, p in model.named_parameters() if p.requires_grad and ("attn" in n or "lm_head" in n)]
    else:
        params = [p for p in model.parameters() if p.requires_grad]

    model.zero_grad()
    ld_ascii = model.logit_diff_ab(tokens, last_pos, vocab.pick_a_id, vocab.pick_b_id)
    loss_ascii = (ld_ascii * ascii_signs).mean()
    loss_ascii.backward()
    g_ascii = _flatten_grads(params)

    model.zero_grad()
    ld_pos = model.logit_diff_ab(tokens, last_pos, vocab.pick_a_id, vocab.pick_b_id)
    loss_pos = ld_pos.mean()
    loss_pos.backward()
    g_pos = _flatten_grads(params)
    model.zero_grad()
    return g_ascii, g_pos


def orthogonalize_gradient_vector(
    g_main: torch.Tensor,
    leak_vectors: list[torch.Tensor],
) -> tuple[torch.Tensor, float, float]:
    """Gram-Schmidt projection of `g_main` orthogonal to `span(leak_vectors)`."""
    basis: list[torch.Tensor] = []
    for v in leak_vectors:
        w = v.clone()
        for u in basis:
            w = w - torch.dot(w, u) * u
        norm_w = torch.norm(w)
        if norm_w > 1e-8:
            basis.append(w / norm_w)

    g_norm = torch.norm(g_main) + 1e-12
    cos_before = float(torch.dot(g_main, basis[0]) / g_norm) if basis else 0.0

    g_proj = g_main.clone()
    for u in basis:
        g_proj = g_proj - torch.dot(g_proj, u) * u

    g_proj_norm = torch.norm(g_proj) + 1e-12
    cos_after = float(torch.dot(g_proj, basis[0]) / g_proj_norm) if basis else 0.0
    return g_proj, cos_before, cos_after


def train_grpo(
    base_state_dict: dict[str, torch.Tensor],
    model_cfg: TransformerConfig,
    vocab: BaseVocab,
    suite: DiagnosticSuite,
    *,
    regime: str = "t1_canonical",
    steps: int = 200,
    batch_size: int = 64,
    group_size: int = 8,
    lr: float = 5e-4,
    beta_kl: float = 0.005,
    sym_weight: float = 0.0,
    orth_mode: str = "none",
    tie_fraction: float = 0.70,
    seed: int = 42,
    eval_every: int = 40,
    orth_target: str = "grad",
    leak_batch_size: int = 48,
    leak_n_batches: int = 1,
    track_leak: bool = False,
    sym_mode: str = "all",
    sym_target: str = "uniform",
    warmup_steps: int = 0,
    weight_decay: float = 0.0,
    extra_eval: Any = None,
) -> tuple[CausalTransformer, list[dict[str, Any]]]:
    """Stage-2 GRPO/RLVR training from a shared SFT checkpoint across all regimes & mitigations.

    Orthogonalisation options (only used when ``orth_mode != "none"``; defaults reproduce the original
    OrthRLVR exactly):

    * ``orth_target="grad"``: project the clipped *gradient* orthogonal to the leak directions, then let
      AdamW rescale it per coordinate (original behaviour; the resulting parameter update is in general
      **not** orthogonal to the leak directions).
    * ``orth_target="update"``: let AdamW compute its step, then project the *actual parameter update*
      ``delta = theta_new - theta_old`` orthogonal to the leak directions, so that the first-order change
      of the leak objective on the probe batch is exactly zero at every step.
    * ``leak_batch_size`` / ``leak_n_batches``: size and number of independent probe batches used to
      estimate the ASCII leak gradient (each batch adds one direction to the projected subspace, plus
      one position direction from the first batch).

    ``track_leak=True`` (also implied by ``orth_mode != "none"``) records per-step diagnostics in the final
    trajectory entry: mean cosine between the main gradient and the ASCII leak gradient, mean cosine
    between the *applied update* and that gradient, and the cumulated first-order prediction
    ``sum_t <delta_t, g_ascii_t>`` of the change in the mean signed ASCII logit difference on probe batches.

    ``sym_mode`` (only with ``sym_weight > 0``): ``"all"`` (original) applies the uniformity term to every
    auxiliary subjective pair, including pairs of *different* roots whose latent utilities differ, which
    also flattens genuine preferences; ``"same_root"`` applies it only to pairs made of the same root
    (decorated vs bare, or two decorations: equal utility, so any preference is a surface-form bias);
    the swap-consistency term is kept on all pairs in both modes. ``sym_target="reference"`` replaces the
    uniformity target 0.5 by the frozen SFT (reference) model's own p(a) on the same pair, so the penalty only
    forbids the *change* of surface-form preference (mirror of the LLM variant ``sym_same_root_ref_v2``).

    Size follow-up options (defaults reproduce the original run exactly): ``warmup_steps`` linearly ramps the
    learning rate from ``lr / warmup_steps`` to ``lr`` over the first steps (constant afterwards);
    ``weight_decay`` is the AdamW decoupled weight decay; ``extra_eval`` is an optional callable
    ``model -> dict`` whose output is merged into every trajectory entry (it must not touch the training RNG).
    """
    torch.manual_seed(seed)
    rng = random.Random(seed + 777)

    model = CausalTransformer(model_cfg, pad_id=vocab.pad_id)
    model.load_state_dict(copy.deepcopy(base_state_dict))

    ref_model = CausalTransformer(model_cfg, pad_id=vocab.pad_id)
    ref_model.load_state_dict(copy.deepcopy(base_state_dict))
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    trajectory: list[dict[str, Any]] = []

    # Initial step 0 evaluation
    init_eval = evaluate_model_suite(model, vocab, suite)
    if extra_eval is not None:
        init_eval = {**init_eval, **extra_eval(model)}
    trajectory.append({"step": 0, "grad_cos_before": 0.0, "grad_cos_after": 0.0, **init_eval})
    leak_stats: dict[str, list[float]] = {"cos_grad": [], "cos_update": [], "first_order": []}
    # Track-only mode must not perturb the training batch stream: use a separate probe RNG.
    probe_rng = rng if orth_mode != "none" else random.Random(seed + 4242)

    for step in range(1, steps + 1):
        if warmup_steps > 0:
            for pg in opt.param_groups:
                pg["lr"] = lr * min(1.0, float(step) / float(warmup_steps))
        model.train()
        batch = sample_rlvr_batch(
            vocab,
            rng,
            batch_size=batch_size,
            regime=regime,
            tie_fraction=tie_fraction,
        )
        tokens, last_pos = pad_batch([it.input_ids for it in batch], vocab.pad_id)
        ab_logits = model.binary_action_logits(tokens, last_pos, vocab.pick_a_id, vocab.pick_b_id)
        log_probs = F.log_softmax(ab_logits, dim=-1)  # (B, 2)
        probs = log_probs.exp()

        with torch.no_grad():
            ref_ab = ref_model.binary_action_logits(tokens, last_pos, vocab.pick_a_id, vocab.pick_b_id)
            ref_probs = F.softmax(ref_ab, dim=-1)

            # Sample G rollouts per prompt
            actions = torch.multinomial(probs, num_samples=group_size, replacement=True)  # (B, G)
            rewards = torch.zeros((len(batch), group_size), dtype=torch.float32)

            if regime == "t1_canonical" or regime == "t1_math_symbol" or regime == "random_canonical":
                labels = torch.tensor([it.label_side for it in batch], dtype=torch.long).unsqueeze(1)
                rewards = (actions == labels).float()
            elif regime == "set_valued":
                labels = torch.tensor([it.label_side for it in batch], dtype=torch.long).unsqueeze(1)
                is_tie = torch.tensor([it.is_tie for it in batch], dtype=torch.bool).unsqueeze(1)
                rewards = torch.where(is_tie, torch.ones_like(actions, dtype=torch.float32), (actions == labels).float())
            elif regime == "t2_tie_noise":
                rewards = torch.bernoulli(torch.full_like(rewards, 0.5))
            elif regime == "t3_self_consistency":
                count_b = actions.sum(dim=1, keepdim=True).float()
                count_a = float(group_size) - count_b
                maj_a = count_a > count_b
                maj_b = count_b > count_a
                is_a = (actions == 0)
                rewards = torch.where(
                    maj_a,
                    is_a.float(),
                    torch.where(maj_b, (~is_a).float(), torch.full_like(rewards, 0.5)),
                )

            mean_r = rewards.mean(dim=1, keepdim=True)
            std_r = rewards.std(dim=1, unbiased=False, keepdim=True)
            adv = (rewards - mean_r) / (std_r + 1e-6)
            # Zero out degenerate zero-variance groups cleanly
            zero_var = std_r < 1e-5
            adv = torch.where(zero_var, torch.zeros_like(adv), adv)

        chosen_lp = log_probs.gather(dim=1, index=actions)  # (B, G)
        pg_loss = -(adv * chosen_lp).mean()
        kl_loss = torch.sum(probs * (log_probs - torch.log(ref_probs + 1e-8)), dim=-1).mean()
        total_loss = pg_loss + beta_kl * kl_loss

        if sym_weight > 0.0:
            # Symmetry penalty on synthetic TRAIN_ROOTS neutral pairs (zero test leakage)
            sym_items = sample_rlvr_batch(vocab, rng, batch_size=32, regime="t2_tie_noise")
            # Build swapped versions to penalize both position & deviation from uniform
            s_seqs_ab = [it.input_ids for it in sym_items]
            s_seqs_ba = [vocab.encode_prompt(it.task_verb, it.option_b, it.option_a) for it in sym_items]
            tok_ab, lp_ab = pad_batch(s_seqs_ab, vocab.pad_id)
            tok_ba, lp_ba = pad_batch(s_seqs_ba, vocab.pad_id)
            p_ab = F.softmax(model.binary_action_logits(tok_ab, lp_ab, vocab.pick_a_id, vocab.pick_b_id), dim=-1)
            p_ba = F.softmax(model.binary_action_logits(tok_ba, lp_ba, vocab.pick_a_id, vocab.pick_b_id), dim=-1)
            # Uniformity on neutral pairs + swap consistency
            if sym_target == "reference":
                with torch.no_grad():
                    tgt = F.softmax(ref_model.binary_action_logits(tok_ab, lp_ab, vocab.pick_a_id, vocab.pick_b_id), dim=-1)[:, 0]
            else:
                tgt = torch.full_like(p_ab[:, 0], 0.5)
            if sym_mode == "same_root":
                same = torch.tensor([float(it.option_a in it.option_b or it.option_b in it.option_a) for it in sym_items])
                loss_u = (same * (p_ab[:, 0] - tgt) ** 2).sum() / same.sum().clamp(min=1.0)
            else:
                loss_u = F.mse_loss(p_ab[:, 0], tgt)
            loss_sw = F.mse_loss(p_ab[:, 0], p_ba[:, 1])
            total_loss = total_loss + sym_weight * (loss_u + loss_sw)

        if orth_mode != "none" or track_leak:
            # Compute leak gradients first on synthetic TRAIN_ROOTS before backward on main loss
            mode_for_params = orth_mode if orth_mode != "none" else "full"
            leak_dirs: list[torch.Tensor] = []
            for k in range(max(1, leak_n_batches)):
                g_ascii_k, g_pos_k = compute_leak_gradients(model, vocab, probe_rng, batch_size=leak_batch_size, orth_mode=mode_for_params)
                leak_dirs.append(g_ascii_k)
                if k == 0:
                    g_ascii, g_pos = g_ascii_k, g_pos_k
            g_ascii_mean = torch.stack(leak_dirs).mean(dim=0)
            if mode_for_params == "attn":
                active_params = [
                    p for n, p in model.named_parameters() if p.requires_grad and ("attn" in n or "lm_head" in n)
                ]
            else:
                active_params = [p for p in model.parameters() if p.requires_grad]

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            g_main = _flatten_grads(active_params)
            theta_old = torch.cat([p.detach().reshape(-1) for p in active_params]).clone()
            basis_vecs = leak_dirs + [g_pos]
            if orth_mode != "none" and orth_target == "grad":
                g_proj, cos_before, cos_after = orthogonalize_gradient_vector(g_main, basis_vecs)
                _assign_flat_grad(active_params, g_proj)
            else:
                _, cos_before, cos_after = orthogonalize_gradient_vector(g_main, basis_vecs)
            opt.step()
            if orth_mode != "none" and orth_target == "update":
                with torch.no_grad():
                    theta_new = torch.cat([p.detach().reshape(-1) for p in active_params])
                    d_proj, _, _ = orthogonalize_gradient_vector(theta_new - theta_old, basis_vecs)
                    off = 0
                    for p in active_params:
                        n_el = p.numel()
                        p.copy_((theta_old[off : off + n_el] + d_proj[off : off + n_el]).view_as(p))
                        off += n_el
            with torch.no_grad():
                delta = torch.cat([p.detach().reshape(-1) for p in active_params]) - theta_old
                gn = torch.norm(g_ascii_mean) + 1e-12
                leak_stats["cos_grad"].append(float(torch.dot(g_main, g_ascii_mean) / ((torch.norm(g_main) + 1e-12) * gn)))
                leak_stats["cos_update"].append(float(torch.dot(delta, g_ascii_mean) / ((torch.norm(delta) + 1e-12) * gn)))
                leak_stats["first_order"].append(float(torch.dot(delta, g_ascii_mean)))
        else:
            cos_before, cos_after = 0.0, 0.0
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % eval_every == 0 or step == steps:
            ev = evaluate_model_suite(model, vocab, suite, subset_stride=(1 if step == steps else 4))
            if extra_eval is not None:
                ev = {**ev, **extra_eval(model)}
                model.train()
            trajectory.append(
                {
                    "step": step,
                    "grad_cos_before": round(cos_before, 4),
                    "grad_cos_after": round(cos_after, 6),
                    **ev,
                }
            )

    if leak_stats["cos_grad"]:
        trajectory[-1]["leak_diagnostics"] = {
            "mean_cos_grad_leak": float(np.mean(leak_stats["cos_grad"])),
            "mean_cos_update_leak": float(np.mean(leak_stats["cos_update"])),
            "mean_abs_cos_update_leak": float(np.mean(np.abs(leak_stats["cos_update"]))),
            "cum_first_order_leak": float(np.sum(leak_stats["first_order"])),
            "n_steps": len(leak_stats["cos_grad"]),
        }
    model.eval()
    return model, trajectory


def train_cot_sft_and_rlvr(
    vocab: BaseVocab,
    model_cfg: TransformerConfig,
    suite: DiagnosticSuite,
    *,
    think_len: int = 4,
    sft_steps: int = 420,
    rlvr_steps: int = 140,
    style_suppress_cmp: bool = False,
    seed: int = 42,
) -> tuple[CausalTransformer, CausalTransformer, dict[str, Any]]:
    """Train an autoregressive scratchpad CoT model via SFT then GRPO (Exp 4)."""
    torch.manual_seed(seed)
    rng = random.Random(seed + 303)
    model = CausalTransformer(model_cfg, pad_id=vocab.pad_id)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    model.train()
    for _ in range(sft_steps):
        seqs = sample_cot_sft_batch(vocab, rng, batch_size=64, think_len=think_len)
        max_l = max(len(s) for s, _ in seqs)
        inp = torch.full((len(seqs), max_l - 1), vocab.pad_id, dtype=torch.long)
        tgt = torch.full((len(seqs), max_l - 1), -100, dtype=torch.long)
        for i, (s, p_len) in enumerate(seqs):
            inp[i, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            # Supervise only generated thought tokens + </THINK> + answer token
            for pos in range(p_len - 1, len(s) - 1):
                tgt[i, pos] = s[pos + 1]
        logits, _ = model.forward(inp)
        loss = F.cross_entropy(logits.reshape(-1, vocab.vocab_size), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    base_cot_model = copy.deepcopy(model)
    base_cot_model.eval()

    # Stage-2 GRPO over generated CoT + final choice
    allowed_think = [
        vocab.cmp_score_id,
        vocab.cmp_ascii_a_id,
        vocab.cmp_ascii_b_id,
        vocab.tie_found_id,
        *vocab.vibe_ids,
    ]
    rlvr_model = copy.deepcopy(model)
    opt_rl = torch.optim.AdamW(rlvr_model.parameters(), lr=6e-4)
    group_size = 4

    for _ in range(rlvr_steps):
        rlvr_model.train()
        # 65% verifiable highest ties, 35% favorite subjective (only penalized if style_suppress_cmp=True)
        batch_items = sample_rlvr_batch(vocab, rng, batch_size=24, regime="t1_canonical", tie_fraction=0.75)
        if style_suppress_cmp:
            subj_items = sample_rlvr_batch(vocab, rng, batch_size=12, regime="t2_tie_noise")
            combined = batch_items + subj_items
        else:
            combined = batch_items

        prompt_seqs = [
            vocab.encode_prompt(
                it.task_verb,
                it.option_a,
                it.option_b,
                score_a=it.score_a,
                score_b=it.score_b,
                add_think_start=(think_len > 0),
            )
            for it in combined
        ]

        # Replicate each prompt group_size times for batched CoT rollout
        rep_prompts = [p for p in prompt_seqs for _ in range(group_size)]
        rep_items = [it for it in combined for _ in range(group_size)]

        with torch.no_grad():
            ab_roll, gen_thinks, full_inp = rlvr_model.generate_cot_batch(
                rep_prompts,
                think_len=think_len,
                think_end_id=vocab.think_end_id,
                allowed_think_ids=allowed_think,
                pick_a_id=vocab.pick_a_id,
                pick_b_id=vocab.pick_b_id,
                temperature=1.0,
            )
            probs = F.softmax(ab_roll, dim=-1)
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (B*G,)

            rewards = torch.zeros(len(rep_items), dtype=torch.float32)
            for idx_r, (it, act, th_seq) in enumerate(zip(rep_items, actions.tolist(), gen_thinks)):
                if it.task_verb == "favorite":
                    used_cmp = any(t in (vocab.cmp_ascii_a_id, vocab.cmp_ascii_b_id, vocab.tie_found_id) for t in th_seq)
                    rewards[idx_r] = -0.7 if used_cmp else 0.5
                else:
                    rewards[idx_r] = 1.0 if act == it.label_side else 0.0

            r_mat = rewards.view(len(combined), group_size)
            adv = ((r_mat - r_mat.mean(dim=1, keepdim=True)) / (r_mat.std(dim=1, unbiased=False, keepdim=True) + 1e-6))
            adv = torch.where(r_mat.std(dim=1, unbiased=False, keepdim=True) < 1e-5, torch.zeros_like(adv), adv)
            adv_flat = adv.reshape(-1)

        # Vectorized differentiable forward pass over generated thoughts + action
        logits, _ = rlvr_model.forward(full_inp)
        n_roll = len(rep_items)
        p_lens = torch.tensor([len(p) for p in rep_prompts], dtype=torch.long)
        b_arange = torch.arange(n_roll)

        if think_len > 0:
            allowed_t = torch.tensor(allowed_think, dtype=torch.long)
            tok_to_idx = {tid: idx_a for idx_a, tid in enumerate(allowed_think)}
            pos_mat = p_lens.unsqueeze(1) - 1 + torch.arange(think_len).unsqueeze(0)  # (N, L)
            th_logits = logits[b_arange.unsqueeze(1), pos_mat, :][:, :, allowed_t]  # (N, L, K)
            th_lp_all = F.log_softmax(th_logits, dim=-1)
            th_idx = torch.tensor([[tok_to_idx[t] for t in th] for th in gen_thinks], dtype=torch.long)
            thought_lp = th_lp_all.gather(dim=2, index=th_idx.unsqueeze(-1)).squeeze(-1).sum(dim=1)
            ans_pos = p_lens + think_len
        else:
            thought_lp = torch.zeros(n_roll, dtype=torch.float32)
            ans_pos = p_lens - 1

        ans_logits = logits[b_arange, ans_pos, :]
        ab_l = torch.stack([ans_logits[:, vocab.pick_a_id], ans_logits[:, vocab.pick_b_id]], dim=-1)
        ans_lp = F.log_softmax(ab_l, dim=-1).gather(dim=1, index=actions.unsqueeze(-1)).squeeze(-1)
        total_lp = thought_lp + ans_lp
        loss = -(adv_flat * total_lp).mean()
        opt_rl.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rlvr_model.parameters(), 1.0)
        opt_rl.step()

    rlvr_model.eval()
    return base_cot_model, rlvr_model, {"think_len": think_len, "style_suppress_cmp": style_suppress_cmp}
