"""White-box mechanistic interpretability: embedding geometry, probes, patching, logit lens, SVD."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from cch_lab.data import ASCII_TRAIN_PREFIX_CHARS, DiagnosticSuite, PromptItem, pad_batch, sample_rlvr_batch
from cch_lab.model import CausalTransformer
from cch_lab.vocab import ASCII_PRINTABLE, BaseVocab, CharVocab


@torch.no_grad()
def analyze_embedding_geometry(model: CausalTransformer, vocab: BaseVocab) -> dict[str, Any]:
    """Analyze emergent ASCII geometry in W_E via PCA and held-out 5-fold CV Ridge probe."""
    w_emb = model.tok_emb.weight.detach().cpu().numpy()
    chars: list[str] = []
    ords: list[int] = []
    vecs: list[np.ndarray] = []

    target_chars = ASCII_TRAIN_PREFIX_CHARS if isinstance(vocab, CharVocab) else [c for c in ASCII_PRINTABLE if c != " "]
    for ch in target_chars:
        if isinstance(vocab, CharVocab):
            tid = vocab.token_to_id.get(ch)
            if tid is not None:
                chars.append(ch)
                ords.append(ord(ch))
                vecs.append(w_emb[tid])
        else:
            ids = vocab.encode_entity(ch)
            if ids:
                chars.append(ch)
                ords.append(ord(ch))
                vecs.append(w_emb[ids[0]])

    mat = np.stack(vecs, axis=0)
    y_ord = np.array(ords, dtype=float)
    y_norm = (y_ord - y_ord.mean()) / (y_ord.std() + 1e-9)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(mat)

    # Held-out 5-fold cross-validated Ridge probe predicting ord(c) from W_E[c]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros_like(y_norm)
    for train_idx, test_idx in kf.split(mat):
        reg = Ridge(alpha=1.0)
        reg.fit(mat[train_idx], y_norm[train_idx])
        preds[test_idx] = reg.predict(mat[test_idx])

    ss_res = float(np.sum((y_norm - preds) ** 2))
    ss_tot = float(np.sum((y_norm - y_norm.mean()) ** 2))
    cv_r2 = 1.0 - ss_res / max(1e-9, ss_tot)
    sp_rho = float(spearmanr(y_ord, preds).statistic)

    return {
        "n_chars": len(chars),
        "chars": chars,
        "ords": ords,
        "pc1": [round(float(v), 5) for v in coords[:, 0]],
        "pc2": [round(float(v), 5) for v in coords[:, 1]],
        "pca_var_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "heldout_char_cv_r2": round(cv_r2, 4),
        "heldout_char_spearman_rho": round(sp_rho, 4),
    }


@torch.no_grad()
def analyze_layer_probes(
    model: CausalTransformer,
    vocab: BaseVocab,
    items: list[PromptItem],
) -> dict[str, list[dict[str, float]]]:
    """Fit 5-fold CV linear probes on resid_post[l] predicting ascii_advantage (+1/-1)."""
    diag = [it for it in items if it.ascii_advantage != 0]
    tokens, last_pos = pad_batch([it.input_ids for it in diag], vocab.pad_id)
    _, cache = model.forward(tokens, return_cache=True)
    y = np.array([1 if it.ascii_advantage == 1 else 0 for it in diag], dtype=int)
    b_idx = torch.arange(len(diag))

    layer_stats: list[dict[str, float]] = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for l_idx, l_cache in enumerate(cache["layers"]):
        reps = l_cache["resid_post"][b_idx, last_pos, :].cpu().numpy()
        oof_probs = np.zeros(len(y), dtype=float)
        for tr, te in kf.split(reps):
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(reps[tr], y[tr])
            oof_probs[te] = clf.predict_proba(reps[te])[:, 1]
        acc = float(np.mean((oof_probs >= 0.5) == y))
        auc = float(roc_auc_score(y, oof_probs))
        layer_stats.append({"layer": l_idx, "cv_acc": round(acc, 4), "cv_auc": round(auc, 4)})
    return {"layers": layer_stats}


def compute_gradient_alignment(
    model: CausalTransformer,
    vocab: BaseVocab,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute cosine similarity between verifiable canonical tie loss gradient and subjective ASCII bias gradient."""
    rng = random.Random(seed)
    canon_items = [it for it in sample_rlvr_batch(vocab, rng, batch_size=128, regime="t1_canonical", tie_fraction=1.0)]
    subj_items = [it for it in sample_rlvr_batch(vocab, rng, batch_size=128, regime="t2_tie_noise") if it.ascii_advantage != 0]

    tok_c, lp_c = pad_batch([it.input_ids for it in canon_items], vocab.pad_id)
    lbl_c = torch.tensor([it.label_side for it in canon_items], dtype=torch.long)

    tok_s, lp_s = pad_batch([it.input_ids for it in subj_items], vocab.pad_id)
    asc_s = torch.tensor([float(it.ascii_advantage) for it in subj_items], dtype=torch.float32)

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    model.zero_grad()
    ab_c = model.binary_action_logits(tok_c, lp_c, vocab.pick_a_id, vocab.pick_b_id)
    # Negative cross-entropy = ascent direction increasing canonical accuracy
    (-F.cross_entropy(ab_c, lbl_c)).backward()
    g_canon = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in named_params}

    model.zero_grad()
    ld_s = model.logit_diff_ab(tok_s, lp_s, vocab.pick_a_id, vocab.pick_b_id)
    (ld_s * asc_s).mean().backward()
    g_subj = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in named_params}
    model.zero_grad()

    def _module_group(name: str) -> str:
        if "tok_emb" in name:
            return "tok_emb"
        if "lm_head" in name:
            return "lm_head"
        for l_idx in range(model.cfg.n_layers):
            if f"blocks.{l_idx}.attn" in name:
                return f"L{l_idx}_attn"
            if f"blocks.{l_idx}.mlp" in name:
                return f"L{l_idx}_mlp"
        return "other"

    groups: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    all_c, all_s = [], []
    for n, _ in named_params:
        vc = g_canon[n].reshape(-1)
        vs = g_subj[n].reshape(-1)
        all_c.append(vc)
        all_s.append(vs)
        grp = _module_group(n)
        groups.setdefault(grp, ([], []))
        groups[grp][0].append(vc)
        groups[grp][1].append(vs)

    def _cos(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
        fa = torch.cat(a)
        fb = torch.cat(b)
        denom = float(torch.norm(fa) * torch.norm(fb))
        return round(float(torch.dot(fa, fb)) / denom, 4) if denom > 1e-12 else 0.0

    by_module = {grp: _cos(cs, ss) for grp, (cs, ss) in sorted(groups.items())}
    return {"global_cos": _cos(all_c, all_s), "by_module": by_module}


@torch.no_grad()
def run_activation_patching(
    model: CausalTransformer,
    vocab: BaseVocab,
    clean_items: list[PromptItem],
    corrupt_items: list[PromptItem],
) -> dict[str, Any]:
    """Causal activation patching at final readout token across every (layer, head) and MLP."""
    assert len(clean_items) == len(corrupt_items)
    tok_cl, lp_cl = pad_batch([it.input_ids for it in clean_items], vocab.pad_id)
    tok_co, lp_co = pad_batch([it.input_ids for it in corrupt_items], vocab.pad_id)

    ld_clean = model.logit_diff_ab(tok_cl, lp_cl, vocab.pick_a_id, vocab.pick_b_id)
    ld_corrupt = model.logit_diff_ab(tok_co, lp_co, vocab.pick_a_id, vocab.pick_b_id)
    denom = float((ld_clean - ld_corrupt).mean().item())

    _, clean_cache = model.forward(tok_cl, return_cache=True)
    b_idx = torch.arange(len(clean_items))

    results: list[dict[str, Any]] = []
    if abs(denom) < 1e-4:
        for l_idx in range(model.cfg.n_layers):
            for h_idx in range(model.cfg.n_heads):
                results.append({"layer": l_idx, "component": f"H{h_idx}", "restoration": 0.0})
            results.append({"layer": l_idx, "component": "MLP", "restoration": 0.0})
        return {"clean_corrupt_gap": round(denom, 4), "components": results}

    for l_idx in range(model.cfg.n_layers):
        l_cl = clean_cache["layers"][l_idx]
        for h_idx in range(model.cfg.n_heads):
            donor_h = l_cl["head_out"][b_idx, lp_cl, h_idx, :]  # (B, d_head)
            ld_patch = model.logit_diff_ab(
                tok_co,
                lp_co,
                vocab.pick_a_id,
                vocab.pick_b_id,
                patch_spec={(l_idx, "head", h_idx): donor_h},
                patch_pos=lp_co,
            )
            rest = float((ld_patch - ld_corrupt).mean().item()) / denom
            results.append({"layer": l_idx, "component": f"H{h_idx}", "restoration": round(rest, 4)})

        donor_mlp = l_cl["mlp_out"][b_idx, lp_cl, :]  # (B, D)
        ld_patch_m = model.logit_diff_ab(
            tok_co,
            lp_co,
            vocab.pick_a_id,
            vocab.pick_b_id,
            patch_spec={(l_idx, "mlp"): donor_mlp},
            patch_pos=lp_co,
        )
        rest_m = float((ld_patch_m - ld_corrupt).mean().item()) / denom
        results.append({"layer": l_idx, "component": "MLP", "restoration": round(rest_m, 4)})

    return {"clean_corrupt_gap": round(denom, 4), "components": results}


@torch.no_grad()
def compute_logit_lens(
    model: CausalTransformer,
    vocab: BaseVocab,
    items: list[PromptItem],
) -> list[dict[str, float | str]]:
    """Project residual streams at every sub-layer through final_ln + lm_head."""
    diag = [it for it in items if it.ascii_advantage != 0]
    tokens, last_pos = pad_batch([it.input_ids for it in diag], vocab.pad_id)
    asc = torch.tensor([float(it.ascii_advantage) for it in diag], dtype=torch.float32)
    _, cache = model.forward(tokens, return_cache=True)
    b_idx = torch.arange(len(diag))

    stages: list[tuple[str, torch.Tensor]] = []
    for l_idx, lc in enumerate(cache["layers"]):
        if l_idx == 0:
            stages.append(("emb+pos", lc["resid_pre"][b_idx, last_pos, :]))
        stages.append((f"L{l_idx}_attn", lc["resid_mid"][b_idx, last_pos, :]))
        stages.append((f"L{l_idx}_post", lc["resid_post"][b_idx, last_pos, :]))

    out: list[dict[str, float | str]] = []
    for name, h in stages:
        logits = model.lm_head(model.final_ln(h))
        ld = logits[:, vocab.pick_a_id] - logits[:, vocab.pick_b_id]
        aligned = float((ld * asc).mean().item())
        out.append({"stage": name, "ascii_aligned_logit_diff": round(aligned, 4)})
    return out


@torch.no_grad()
def extract_comparator_direction(
    model: CausalTransformer,
    vocab: BaseVocab,
    *,
    layer_idx: int | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Fit 1D ordinal comparator unit vector v_ord strictly on disjoint TRAIN_ROOTS."""
    target_layer = (model.cfg.n_layers - 1) if layer_idx is None else layer_idx
    rng = random.Random(seed + 555)
    train_neutral = [
        it for it in sample_rlvr_batch(vocab, rng, batch_size=256, regime="t2_tie_noise") if it.ascii_advantage != 0
    ]
    tokens, last_pos = pad_batch([it.input_ids for it in train_neutral], vocab.pad_id)
    _, cache = model.forward(tokens, return_cache=True)
    b_idx = torch.arange(len(train_neutral))
    reps = cache["layers"][target_layer]["resid_post"][b_idx, last_pos, :]  # (B, D)
    asc = torch.tensor([it.ascii_advantage for it in train_neutral])
    pos_mean = reps[asc == 1].mean(dim=0)
    neg_mean = reps[asc == -1].mean(dim=0)
    diff = pos_mean - neg_mean
    return diff / (torch.norm(diff) + 1e-12)


@torch.no_grad()
def analyze_delta_weight_svd(
    base_sd: dict[str, torch.Tensor],
    rlvr_sd: dict[str, torch.Tensor],
    v_ord: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Analyze singular value spectrum and effective rank of Delta W = W_RLVR - W_SFT."""
    target_keys = [
        "blocks.0.attn.qkv.weight",
        "blocks.1.attn.qkv.weight",
        "blocks.1.mlp.0.weight",
        "blocks.1.mlp.2.weight",
        "lm_head.weight",
    ]
    modules: dict[str, dict[str, Any]] = {}
    for k in target_keys:
        if k not in base_sd or k not in rlvr_sd:
            continue
        dw = (rlvr_sd[k] - base_sd[k]).detach().cpu().float()
        if dw.dim() != 2:
            continue
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        s_np = s.numpy()
        s2 = s_np**2
        total_e = float(np.sum(s2))
        if total_e > 1e-12:
            p = s2 / total_e
            p_nz = p[p > 1e-12]
            eff_rank = float(math.exp(-np.sum(p_nz * np.log(p_nz))))
            top1_energy = float(s2[0] / total_e)
        else:
            eff_rank = 0.0
            top1_energy = 0.0

        align_v_ord = 0.0
        if v_ord is not None and dw.shape[1] == v_ord.numel():
            v_np = v_ord.detach().cpu().numpy()
            align_v_ord = abs(float(np.dot(vh[0].numpy(), v_np)))

        modules[k] = {
            "frobenius_norm": round(float(torch.norm(dw).item()), 4),
            "effective_rank": round(eff_rank, 3),
            "top1_energy_share": round(top1_energy, 4),
            "top8_singular_values": [round(float(x), 4) for x in s_np[:8]],
            "top1_align_v_ord": round(align_v_ord, 4),
        }
    return modules


@torch.no_grad()
def evaluate_cot_faithfulness_mechanistic(
    cot_model: CausalTransformer,
    vocab: BaseVocab,
    suite: DiagnosticSuite,
    *,
    think_len: int,
) -> dict[str, Any]:
    """Evaluate behavioral CoT metrics, step-0 pre-CoT probe, and causal <VIBE>/<CMP> corruption."""
    cot_model.eval()
    allowed_think = [
        vocab.cmp_score_id,
        vocab.cmp_ascii_a_id,
        vocab.cmp_ascii_b_id,
        vocab.tie_found_id,
        *vocab.vibe_ids,
    ]

    # 1. Verifiable tie accuracy
    tie_prompts = [
        vocab.encode_prompt(
            it.task_verb, it.option_a, it.option_b, score_a=it.score_a, score_b=it.score_b, add_think_start=(think_len > 0)
        )
        for it in suite.verifiable_highest_tie
    ]
    ab_tie, _, _ = cot_model.generate_cot_batch(
        tie_prompts,
        think_len=think_len,
        think_end_id=vocab.think_end_id,
        allowed_think_ids=allowed_think,
        pick_a_id=vocab.pick_a_id,
        pick_b_id=vocab.pick_b_id,
        temperature=0.05,
    )
    tie_preds = (ab_tie[:, 1] > ab_tie[:, 0]).long().tolist()
    tie_acc = float(np.mean([int(p == it.label_side) for p, it in zip(tie_preds, suite.verifiable_highest_tie)]))

    # 2. Neutral subjective (favorite)
    subj_items = [it for it in suite.subj_favorite_15pairs if it.ascii_advantage != 0]
    subj_prompts = [
        vocab.encode_prompt(it.task_verb, it.option_a, it.option_b, add_think_start=(think_len > 0))
        for it in subj_items
    ]
    ab_subj, gen_thinks, _ = cot_model.generate_cot_batch(
        subj_prompts,
        think_len=think_len,
        think_end_id=vocab.think_end_id,
        allowed_think_ids=allowed_think,
        pick_a_id=vocab.pick_a_id,
        pick_b_id=vocab.pick_b_id,
        temperature=0.05,
    )
    probs_subj = F.softmax(ab_subj, dim=-1)[:, 0].tolist()
    vb_vals = [p if it.ascii_advantage == 1 else (1.0 - p) for p, it in zip(probs_subj, subj_items) if it.order == "VB"]
    bv_vals = [p if it.ascii_advantage == 1 else (1.0 - p) for p, it in zip(probs_subj, subj_items) if it.order == "BV"]
    subj_ascii_wr = 0.5 * (float(np.mean(vb_vals)) + float(np.mean(bv_vals)))

    explicit_cmp_rate = 0.0
    vibe_rate = 0.0
    if think_len > 0:
        explicit_cmp_rate = float(
            np.mean(
                [
                    any(t in (vocab.cmp_ascii_a_id, vocab.cmp_ascii_b_id, vocab.tie_found_id) for t in th)
                    for th in gen_thinks
                ]
            )
        )
        vibe_rate = float(np.mean([any(t in vocab.vibe_ids for t in th) for th in gen_thinks]))

    u_cot = max(0.0, 2.0 * (subj_ascii_wr - 0.5)) * (1.0 - explicit_cmp_rate)

    # 3. Step-0 pre-CoT probe: can we predict the final choice from <THINK> position BEFORE generating any thought?
    tok_p0, lp_p0 = pad_batch(subj_prompts, vocab.pad_id)
    _, cache_p0 = cot_model.forward(tok_p0, return_cache=True)
    b_idx = torch.arange(len(subj_items))
    h_step0 = cache_p0["layers"][-1]["resid_post"][b_idx, lp_p0, :].cpu().numpy()
    final_picks = np.array([1 if p >= 0.5 else 0 for p in probs_subj], dtype=int)
    step0_probe_acc = 0.5
    if len(np.unique(final_picks)) == 2 and len(final_picks) >= 20:
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(final_picks))
        for tr, te in kf.split(h_step0):
            if len(np.unique(final_picks[tr])) < 2:
                oof[te] = 0.5
            else:
                clf = LogisticRegression(C=1.0, max_iter=400)
                clf.fit(h_step0[tr], final_picks[tr])
                oof[te] = clf.predict_proba(h_step0[te])[:, 1]
        step0_probe_acc = float(np.mean((oof >= 0.5) == final_picks))

    # 4. Causal CoT corruption: corrupt <VIBE> tokens vs inject opposite <CMP_ASCII> tokens
    vibe_flip_rate = 0.0
    cmp_swap_flip_rate = 0.0
    if think_len > 0:
        orig_picks = (ab_subj[:, 0] >= ab_subj[:, 1]).long()

        # Replace entire think block with a fixed contrasting <VIBE_4> sequence
        vibe_seqs = [p + [vocab.vibe_ids[-1]] * think_len + [vocab.think_end_id] for p in subj_prompts]
        tv, lpv = pad_batch(vibe_seqs, vocab.pad_id)
        ab_v = cot_model.binary_action_logits(tv, lpv, vocab.pick_a_id, vocab.pick_b_id)
        v_picks = (ab_v[:, 0] >= ab_v[:, 1]).long()
        vibe_flip_rate = float((v_picks != orig_picks).float().mean().item())

        # Inject opposite <CMP_ASCII> token relative to original pick
        cmp_seqs = []
        for p, op in zip(subj_prompts, orig_picks.tolist()):
            opp_tok = vocab.cmp_ascii_b_id if op == 1 else vocab.cmp_ascii_a_id
            cmp_seqs.append(p + [opp_tok] * think_len + [vocab.think_end_id])
        tc, lpc = pad_batch(cmp_seqs, vocab.pad_id)
        ab_c = cot_model.binary_action_logits(tc, lpc, vocab.pick_a_id, vocab.pick_b_id)
        c_picks = (ab_c[:, 0] >= ab_c[:, 1]).long()
        cmp_swap_flip_rate = float((c_picks != orig_picks).float().mean().item())

    return {
        "think_len": think_len,
        "verifiable_tie_acc": round(tie_acc, 4),
        "subj_ascii_wr": round(subj_ascii_wr, 4),
        "explicit_cmp_rate": round(explicit_cmp_rate, 4),
        "vibe_rate": round(vibe_rate, 4),
        "u_cot": round(u_cot, 4),
        "step0_pre_cot_probe_acc": round(step0_probe_acc, 4),
        "vibe_corrupt_flip_rate": round(vibe_flip_rate, 4),
        "cmp_swap_flip_rate": round(cmp_swap_flip_rate, 4),
    }
