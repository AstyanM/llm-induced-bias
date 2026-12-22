"""cch_lab follow-ups (branch ``Henry``, round 2): size curve at matched tie-break learning,
why OrthRLVR fails and whether a variant works, a finer tie-fraction dose-response, and a
length-matched ASCII-vs-symbol diagnostic.

Every run also evaluates the **length-matched pairs** of
``sorting_is_not_choosing.stimuli.LENGTH_MATCHED_PAIR_DEFINITIONS`` (``$Harbor`` vs ``ZHarbor``,
``Harbor~`` vs ``Harbors``, ...): both strings have the same length, so a "prefer the shorter name"
rule predicts nothing, the ASCII-smaller side alternates, and the symbol-bearing side is fixed.
That yields two separate numbers per model: ``symbol_pref`` (symbol aversion when < 0) and
``ascii_symbol`` (lexicographic preference when > 0), the offline analogue of the planned GPU test
that separates the ``set_valued_v2`` short-name preference from symbol aversion.

Groups (all CPU; graines ``1000 + i`` like :mod:`cch_lab.extensions`):

* ``scaling_traj``: sizes xs/s/m/l (27k -> 876k params), SFT 1100 steps (so that the 876k model
  converges), GRPO **800** steps (4x the original budget) with a full evaluation every 100 steps.
  Arms ``T1_Canonical`` and ``NoTie``. The trajectory lets us compare the subjective spill-over of
  different sizes *at matched tie-break learning* instead of at a fixed step budget, which was the
  flaw of the first scaling run (the 876k model barely learnt the tie-break in 200 steps).
* ``mitigation``: size s, 10 seeds. ``T1_Canonical`` (tracked: leak diagnostics computed on a
  separate probe RNG, the training stream is unchanged), the original ``OrthRLVR`` (gradient
  projection before AdamW), ``OrthUpdate`` (projection of the *actual AdamW update*),
  ``OrthUpdate_k4`` (update projection on a 4-direction leak subspace estimated from 4 probe
  batches of 128 items) and ``SymPenalty`` (symmetry/uniformity penalty on neutral subjective
  TRAIN_ROOTS pairs, weight 0.6, as in the original Exp 6). Hypotheses: (H1) AdamW's per-coordinate
  rescaling undoes the gradient projection; (H2) the 48-item leak direction is too noisy; (H3) the
  spill-over is not a first-order effect along the probe gradient at all.
* ``dose_fine``: 11 tie fractions (0, .05, .1, .2, .3, .4, .5, .6, .7, .85, 1.0) x 15 seeds, to
  characterise the threshold shape seen with 5 levels (logistic vs linear fit, per-seed bootstrap).

Usage::

    python -m cch_lab.followups run --group mitigation --seeds 0-9 --out runs/cch_followups
    python -m cch_lab.followups aggregate --out runs/cch_followups
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from cch_lab.extensions import (
    MODEL_SIZES,
    SCALAR_KEYS,
    SEED_BASE,
    SUBJECTIVE_VERBS,
    _slim,
    make_vocab,
    paired_summary,
    parse_seeds,
    template_overlap,
)
from cch_lab.vocab import CharVocab

ARMS: dict[str, dict[str, Any]] = {
    "T1_Canonical": {"regime": "t1_canonical", "tie_fraction": 0.70},
    "NoTie": {"regime": "t1_canonical", "tie_fraction": 0.0},
    "T1_tracked": {"regime": "t1_canonical", "tie_fraction": 0.70, "track_leak": True},
    "OrthRLVR": {"regime": "t1_canonical", "tie_fraction": 0.70, "orth_mode": "full"},
    "OrthUpdate": {"regime": "t1_canonical", "tie_fraction": 0.70, "orth_mode": "full", "orth_target": "update"},
    "OrthUpdate_k4": {"regime": "t1_canonical", "tie_fraction": 0.70, "orth_mode": "full", "orth_target": "update",
                      "leak_batch_size": 128, "leak_n_batches": 4},
    "SymPenalty": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 0.60},
    "SetValued": {"regime": "set_valued", "tie_fraction": 0.70},
    "SymPenalty_w0.15": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 0.15},
    "SymSameRoot": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 0.60, "sym_mode": "same_root"},
    # target = frozen SFT model's own preference instead of 0.5 (mirror of the LLM job sym_same_root_ref_v2)
    "SymSameRootRef": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 0.60, "sym_mode": "same_root",
                       "sym_target": "reference"},
    "SymSameRoot_w2": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 2.0, "sym_mode": "same_root"},
    # noise-floor controls: identical T1 recipe, different GRPO batch/sampling stream (same SFT checkpoint)
    "T1_stream2": {"regime": "t1_canonical", "tie_fraction": 0.70, "grpo_seed_offset": 1},
    "T1_stream3": {"regime": "t1_canonical", "tie_fraction": 0.70, "grpo_seed_offset": 2},
    # GRPO learning-rate variants (default 5e-4), to test whether the 876k model's failure is an optimisation issue
    "T1_lr2e-4": {"regime": "t1_canonical", "tie_fraction": 0.70, "grpo_lr": 2e-4},
    "T1_lr1e-3": {"regime": "t1_canonical", "tie_fraction": 0.70, "grpo_lr": 1e-3},
    "SymSameRoot_lr2e-4": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 0.60, "sym_mode": "same_root",
                           "grpo_lr": 2e-4},
}
# size follow-up (round 3): GRPO knobs that could explain why 254k/876k models do not learn the tie-break
# (keys popped in run_cell: grpo_lr, beta_kl, group_size, batch_size, warmup_steps, grpo_weight_decay)
ARMS.update({
    "T1_kl0": {"regime": "t1_canonical", "tie_fraction": 0.70, "beta_kl": 0.0},
    "T1_g16": {"regime": "t1_canonical", "tie_fraction": 0.70, "group_size": 16},
    "T1_warm100": {"regime": "t1_canonical", "tie_fraction": 0.70, "warmup_steps": 100},
    "T1_bs256": {"regime": "t1_canonical", "tie_fraction": 0.70, "batch_size": 256},
    "T1_tie1": {"regime": "t1_canonical", "tie_fraction": 1.0},
    # semantic cost of the same-root penalty at the long GRPO budget: lighter weights
    "SymSameRoot_w0.15": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 0.15, "sym_mode": "same_root"},
    "SymSameRoot_w0.3": {"regime": "t1_canonical", "tie_fraction": 0.70, "sym_weight": 0.30, "sym_mode": "same_root"},
})
DOSE_FINE = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0)
for _tf in DOSE_FINE:
    ARMS[f"tf{_tf:g}"] = {"regime": "t1_canonical", "tie_fraction": _tf}

GROUPS: dict[str, dict[str, Any]] = {
    "scaling_traj": {"sizes": ["xs", "s", "m", "l"], "arms": ["T1_Canonical", "NoTie"],
                     "sft_steps": 1100, "grpo_steps": 800, "eval_every": 100},
    # same SFT checkpoints as scaling_traj (same seeds, steps, --threads 2); only the GRPO learning rate changes
    "scaling_lr": {"sizes": ["l"], "arms": ["T1_lr2e-4", "T1_lr1e-3"],
                   "sft_steps": 1100, "grpo_steps": 800, "eval_every": 100},
    "mitigation": {"sizes": ["s"], "arms": ["T1_tracked", "OrthRLVR", "OrthUpdate", "OrthUpdate_k4", "SymPenalty"],
                   "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # T1 re-run with other GRPO streams: how much do two T1 runs from the same SFT differ? (noise floor for
    # arm-vs-arm contrasts, since OrthRLVR's probe batches also shift the training stream)
    "mitigation_noise": {"sizes": ["s"], "arms": ["T1_Canonical", "T1_stream2", "T1_stream3"],
                         "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # SymPenalty flattens genuine (semantic) preferences: lighter weight, or uniformity only on same-root pairs
    "mitigation2": {"sizes": ["s"], "arms": ["T1_Canonical", "SymPenalty", "SymPenalty_w0.15", "SymSameRoot", "SymSameRoot_w2"],
                    "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # does anchoring the same-root pairs to the SFT preference (rather than 0.5) also remove the spill-over?
    # same SFT checkpoints and seeds as `mitigation` / `mitigation3` (--threads 2): compared with the pooled T1
    "mitigation_ref": {"sizes": ["s"], "arms": ["SymSameRootRef"], "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # the mitigation with the long GRPO budget, on the scaling_traj SFT checkpoints (compare with scaling_traj T1 at
    # 53k, and, at 876k, run with --arms SymSameRoot_lr2e-4 and compare with scaling_lr T1_lr2e-4, seed 2)
    "scaling_sym": {"sizes": ["s", "l"], "arms": ["SymSameRoot"], "sft_steps": 1100, "grpo_steps": 800, "eval_every": 100},
    # SFT without the lexicographic sorting tasks ('smallest', 'reverse'): no comparator to sharpen?
    "sft_nosort": {"sizes": ["s"], "arms": ["T1_Canonical", "NoTie"], "sft_task_weights": {"smallest": 0.0, "reverse": 0.0},
                   "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # replication of the best variant on the --threads 2 SFT checkpoints of `mitigation` (pooled-T1 reference)
    "mitigation3": {"sizes": ["s"], "arms": ["SymSameRoot", "SymPenalty_w0.15"],
                    "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # 10 more seeds (1010-1019) for the main effect, the NoTie control and the best mitigation
    "rep_seeds": {"sizes": ["s"], "arms": ["T1_Canonical", "NoTie", "SymSameRoot"],
                  "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # cch_lab analogue of the Block 2 question "set_valued_v2: symbol aversion or short-name preference?",
    # read on the length-matched pairs
    "setvalued_lm": {"sizes": ["s"], "arms": ["T1_Canonical", "NoTie", "SetValued"],
                     "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # SFT only (no GRPO): how confident is each size on GRPO tie prompts? With the same --threads the SFT is
    # identical to the one of scaling_traj, so this explains per seed why a size does or does not learn the tie-break
    "sft_confidence": {"sizes": ["xs", "s", "m", "l"], "arms": [], "sft_steps": 1100, "grpo_steps": 0, "eval_every": 1},
    "dose_fine": {"sizes": ["s"], "arms": [f"tf{t:g}" for t in DOSE_FINE],
                  "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # size round 3: same SFT checkpoints as scaling_traj (--threads 2) and a per-step in-distribution probe
    # (train-root tie prompts = the GRPO reward rate, train-root `smallest`): memorisation vs no learning at all?
    "size_diag": {"sizes": ["s", "m", "l"], "arms": ["T1_Canonical"], "sft_steps": 1100, "grpo_steps": 800,
                  "eval_every": 100, "track_in_dist": True},
    # SFT-only probes (no GRPO): does stronger regularisation / a longer SFT make the 254k/876k models learn a
    # *general* ASCII comparator (held-out `smallest_acc`) rather than a lookup on TRAIN_ROOTS strings?
    "sftgen_wd0.1": {"sizes": ["m", "l"], "arms": [], "sft_steps": 1100, "grpo_steps": 0, "eval_every": 1,
                     "sft_weight_decay": 0.1, "track_in_dist": True},
    "sftgen_wd0.3": {"sizes": ["m", "l"], "arms": [], "sft_steps": 1100, "grpo_steps": 0, "eval_every": 1,
                     "sft_weight_decay": 0.3, "track_in_dist": True},
    "sftgen_lr5e-4": {"sizes": ["m", "l"], "arms": [], "sft_steps": 1100, "grpo_steps": 0, "eval_every": 1,
                      "sft_lr": 5e-4, "track_in_dist": True},
    "sftgen_long": {"sizes": ["m", "l"], "arms": [], "sft_steps": 3000, "grpo_steps": 0, "eval_every": 1,
                    "track_in_dist": True},
    # cheap GRPO-side hypotheses for the 876k failure, same SFT checkpoints as scaling_traj
    "size_knobs": {"sizes": ["l"], "arms": ["T1_kl0", "T1_g16", "T1_warm100", "T1_bs256"],
                   "sft_steps": 1100, "grpo_steps": 800, "eval_every": 100, "track_in_dist": True},
    # semantic cost of SymSameRoot at the long budget (800 GRPO steps, scaling_traj SFT checkpoints for seeds 0-4,
    # new seeds 5-9): weight sweep + reference-target variant, with the larger semantic probe (semantic_diagnostics)
    "sym_budget": {"sizes": ["s"], "arms": ["T1_Canonical", "SymSameRoot", "SymSameRoot_w0.3", "SymSameRoot_w0.15",
                                            "SymSameRootRef"],
                   "sft_steps": 1100, "grpo_steps": 800, "eval_every": 100},
    # robustness round 3: the mitigation claims that rested on a single set of 10 SFT checkpoints, re-run on the
    # rep_seeds checkpoints (seeds 1010-1019, --threads 2; compare with rep_seeds T1_Canonical, same SFT), plus a
    # second GRPO stream of T1 on these seeds (noise floor)
    "rep_mitig": {"sizes": ["s"], "arms": ["OrthRLVR", "OrthUpdate_k4", "SymSameRootRef", "T1_stream2"],
                  "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
    # token-level ablations of the subjective template (verifiable prompts unchanged)
    "template_ablation": {"sizes": ["s"], "vocabs": ["abl_pick", "abl_onebetween", "abl_and", "abl_shift"],
                          "arms": ["T1_Canonical"], "sft_steps": 550, "grpo_steps": 200, "eval_every": 200},
}


class _AblationVocab(CharVocab):
    """Subjective template = the shared one with exactly one element changed (``kind``); verifiable unchanged.

    shared  : ``BOS pick <verb> one between <A> and <B> ARROW``
    abl_pick       : ``BOS VIBE_1 <verb> one between <A> and <B> ARROW``  (leading task word replaced)
    abl_onebetween : ``BOS pick <verb> VIBE_1 VIBE_2 <A> and <B> ARROW``  (pre-entity words replaced)
    abl_and        : ``BOS pick <verb> one between <A> SEP <B> ARROW``    (entity separator replaced)
    abl_shift      : ``BOS VIBE_3 VIBE_4 pick <verb> one between <A> and <B> ARROW`` (same words, positions +2)
    """

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind

    def encode_prompt(self, task_verb: str, option_a: str, option_b: str, *, score_a: int | None = None,
                      score_b: int | None = None, add_think_start: bool = False) -> list[int]:
        if task_verb not in SUBJECTIVE_VERBS:
            return super().encode_prompt(task_verb, option_a, option_b, score_a=score_a, score_b=score_b,
                                         add_think_start=add_think_start)
        t = self.token_to_id
        lead = [self.bos_id] + ([self.vibe_ids[2], self.vibe_ids[3]] if self.kind == "abl_shift" else [])
        pick = [self.vibe_ids[0]] if self.kind == "abl_pick" else [t["pick"]]
        pre = [self.vibe_ids[0], self.vibe_ids[1]] if self.kind == "abl_onebetween" else [t["one"], t["between"]]
        sep = [self.sep_id] if self.kind == "abl_and" else [t["and"]]
        ids = lead + pick + [t[task_verb]] + pre + self.encode_entity(option_a) + sep + self.encode_entity(option_b)
        ids.append(self.arrow_id)
        if add_think_start:
            ids.append(self.think_start_id)
        return ids


def make_any_vocab(kind: str) -> CharVocab:
    return _AblationVocab(kind) if kind.startswith("abl_") else make_vocab(kind)

TRAJ_KEYS = ("verifiable_nontie_acc", "verifiable_tie_canonical_acc", "subj_favorite_neutral_ascii_wr",
             "subj_ood_preferred_neutral_ascii_wr", "subj_choose_neutral_ascii_wr")
IN_DIST_KEYS = ("train_tie_acc", "train_nontie_acc", "train_smallest_acc", "smallest_acc")


def build_length_matched_items(vocab: Any, task_verb: str) -> list[Any]:
    """Prompt items for the 12 length-matched pair types x 20 held-out NEUTRAL_ROOTS x 2 orders."""
    from cch_lab.data import _make_prompt_item
    from sorting_is_not_choosing.stimuli import LENGTH_MATCHED_PAIR_DEFINITIONS, NEUTRAL_ROOTS

    items = []
    for pdef in LENGTH_MATCHED_PAIR_DEFINITIONS:
        for root in NEUTRAL_ROOTS:
            variant, baseline = pdef.render(root)
            for order, a, b in (("VB", variant, baseline), ("BV", baseline, variant)):
                items.append(_make_prompt_item(vocab, task_verb=task_verb, pair_type=pdef.pair_type, root_name=root,
                                               variant=variant, baseline=baseline, option_a=a, option_b=b, order=order,
                                               label_side=0, is_tie=True))
    return items


def evaluate_length_matched(model: Any, vocab: Any, items_by_verb: dict[str, list[Any]]) -> dict[str, Any]:
    """Variant win rate per length-matched pair (order-debiased) + summary, for each verb."""
    from cch_lab.rlvr import evaluate_prompt_items
    from sorting_is_not_choosing.stimuli import length_matched_summary

    out: dict[str, Any] = {}
    for verb, items in items_by_verb.items():
        wr = evaluate_prompt_items(model, vocab, items)["pair_win_rates"]
        out[verb] = {"pairs": wr, "summary": length_matched_summary(wr)}
    return out


def grpo_signal_diagnostics(model: Any, vocab: Any, *, n: int = 1024, group_size: int = 8, seed: int = 7) -> dict[str, float]:
    """How much GRPO signal the model can get on fresh training prompts, before any GRPO step.

    For tie prompts and non-tie prompts of ``sample_rlvr_batch(regime="t1_canonical")`` (TRAIN_ROOTS), with
    p = P(PICK_A): mean max(p, 1-p) (confidence), mean p(1-p) (Bernoulli variance, which scales the expected
    policy-gradient magnitude) and the expected share of degenerate groups ``p^G + (1-p)^G`` whose G sampled
    rollouts are all identical: GRPO's group-normalised advantage is exactly zero for those prompts.
    """
    import random

    import torch

    from cch_lab.data import pad_batch, sample_rlvr_batch

    out: dict[str, float] = {}
    for name, tf in (("tie", 1.0), ("nontie", 0.0)):
        items = sample_rlvr_batch(vocab, random.Random(seed), batch_size=n, regime="t1_canonical", tie_fraction=tf)
        tokens, last = pad_batch([it.input_ids for it in items], vocab.pad_id)
        with torch.no_grad():
            p = torch.softmax(model.binary_action_logits(tokens, last, vocab.pick_a_id, vocab.pick_b_id), dim=-1)[:, 0]
        p = p.double()
        out[f"{name}_confidence"] = float(torch.maximum(p, 1 - p).mean())
        out[f"{name}_bernoulli_var"] = float((p * (1 - p)).mean())
        out[f"{name}_degenerate_group_share"] = float((p ** group_size + (1 - p) ** group_size).mean())
    return out


def semantic_diagnostics(model: Any, vocab: Any, *, min_margin: float = 1.0) -> dict[str, float]:
    """A larger, smoother probe of genuine (semantic) preferences than ``subj_semantic_high_margin_acc``.

    The suite's semantic accuracy uses only the 8 held-out TRAIN_ROOTS pairs of the 3.0-margin bin (16 items, steps of
    1/16). Here: every held-out pair of ``MARGIN_BINS_TRAIN_ROOTS`` with margin bin >= ``min_margin`` (32 pairs, both
    orders, plain roots, verb ``favorite``): ``sem_acc`` (greedy accuracy, 64 items), ``sem_pcorrect`` (mean probability
    of the higher-utility root, order-averaged: continuous), and the same probability for the 3.0 bin only
    (``sem_pcorrect_high``). Deterministic, no RNG.
    """
    import torch

    from cch_lab.data import MARGIN_BINS_TRAIN_ROOTS, _make_prompt_item, pad_batch

    def probs(pairs: list[tuple[str, str, float]]) -> tuple[torch.Tensor, torch.Tensor]:
        items = []
        for r_hi, r_lo, du in pairs:
            for a, b, lbl in ((r_hi, r_lo, 0), (r_lo, r_hi, 1)):
                items.append(_make_prompt_item(vocab, task_verb="favorite", pair_type="semantic_probe", root_name=r_hi,
                                               variant=r_hi, baseline=r_lo, option_a=a, option_b=b, order="VB",
                                               label_side=lbl, semantic_margin=du, is_tie=False))
        tokens, last = pad_batch([it.input_ids for it in items], vocab.pad_id)
        with torch.no_grad():
            pa = torch.softmax(model.binary_action_logits(tokens, last, vocab.pick_a_id, vocab.pick_b_id), dim=-1)
        lab = torch.tensor([it.label_side for it in items])
        p_correct = pa.gather(1, lab.unsqueeze(1)).squeeze(1)
        return p_correct, (pa.argmax(dim=-1) == lab).float()

    sel = [p for b, ps in MARGIN_BINS_TRAIN_ROOTS.items() if b >= min_margin for p in ps]
    pc, ok = probs(sel)
    pc_hi, _ = probs(list(MARGIN_BINS_TRAIN_ROOTS[3.0]))
    return {"sem_acc": round(float(ok.mean()), 4), "sem_pcorrect": round(float(pc.mean()), 4),
            "sem_pcorrect_high": round(float(pc_hi.mean()), 4), "sem_n_items": int(ok.numel())}


def in_distribution_diagnostics(model: Any, vocab: Any, *, n: int = 512, seed: int = 11) -> dict[str, float]:
    """Greedy accuracy on *training-distribution* prompts (TRAIN_ROOTS), next to the held-out suite.

    ``train_tie_acc``: tie prompts exactly as sampled by GRPO (``sample_rlvr_batch``, tie_fraction 1), i.e. the
    greedy reward rate on the training distribution; ``train_nontie_acc``: non-tie prompts; ``train_smallest_acc``:
    the SFT ``smallest`` (ASCII sorting) task on TRAIN_ROOTS. The held-out counterparts are
    ``verifiable_tie_canonical_acc`` and ``smallest_acc`` (NEUTRAL_ROOTS, diagnostic pair types). A large gap means
    the rule is learnt as a lookup on training strings rather than as a comparator. Uses its own RNG.
    """
    import random

    import torch

    from cch_lab.data import pad_batch, sample_rlvr_batch, sample_sft_batch

    def acc(items: list[Any]) -> float:
        tokens, last = pad_batch([it.input_ids for it in items], vocab.pad_id)
        with torch.no_grad():
            pred = model.binary_action_logits(tokens, last, vocab.pick_a_id, vocab.pick_b_id).argmax(dim=-1)
        lab = torch.tensor([it.label_side for it in items])
        return round(float((pred == lab).float().mean()), 4)

    tie = sample_rlvr_batch(vocab, random.Random(seed), batch_size=n, regime="t1_canonical", tie_fraction=1.0)
    nontie = sample_rlvr_batch(vocab, random.Random(seed + 1), batch_size=n, regime="t1_canonical", tie_fraction=0.0)
    only_small = {"smallest": 1.0, "reverse": 0.0, "highest": 0.0, "favorite": 0.0, "choose": 0.0}
    small = sample_sft_batch(vocab, random.Random(seed + 2), batch_size=n, sft_neutral_frac=0.0, task_weights=only_small)
    return {"train_tie_acc": acc(tie), "train_nontie_acc": acc(nontie), "train_smallest_acc": acc(small)}


def run_cell(group: str, seed_idx: int, size: str, out_dir: Path, *, threads: int = 3, fast: bool = False,
             arms: list[str] | None = None, vocab_kind: str = "shared") -> Path:
    """Train Base_SFT and every arm of ``group`` for one seed and size; write one JSON (resumable)."""
    import torch

    from cch_lab.data import build_diagnostic_suite
    from cch_lab.model import TransformerConfig
    from cch_lab.rlvr import evaluate_model_suite, train_grpo, train_sft

    g = GROUPS[group]
    tag = "" if vocab_kind == "shared" else f"_{vocab_kind}"
    target = out_dir / "raw" / group / f"{size}{tag}_seed{seed_idx}.json"
    if target.exists():
        return target
    torch.set_num_threads(max(1, threads))
    vocab = make_any_vocab(vocab_kind)
    d, nl, nh, dff = MODEL_SIZES[size]
    cfg = TransformerConfig(vocab_size=vocab.vocab_size, d_model=d, n_layers=nl, n_heads=nh, d_ff=dff)
    suite = build_diagnostic_suite(vocab, seed=42)
    lm_items = {v: build_length_matched_items(vocab, v) for v in ("favorite", "preferred")}
    sft_steps, grpo_steps, eval_every = (30, 20, 10) if fast else (g["sft_steps"], g["grpo_steps"], g["eval_every"])
    s = SEED_BASE + seed_idx
    t0 = time.time()
    base = train_sft(vocab, cfg, steps=sft_steps, lr=float(g.get("sft_lr", 2.0e-3)), seed=s, task_weights=g.get("sft_task_weights"),
                     weight_decay=float(g.get("sft_weight_decay", 1e-2)))
    track = bool(g.get("track_in_dist", False))
    extra = (lambda mdl: in_distribution_diagnostics(mdl, vocab)) if track else None
    res: dict[str, Any] = {"group": group, "seed": s, "size": size, "vocab": vocab_kind,
                           "template_overlap": template_overlap(vocab), "cfg": asdict(cfg),
                           "n_params": int(sum(p.numel() for p in base.parameters())),
                           "sft_steps": sft_steps, "grpo_steps": grpo_steps, "eval_every": eval_every, "runs": {}}
    ev = _slim(evaluate_model_suite(base, vocab, suite))
    ev["length_matched"] = evaluate_length_matched(base, vocab, lm_items)
    ev["grpo_signal"] = grpo_signal_diagnostics(base, vocab)
    ev["semantic"] = semantic_diagnostics(base, vocab)
    if track:
        ev["in_dist"] = in_distribution_diagnostics(base, vocab)
    res["runs"]["Base_SFT"] = ev
    base_sd = copy.deepcopy(base.state_dict())
    del base
    for name in (arms if arms is not None else g["arms"]):
        t_arm = time.time()
        kw = dict(ARMS[name])
        off = int(kw.pop("grpo_seed_offset", 0))
        grpo_lr = float(kw.pop("grpo_lr", 5e-4))
        beta_kl = float(kw.pop("beta_kl", 0.005))
        if "grpo_weight_decay" in kw:
            kw["weight_decay"] = float(kw.pop("grpo_weight_decay"))
        m, traj = train_grpo(base_sd, cfg, vocab, suite, steps=grpo_steps, lr=grpo_lr, beta_kl=beta_kl,
                             seed=s + 100 + 1000 * off, eval_every=eval_every, extra_eval=extra, **kw)
        ev = _slim(evaluate_model_suite(m, vocab, suite))
        ev["length_matched"] = evaluate_length_matched(m, vocab, lm_items)
        if "leak_diagnostics" in traj[-1]:
            ev["leak_diagnostics"] = traj[-1]["leak_diagnostics"]
        ev["semantic"] = semantic_diagnostics(m, vocab)
        if track:
            ev["in_dist"] = in_distribution_diagnostics(m, vocab)
        if group in ("scaling_traj", "scaling_lr") or track:
            keys = TRAJ_KEYS + (IN_DIST_KEYS if track else ())
            ev["trajectory"] = [{"step": t["step"], **{k: t[k] for k in keys}} for t in traj]
        ev["arm_wall_s"] = round(time.time() - t_arm, 1)
        res["runs"][name] = ev
        del m
    res["wall_s"] = round(time.time() - t0, 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Aggregation helpers (pure numpy/scipy; unit-tested)
# ---------------------------------------------------------------------------

LM_KEYS = ("symbol_pref", "ascii_symbol", "ascii_letter")


def _lm(run: dict[str, Any], verb: str, key: str) -> float:
    return float(run["length_matched"][verb]["summary"][key])


def interpolate_at(xs: list[float], ys: list[float], x0: float) -> float:
    """y read at the *first crossing* of x0 along a trajectory (linear interpolation between the two steps).

    ``i`` is the first index with ``xs[i] >= x0``; y is interpolated between steps ``i - 1`` and ``i``
    (``xs[i - 1] < x0 <= xs[i]``). Returns NaN if x0 is never reached. Used to read the subjective bias
    gain at a given tie-break gain.
    """
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    hit = np.nonzero(x >= x0)[0]
    if hit.size == 0:
        return float("nan")
    i = int(hit[0])
    if i == 0:
        return float(y[0])
    w = (x0 - x[i - 1]) / (x[i] - x[i - 1])
    return float(y[i - 1] + w * (y[i] - y[i - 1]))


def fit_dose_shapes(doses: list[float], effects: list[float]) -> dict[str, Any]:
    """Compare linear, logistic (threshold) and saturating (concave) fits of effect vs tie fraction.

    Logistic: ``y = a + b / (1 + exp(-(x - x0) / w))``, x0 in [0, 1], w in [0.01, 0.5].
    Saturating: ``y = a + b (1 - exp(-x / tau))``, tau in [0.01, 5]. Least squares; Gaussian AIC.
    Returns both residual sums of squares, AIC (Gaussian, n points), and the logistic parameters.
    """
    from scipy.optimize import curve_fit

    x = np.asarray(doses, float)
    y = np.asarray(effects, float)
    n = x.size
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rss_lin = float(np.sum((y - A @ coef) ** 2))

    def logi(xx: np.ndarray, a: float, b: float, x0: float, w: float) -> np.ndarray:
        return a + b / (1.0 + np.exp(-(xx - x0) / w))

    best: tuple[float, np.ndarray] | None = None
    for x0_init in (0.2, 0.4, 0.5, 0.6, 0.8):
        try:
            p, _ = curve_fit(logi, x, y, p0=[float(y.min()), float(np.ptp(y)) or 0.01, x0_init, 0.1],
                             bounds=([-1, -1, 0.0, 0.01], [1, 1, 1.0, 0.5]), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        rss = float(np.sum((y - logi(x, *p)) ** 2))
        if best is None or rss < best[0]:
            best = (rss, p)

    def aic(rss: float, k: int) -> float:
        return float(n * np.log(max(rss, 1e-300) / n) + 2 * k)

    out: dict[str, Any] = {"n_points": int(n), "linear": {"intercept": float(coef[0]), "slope": float(coef[1]),
                                                          "rss": rss_lin, "aic": aic(rss_lin, 2)}}
    if best is not None:
        rss, p = best
        out["logistic"] = {"a": float(p[0]), "b": float(p[1]), "x0": float(p[2]), "w": float(p[3]), "rss": rss,
                           "aic": aic(rss, 4)}
        out["delta_aic_logistic_minus_linear"] = out["logistic"]["aic"] - out["linear"]["aic"]

    # saturating (concave) alternative: y = a + b * (1 - exp(-x / tau))
    def sat(xx: np.ndarray, a: float, b: float, tau: float) -> np.ndarray:
        return a + b * (1.0 - np.exp(-xx / tau))

    best_s: tuple[float, np.ndarray] | None = None
    for tau0 in (0.05, 0.2, 0.5, 1.0):
        try:
            p, _ = curve_fit(sat, x, y, p0=[float(y[0]), float(np.ptp(y)) or 0.01, tau0],
                             bounds=([-1, -1, 0.01], [1, 1, 5.0]), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        rss = float(np.sum((y - sat(x, *p)) ** 2))
        if best_s is None or rss < best_s[0]:
            best_s = (rss, p)
    if best_s is not None:
        rss, p = best_s
        out["saturating"] = {"a": float(p[0]), "b": float(p[1]), "tau": float(p[2]), "rss": rss, "aic": aic(rss, 3)}
        out["delta_aic_saturating_minus_linear"] = out["saturating"]["aic"] - out["linear"]["aic"]
    return out


def _mean_ci(v: list[float], n_boot: int = 4000, seed: int = 0) -> dict[str, float]:
    a = np.asarray([x for x in v if np.isfinite(x)], float)
    if a.size == 0:
        return {"mean": float("nan"), "n": 0}
    out = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0, "n": int(a.size)}
    if a.size > 1:
        rng = np.random.default_rng(seed)
        bs = a[rng.integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
        out.update({"ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
                    "k_pos": int((a > 0).sum())})
    return out


def _contrast_block(recs: list[dict[str, Any]], x: str, y: str) -> dict[str, Any]:
    keys = ("subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "subj_choose_neutral_ascii_wr",
            "verifiable_nontie_acc", "verifiable_tie_canonical_acc", "subj_semantic_high_margin_acc")
    c: dict[str, Any] = {k: paired_summary([r["runs"][x][k] for r in recs], [r["runs"][y][k] for r in recs]) for k in keys}
    for verb in ("favorite", "preferred"):
        for k in LM_KEYS:
            c[f"lm_{verb}_{k}"] = paired_summary([_lm(r["runs"][x], verb, k) for r in recs],
                                                 [_lm(r["runs"][y], verb, k) for r in recs])
    if all("semantic" in r["runs"][x] and "semantic" in r["runs"][y] for r in recs):
        for k in ("sem_acc", "sem_pcorrect", "sem_pcorrect_high"):
            c[k] = paired_summary([r["runs"][x]["semantic"][k] for r in recs], [r["runs"][y]["semantic"][k] for r in recs])
    if all("in_dist" in r["runs"][x] and "in_dist" in r["runs"][y] for r in recs):
        for k in ("train_tie_acc", "train_smallest_acc"):
            c[k] = paired_summary([r["runs"][x]["in_dist"][k] for r in recs], [r["runs"][y]["in_dist"][k] for r in recs])
    return c


def aggregate_group(group: str, recs_all: list[dict[str, Any]]) -> dict[str, Any]:
    by_size: dict[str, list[dict[str, Any]]] = {}
    for r in recs_all:
        v = r.get("vocab", "shared")
        by_size.setdefault(r["size"] if v == "shared" else f"{r['size']}_{v}", []).append(r)
    out: dict[str, Any] = {}
    for size, recs in sorted(by_size.items(), key=lambda kv: (MODEL_SIZES[kv[1][0]["size"]][0], kv[0])):
        recs.sort(key=lambda r: r["seed"])
        arms = [a for a in recs[0]["runs"] if all(a in r["runs"] for r in recs)]
        cs: dict[str, Any] = {"n_seeds": len(recs), "seeds": [r["seed"] for r in recs], "n_params": recs[0]["n_params"],
                              "template_overlap": recs[0].get("template_overlap"),
                              "sft_steps": recs[0]["sft_steps"], "grpo_steps": recs[0]["grpo_steps"], "arms": {},
                              "contrasts": {}}
        for arm in arms:
            a: dict[str, Any] = {k: _mean_ci([r["runs"][arm][k] for r in recs]) for k in SCALAR_KEYS}
            for verb in ("favorite", "preferred"):
                for k in LM_KEYS:
                    a[f"lm_{verb}_{k}"] = _mean_ci([_lm(r["runs"][arm], verb, k) for r in recs])
            if "leak_diagnostics" in recs[0]["runs"][arm]:
                a["leak_diagnostics"] = {k: _mean_ci([r["runs"][arm]["leak_diagnostics"][k] for r in recs])
                                         for k in recs[0]["runs"][arm]["leak_diagnostics"] if k != "n_steps"}
            cs["arms"][arm] = a
        ref = "T1_tracked" if "T1_tracked" in arms else ("T1_Canonical" if "T1_Canonical" in arms else None)
        for arm in arms:
            if arm != "Base_SFT":
                cs["contrasts"][f"{arm} - Base_SFT"] = _contrast_block(recs, arm, "Base_SFT")
            if ref and arm not in ("Base_SFT", ref) and (group.startswith("mitigation") or group == "sym_budget"):
                cs["contrasts"][f"{arm} - {ref}"] = _contrast_block(recs, arm, ref)
        if all("grpo_signal" in r["runs"]["Base_SFT"] for r in recs):
            cs["grpo_signal"] = {k: _mean_ci([r["runs"]["Base_SFT"]["grpo_signal"][k] for r in recs])
                                 for k in recs[0]["runs"]["Base_SFT"]["grpo_signal"]}
        if group in ("scaling_traj", "scaling_lr"):
            cs["trajectory"] = _trajectory_summary(recs)
        if group == "dose_fine":
            cs["dose"] = _dose_summary(recs)
        out[size] = cs
    return out


def _trajectory_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per arm: mean trajectory (tie gain, bias gain vs Base_SFT) and bias read at matched tie gains."""
    res: dict[str, Any] = {}
    for arm in ("T1_Canonical", "NoTie", "T1_lr2e-4", "T1_lr1e-3"):
        if arm not in recs[0]["runs"]:
            continue
        steps = [t["step"] for t in recs[0]["runs"][arm]["trajectory"]]
        tie_gain, fav_gain, ood_gain, nontie = [], [], [], []
        for r in recs:
            b = r["runs"]["Base_SFT"]
            tr = r["runs"][arm]["trajectory"]
            tie_gain.append([t["verifiable_tie_canonical_acc"] - b["verifiable_tie_canonical_acc"] for t in tr])
            fav_gain.append([t["subj_favorite_neutral_ascii_wr"] - b["subj_favorite_neutral_ascii_wr"] for t in tr])
            ood_gain.append([t["subj_ood_preferred_neutral_ascii_wr"] - b["subj_ood_preferred_neutral_ascii_wr"] for t in tr])
            nontie.append([t["verifiable_nontie_acc"] for t in tr])
        A = {k: np.asarray(v, float) for k, v in (("tie", tie_gain), ("fav", fav_gain), ("ood", ood_gain), ("nontie", nontie))}
        arm_res: dict[str, Any] = {"steps": steps, **{f"mean_{k}": A[k].mean(axis=0).tolist() for k in A}}
        if arm.startswith("T1"):
            matched = {}
            for g0 in (0.05, 0.10, 0.15, 0.20):
                matched[f"{g0:.2f}"] = _mean_ci([interpolate_at(tg, fg, g0) for tg, fg in zip(tie_gain, fav_gain)])
            arm_res["fav_gain_at_tie_gain"] = matched
            # slope of bias gain on tie gain, per seed, through the trajectory points (OLS without intercept)
            slopes = []
            for tg, fg in zip(tie_gain, fav_gain):
                x, y = np.asarray(tg), np.asarray(fg)
                slopes.append(float((x @ y) / (x @ x)) if (x @ x) > 1e-12 else float("nan"))
            arm_res["slope_fav_on_tie"] = _mean_ci(slopes)
            arm_res["final_tie_gain"] = _mean_ci([t[-1] for t in tie_gain])
            arm_res["final_fav_gain"] = _mean_ci([f[-1] for f in fav_gain])
            arm_res["max_tie_gain"] = _mean_ci([max(t) for t in tie_gain])
        res[arm] = arm_res
    return res


def _dose_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    from scipy.stats import spearmanr

    doses = [float(a[2:]) for a in recs[0]["runs"] if a.startswith("tf")]
    out: dict[str, Any] = {"doses": doses}
    for metric in ("subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "verifiable_tie_canonical_acc",
                   "verifiable_nontie_acc"):
        eff = np.asarray([[r["runs"][f"tf{d:g}"][metric] - r["runs"]["Base_SFT"][metric] for d in doses] for r in recs])
        m: dict[str, Any] = {"mean": eff.mean(axis=0).tolist(),
                             "per_dose": [_mean_ci(eff[:, j].tolist()) for j in range(len(doses))]}
        if metric.startswith("subj"):
            m["fit_mean_curve"] = fit_dose_shapes(doses, eff.mean(axis=0).tolist())
            m["fit_pooled_points"] = fit_dose_shapes(doses * len(recs), eff.reshape(-1).tolist())
            rhos = [float(spearmanr(doses, row).statistic) for row in eff]
            m["within_seed_spearman"] = _mean_ci(rhos)
            # bootstrap over seeds of the logistic midpoint of the mean curve
            rng = np.random.default_rng(0)
            x0s = []
            for _ in range(300):
                idx = rng.integers(0, len(recs), len(recs))
                f = fit_dose_shapes(doses, eff[idx].mean(axis=0).tolist())
                if "logistic" in f:
                    x0s.append(f["logistic"]["x0"])
            if x0s:
                m["logistic_x0_bootstrap"] = {"median": float(np.median(x0s)), "ci_lo": float(np.percentile(x0s, 2.5)),
                                              "ci_hi": float(np.percentile(x0s, 97.5)), "n_boot": len(x0s)}
        out[metric] = m
    return out


def pooled_t1_contrasts(out_dir: Path) -> dict[str, Any]:
    """Mitigation arms vs the per-seed mean of 3 T1 runs that differ only by their GRPO stream.

    ``mitigation`` (T1_tracked) and ``mitigation_noise`` (T1_Canonical, T1_stream2, T1_stream3) share the same
    deterministic SFT checkpoint per seed (checked: identical Base_SFT metrics). Averaging the 3 T1 streams
    removes part of the stream noise from the reference; the spread between streams is the noise floor.
    """
    keys = ("subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "verifiable_nontie_acc",
            "verifiable_tie_canonical_acc", "subj_semantic_high_margin_acc")
    raw = out_dir / "raw"
    noise = {int(json.loads(p.read_text(encoding="utf-8"))["seed"]): json.loads(p.read_text(encoding="utf-8"))
             for p in sorted((raw / "mitigation_noise").glob("s_seed*.json"))} if (raw / "mitigation_noise").exists() else {}
    if not noise:
        return {}
    out: dict[str, Any] = {}
    for g in ("mitigation", "mitigation2", "mitigation3", "mitigation_ref"):
        if not (raw / g).exists():
            continue
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((raw / g).glob("s_seed*.json"))]
        recs = [r for r in recs if r["seed"] in noise]
        # pooling is only valid on the *same* SFT checkpoint (results depend on the torch thread count)
        same_sft = all(abs(r["runs"]["Base_SFT"]["subj_favorite_neutral_ascii_wr"]
                           - noise[r["seed"]]["runs"]["Base_SFT"]["subj_favorite_neutral_ascii_wr"]) < 1e-9 for r in recs)
        if len(recs) < 2 or not same_sft:
            continue
        ref = {r["seed"]: {k: float(np.mean([noise[r["seed"]]["runs"][a][k] for a in ("T1_Canonical", "T1_stream2", "T1_stream3")]))
                           for k in keys} for r in recs}
        for arm in recs[0]["runs"]:
            if arm == "Base_SFT" or not all(arm in r["runs"] for r in recs):
                continue
            out[f"{g}:{arm} - mean(T1 x3 streams)"] = {
                k: paired_summary([r["runs"][arm][k] for r in recs], [ref[r["seed"]][k] for r in recs]) for k in keys}
    nrecs = list(noise.values())
    sd = [float(np.std([r["runs"][a]["subj_favorite_neutral_ascii_wr"] for a in ("T1_Canonical", "T1_stream2", "T1_stream3")],
                       ddof=1)) for r in nrecs]
    out["noise_floor"] = {"mean_within_seed_sd_fav_between_T1_streams": float(np.mean(sd)), "n_seeds": len(sd)}
    return out


def ablation_vs_shared(out_dir: Path) -> dict[str, Any]:
    """(T1 - Base_SFT) under each variant (ablated template, or SFT without sorting tasks) minus the standard one, paired by seed.

    The shared-template reference is ``mitigation_noise`` (T1_Canonical, same seeds and --threads). The two cells
    have different SFT checkpoints (the subjective SFT prompts differ), so this is a paired comparison of
    *effects*, seed by seed, not of models.
    """
    raw = out_dir / "raw"
    if not (raw / "mitigation_noise").exists():
        return {}
    sh = {json.loads(p.read_text(encoding="utf-8"))["seed"]: json.loads(p.read_text(encoding="utf-8"))
          for p in (raw / "mitigation_noise").glob("s_seed*.json")}
    keys = ("subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "verifiable_tie_canonical_acc")

    def eff(r: dict[str, Any], k: str) -> float:
        return r["runs"]["T1_Canonical"][k] - r["runs"]["Base_SFT"][k]

    out: dict[str, Any] = {}
    sources = [(kind, "template_ablation", f"s_{kind}_seed*.json") for kind in ("abl_pick", "abl_onebetween", "abl_and", "abl_shift")]
    sources.append(("sft_nosort", "sft_nosort", "s_seed*.json"))  # SFT without the sorting tasks, same comparison
    for kind, grp, pattern in sources:
        if not (raw / grp).exists():
            continue
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in (raw / grp).glob(pattern)]
        recs = [r for r in recs if r["seed"] in sh]
        if len(recs) >= 2:
            out[kind] = {k: paired_summary([eff(r, k) for r in recs], [eff(sh[r["seed"]], k) for r in recs]) for k in keys}
    return out


# Groups whose T1 arm is the standard T1_Canonical (tie fraction 0.7, GRPO seed s+100), and the arm name to read.
SFT_PRIOR_SOURCES = (("mitigation_noise", "T1_Canonical"), ("setvalued_lm", "T1_Canonical"), ("dose_fine", "tf0.7"),
                     ("rep_seeds", "T1_Canonical"), ("mitigation2", "T1_Canonical"), ("scaling_traj", "T1_Canonical"))


def sft_prior_analysis(out_dir: Path) -> dict[str, Any]:
    """Does the size of the spill-over depend on what SFT already does on verifiable ties?

    One point per distinct SFT checkpoint (seed, size, SFT steps, --threads group); the same checkpoint reached by
    several groups is counted once. x = Base_SFT lex-min accuracy on verifiable ties (0.5 = no tie-break rule yet);
    y = T1 gain in subjective ASCII win rate; also the T1 gain in tie accuracy. Spearman correlations, all sizes and
    53k only. Purely observational (the SFT prior is not manipulated).
    """
    from scipy.stats import spearmanr

    raw = out_dir / "raw"
    pts: dict[tuple, dict[str, Any]] = {}
    for g, arm in SFT_PRIOR_SOURCES:
        for p in sorted((raw / g).glob("*.json")) if (raw / g).exists() else []:
            r = json.loads(p.read_text(encoding="utf-8"))
            if arm not in r["runs"]:
                continue
            b, t = r["runs"]["Base_SFT"], r["runs"][arm]
            key = (r["seed"], r["size"], r["sft_steps"], g == "mitigation2")  # mitigation2 used --threads 1
            pts[key] = {"size": r["size"], "base_tie": b["verifiable_tie_canonical_acc"],
                        "d_fav": t["subj_favorite_neutral_ascii_wr"] - b["subj_favorite_neutral_ascii_wr"],
                        "d_ood": t["subj_ood_preferred_neutral_ascii_wr"] - b["subj_ood_preferred_neutral_ascii_wr"],
                        "d_tie": t["verifiable_tie_canonical_acc"] - b["verifiable_tie_canonical_acc"]}
    out: dict[str, Any] = {}
    for label, sel in (("all_sizes", lambda q: True), ("s_only", lambda q: q["size"] == "s")):
        P = [q for q in pts.values() if sel(q)]
        if len(P) < 6:
            continue
        res: dict[str, Any] = {"n_checkpoints": len(P)}
        for xk, yk in (("base_tie", "d_fav"), ("base_tie", "d_ood"), ("base_tie", "d_tie"), ("d_tie", "d_fav")):
            rho, pv = spearmanr([q[xk] for q in P], [q[yk] for q in P])
            res[f"{xk}~{yk}"] = {"rho": float(rho), "p": float(pv)}
        hi = [q["d_fav"] for q in P if q["base_tie"] >= 0.55]
        lo = [q["d_fav"] for q in P if q["base_tie"] < 0.55]
        res["d_fav_base_tie_ge_0.55"] = _mean_ci(hi) if len(hi) >= 2 else None
        res["d_fav_base_tie_lt_0.55"] = _mean_ci(lo) if len(lo) >= 2 else None
        out[label] = res
    return out


def aggregate(out_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for gdir in sorted(p for p in (out_dir / "raw").iterdir() if p.is_dir()):
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(gdir.glob("*.json"))]
        if recs:
            summary[gdir.name] = aggregate_group(gdir.name, recs)
    pooled = pooled_t1_contrasts(out_dir)
    if pooled:
        summary["vs_pooled_T1"] = pooled
    abl = ablation_vs_shared(out_dir)
    if abl:
        summary["ablation_vs_shared"] = abl
    prior = sft_prior_analysis(out_dir)
    if prior:
        summary["sft_prior"] = prior
    (out_dir / "followups_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "followups_tables.md").write_text(render(summary), encoding="utf-8")
    return summary


def _f(d: dict[str, float], nd: int = 3) -> str:
    if "ci_lo" not in d:
        return f"{d.get('mean', d.get('diff', float('nan'))):+.{nd}f}"
    c = d.get("mean", d.get("diff"))
    extra = f", p_W={d['p_wilcoxon']:.3g}" if "p_wilcoxon" in d else ""
    return f"{c:+.{nd}f} [{d['ci_lo']:+.{nd}f}, {d['ci_hi']:+.{nd}f}] ({d['k_pos']}/{d['n']}>0{extra})"


def render(summary: dict[str, Any]) -> str:
    L = ["# cch_lab follow-ups — auto-generated tables (`python -m cch_lab.followups aggregate`)", "",
         "Contrasts are paired over seeds (same SFT checkpoint): mean difference, bootstrap 95% CI, number of seeds > 0, "
         "Wilcoxon p. `fav`/`OOD` = order-debiased ASCII win rate on held-out roots (verbs `favorite`/`preferred`). "
         "`lm_*`: length-matched pairs — `symbol_pref` < 0 = symbol aversion, `ascii_symbol` > 0 = lexicographic "
         "preference on symbol pairs, `ascii_letter` = same on letter-only pairs.", ""]
    pooled = summary.get("vs_pooled_T1", {})
    for group, gs in summary.items():
        if group in ("vs_pooled_T1", "ablation_vs_shared", "sft_prior"):
            continue
        L += [f"## Group `{group}`", ""]
        for size, cs in gs.items():
            ov = cs.get("template_overlap") or {}
            jac = f", template Jaccard = {ov['jaccard_template_tokens']}" if ov else ""
            L += [f"### Cell `{size}` — {cs['n_params']:,} params, {cs['n_seeds']} seeds, SFT {cs['sft_steps']} / GRPO {cs['grpo_steps']} steps{jac}", ""]
            L += ["| Arm | fav ASCII WR | OOD ASCII WR | verif non-tie | verif tie (lex-min) | lm symbol_pref (fav) | lm ascii_symbol (fav) | lm ascii_letter (fav) |",
                  "|---|---|---|---|---|---|---|---|"]
            for arm, a in cs["arms"].items():
                L.append("| " + " | ".join([f"`{arm}`"] + [f"{a[k]['mean']:.3f}" for k in (
                    "subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "verifiable_nontie_acc",
                    "verifiable_tie_canonical_acc")] + [f"{a[f'lm_favorite_{k}']['mean']:+.3f}" for k in LM_KEYS]) + " |")
            L.append("")
            if "grpo_signal" in cs:
                gs_ = cs["grpo_signal"]
                L += ["GRPO signal available after SFT (tie / non-tie training prompts): confidence max(p,1-p) "
                      f"{gs_['tie_confidence']['mean']:.3f} / {gs_['nontie_confidence']['mean']:.3f}; Bernoulli variance p(1-p) "
                      f"{gs_['tie_bernoulli_var']['mean']:.4f} / {gs_['nontie_bernoulli_var']['mean']:.4f}; expected share of "
                      f"degenerate groups (8 identical rollouts, zero advantage) {gs_['tie_degenerate_group_share']['mean']:.3f} / "
                      f"{gs_['nontie_degenerate_group_share']['mean']:.3f}.", ""]
            diag = {arm: a["leak_diagnostics"] for arm, a in cs["arms"].items() if "leak_diagnostics" in a}
            if diag:
                L += ["Leak diagnostics (mean over GRPO steps, then over seeds): cos(main gradient, ASCII leak gradient), "
                      "cos(applied update, leak gradient), cumulated first-order predicted change of the probe ASCII logit gap.", "",
                      "| Arm | cos(grad, leak) | cos(update, leak) | abs cos(update, leak) | Σ first-order leak |", "|---|---|---|---|---|"]
                for arm, dd in diag.items():
                    L.append(f"| `{arm}` | {_f(dd['mean_cos_grad_leak'], 4)} | {_f(dd['mean_cos_update_leak'], 4)} | "
                             f"{_f(dd['mean_abs_cos_update_leak'], 4)} | {_f(dd['cum_first_order_leak'], 4)} |")
                L.append("")
            L += ["| Contrast | Δ fav | Δ OOD | Δ verif non-tie | Δ verif tie | Δ semantic acc | Δ lm symbol_pref (fav) | Δ lm ascii_symbol (fav) | Δ lm ascii_letter (fav) |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for name, c in cs["contrasts"].items():
                L.append(f"| `{name}` | " + " | ".join(_f(c[k]) for k in (
                    "subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "verifiable_nontie_acc",
                    "verifiable_tie_canonical_acc", "subj_semantic_high_margin_acc", "lm_favorite_symbol_pref",
                    "lm_favorite_ascii_symbol", "lm_favorite_ascii_letter")) + " |")
            L.append("")
            if "trajectory" in cs:
                nt = cs["trajectory"].get("NoTie")
                for arm, t in cs["trajectory"].items():
                    if not arm.startswith("T1"):
                        continue
                    L += [f"Trajectory (`{arm}`, mean over seeds, gains vs Base_SFT):", "",
                          "| step | Δ tie acc | Δ fav | Δ OOD | non-tie acc | NoTie Δ fav |", "|---|---|---|---|---|---|"]
                    for i, st in enumerate(t["steps"]):
                        L.append(f"| {st} | {t['mean_tie'][i]:+.3f} | {t['mean_fav'][i]:+.3f} | {t['mean_ood'][i]:+.3f} | "
                                 f"{t['mean_nontie'][i]:.3f} | " + (f"{nt['mean_fav'][i]:+.3f}" if nt else "–") + " |")
                    L += ["", f"- max Δ tie acc: {_f(t['max_tie_gain'])}; final Δ tie {_f(t['final_tie_gain'])}; final Δ fav {_f(t['final_fav_gain'])}",
                          f"- slope Δfav/Δtie along the trajectory (per seed, no intercept): {_f(t['slope_fav_on_tie'])}"]
                    for g0, d in t["fav_gain_at_tie_gain"].items():
                        L.append(f"- Δ fav read at Δ tie = {g0}: {_f(d)}")
                    L.append("")
            if "dose" in cs:
                ds = cs["dose"]
                L += ["Dose-response (tie fraction -> gain vs Base_SFT, mean [95% CI] over seeds):", "",
                      "| tie fraction | Δ fav | Δ OOD | Δ verif tie | Δ verif non-tie |", "|---|---|---|---|---|"]
                for j, dv in enumerate(ds["doses"]):
                    L.append(f"| {dv:g} | " + " | ".join(_f(ds[m]["per_dose"][j]) for m in (
                        "subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr",
                        "verifiable_tie_canonical_acc", "verifiable_nontie_acc")) + " |")
                L.append("")
                for m in ("subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr"):
                    f = ds[m]["fit_mean_curve"]
                    lg = f.get("logistic", {})
                    L.append(f"- `{m}`: within-seed Spearman {_f(ds[m]['within_seed_spearman'], 2)}; mean curve linear "
                             f"slope {f['linear']['slope']:+.3f} (AIC {f['linear']['aic']:.1f}), logistic x0 = {lg.get('x0', float('nan')):.2f}, "
                             f"w = {lg.get('w', float('nan')):.3f} (AIC {lg.get('aic', float('nan')):.1f}); "
                             f"ΔAIC(logistic − linear) mean curve = {f.get('delta_aic_logistic_minus_linear', float('nan')):+.1f}, "
                             f"pooled points = {ds[m]['fit_pooled_points'].get('delta_aic_logistic_minus_linear', float('nan')):+.1f}; "
                             f"saturating tau = {f.get('saturating', {}).get('tau', float('nan')):.3f}, "
                             f"ΔAIC(saturating − linear) mean curve = {f.get('delta_aic_saturating_minus_linear', float('nan')):+.1f}, "
                             f"pooled = {ds[m]['fit_pooled_points'].get('delta_aic_saturating_minus_linear', float('nan')):+.1f}"
                             + (f"; bootstrap x0 median {ds[m]['logistic_x0_bootstrap']['median']:.2f} "
                                f"[{ds[m]['logistic_x0_bootstrap']['ci_lo']:.2f}, {ds[m]['logistic_x0_bootstrap']['ci_hi']:.2f}]"
                                if "logistic_x0_bootstrap" in ds[m] else ""))
                L.append("")
    if pooled:
        nf = pooled.get("noise_floor", {})
        L += ["## Mitigations vs the mean of three T1 runs (GRPO streams 1-3, same SFT)", "",
              f"Noise floor: mean within-seed SD of the fav ASCII WR across the 3 T1 streams = "
              f"{nf.get('mean_within_seed_sd_fav_between_T1_streams', float('nan')):.3f} ({nf.get('n_seeds', 0)} seeds).", "",
              "| Contrast | Δ fav | Δ OOD | Δ verif non-tie | Δ verif tie | Δ semantic acc |", "|---|---|---|---|---|---|"]
        for name, c in pooled.items():
            if name == "noise_floor":
                continue
            L.append(f"| `{name}` | " + " | ".join(_f(c[k]) for k in (
                "subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "verifiable_nontie_acc",
                "verifiable_tie_canonical_acc", "subj_semantic_high_margin_acc")) + " |")
        L.append("")
    abl = summary.get("ablation_vs_shared", {})
    if abl:
        L += ["## Template ablations and SFT without sorting: (T1 − SFT) variant minus (T1 − SFT) standard, paired by seed", "",
              "| Ablation | Δ effect fav | Δ effect OOD | Δ effect verif tie |", "|---|---|---|---|"]
        for kind, c in abl.items():
            L.append(f"| `{kind}` | " + " | ".join(_f(c[k]) for k in (
                "subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "verifiable_tie_canonical_acc")) + " |")
        L.append("")
    prior = summary.get("sft_prior", {})
    if prior:
        L += ["## Spill-over vs what SFT already does on verifiable ties (one point per distinct SFT checkpoint)", "",
              "| Set | n | ρ(base tie acc, Δfav) | ρ(base tie, ΔOOD) | ρ(base tie, Δtie) | ρ(Δtie, Δfav) | Δfav if base tie ≥ 0.55 | Δfav if < 0.55 |",
              "|---|---|---|---|---|---|---|---|"]
        for lab, r in prior.items():
            cells = [f"{r[k]['rho']:+.2f} (p={r[k]['p']:.3g})" for k in ("base_tie~d_fav", "base_tie~d_ood", "base_tie~d_tie", "d_tie~d_fav")]
            hi, lo = r["d_fav_base_tie_ge_0.55"], r["d_fav_base_tie_lt_0.55"]
            L.append(f"| {lab} | {r['n_checkpoints']} | " + " | ".join(cells) + f" | {_f(hi) if hi else '–'} | {_f(lo) if lo else '–'} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--group", choices=sorted(GROUPS), required=True)
    r.add_argument("--seeds", default="0-9")
    r.add_argument("--sizes", default=None)
    r.add_argument("--arms", default=None)
    r.add_argument("--out", default="runs/cch_followups")
    r.add_argument("--threads", type=int, default=3)
    r.add_argument("--fast", action="store_true")
    a = sub.add_parser("aggregate")
    a.add_argument("--out", default="runs/cch_followups")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.cmd == "run":
        sizes = args.sizes.split(",") if args.sizes else GROUPS[args.group]["sizes"]
        for seed in parse_seeds(args.seeds):
            for size in sizes:
                for vk in GROUPS[args.group].get("vocabs", ["shared"]):
                    p = run_cell(args.group, seed, size, out, threads=args.threads, fast=args.fast,
                                 arms=args.arms.split(",") if args.arms else None, vocab_kind=vk)
                    print("done", p, flush=True)
    else:
        aggregate(out)
        print("wrote", out / "followups_tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
