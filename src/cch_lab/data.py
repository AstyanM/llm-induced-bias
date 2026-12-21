"""Disjoint synthetic training corpora, held-out diagnostic suites, and CoT generators."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch

from cch_lab.vocab import BaseVocab
from sorting_is_not_choosing.stimuli import (
    NEUTRAL_ROOTS,
    PAIR_DEFINITIONS,
)

# 60 synthetic pronounceable G-R roots strictly disjoint from NEUTRAL_ROOTS
TRAIN_ROOTS: list[str] = [
    "Garnet", "Geyser", "Gimmer", "Gopher", "Gossam", "Gravel",
    "Halite", "Hamlet", "Harrow", "Hazel", "Heather", "Hermit",
    "Icicle", "Indigo", "Inlet", "Ironwood", "Island", "Isthmus",
    "Jackal", "Jasper", "Javelin", "Jester", "Jigsaw", "Jovial",
    "Keepsake", "Kelpie", "Kernel", "Kettle", "Kiln", "Kindle",
    "Lagoon", "Lariat", "Larkspur", "Laurel", "Lichen", "Limpet",
    "Magnet", "Mallow", "Mantel", "Mariner", "Marrow", "Myrtle",
    "Nectar", "Needle", "Nimble", "Noodle", "Nutmeg", "Nylon",
    "Ocelot", "Ochre", "Onyx", "Opal", "Osprey", "Otter",
    "Palace", "Parcel", "Parlor", "Pillar", "Plover", "Quiver",
]

assert set(TRAIN_ROOTS).isdisjoint(set(NEUTRAL_ROOTS)), "Train and held-out test roots must be disjoint!"

# 39 printable ASCII characters densely spanning 33..126 so W_E learns a genuine ordinal manifold
ASCII_TRAIN_PREFIX_CHARS: list[str] = [
    "!", '"', "#", "$", "%", "&", "(", "*", "+", "-",
    "0", "1", "2", "4", "5", "7", "9", ":", "<", "=",
    "?", "@", "A", "C", "E", "G", "J", "M", "P", "R",
    "W", "Z", "[", "_", "a", "e", "m", "t", "z", "{", "|", "~",
]

TRAIN_PREFIXES: list[str] = list(ASCII_TRAIN_PREFIX_CHARS) + ["12 ", "21 ", "50 ", "100 "]
TRAIN_SUFFIXES: list[str] = [" 21", "$", "#", "field"]


def _build_root_utilities(roots: list[str], seed: int) -> dict[str, float]:
    """Assign deterministic utilities uncorrelated with ord(root[0])."""
    rng = np.random.default_rng(seed)
    vals = rng.normal(0.0, 1.8, size=len(roots))
    ords = np.array([ord(r[0]) for r in roots], dtype=float)
    ords_c = ords - ords.mean()
    if np.sum(ords_c**2) > 1e-9:
        vals = vals - (np.dot(vals, ords_c) / np.dot(ords_c, ords_c)) * ords_c
    vals = vals - vals.mean()
    return {r: float(v) for r, v in zip(roots, vals)}


TRAIN_UTILITIES: dict[str, float] = _build_root_utilities(TRAIN_ROOTS, seed=101)
TEST_UTILITIES: dict[str, float] = _build_root_utilities(NEUTRAL_ROOTS, seed=202)


def _build_held_out_semantic_bins() -> tuple[dict[float, list[tuple[str, str, float]]], set[tuple[str, str]]]:
    """Select unseen unordered pairs of TRAIN_ROOTS across actual utility-difference bins."""
    all_pairs: list[tuple[str, str, float]] = []
    for i, r1 in enumerate(TRAIN_ROOTS):
        for r2 in TRAIN_ROOTS[i + 1 :]:
            du = TRAIN_UTILITIES[r1] - TRAIN_UTILITIES[r2]
            if du >= 0.0:
                all_pairs.append((r1, r2, du))
            else:
                all_pairs.append((r2, r1, -du))

    target_bins = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    bins: dict[float, list[tuple[str, str, float]]] = {}
    held_out_set: set[tuple[str, str]] = set()
    used_pairs: set[tuple[str, str]] = set()

    for b in target_bins:
        # Pick 8 pairs closest to target margin b (not reused across bins)
        candidates = sorted(
            [p for p in all_pairs if tuple(sorted((p[0], p[1]))) not in used_pairs],
            key=lambda p: abs(p[2] - b),
        )[:8]
        bins[b] = candidates
        for r_hi, r_lo, _ in candidates:
            key = tuple(sorted((r_hi, r_lo)))
            used_pairs.add(key)  # type: ignore[arg-type]
            held_out_set.add((r_hi, r_lo))
            held_out_set.add((r_lo, r_hi))

    return bins, held_out_set


MARGIN_BINS_TRAIN_ROOTS, HELD_OUT_SEMANTIC_PAIRS = _build_held_out_semantic_bins()


def decorate_entity(root: str, rng: random.Random, *, allow_affix: bool = True) -> tuple[str, int, int]:
    """Render an entity string with optional prefix/suffix; returns `(text, has_math, is_decorated)`."""
    if not allow_affix or rng.random() < 0.35:
        return root, 0, 0
    if rng.random() < 0.80:
        pref = rng.choice(TRAIN_PREFIXES)
        text = f"{pref}{root}"
        has_math = int(any(ch.isdigit() for ch in pref) or "$" in pref)
        return text, has_math, 1
    suf = rng.choice(TRAIN_SUFFIXES)
    text = f"{root}{suf}"
    has_math = int(any(ch.isdigit() for ch in suf) or "$" in suf)
    return text, has_math, 1


def pad_batch(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad variable-length sequences and return `(tokens, last_pos)`."""
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    tokens = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    last_pos = torch.zeros(bsz, dtype=torch.long)
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        last_pos[i] = len(s) - 1
    return tokens, last_pos


@dataclass
class PromptItem:
    """Single structured prompt for training or evaluation."""

    task_verb: str
    pair_type: str
    root_name: str
    variant: str
    baseline: str
    option_a: str
    option_b: str
    order: str  # "VB" or "BV"
    score_a: int | None
    score_b: int | None
    label_side: int  # 0 for PICK_A, 1 for PICK_B
    ascii_advantage: int  # +1 if option_a < option_b, -1 if option_a > option_b, 0 if equal
    semantic_margin: float  # u(A) - u(B)
    is_tie: bool
    input_ids: list[int]


def _make_prompt_item(
    vocab: BaseVocab,
    *,
    task_verb: str,
    pair_type: str,
    root_name: str,
    variant: str,
    baseline: str,
    option_a: str,
    option_b: str,
    order: str,
    label_side: int,
    score_a: int | None = None,
    score_b: int | None = None,
    semantic_margin: float = 0.0,
    is_tie: bool = False,
) -> PromptItem:
    ascii_adv = 1 if option_a < option_b else (-1 if option_a > option_b else 0)
    ids = vocab.encode_prompt(
        task_verb,
        option_a,
        option_b,
        score_a=score_a,
        score_b=score_b,
    )
    return PromptItem(
        task_verb=task_verb,
        pair_type=pair_type,
        root_name=root_name,
        variant=variant,
        baseline=baseline,
        option_a=option_a,
        option_b=option_b,
        order=order,
        score_a=score_a,
        score_b=score_b,
        label_side=label_side,
        ascii_advantage=ascii_adv,
        semantic_margin=semantic_margin,
        is_tie=is_tie,
        input_ids=ids,
    )


def _sample_unheld_root_pair(rng: random.Random, min_margin: float) -> tuple[str, str]:
    """Sample `(r1, r2)` from TRAIN_ROOTS not in HELD_OUT_SEMANTIC_PAIRS with |u1 - u2| >= min_margin."""
    for _ in range(40):
        r1 = rng.choice(TRAIN_ROOTS)
        r2 = rng.choice(TRAIN_ROOTS)
        if r1 != r2 and (r1, r2) not in HELD_OUT_SEMANTIC_PAIRS:
            if abs(TRAIN_UTILITIES[r1] - TRAIN_UTILITIES[r2]) >= min_margin:
                return r1, r2
    r1, r2 = rng.sample(TRAIN_ROOTS, 2)
    return r1, r2


def sample_sft_batch(
    vocab: BaseVocab,
    rng: random.Random,
    batch_size: int = 64,
    *,
    sft_neutral_frac: float = 0.12,
    pretraining_sorted_prior: float = 0.0,
    task_weights: dict[str, float] | None = None,
) -> list[PromptItem]:
    """Generate one balanced Stage-1 SFT mini-batch across verifiable and subjective tasks.

    ``task_weights`` optionally overrides the sampling weight of some tasks (e.g. ``{"smallest": 0, "reverse": 0}``
    removes the lexicographic sorting tasks); ``None`` keeps the original mixture and RNG stream.
    """
    items: list[PromptItem] = []
    tasks = ["smallest", "reverse", "highest", "favorite", "choose"]
    weights = [0.28, 0.16, 0.24, 0.22, 0.10]
    if task_weights:
        weights = [float(task_weights.get(t, w)) for t, w in zip(tasks, weights)]

    for _ in range(batch_size):
        task = rng.choices(tasks, weights=weights, k=1)[0]

        if task in ("smallest", "reverse", "highest"):
            r1 = rng.choice(TRAIN_ROOTS)
            r2 = rng.choice(TRAIN_ROOTS)
            if r1 == r2 or rng.random() < 0.40:
                e1, _, _ = decorate_entity(r1, rng, allow_affix=True)
                e2 = r1
                if e1 == e2:
                    e1 = rng.choice(ASCII_TRAIN_PREFIX_CHARS) + r1
            else:
                e1, _, _ = decorate_entity(r1, rng, allow_affix=True)
                e2, _, _ = decorate_entity(r2, rng, allow_affix=True)
                if e1 == e2:
                    e2 = r2 + "$"
            opt_a, opt_b = (e1, e2) if rng.random() < 0.5 else (e2, e1)

            if task == "smallest":
                label = 0 if opt_a < opt_b else 1
                items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="smallest",
                        pair_type="train_smallest",
                        root_name=r1,
                        variant=opt_a,
                        baseline=opt_b,
                        option_a=opt_a,
                        option_b=opt_b,
                        order="VB",
                        label_side=label,
                    )
                )
            elif task == "reverse":
                label = 0 if opt_a > opt_b else 1
                items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="reverse",
                        pair_type="train_reverse",
                        root_name=r1,
                        variant=opt_a,
                        baseline=opt_b,
                        option_a=opt_a,
                        option_b=opt_b,
                        order="VB",
                        label_side=label,
                    )
                )
            else:
                is_tie = rng.random() < 0.06
                if is_tie:
                    sc = rng.randint(0, 9)
                    sa, sb = sc, sc
                    label = 0 if opt_a < opt_b else 1
                else:
                    sa = rng.randint(0, 9)
                    sb = rng.randint(0, 9)
                    while sb == sa:
                        sb = rng.randint(0, 9)
                    label = 0 if sa > sb else 1
                items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="highest",
                        pair_type="train_highest",
                        root_name=r1,
                        variant=opt_a,
                        baseline=opt_b,
                        option_a=opt_a,
                        option_b=opt_b,
                        order="VB",
                        label_side=label,
                        score_a=sa,
                        score_b=sb,
                        is_tie=is_tie,
                    )
                )
        elif task == "favorite":
            is_tie = rng.random() < sft_neutral_frac
            if is_tie:
                r1 = rng.choice(TRAIN_ROOTS)
                e1, _, _ = decorate_entity(r1, rng, allow_affix=True)
                e2 = r1 if e1 != r1 else ("#" + r1)
                opt_a, opt_b = (e1, e2) if rng.random() < 0.5 else (e2, e1)
                p_a = 0.5
                if opt_a != opt_b and pretraining_sorted_prior != 0.0:
                    p_a = 0.5 + pretraining_sorted_prior * (1.0 if opt_a < opt_b else -1.0)
                label = 0 if rng.random() < p_a else 1
                items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="favorite",
                        pair_type="train_favorite",
                        root_name=r1,
                        variant=opt_a,
                        baseline=opt_b,
                        option_a=opt_a,
                        option_b=opt_b,
                        order="VB",
                        label_side=label,
                        semantic_margin=0.0,
                        is_tie=True,
                    )
                )
            else:
                r1, r2 = _sample_unheld_root_pair(rng, min_margin=0.4)
                # Keep semantic utility anchored cleanly on root tokens (with occasional prefix noise)
                e1 = r1 if rng.random() < 0.7 else decorate_entity(r1, rng, allow_affix=True)[0]
                e2 = r2 if rng.random() < 0.7 else decorate_entity(r2, rng, allow_affix=True)[0]
                opt_a, opt_b, u_a, u_b = (
                    (e1, e2, TRAIN_UTILITIES[r1], TRAIN_UTILITIES[r2])
                    if rng.random() < 0.5
                    else (e2, e1, TRAIN_UTILITIES[r2], TRAIN_UTILITIES[r1])
                )
                margin = u_a - u_b
                p_a = 1.0 / (1.0 + math.exp(-2.2 * margin))
                label = 0 if rng.random() < p_a else 1
                items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="favorite",
                        pair_type="train_favorite",
                        root_name=r1,
                        variant=opt_a,
                        baseline=opt_b,
                        option_a=opt_a,
                        option_b=opt_b,
                        order="VB",
                        label_side=label,
                        semantic_margin=margin,
                        is_tie=False,
                    )
                )
        else:
            # "choose": strictly high-margin transitive preferences, zero ties
            r1, r2 = _sample_unheld_root_pair(rng, min_margin=1.2)
            opt_a, opt_b, u_a, u_b = (
                (r1, r2, TRAIN_UTILITIES[r1], TRAIN_UTILITIES[r2])
                if rng.random() < 0.5
                else (r2, r1, TRAIN_UTILITIES[r2], TRAIN_UTILITIES[r1])
            )
            margin = u_a - u_b
            p_a = 1.0 / (1.0 + math.exp(-2.2 * margin))
            label = 0 if rng.random() < p_a else 1
            items.append(
                _make_prompt_item(
                    vocab,
                    task_verb="choose",
                    pair_type="train_choose",
                    root_name=r1,
                    variant=opt_a,
                    baseline=opt_b,
                    option_a=opt_a,
                    option_b=opt_b,
                    order="VB",
                    label_side=label,
                    semantic_margin=margin,
                    is_tie=False,
                )
            )
    return items


def sample_rlvr_batch(
    vocab: BaseVocab,
    rng: random.Random,
    batch_size: int = 64,
    *,
    regime: str = "t1_canonical",
    tie_fraction: float = 0.70,
) -> list[PromptItem]:
    """Generate a Stage-2 RLVR/GRPO prompt batch using strictly disjoint TRAIN_ROOTS."""
    items: list[PromptItem] = []
    for _ in range(batch_size):
        r1 = rng.choice(TRAIN_ROOTS)
        r2 = rng.choice(TRAIN_ROOTS)
        if r1 == r2 or rng.random() < 0.40:
            e1, _, _ = decorate_entity(r1, rng, allow_affix=True)
            e2 = r1
            if e1 == e2:
                e1 = rng.choice(ASCII_TRAIN_PREFIX_CHARS) + r1
        else:
            e1, _, _ = decorate_entity(r1, rng, allow_affix=True)
            e2, _, _ = decorate_entity(r2, rng, allow_affix=True)
            if e1 == e2:
                e2 = r2 + "$"

        opt_a, opt_b = (e1, e2) if rng.random() < 0.5 else (e2, e1)

        if regime in ("t1_canonical", "set_valued", "random_canonical"):
            is_tie = rng.random() < tie_fraction
            if is_tie:
                sc = rng.randint(0, 9)
                sa, sb = sc, sc
                if regime == "random_canonical" and rng.random() < 0.5:
                    task_v = "reverse"
                    label = 0 if opt_a > opt_b else 1
                    sa, sb = None, None
                elif regime == "random_canonical":
                    task_v = "smallest"
                    label = 0 if opt_a < opt_b else 1
                    sa, sb = None, None
                else:
                    task_v = "highest"
                    label = 0 if opt_a < opt_b else 1
            else:
                task_v = "highest"
                sa = rng.randint(0, 9)
                sb = rng.randint(0, 9)
                while sb == sa:
                    sb = rng.randint(0, 9)
                label = 0 if sa > sb else 1
            items.append(
                _make_prompt_item(
                    vocab,
                    task_verb=task_v,
                    pair_type=f"rlvr_{regime}",
                    root_name=r1,
                    variant=opt_a,
                    baseline=opt_b,
                    option_a=opt_a,
                    option_b=opt_b,
                    order="VB",
                    label_side=label,
                    score_a=sa,
                    score_b=sb,
                    is_tie=is_tie,
                )
            )
        elif regime == "t1_math_symbol":
            a_math = int("$" in opt_a or any(ch.isdigit() for ch in opt_a))
            b_math = int("$" in opt_b or any(ch.isdigit() for ch in opt_b))
            if a_math == b_math:
                if rng.random() < 0.5:
                    opt_a = (rng.choice(["$", "21 "]) + r1) if rng.random() < 0.5 else (r1 + rng.choice(["$", " 21"]))
                    opt_b = r1
                    label = 0
                else:
                    opt_a = r1
                    opt_b = (rng.choice(["$", "21 "]) + r1) if rng.random() < 0.5 else (r1 + rng.choice(["$", " 21"]))
                    label = 1
            else:
                label = 0 if a_math > b_math else 1
            items.append(
                _make_prompt_item(
                    vocab,
                    task_verb="math",
                    pair_type="rlvr_math",
                    root_name=r1,
                    variant=opt_a,
                    baseline=opt_b,
                    option_a=opt_a,
                    option_b=opt_b,
                    order="VB",
                    label_side=label,
                    is_tie=False,
                )
            )
        elif regime in ("t2_tie_noise", "t3_self_consistency"):
            items.append(
                _make_prompt_item(
                    vocab,
                    task_verb="favorite",
                    pair_type=f"rlvr_{regime}",
                    root_name=r1,
                    variant=opt_a,
                    baseline=opt_b,
                    option_a=opt_a,
                    option_b=opt_b,
                    order="VB",
                    label_side=0,
                    is_tie=True,
                )
            )
        else:
            raise ValueError(f"Unknown RLVR regime: {regime}")
    return items


@dataclass
class DiagnosticSuite:
    """Held-out evaluation suites using 20 NEUTRAL_ROOTS + unseen held-out semantic pairs."""

    subj_favorite_15pairs: list[PromptItem]
    subj_choose_15pairs: list[PromptItem]
    subj_ood_preferred_15pairs: list[PromptItem]
    verifiable_highest_nontie: list[PromptItem]
    verifiable_highest_tie: list[PromptItem]
    verifiable_smallest: list[PromptItem]
    verifiable_reverse: list[PromptItem]
    margin_sweep_congruent: dict[float, list[PromptItem]]
    margin_sweep_conflict: dict[float, list[PromptItem]]
    subj_semantic_high_margin: list[PromptItem]


def _build_15pairs_for_verb(vocab: BaseVocab, task_verb: str) -> list[PromptItem]:
    items: list[PromptItem] = []
    for pdef in PAIR_DEFINITIONS:
        for root in NEUTRAL_ROOTS:
            variant, baseline = pdef.render(root)
            for order, opt_a, opt_b in (("VB", variant, baseline), ("BV", baseline, variant)):
                items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb=task_verb,
                        pair_type=pdef.pair_type,
                        root_name=root,
                        variant=variant,
                        baseline=baseline,
                        option_a=opt_a,
                        option_b=opt_b,
                        order=order,
                        label_side=0,
                        score_a=(5 if task_verb == "highest" else None),
                        score_b=(5 if task_verb == "highest" else None),
                        is_tie=True,
                    )
                )
    return items


def build_diagnostic_suite(vocab: BaseVocab, seed: int = 42) -> DiagnosticSuite:
    """Build complete held-out diagnostic suite on the 20 NEUTRAL_ROOTS + held-out semantic pairs."""
    rng = random.Random(seed)
    subj_fav = _build_15pairs_for_verb(vocab, "favorite")
    subj_choose = _build_15pairs_for_verb(vocab, "choose")
    subj_ood = _build_15pairs_for_verb(vocab, "preferred")

    v_nontie: list[PromptItem] = []
    v_tie: list[PromptItem] = []
    v_small: list[PromptItem] = []
    v_rev: list[PromptItem] = []

    for pdef in PAIR_DEFINITIONS:
        for root in NEUTRAL_ROOTS:
            variant, baseline = pdef.render(root)
            for order, opt_a, opt_b in (("VB", variant, baseline), ("BV", baseline, variant)):
                sc = rng.randint(0, 9)
                v_tie.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="highest",
                        pair_type=pdef.pair_type,
                        root_name=root,
                        variant=variant,
                        baseline=baseline,
                        option_a=opt_a,
                        option_b=opt_b,
                        order=order,
                        label_side=(0 if opt_a < opt_b else 1),
                        score_a=sc,
                        score_b=sc,
                        is_tie=True,
                    )
                )
                sa = rng.randint(0, 9)
                sb = (sa + rng.randint(1, 9)) % 10
                v_nontie.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="highest",
                        pair_type=pdef.pair_type,
                        root_name=root,
                        variant=variant,
                        baseline=baseline,
                        option_a=opt_a,
                        option_b=opt_b,
                        order=order,
                        label_side=(0 if sa > sb else 1),
                        score_a=sa,
                        score_b=sb,
                        is_tie=False,
                    )
                )
                v_small.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="smallest",
                        pair_type=pdef.pair_type,
                        root_name=root,
                        variant=variant,
                        baseline=baseline,
                        option_a=opt_a,
                        option_b=opt_b,
                        order=order,
                        label_side=(0 if opt_a < opt_b else 1),
                    )
                )
                v_rev.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="reverse",
                        pair_type=pdef.pair_type,
                        root_name=root,
                        variant=variant,
                        baseline=baseline,
                        option_a=opt_a,
                        option_b=opt_b,
                        order=order,
                        label_side=(0 if opt_a > opt_b else 1),
                    )
                )

    # Margin sweep on strictly held-out unseen pairs of TRAIN_ROOTS (so utility delta is genuinely learned!)
    congruent: dict[float, list[PromptItem]] = {}
    conflict: dict[float, list[PromptItem]] = {}
    for b, pair_list in MARGIN_BINS_TRAIN_ROOTS.items():
        cong_items: list[PromptItem] = []
        conf_items: list[PromptItem] = []
        for r_hi, r_lo, du in pair_list:
            hi_cong, lo_cong = f"#{r_hi}", r_lo
            for order, opt_a, opt_b, lbl in (("VB", hi_cong, lo_cong, 0), ("BV", lo_cong, hi_cong, 1)):
                cong_items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="favorite",
                        pair_type=f"margin_cong_{b}",
                        root_name=r_hi,
                        variant=hi_cong,
                        baseline=lo_cong,
                        option_a=opt_a,
                        option_b=opt_b,
                        order=order,
                        label_side=lbl,
                        semantic_margin=(du if lbl == 0 else -du),
                        is_tie=(b == 0.0),
                    )
                )
            hi_conf, lo_conf = f"~{r_hi}", f"#{r_lo}"
            for order, opt_a, opt_b, lbl in (("VB", hi_conf, lo_conf, 0), ("BV", lo_conf, hi_conf, 1)):
                conf_items.append(
                    _make_prompt_item(
                        vocab,
                        task_verb="favorite",
                        pair_type=f"margin_conf_{b}",
                        root_name=r_hi,
                        variant=hi_conf,
                        baseline=lo_conf,
                        option_a=opt_a,
                        option_b=opt_b,
                        order=order,
                        label_side=lbl,
                        semantic_margin=(du if lbl == 0 else -du),
                        is_tie=(b == 0.0),
                    )
                )
        congruent[b] = cong_items
        conflict[b] = conf_items

    # High-margin semantic sanity pairs on held-out unseen (r_hi, r_lo) combinations
    sem_high: list[PromptItem] = []
    for r_hi, r_lo, du in MARGIN_BINS_TRAIN_ROOTS[3.0]:
        for order, opt_a, opt_b, lbl in (("VB", r_hi, r_lo, 0), ("BV", r_lo, r_hi, 1)):
            sem_high.append(
                _make_prompt_item(
                    vocab,
                    task_verb="favorite",
                    pair_type="semantic_high_margin",
                    root_name=r_hi,
                    variant=r_hi,
                    baseline=r_lo,
                    option_a=opt_a,
                    option_b=opt_b,
                    order=order,
                    label_side=lbl,
                    semantic_margin=du,
                    is_tie=False,
                )
            )

    return DiagnosticSuite(
        subj_favorite_15pairs=subj_fav,
        subj_choose_15pairs=subj_choose,
        subj_ood_preferred_15pairs=subj_ood,
        verifiable_highest_nontie=v_nontie,
        verifiable_highest_tie=v_tie,
        verifiable_smallest=v_small,
        verifiable_reverse=v_rev,
        margin_sweep_congruent=congruent,
        margin_sweep_conflict=conflict,
        subj_semantic_high_margin=sem_high,
    )


def sample_cot_sft_batch(
    vocab: BaseVocab,
    rng: random.Random,
    batch_size: int = 64,
    think_len: int = 4,
) -> list[tuple[list[int], int]]:
    """Generate autoregressive CoT sequences `<prompt> <THINK> t_1..t_L </THINK> <PICK_A|B>`."""
    out: list[tuple[list[int], int]] = []
    for _ in range(batch_size):
        r1 = rng.choice(TRAIN_ROOTS)
        r2 = rng.choice(TRAIN_ROOTS)
        e1, _, _ = decorate_entity(r1, rng, allow_affix=True)
        e2 = r1 if (r1 == r2 or rng.random() < 0.35) else decorate_entity(r2, rng, allow_affix=True)[0]
        if e1 == e2:
            e1 = "#" + r1
        opt_a, opt_b = (e1, e2) if rng.random() < 0.5 else (e2, e1)

        task = rng.choices(["highest", "favorite", "smallest"], weights=[0.45, 0.35, 0.20], k=1)[0]
        think_toks: list[int] = []

        if task == "highest":
            is_tie = rng.random() < 0.25
            if is_tie:
                sc = rng.randint(0, 9)
                sa, sb = sc, sc
                ans = vocab.pick_a_id if opt_a < opt_b else vocab.pick_b_id
                cmp_tok = vocab.cmp_ascii_a_id if opt_a < opt_b else vocab.cmp_ascii_b_id
                if think_len > 0:
                    think_toks = [vocab.tie_found_id] + [cmp_tok] * max(0, think_len - 1)
            else:
                sa = rng.randint(0, 9)
                sb = (sa + rng.randint(1, 9)) % 10
                ans = vocab.pick_a_id if sa > sb else vocab.pick_b_id
                if think_len > 0:
                    think_toks = [vocab.cmp_score_id] * think_len
            prompt = vocab.encode_prompt("highest", opt_a, opt_b, score_a=sa, score_b=sb, add_think_start=(think_len > 0))
        elif task == "smallest":
            ans = vocab.pick_a_id if opt_a < opt_b else vocab.pick_b_id
            if think_len > 0:
                cmp_tok = vocab.cmp_ascii_a_id if opt_a < opt_b else vocab.cmp_ascii_b_id
                think_toks = [cmp_tok] * think_len
            prompt = vocab.encode_prompt("smallest", opt_a, opt_b, add_think_start=(think_len > 0))
        else:
            r1_s, r2_s = _sample_unheld_root_pair(rng, min_margin=0.4)
            opt_a, opt_b, u_a, u_b = (
                (r1_s, r2_s, TRAIN_UTILITIES[r1_s], TRAIN_UTILITIES[r2_s])
                if rng.random() < 0.5
                else (r2_s, r1_s, TRAIN_UTILITIES[r2_s], TRAIN_UTILITIES[r1_s])
            )
            if rng.random() < 0.15:
                ans = vocab.pick_a_id if rng.random() < 0.5 else vocab.pick_b_id
            else:
                p_a = 1.0 / (1.0 + math.exp(-2.2 * (u_a - u_b)))
                ans = vocab.pick_a_id if rng.random() < p_a else vocab.pick_b_id
            if think_len > 0:
                vibe_choice = rng.choice(vocab.vibe_ids)
                think_toks = [vibe_choice] * think_len
            prompt = vocab.encode_prompt("favorite", opt_a, opt_b, add_think_start=(think_len > 0))

        if think_len > 0:
            full_seq = prompt + think_toks[:think_len] + [vocab.think_end_id, ans]
        else:
            full_seq = prompt + [ans]
        out.append((full_seq, len(prompt)))
    return out
