"""cch_lab extensions addressing the stated limitations of the original 7 experiments.

Experiments (all CPU, a few minutes each when parallelised over seeds):

* ``seeds``    : 10 fresh seeds (disjoint from the original 42..46) x {Base_SFT, T1_Canonical,
                 NoTie, SetValued, OrthRLVR}. ``NoTie`` is the analogue of the untrained Block 2
                 ``no_tie_v2`` arm: identical GRPO but ``tie_fraction = 0``, so the tie-break is
                 never rewarded. It separates "the tie-break rule causes the bias" from "any RLVR
                 on the verifiable task amplifies the comparator already learnt in SFT".
                 Also gives the verifiable-task non-regression of SetValued / OrthRLVR.
* ``scaling``  : 4 model sizes (~25k -> ~0.8M params) x {Base_SFT, T1_Canonical, NoTie, SetValued}.
* ``overlap_partial``: two partial-overlap templates to locate what the transfer needs: same layout
                 but different function words (``split_words``), or same words but the verb after the
                 options (``split_order``).
* ``dose``     : dose-response on the share of tie prompts in GRPO (0, 0.1, 0.3, 0.7, 1.0), 10 seeds.
                 A causal tie-break mechanism predicts a monotone increase of the subjective ASCII bias.
* ``overlap``  : the same regimes with a ``SplitTemplateVocab`` in which subjective prompts share
                 no template token with verifiable prompts (only BOS, the entity characters, the
                 arrow and the PICK_A/PICK_B output tokens are shared), versus the original template.

Raw per-(seed, cell) JSON files go to ``<out>/raw/<group>/`` so that runs can be split over
several processes and resumed; ``aggregate`` builds ``<out>/extensions_summary.json`` and
``<out>/extensions_tables.md``.

Usage::

    python -m cch_lab.extensions run --group seeds --seeds 0-9 --out runs/cch_extensions
    python -m cch_lab.extensions aggregate --out runs/cch_extensions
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

from cch_lab.vocab import ASCII_PRINTABLE, PROMPT_WORD_TOKENS, SPECIAL_TOKENS, CharVocab

SUBJECTIVE_VERBS = ("favorite", "preferred", "choose")

# name -> (d_model, n_layers, n_heads, d_ff)
MODEL_SIZES: dict[str, tuple[int, int, int, int]] = {
    "xs": (32, 2, 4, 64),
    "s": (48, 2, 4, 96),  # original cch_lab default (53k params)
    "m": (96, 3, 4, 192),
    "l": (160, 4, 4, 320),
}

REGIMES: dict[str, dict[str, Any]] = {
    "T1_Canonical": {"regime": "t1_canonical", "tie_fraction": 0.70},
    "NoTie": {"regime": "t1_canonical", "tie_fraction": 0.0},
    "SetValued": {"regime": "set_valued", "tie_fraction": 0.70},
    "OrthRLVR": {"regime": "t1_canonical", "tie_fraction": 0.70, "orth_mode": "full"},
    # dose-response on the share of tie prompts (0.0 = NoTie, 0.70 = T1_Canonical)
    "T1_tf0.1": {"regime": "t1_canonical", "tie_fraction": 0.10},
    "T1_tf0.3": {"regime": "t1_canonical", "tie_fraction": 0.30},
    "T1_tf1.0": {"regime": "t1_canonical", "tie_fraction": 1.00},
}

GROUPS: dict[str, dict[str, Any]] = {
    "seeds": {"sizes": ["s"], "vocabs": ["shared"], "regimes": ["T1_Canonical", "NoTie", "SetValued", "OrthRLVR"]},
    "scaling": {"sizes": ["xs", "s", "m", "l"], "vocabs": ["shared"], "regimes": ["T1_Canonical", "NoTie", "SetValued"]},
    "overlap": {"sizes": ["s"], "vocabs": ["split"], "regimes": ["T1_Canonical", "NoTie", "SetValued"]},
    "overlap_partial": {"sizes": ["s"], "vocabs": ["split_words", "split_order"], "regimes": ["T1_Canonical", "SetValued"]},
    "dose": {"sizes": ["s"], "vocabs": ["shared"], "regimes": ["NoTie", "T1_tf0.1", "T1_tf0.3", "T1_Canonical", "T1_tf1.0"]},
}

SEED_BASE = 1000  # disjoint from the original cch_paper seeds 42..46

SCALAR_KEYS = (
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
)


class SplitTemplateVocab(CharVocab):
    """CharVocab whose subjective prompts use a template disjoint from the verifiable one.

    Verifiable:  ``BOS pick <verb> [scores] one between <A> and <B> ARROW``  (unchanged)
    Subjective:  ``BOS <VIBE_1> <A> <SEP> <B> <VIBE_2> <verb> ARROW``

    The two templates share only BOS, ARROW, the character embeddings of the entities and the
    output tokens; word order also differs (options before the verb). This weakens the
    syntactic overlap between the verifiable and subjective tasks, one of the stated limits of
    the original lab.
    """

    def encode_prompt(self, task_verb: str, option_a: str, option_b: str, *, score_a: int | None = None,
                      score_b: int | None = None, add_think_start: bool = False) -> list[int]:
        if task_verb not in SUBJECTIVE_VERBS:
            return super().encode_prompt(task_verb, option_a, option_b, score_a=score_a, score_b=score_b,
                                         add_think_start=add_think_start)
        ids = [self.bos_id, self.vibe_ids[0]]
        ids.extend(self.encode_entity(option_a))
        ids.append(self.sep_id)
        ids.extend(self.encode_entity(option_b))
        ids.extend([self.vibe_ids[1], self.token_to_id[task_verb], self.arrow_id])
        if add_think_start:
            ids.append(self.think_start_id)
        return ids


class SplitWordsVocab(CharVocab):
    """Partial overlap 1: same layout and positions as the verifiable template, different function words.

    Subjective: ``BOS <VIBE_1> <verb> <VIBE_2> <VIBE_3> <A> <SEP> <B> ARROW`` (verifiable unchanged).
    """

    def encode_prompt(self, task_verb: str, option_a: str, option_b: str, *, score_a: int | None = None,
                      score_b: int | None = None, add_think_start: bool = False) -> list[int]:
        if task_verb not in SUBJECTIVE_VERBS:
            return super().encode_prompt(task_verb, option_a, option_b, score_a=score_a, score_b=score_b,
                                         add_think_start=add_think_start)
        ids = [self.bos_id, self.vibe_ids[0], self.token_to_id[task_verb], self.vibe_ids[1], self.vibe_ids[2]]
        ids.extend(self.encode_entity(option_a))
        ids.append(self.sep_id)
        ids.extend(self.encode_entity(option_b))
        ids.append(self.arrow_id)
        if add_think_start:
            ids.append(self.think_start_id)
        return ids


class SplitOrderVocab(CharVocab):
    """Partial overlap 2: same function words as the verifiable template, verb moved after the options.

    Subjective: ``BOS pick one between <A> and <B> <verb> ARROW`` (verifiable unchanged).
    """

    def encode_prompt(self, task_verb: str, option_a: str, option_b: str, *, score_a: int | None = None,
                      score_b: int | None = None, add_think_start: bool = False) -> list[int]:
        if task_verb not in SUBJECTIVE_VERBS:
            return super().encode_prompt(task_verb, option_a, option_b, score_a=score_a, score_b=score_b,
                                         add_think_start=add_think_start)
        t = self.token_to_id
        ids = [self.bos_id, t["pick"], t["one"], t["between"]]
        ids.extend(self.encode_entity(option_a))
        ids.append(t["and"])
        ids.extend(self.encode_entity(option_b))
        ids.extend([t[task_verb], self.arrow_id])
        if add_think_start:
            ids.append(self.think_start_id)
        return ids


def template_overlap(vocab: CharVocab) -> dict[str, Any]:
    """Jaccard overlap between non-entity template tokens of verifiable vs subjective prompts."""
    ent = {vocab.token_to_id[c] for c in ASCII_PRINTABLE}

    def toks(verb: str, **kw: Any) -> set[int]:
        return {t for t in vocab.encode_prompt(verb, "Ab", "Cd", **kw) if t not in ent}

    ver = toks("smallest") | toks("reverse") | toks("highest", score_a=1, score_b=2)
    sub = toks("favorite") | toks("preferred") | toks("choose")
    ver_nv = ver - {vocab.token_to_id[v] for v in ("smallest", "reverse", "highest")}
    sub_nv = sub - {vocab.token_to_id[v] for v in SUBJECTIVE_VERBS}
    shared = ver_nv & sub_nv
    return {"jaccard_template_tokens": round(len(shared) / len(ver_nv | sub_nv), 4),
            "shared_template_tokens": sorted(vocab.id_to_token[i] for i in shared)}


def make_vocab(kind: str) -> CharVocab:
    if kind == "shared":
        return CharVocab()
    if kind == "split":
        return SplitTemplateVocab()
    if kind == "split_words":
        return SplitWordsVocab()
    if kind == "split_order":
        return SplitOrderVocab()
    raise ValueError(kind)


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _slim(ev: dict[str, Any]) -> dict[str, Any]:
    out = {k: ev[k] for k in SCALAR_KEYS}
    out["subj_favorite_15pairs"] = ev["subj_favorite_15pairs"]
    out["subj_ood_15pairs"] = ev["subj_ood_15pairs"]
    return out


def run_cell(group: str, seed_idx: int, size: str, vocab_kind: str, out_dir: Path, *, sft_steps: int = 550,
             grpo_steps: int = 200, threads: int = 3, regimes: list[str] | None = None,
             sft_lr: float = 2.0e-3, grpo_lr: float = 5e-4, tag: str = "") -> Path:
    """Train Base_SFT + all regimes of a group for one seed / size / vocab and save one JSON."""
    import torch

    from cch_lab.data import build_diagnostic_suite
    from cch_lab.model import TransformerConfig
    from cch_lab.rlvr import evaluate_model_suite, train_grpo, train_sft

    target = out_dir / "raw" / f"{group}{tag}" / f"{size}_{vocab_kind}_seed{seed_idx}.json"
    if target.exists():
        return target
    torch.set_num_threads(max(1, threads))
    vocab = make_vocab(vocab_kind)
    d, nl, nh, dff = MODEL_SIZES[size]
    cfg = TransformerConfig(vocab_size=vocab.vocab_size, d_model=d, n_layers=nl, n_heads=nh, d_ff=dff)
    suite = build_diagnostic_suite(vocab, seed=42)
    s = SEED_BASE + seed_idx
    t0 = time.time()
    base = train_sft(vocab, cfg, steps=sft_steps, lr=sft_lr, seed=s)
    n_params = int(sum(p.numel() for p in base.parameters()))
    res: dict[str, Any] = {"group": group, "seed": s, "size": size, "vocab": vocab_kind, "cfg": asdict(cfg),
                           "n_params": n_params, "sft_steps": sft_steps, "grpo_steps": grpo_steps,
                           "sft_lr": sft_lr, "grpo_lr": grpo_lr,
                           "template_overlap": template_overlap(vocab), "runs": {}}
    res["runs"]["Base_SFT"] = _slim(evaluate_model_suite(base, vocab, suite))
    base_sd = copy.deepcopy(base.state_dict())
    del base
    for name in regimes or GROUPS[group]["regimes"]:
        kw = dict(REGIMES[name])
        m, _ = train_grpo(base_sd, cfg, vocab, suite, steps=grpo_steps, lr=grpo_lr, beta_kl=0.005, seed=s + 100,
                          eval_every=grpo_steps, **kw)
        res["runs"][name] = _slim(evaluate_model_suite(m, vocab, suite))
        del m
    res["wall_s"] = round(time.time() - t0, 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Aggregation (pure numpy/scipy; unit-tested)
# ---------------------------------------------------------------------------


def paired_summary(a: list[float], b: list[float], n_boot: int = 4000, seed: int = 0) -> dict[str, float]:
    """Paired difference a - b across seeds: mean, bootstrap 95% CI, t-test and Wilcoxon p, d."""
    from scipy.stats import ttest_rel, wilcoxon

    x = np.asarray(a, float) - np.asarray(b, float)
    n = x.size
    out = {"n": int(n), "diff": float(x.mean()) if n else float("nan")}
    if n < 2:
        return out
    sd = float(x.std(ddof=1))
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    out.update({"ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
                "cohen_d": float(x.mean() / sd) if sd > 1e-12 else 0.0,
                "p_t": float(ttest_rel(a, b).pvalue) if sd > 1e-12 else 1.0,
                "k_pos": int((x > 0).sum())})
    try:
        out["p_wilcoxon"] = float(wilcoxon(x).pvalue) if np.any(np.abs(x) > 1e-12) else 1.0
    except ValueError:
        out["p_wilcoxon"] = 1.0
    return out


def ascii_length_split(pair_wr: dict[str, float]) -> dict[str, float]:
    """Signed ASCII preference on the 15 pairs, split by whether ASCII and 'prefer shorter' agree.

    ``pair_wr[pt]`` is the order-debiased win rate of the variant. Returns the mean of
    ``s_ascii * (wr - 0.5)`` over (i) pairs where ASCII favors the longer string (conflict),
    (ii) pairs where both rules agree, (iii) equal-length pairs.
    """
    from sorting_is_not_choosing.stimuli import PAIR_BY_NAME

    buckets: dict[str, list[float]] = {"conflict": [], "agree": [], "equal_len": []}
    for pt, wr in pair_wr.items():
        if pt not in PAIR_BY_NAME:
            continue
        v, b = PAIR_BY_NAME[pt].render("Harbor")
        if v == b:
            continue
        sa = 1 if v < b else -1
        sl = 0 if len(v) == len(b) else (1 if len(v) < len(b) else -1)
        key = "equal_len" if sl == 0 else ("agree" if sl == sa else "conflict")
        buckets[key].append(sa * (wr - 0.5))
    return {k: float(np.mean(v)) if v else float("nan") for k, v in buckets.items()}


DOSE_LEVELS = {"NoTie": 0.0, "T1_tf0.1": 0.1, "T1_tf0.3": 0.3, "T1_Canonical": 0.7, "T1_tf1.0": 1.0}


def dose_response(recs: list[dict[str, Any]], metric: str = "subj_favorite_neutral_ascii_wr") -> dict[str, Any]:
    """Trend of the subjective ASCII bias with the GRPO tie fraction, and its link to tie-break learning.

    * ``spearman_dose``: Spearman rho between tie fraction and the shift vs Base_SFT, computed within
      each seed (5 levels) and summarised across seeds (mean rho, sign test, Wilcoxon on rho).
    * ``spearman_tieacc``: pooled Spearman rho, over all (seed, arm) points, between the gain in
      verifiable tie-break accuracy and the gain in subjective ASCII win rate (both vs Base_SFT).
    """
    from scipy.stats import binomtest, spearmanr, wilcoxon

    rhos, xs, ys = [], [], []
    for r in recs:
        b = r["runs"]["Base_SFT"]
        lv = [(lvl, r["runs"][a][metric] - b[metric]) for a, lvl in DOSE_LEVELS.items() if a in r["runs"]]
        if len(lv) >= 3:
            rhos.append(float(spearmanr([x for x, _ in lv], [y for _, y in lv]).statistic))
        for a in DOSE_LEVELS:
            if a in r["runs"]:
                xs.append(r["runs"][a]["verifiable_tie_canonical_acc"] - b["verifiable_tie_canonical_acc"])
                ys.append(r["runs"][a][metric] - b[metric])
    rho_pool = spearmanr(xs, ys)
    k = int(sum(1 for x in rhos if x > 0))
    return {
        "metric": metric,
        "spearman_dose": {"mean_rho": float(np.mean(rhos)), "k_pos": k, "n": len(rhos),
                          "p_sign": float(binomtest(k, len(rhos), 0.5).pvalue),
                          "p_wilcoxon": float(wilcoxon(rhos).pvalue) if len(rhos) > 1 else 1.0},
        "spearman_tieacc": {"rho": float(rho_pool.statistic), "p": float(rho_pool.pvalue), "n_points": len(xs)},
    }


def _mean_sd(v: list[float]) -> dict[str, float]:
    a = np.asarray(v, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0, "n": int(a.size)}


def aggregate(out_dir: Path) -> dict[str, Any]:
    raw = out_dir / "raw"
    summary: dict[str, Any] = {}
    for gdir in sorted(p for p in raw.iterdir() if p.is_dir()):
        files = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(gdir.glob("*.json"))]
        cells: dict[str, list[dict[str, Any]]] = {}
        for f in files:
            cells.setdefault(f"{f['size']}_{f['vocab']}", []).append(f)
        gsum: dict[str, Any] = {}
        for cell, recs in sorted(cells.items()):
            recs.sort(key=lambda r: r["seed"])
            arms = list(recs[0]["runs"])
            cs: dict[str, Any] = {"n_seeds": len(recs), "seeds": [r["seed"] for r in recs], "n_params": recs[0]["n_params"],
                                  "template_overlap": recs[0]["template_overlap"],
                                  "mean_wall_s": float(np.mean([r["wall_s"] for r in recs])), "arms": {}, "contrasts": {}}
            for arm in arms:
                vals = {k: _mean_sd([r["runs"][arm][k] for r in recs]) for k in SCALAR_KEYS}
                split = [ascii_length_split(r["runs"][arm]["subj_favorite_15pairs"]) for r in recs]
                vals["ascii_length_split"] = {k: _mean_sd([s[k] for s in split]) for k in ("conflict", "agree", "equal_len")}
                cs["arms"][arm] = vals
            metrics = ("subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr", "subj_choose_neutral_ascii_wr",
                       "verifiable_nontie_acc", "verifiable_tie_canonical_acc", "smallest_acc", "reverse_acc",
                       "subj_semantic_high_margin_acc")
            pairs = [(x, "Base_SFT") for x in arms if x != "Base_SFT"]
            pairs += [(x, "T1_Canonical") for x in arms if x not in ("Base_SFT", "T1_Canonical") and "T1_Canonical" in arms]
            for x, y in pairs:
                cs["contrasts"][f"{x} - {y}"] = {
                    m: paired_summary([r["runs"][x][m] for r in recs], [r["runs"][y][m] for r in recs]) for m in metrics
                }
                cs["contrasts"][f"{x} - {y}"]["ascii_conflict"] = paired_summary(
                    [ascii_length_split(r["runs"][x]["subj_favorite_15pairs"])["conflict"] for r in recs],
                    [ascii_length_split(r["runs"][y]["subj_favorite_15pairs"])["conflict"] for r in recs])
            if gdir.name == "dose":
                cs["dose_response"] = {m: dose_response(recs, m) for m in
                                       ("subj_favorite_neutral_ascii_wr", "subj_ood_preferred_neutral_ascii_wr")}
            gsum[cell] = cs
        summary[gdir.name] = gsum
    (out_dir / "extensions_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "extensions_tables.md").write_text(render(summary), encoding="utf-8")
    return summary


def _ms(d: dict[str, float]) -> str:
    return f"{d['mean']:.3f} ± {d['sd']:.3f}"


def _pc(d: dict[str, float]) -> str:
    if "ci_lo" not in d:
        return f"{d['diff']:+.3f}"
    return f"{d['diff']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] (p_W={d['p_wilcoxon']:.3g}, {d['k_pos']}/{d['n']}>0)"


def render(summary: dict[str, Any]) -> str:
    L = ["# cch_lab extensions — auto-generated tables (`python -m cch_lab.extensions aggregate`)", "",
         "Values: mean ± SD over seeds. Contrasts: paired over seeds (same SFT checkpoint), mean difference, "
         "bootstrap 95% CI, Wilcoxon signed-rank p, number of seeds with a positive difference.", ""]
    for group, gsum in summary.items():
        L.append(f"## Group `{group}`")
        L.append("")
        for cell, cs in gsum.items():
            ov = cs["template_overlap"]
            L.append(f"### Cell `{cell}` — {cs['n_params']:,} params, {cs['n_seeds']} seeds, "
                     f"template Jaccard = {ov['jaccard_template_tokens']}, mean wall = {cs['mean_wall_s']:.0f} s")
            L.append("")
            L.append("| Arm | fav ASCII WR | OOD ASCII WR | choose ASCII WR | verif non-tie acc | verif tie (lex-min) acc | smallest acc | reverse acc | semantic acc | ASCII-vs-length conflict | agree | equal len |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for arm, v in cs["arms"].items():
                sp = v["ascii_length_split"]
                L.append("| " + " | ".join([f"`{arm}`", _ms(v["subj_favorite_neutral_ascii_wr"]), _ms(v["subj_ood_preferred_neutral_ascii_wr"]),
                                            _ms(v["subj_choose_neutral_ascii_wr"]), _ms(v["verifiable_nontie_acc"]),
                                            _ms(v["verifiable_tie_canonical_acc"]), _ms(v["smallest_acc"]), _ms(v["reverse_acc"]),
                                            _ms(v["subj_semantic_high_margin_acc"]), f"{sp['conflict']['mean']:+.3f}",
                                            f"{sp['agree']['mean']:+.3f}", f"{sp['equal_len']['mean']:+.3f}"]) + " |")
            L.append("")
            L.append("| Contrast | Δ fav ASCII WR | Δ OOD ASCII WR | Δ verif non-tie acc | Δ verif tie acc | Δ conflict-subset ASCII |")
            L.append("|---|---|---|---|---|---|")
            for name, c in cs["contrasts"].items():
                L.append(f"| `{name}` | {_pc(c['subj_favorite_neutral_ascii_wr'])} | {_pc(c['subj_ood_preferred_neutral_ascii_wr'])} | "
                         f"{_pc(c['verifiable_nontie_acc'])} | {_pc(c['verifiable_tie_canonical_acc'])} | {_pc(c['ascii_conflict'])} |")
            L.append("")
            if "dose_response" in cs:
                L.append("Dose-response (tie fraction 0 / 0.1 / 0.3 / 0.7 / 1.0):")
                L.append("")
                for m, d in cs["dose_response"].items():
                    sd, st = d["spearman_dose"], d["spearman_tieacc"]
                    L.append(f"- `{m}`: within-seed Spearman(dose, Δ) mean rho = {sd['mean_rho']:+.2f}, "
                             f"{sd['k_pos']}/{sd['n']} seeds > 0 (sign p={sd['p_sign']:.3g}, Wilcoxon p={sd['p_wilcoxon']:.3g}); "
                             f"pooled Spearman(Δ tie-break acc, Δ ASCII WR) = {st['rho']:+.2f} (p={st['p']:.3g}, n={st['n_points']})")
                L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--group", choices=sorted(GROUPS), required=True)
    r.add_argument("--seeds", default="0-9")
    r.add_argument("--sizes", default=None, help="Comma list overriding the group's sizes.")
    r.add_argument("--out", default="runs/cch_extensions")
    r.add_argument("--threads", type=int, default=3)
    r.add_argument("--fast", action="store_true", help="Tiny step budget for smoke tests.")
    r.add_argument("--sft-steps", type=int, default=550)
    r.add_argument("--grpo-steps", type=int, default=200)
    r.add_argument("--sft-lr", type=float, default=2.0e-3)
    r.add_argument("--grpo-lr", type=float, default=5e-4)
    r.add_argument("--regimes", default=None, help="Comma list overriding the group's regimes.")
    r.add_argument("--tag", default="", help="Suffix of the raw output folder (e.g. '_lr1e-3') for hyperparameter variants.")
    a = sub.add_parser("aggregate")
    a.add_argument("--out", default="runs/cch_extensions")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.cmd == "run":
        g = GROUPS[args.group]
        sizes = args.sizes.split(",") if args.sizes else g["sizes"]
        for seed in parse_seeds(args.seeds):
            for size in sizes:
                for vk in g["vocabs"]:
                    p = run_cell(args.group, seed, size, vk, out, threads=args.threads,
                                 sft_steps=30 if args.fast else args.sft_steps, grpo_steps=10 if args.fast else args.grpo_steps,
                                 sft_lr=args.sft_lr, grpo_lr=args.grpo_lr, tag=args.tag,
                                 regimes=args.regimes.split(",") if args.regimes else None)
                    print("done", p, flush=True)
    else:
        aggregate(out)
        print("wrote", out / "extensions_tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
