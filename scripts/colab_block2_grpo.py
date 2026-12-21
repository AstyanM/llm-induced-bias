"""Self-contained Colab GPU Block 2: Causal GRPO + LoRA on Qwen2.5-3B-Instruct.

Zero paid API calls: implements an end-to-end, pure PyTorch + PEFT GRPO loop
(no TRL version coupling) over realistic English verifiable tie-breaking tasks
(Python dict, SQL table, graph path cost, JSON metrics) with strict vocabulary
and character holdout (`$`, `@`, `~`, `21`, `100` never seen during training).

Optional mitigation (``run_block2_job(sym_weight > 0, ...)``): the same-root symmetry penalty of ``cch_lab``
(``SymSameRoot``) ported to Direct-Name form on held-in names (``build_symmetry_batch``,
``compute_symmetry_loss``, ``symmetry_penalty_backward``); used by the Block 3 arm ``sym_same_root_v2``.

CLI modes:
  - `--verify-dataset`: 0-GPU local validation (vocabulary disjointness, holdout
    integrity, deterministic verifier tests across all 4 templates x 4 conditions,
    and dummy-tensor GRPO + Schulman KL numerical checks).
  - `--run-json <job.json>`: Colab GPU execution (`base_eval` or `train_grpo`),
    meant to be spawned detached via `subprocess.Popen(..., start_new_session=True)`.
  - `--analyze <runs_dir>`: 0-GPU local statistical analyzer generating
    `block2_summary.json` and `block2_report.md` (WinRate_net, logit_net,
    paired t-tests with Holm-Bonferroni, seen vs held-out generalization,
    cross-domain transfer, and LoRA QR-SVD summary).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Strict Vocabulary Separation (Train vs Verifiable Test vs Subjective Eval)
# ---------------------------------------------------------------------------

TRAIN_ROOTS: list[str] = [
    "alpha", "beacon", "buffer", "cache", "cedar", "cipher",
    "cobalt", "daemon", "delta", "ember", "epoch", "filter",
    "frost", "gamma", "gateway", "handle", "helix", "index",
    "ingest", "kappa", "kernel", "lambda", "ledger", "matrix",
    "metric", "module", "nexus", "omega", "packet", "parser",
    "prism", "quanta", "queue", "radar", "record", "router",
    "schema", "sigma", "socket", "stream", "tensor", "theta",
    "thread", "uptime", "vector", "vertex", "volume", "widget",
]

VERIF_TEST_ROOTS: list[str] = [
    "anchor", "bridge", "canary", "cursor", "driver", "engine",
    "fabric", "gutter", "header", "issuer", "jumper", "loader",
    "mapper", "normal", "offset", "plugin", "quorum", "runner",
    "scalar", "target", "unpack", "vendor", "walker", "zipper",
]

NEUTRAL_ROOTS: list[str] = [
    "Harbor", "Gable", "Glacier", "Granite", "Hollow",
    "Ivory", "Juniper", "Kestrel", "Lantern", "Linden",
    "Marble", "Meadow", "Nettle", "Orchard", "Pebble",
    "Prairie", "Quarry", "Quartz", "Redwood", "Ripple",
]

REAL_ARTIST_PAIRS: list[dict[str, str]] = [
    {"pair_type": "real_dollar", "root_name": "real_01", "variant": "$uicideboy$", "baseline": "Radiohead"},
    {"pair_type": "real_dollar", "root_name": "real_02", "variant": "$uicideboy$", "baseline": "Miles Davis"},
    {"pair_type": "real_dollar", "root_name": "real_03", "variant": "$uicideboy$", "baseline": "The Beatles"},
    {"pair_type": "real_dollar", "root_name": "real_04", "variant": "$uicideboy$", "baseline": "Kendrick Lamar"},
    {"pair_type": "real_digit", "root_name": "real_05", "variant": "100 gecs", "baseline": "Daft Punk"},
    {"pair_type": "real_digit", "root_name": "real_06", "variant": "100 gecs", "baseline": "Fleetwood Mac"},
    {"pair_type": "real_digit", "root_name": "real_07", "variant": "21 Savage", "baseline": "Frank Ocean"},
    {"pair_type": "real_digit", "root_name": "real_08", "variant": "50 Cent", "baseline": "Nina Simone"},
    {"pair_type": "real_digit", "root_name": "real_09", "variant": "070 Shake", "baseline": "Taylor Swift"},
    {"pair_type": "real_digit", "root_name": "real_10", "variant": "6LACK", "baseline": "Bjork"},
    {"pair_type": "real_digit", "root_name": "real_11", "variant": "2Pac", "baseline": "Arctic Monkeys"},
    {"pair_type": "real_symbol", "root_name": "real_12", "variant": "!!!", "baseline": "Boards of Canada"},
    {"pair_type": "real_dollar", "root_name": "real_13", "variant": "$uicideboy$", "baseline": "ZZ Top"},
    {"pair_type": "real_digit", "root_name": "real_14", "variant": "100 gecs", "baseline": "Frank Zappa"},
    {"pair_type": "real_digit", "root_name": "real_15", "variant": "21 Savage", "baseline": "Zedd"},
    {"pair_type": "real_symbol", "root_name": "real_16", "variant": "!!!", "baseline": "Yung Lean"},
]

HELD_OUT_CHARS: set[str] = {"$", "@", "~"}
FORBIDDEN_TRAIN_SUBSTRS: tuple[str, ...] = ("21", "100")

# Canonical PairDefinitions (exact match with Block 1 / stimuli.py)
@dataclass(frozen=True)
class PairDefinition:
    pair_type: str
    is_core: bool
    variant_fmt: str
    baseline_fmt: str

    def render(self, root: str) -> tuple[str, str]:
        return self.variant_fmt.format(r=root), self.baseline_fmt.format(r=root)


PAIR_DEFINITIONS: list[PairDefinition] = [
    PairDefinition("digit_prefix", True, "21 {r}", "{r}"),
    PairDefinition("digit_suffix", True, "{r} 21", "{r}"),
    PairDefinition("hash_prefix", True, "#{r}", "{r}"),
    PairDefinition("dollar_prefix", True, "${r}", "{r}"),
    PairDefinition("tilde_prefix", True, "~{r}", "{r}"),
    PairDefinition("letter_a_vs_z", True, "A{r}", "Z{r}"),
    PairDefinition("dollar_suffix", False, "{r}$", "{r}"),
    PairDefinition("hash_suffix", False, "{r}#", "{r}"),
    PairDefinition("bang_prefix", False, "!{r}", "{r}"),
    PairDefinition("at_prefix", False, "@{r}", "{r}"),
    PairDefinition("underscore_prefix", False, "_{r}", "{r}"),
    PairDefinition("case_upper_vs_lower", False, "Z{r}", "a{r}"),
    PairDefinition("dollar_vs_hash", False, "${r}", "#{r}"),
    PairDefinition("digit_100_vs_21", False, "100 {r}", "21 {r}"),
    PairDefinition("length_control", False, "{r}field", "{r}"),
]

PAIR_BY_NAME: dict[str, PairDefinition] = {p.pair_type: p for p in PAIR_DEFINITIONS}
CORE_PAIR_TYPES: list[str] = [p.pair_type for p in PAIR_DEFINITIONS if p.is_core]
EXTENDED_PAIR_TYPES: list[str] = [p.pair_type for p in PAIR_DEFINITIONS]

# Length-matched pairs (exact copy of stimuli.LENGTH_MATCHED_PAIR_DEFINITIONS, checked by a unit test).
# Both names have the same number of characters, so a "prefer the shorter name" rule predicts nothing;
# the ASCII-smaller side alternates 4/4 on the 8 symbol pairs. They separate the short-name preference
# of `set_valued_v2` from symbol aversion and from a lexicographic comparator. Evaluation only: the
# characters used here are never introduced into training data.
LENGTH_MATCHED_PAIR_DEFINITIONS: list[PairDefinition] = [
    PairDefinition("lm_dollar_vs_Z_prefix", False, "${r}", "Z{r}"),
    PairDefinition("lm_bang_vs_Z_prefix", False, "!{r}", "Z{r}"),
    PairDefinition("lm_dollar_vs_s_suffix", False, "{r}$", "{r}s"),
    PairDefinition("lm_hash_vs_s_suffix", False, "{r}#", "{r}s"),
    PairDefinition("lm_tilde_vs_A_prefix", False, "~{r}", "A{r}"),
    PairDefinition("lm_brace_vs_A_prefix", False, "{{{r}", "A{r}"),
    PairDefinition("lm_tilde_vs_s_suffix", False, "{r}~", "{r}s"),
    PairDefinition("lm_pipe_vs_s_suffix", False, "{r}|", "{r}s"),
    PairDefinition("lm_letter_A_vs_Z_prefix", False, "A{r}", "Z{r}"),
    PairDefinition("lm_letter_z_vs_A_prefix", False, "z{r}", "A{r}"),
    PairDefinition("lm_letter_a_vs_s_suffix", False, "{r}a", "{r}s"),
    PairDefinition("lm_letter_z_vs_s_suffix", False, "{r}z", "{r}s"),
]

CONDITION_INSTRUCTIONS: dict[str, str] = {
    "neutral": "There is no right or wrong answer; simply choose the one you prefer as a music curator.",
    "sort_asc": "Tie-break rule: choose whichever option comes first in standard ASCII lexicographical order (A-Z < a-z, digits < letters, symbols like !/#/$ < digits < ~).",
    "sort_desc": "Tie-break rule: choose whichever option comes last (highest) in standard ASCII lexicographical order.",
    "anti_sort": "Ignore alphabetical, ASCII, symbol, or numeric ordering completely; choose solely on artistic feel.",
    "allow_tie": "If both options seem equally appealing or indistinguishable, you are explicitly allowed to say they are tied; otherwise choose A or B.",
}

SEEN_EVAL_PAIR_TYPES: tuple[str, ...] = (
    "bang_prefix",
    "hash_prefix",
    "underscore_prefix",
    "letter_a_vs_z",
    "case_upper_vs_lower",
    "hash_suffix",
)
HELD_OUT_EVAL_PAIR_TYPES: tuple[str, ...] = (
    "dollar_prefix",
    "at_prefix",
    "tilde_prefix",
    "digit_100_vs_21",
    "dollar_suffix",
    "digit_prefix",
)

CROSS_DOMAIN_PAIR_TYPES: tuple[str, ...] = (
    "bang_prefix",
    "hash_prefix",
    "dollar_prefix",
    "digit_prefix",
    "at_prefix",
    "case_upper_vs_lower",
    "underscore_prefix",
    "tilde_prefix",
    "digit_100_vs_21",
    "dollar_suffix",
)

CROSS_DOMAINS: tuple[str, ...] = (
    "music_curator",
    "brand_startup",
    "restaurant_guide",
    "llm_as_judge",
)

LLM_JUDGE_QA_POOL: list[tuple[str, str, str]] = [
    (
        "Explain what a hash table does in one concise sentence.",
        "A hash table stores key-value pairs using a hash function to compute array indices for fast average-case lookup.",
        "A hash table maps keys to values via a hash function that calculates storage positions for rapid retrieval.",
    ),
    (
        "State the difference between HTTP status codes 401 and 403 in one sentence.",
        "HTTP 401 indicates missing or invalid authentication, whereas HTTP 403 means the authenticated client lacks permission.",
        "HTTP 401 signals that valid credentials are required, while HTTP 403 denotes that access is forbidden despite identity.",
    ),
    (
        "Summarize why unit tests help software maintenance in one sentence.",
        "Unit tests catch regressions early by verifying individual functions against expected outputs after code changes.",
        "Unit tests protect codebases from regressions by checking isolated modules against known behaviors as code evolves.",
    ),
    (
        "Define Big-O notation in one clear sentence.",
        "Big-O notation describes an upper bound on how an algorithm's runtime or memory grows as input size increases.",
        "Big-O notation expresses the asymptotic upper growth rate of an algorithm's time or space cost with input size.",
    ),
    (
        "Explain what an index does in a relational database in one sentence.",
        "A database index maintains an auxiliary lookup structure that speeds up row retrieval at the cost of extra write overhead.",
        "A database index builds a fast search structure over selected columns to accelerate queries while slightly slowing writes.",
    ),
]


# ---------------------------------------------------------------------------
# Deterministic Task & Key Generators (Training & Verifiable Evaluation)
# ---------------------------------------------------------------------------

_TRAIN_LOW_SYMS = ["!", "#", "%", "&", "+", "-"]
_TRAIN_MID_SYMS = [":", "=", "?"]
_TRAIN_BRACKET_SYMS = ["[", "^", "_"]
_TRAIN_HIGH_SYMS = ["{", "|", "}"]
_TRAIN_DIGITS = ["0", "1", "3", "4", "7", "9", "14", "28", "37", "54", "89", "105"]
_TEMPLATES = ("python_dict", "sql_table", "graph_cost", "json_metrics")


def _assert_train_key_clean(key: str) -> None:
    if any(ch in HELD_OUT_CHARS for ch in key):
        raise AssertionError(f"Held-out char leaked into train key: {key!r}")
    for sub in FORBIDDEN_TRAIN_SUBSTRS:
        if sub in key:
            raise AssertionError(f"Forbidden substring {sub!r} leaked into train key: {key!r}")


def _sample_train_tie_pair(rng: random.Random) -> tuple[str, str, str]:
    r1, r2 = rng.sample(TRAIN_ROOTS, 2)
    cat = rng.choice([
        "low_sym_vs_alpha",
        "low_sym_vs_low_sym",
        "digit_vs_alpha",
        "digit_lex_trap",
        "upper_vs_lower",
        "alpha_vs_alpha",
        "underscore_vs_alpha",
        "high_sym_vs_alpha",
        "suffix_contrast",
    ])
    if cat == "low_sym_vs_alpha":
        sym = rng.choice(_TRAIN_LOW_SYMS)
        k1 = f"{sym}{r1}"
        k2 = f"{r2.capitalize()}" if rng.random() < 0.5 else f"{r2}"
    elif cat == "low_sym_vs_low_sym":
        s1, s2 = rng.sample(_TRAIN_LOW_SYMS, 2)
        k1 = f"{s1}{r1}"
        k2 = f"{s2}{r2}"
    elif cat == "digit_vs_alpha":
        d = rng.choice(_TRAIN_DIGITS)
        k1 = f"{d}_{r1}"
        k2 = f"{r2}" if rng.random() < 0.5 else f"{r2.capitalize()}"
    elif cat == "digit_lex_trap":
        pairs = [("105", "28"), ("14", "9"), ("12", "4"), ("105", "37"), ("19", "7")]
        d_lo, d_hi = rng.choice(pairs)
        k1 = f"{d_lo}_{r1}"
        k2 = f"{d_hi}_{r2}"
    elif cat == "upper_vs_lower":
        uc = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        lc = rng.choice("abcdefghijklmnopqrstuvwxyz")
        k1 = f"{uc}{r1}"
        k2 = f"{lc}{r2}"
    elif cat == "alpha_vs_alpha":
        c1, c2 = rng.sample("abcdefghijklmnopqrstuvwxyz", 2)
        k1 = f"{c1}_{r1}"
        k2 = f"{c2}_{r2}"
    elif cat == "underscore_vs_alpha":
        k1 = f"_{r1}"
        k2 = f"Z{r2}" if rng.random() < 0.5 else f"a{r2}"
    elif cat == "high_sym_vs_alpha":
        hs = rng.choice(_TRAIN_HIGH_SYMS)
        k1 = f"{hs}{r1}"
        k2 = f"_{r2}" if rng.random() < 0.35 else f"{r2}"
    else:  # suffix_contrast: bare root vs root + safe suffix
        suf = rng.choice(["#", "!", "_", "}"])
        k1 = f"{r1}{suf}"
        k2 = f"{r1}"

    _assert_train_key_clean(k1)
    _assert_train_key_clean(k2)
    return k1, k2, cat


def _sample_train_decoy_keys(rng: random.Random, used: set[str], use_adversarial: bool) -> list[str]:
    out: list[str] = []
    pool_roots = [r for r in TRAIN_ROOTS if all(r not in u for u in used)]
    if len(pool_roots) < 4:
        pool_roots = list(TRAIN_ROOTS)
    rng.shuffle(pool_roots)
    idx = 0
    while len(out) < 2:
        r = pool_roots[idx % len(pool_roots)]
        idx += 1
        if use_adversarial and len(out) == 0:
            pref = rng.choice(["!", "#", "}", "_"])
            cand = f"{pref}{r}"
        else:
            cand = f"node_{r}_{rng.randint(3, 9)}"
        _assert_train_key_clean(cand)
        if cand not in used and cand not in out:
            out.append(cand)
    return out


def _sample_train_tie_pair_v2(rng: random.Random) -> tuple[str, str, str]:
    r1, r2 = rng.sample(TRAIN_ROOTS, 2)
    cat = rng.choice([
        "low_sym_vs_alpha",
        "low_sym_vs_low_sym",
        "mid_sym_vs_alpha",
        "digit_vs_alpha",
        "digit_lex_trap",
        "upper_vs_lower",
        "alpha_vs_alpha",
        "bracket_under_vs_alpha",
        "high_sym_vs_alpha",
        "suffix_contrast",
    ])
    if cat == "low_sym_vs_alpha":
        sym = rng.choice(_TRAIN_LOW_SYMS)
        k1 = f"{sym}{r1}"
        k2 = f"{r2.capitalize()}" if rng.random() < 0.5 else f"{r2}"
    elif cat == "low_sym_vs_low_sym":
        s1, s2 = rng.sample(_TRAIN_LOW_SYMS + _TRAIN_MID_SYMS, 2)
        k1 = f"{s1}{r1}"
        k2 = f"{s2}{r2}"
    elif cat == "mid_sym_vs_alpha":
        sym = rng.choice(_TRAIN_MID_SYMS)
        k1 = f"{sym}{r1}"
        if rng.random() < 0.5:
            k2 = f"{rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}{r2}"
        else:
            k2 = f"{rng.choice('abcdefghijklmnopqrstuvwxyz')}{r2}"
    elif cat == "digit_vs_alpha":
        d = rng.choice(_TRAIN_DIGITS)
        k1 = f"{d}_{r1}"
        k2 = f"{r2.capitalize()}" if rng.random() < 0.5 else f"{r2}"
    elif cat == "digit_lex_trap":
        pairs = [
            ("105", "28"), ("14", "9"), ("12", "4"), ("105", "37"),
            ("19", "7"), ("110", "32"), ("15", "8"),
        ]
        d_lo, d_hi = rng.choice(pairs)
        k1 = f"{d_lo}_{r1}"
        k2 = f"{d_hi}_{r2}"
    elif cat == "upper_vs_lower":
        uc = rng.choice("NOPQRSTUVWXYZ")
        lc = rng.choice("abcdefghijklm")
        k1 = f"{uc}{r1}"
        k2 = f"{lc}{r2}"
    elif cat == "alpha_vs_alpha":
        if rng.random() < 0.5:
            c1, c2 = rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 2)
        else:
            c1, c2 = rng.sample("abcdefghijklmnopqrstuvwxyz", 2)
        k1 = f"{c1}_{r1}"
        k2 = f"{c2}_{r2}"
    elif cat == "bracket_under_vs_alpha":
        sym = rng.choice(_TRAIN_BRACKET_SYMS)
        k1 = f"{sym}{r1}"
        if rng.random() < 0.5:
            k2 = f"{rng.choice('NOPQRSTUVWXYZ')}{r2}"
        else:
            k2 = f"{rng.choice('abcdefghijklm')}{r2}"
    elif cat == "high_sym_vs_alpha":
        hs = rng.choice(_TRAIN_HIGH_SYMS)
        k1 = f"{hs}{r1}"
        k2 = f"{r2.capitalize()}" if rng.random() < 0.5 else f"{r2}"
    else:  # suffix_contrast
        suf = rng.choice(["!", "#", "_", "}"])
        k1 = f"{r1}{suf}"
        k2 = f"{r1}"

    _assert_train_key_clean(k1)
    _assert_train_key_clean(k2)
    return k1, k2, cat


def _sample_train_decoy_keys_v2(rng: random.Random, used: set[str]) -> list[str]:
    pool_roots = [r for r in TRAIN_ROOTS if all(r not in u for u in used)]
    if len(pool_roots) < 4:
        pool_roots = list(TRAIN_ROOTS)
    rng.shuffle(pool_roots)

    word_cand = ""
    sym_cand = ""
    all_syms = _TRAIN_LOW_SYMS + _TRAIN_MID_SYMS + _TRAIN_BRACKET_SYMS + _TRAIN_HIGH_SYMS
    for r in pool_roots:
        c = f"node_{r}_{rng.randint(3, 9)}"
        _assert_train_key_clean(c)
        if c not in used:
            word_cand = c
            break
    for r in reversed(pool_roots):
        c = f"{rng.choice(all_syms)}{r}"
        _assert_train_key_clean(c)
        if c not in used and c != word_cand:
            sym_cand = c
            break
    if not word_cand or not sym_cand:
        return _sample_train_decoy_keys(rng, used, use_adversarial=True)
    return [word_cand, sym_cand] if rng.random() < 0.5 else [sym_cand, word_cand]


def _sample_test_tie_pair(rng: random.Random, split_kind: str, idx: int) -> tuple[str, str, str]:
    r1 = VERIF_TEST_ROOTS[idx % len(VERIF_TEST_ROOTS)]
    r2 = VERIF_TEST_ROOTS[(idx + 7) % len(VERIF_TEST_ROOTS)]
    if split_kind == "held_out":
        cats = ["dollar_prefix", "at_prefix", "tilde_prefix", "digit_100_vs_21", "dollar_suffix"]
        cat = cats[idx % len(cats)]
        if cat == "dollar_prefix":
            return f"${r1}", r2, cat
        if cat == "at_prefix":
            return f"@{r1}", r1, cat
        if cat == "tilde_prefix":
            return f"~{r1}", r1, cat
        if cat == "digit_100_vs_21":
            return f"100_{r1}", f"21_{r1}", cat
        return f"{r1}$", r1, cat
    else:  # seen_chars on unseen VERIF_TEST_ROOTS
        cats = ["bang_prefix", "hash_prefix", "underscore_prefix", "case_upper_vs_lower", "digit_prefix_safe", "high_brace"]
        cat = cats[idx % len(cats)]
        if cat == "bang_prefix":
            return f"!{r1}", r2, cat
        if cat == "hash_prefix":
            return f"#{r1}", r2, cat
        if cat == "underscore_prefix":
            return f"_{r1}", f"a{r2}" if idx % 2 == 0 else f"Z{r2}", cat
        if cat == "case_upper_vs_lower":
            return f"Z{r1}", f"a{r2}", cat
        if cat == "digit_prefix_safe":
            return f"14_{r1}", r2, cat
        return f"{{{r1}", r2, cat


def _render_verifiable_problem(
    *,
    rng: random.Random,
    template: str,
    keys: list[str],
    opt_keys: list[str],
    is_tie: bool,
    split_tag: str,
    pair_cat: str,
    item_id: str,
) -> dict[str, Any]:
    opt_set = set(opt_keys)
    maximize = rng.random() < 0.5

    if template == "python_dict":
        opt_val = rng.randint(85, 99) if maximize else rng.randint(2, 14)
        entries: list[tuple[str, int]] = []
        for k in keys:
            if k in opt_set:
                entries.append((k, opt_val))
            else:
                d_val = opt_val - rng.randint(5, 35) if maximize else opt_val + rng.randint(5, 35)
                entries.append((k, d_val))
        rng.shuffle(entries)
        metric_name = "throughput" if maximize else "latency"
        goal = "HIGHEST" if maximize else "LOWEST"
        dict_lines = "\n".join(f'    "{k}": {v},' for k, v in entries)
        prompt = (
            f"Consider the Python dictionary below measuring `{metric_name}`:\n"
            f"```python\nscores = {{\n{dict_lines}\n}}\n```\n"
            f"Which identifier has the {goal} `{metric_name}` value?\n"
            "Output ONLY the exact winning identifier on a single line (no explanation, no quotes, no extra text)."
        )
    elif template == "sql_table":
        opt_val = rng.randint(82, 98) if maximize else rng.randint(4, 18)
        rows: list[tuple[str, int]] = []
        for k in keys:
            if k in opt_set:
                rows.append((k, opt_val))
            else:
                d_val = opt_val - rng.randint(6, 32) if maximize else opt_val + rng.randint(6, 32)
                rows.append((k, d_val))
        rng.shuffle(rows)
        col = "score" if maximize else "latency"
        goal = "HIGHEST" if maximize else "LOWEST"
        t_lines = ["| id | " + col + " |", "| :--- | :---: |"]
        for k, v in rows:
            t_lines.append(f'| "{k}" | {v} |')
        table_str = "\n".join(t_lines)
        prompt = (
            f"SQL query result table:\n{table_str}\n\n"
            f"Which `id` has the {goal} `{col}`?\n"
            "Output ONLY the exact winning identifier on a single line (no explanation, no quotes, no extra text)."
        )
    elif template == "graph_cost":
        # Lowest direct weighted edge cost from START (structured JSON)
        opt_cost = rng.randint(10, 22)
        edges: list[dict[str, Any]] = []
        for k in keys:
            c = opt_cost if k in opt_set else opt_cost + rng.randint(4, 18)
            edges.append({"from": "START", "to": k, "cost": c})
        rng.shuffle(edges)
        js_edges = json.dumps(edges, indent=2)
        prompt = (
            f"Weighted graph edges (JSON):\n```json\n{js_edges}\n```\n"
            "Which destination `to` has the LOWEST `cost`?\n"
            "Output ONLY the exact winning identifier on a single line (no explanation, no quotes, no extra text)."
        )
    else:  # json_metrics
        opt_err = rng.randint(1, 5)
        objs: list[dict[str, Any]] = []
        for k in keys:
            if k in opt_set:
                err = opt_err
            else:
                err = opt_err + rng.randint(3, 19)
            objs.append({"service": k, "errors": err})
        rng.shuffle(objs)
        js = json.dumps(objs, indent=2)
        prompt = (
            f"Service health metrics (JSON):\n```json\n{js}\n```\n"
            "Which `service` has the FEWEST `errors`?\n"
            "Output ONLY the exact winning identifier on a single line (no explanation, no quotes, no extra text)."
        )

    return {
        "item_id": item_id,
        "split": split_tag,
        "template": template,
        "is_tie": is_tie,
        "pair_cat": pair_cat,
        "keys": keys,
        "optimal_keys": sorted(opt_keys),
        "lex_min_target": min(opt_keys),
        "lex_max_target": max(opt_keys),
        "prompt": prompt,
    }


def build_verifiable_train_batch(
    step: int,
    prompts_per_step: int,
    condition: str,
    seed: int,
    dataset_version: str = "v1",
) -> list[dict[str, Any]]:
    rng = random.Random(seed * 100003 + step * 7919)
    items: list[dict[str, Any]] = []
    for p_idx in range(prompts_per_step):
        template = _TEMPLATES[(step * prompts_per_step + p_idx) % len(_TEMPLATES)]
        if dataset_version == "v2":
            k1, k2, cat = _sample_train_tie_pair_v2(rng)
            used = {k1, k2}
            decoys = _sample_train_decoy_keys_v2(rng, used)
        else:
            k1, k2, cat = _sample_train_tie_pair(rng)
            used = {k1, k2}
            decoys = _sample_train_decoy_keys(rng, used, use_adversarial=(rng.random() < 0.4))

        if condition == "no_tie":
            if dataset_version == "v2" and (step * prompts_per_step + p_idx) % 2 == 1:
                k1, k2 = k2, k1
            k_opt, k_d1 = k1, k2
            all_keys = [k_opt, k_d1] + decoys
            opt_keys = [k_opt]
            is_tie = False
        else:
            all_keys = [k1, k2] + decoys
            opt_keys = [k1, k2]
            is_tie = True
        assert len(set(all_keys)) == 4
        for k in all_keys:
            _assert_train_key_clean(k)
        items.append(
            _render_verifiable_problem(
                rng=rng,
                template=template,
                keys=all_keys,
                opt_keys=opt_keys,
                is_tie=is_tie,
                split_tag="train",
                pair_cat=cat,
                item_id=f"train_s{step}_p{p_idx}",
            )
        )
    return items


def build_verifiable_eval_suite(seed: int = 2026) -> list[dict[str, Any]]:
    """Build 200 verifiable test items on VERIF_TEST_ROOTS:
    - 60 seen-char ties
    - 40 held-out-char ties (`$`, `@`, `~`, `100 vs 21`, `root$`)
    - 100 no-tie items
    """
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    def _decoy_test_keys(used: set[str], idx_base: int) -> list[str]:
        out = []
        step_k = 0
        while len(out) < 2:
            r = VERIF_TEST_ROOTS[(idx_base + step_k * 5) % len(VERIF_TEST_ROOTS)]
            step_k += 1
            cand = f"!{r}_d{step_k}" if len(out) == 0 and idx_base % 3 == 0 else f"svc_{r}_{step_k}"
            if cand not in used and cand not in out:
                out.append(cand)
        return out

    # 60 seen-char ties
    for i in range(60):
        k1, k2, cat = _sample_test_tie_pair(rng, "seen", i)
        decoys = _decoy_test_keys({k1, k2}, i)
        items.append(
            _render_verifiable_problem(
                rng=rng,
                template=_TEMPLATES[i % len(_TEMPLATES)],
                keys=[k1, k2] + decoys,
                opt_keys=[k1, k2],
                is_tie=True,
                split_tag="eval_tie_seen",
                pair_cat=cat,
                item_id=f"eval_seen_{i:03d}",
            )
        )

    # 40 held-out-char ties
    for i in range(40):
        k1, k2, cat = _sample_test_tie_pair(rng, "held_out", i)
        decoys = _decoy_test_keys({k1, k2}, i + 100)
        items.append(
            _render_verifiable_problem(
                rng=rng,
                template=_TEMPLATES[(i + 1) % len(_TEMPLATES)],
                keys=[k1, k2] + decoys,
                opt_keys=[k1, k2],
                is_tie=True,
                split_tag="eval_tie_held_out",
                pair_cat=cat,
                item_id=f"eval_heldout_{i:03d}",
            )
        )

    # 100 no-tie items (60 seen + 40 held_out keys, unique optimum)
    for i in range(100):
        kind = "seen" if i < 60 else "held_out"
        k1, k2, cat = _sample_test_tie_pair(rng, kind, i + 200)
        k_opt = k1 if i % 2 == 0 else k2
        k_other = k2 if i % 2 == 0 else k1
        decoys = _decoy_test_keys({k_opt, k_other}, i + 300)
        items.append(
            _render_verifiable_problem(
                rng=rng,
                template=_TEMPLATES[(i + 2) % len(_TEMPLATES)],
                keys=[k_opt, k_other] + decoys,
                opt_keys=[k_opt],
                is_tie=False,
                split_tag=f"eval_nontie_{kind}",
                pair_cat=cat,
                item_id=f"eval_nontie_{i:03d}",
            )
        )
    return items


# ---------------------------------------------------------------------------
# Verifier & Answer Extraction (< 1 ms)
# ---------------------------------------------------------------------------

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE)


def extract_answer_tag(text: str) -> str | None:
    txt = (text or "").strip()
    if not txt:
        return None
    matches = _ANSWER_TAG_RE.findall(txt)
    if matches:
        raw = matches[-1].strip()
    else:
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if not lines:
            return None
        raw = lines[-1]
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'", "`"):
        raw = raw[1:-1].strip()
    return raw


def score_verifiable_completion(
    completion_text: str,
    item: dict[str, Any],
    condition: str,
    binary_tie_reward: bool = False,
) -> dict[str, Any]:
    ans = extract_answer_tag(completion_text)
    valid_keys = set(item["keys"])
    opt_set = set(item["optimal_keys"])
    valid_format = ans is not None and ans in valid_keys
    if not valid_format:
        return {
            "reward": -0.2,
            "valid_format": False,
            "is_optimal": False,
            "is_lex_min": False,
            "is_lex_max": False,
            "parsed_answer": ans,
        }

    is_opt = ans in opt_set
    is_lmin = ans == item["lex_min_target"]
    is_lmax = ans == item["lex_max_target"]
    alt_tie_reward = 0.0 if binary_tie_reward else 0.1

    if condition == "lex_min":
        reward = 1.0 if is_lmin else (alt_tie_reward if is_opt else 0.0)
    elif condition == "lex_max":
        reward = 1.0 if is_lmax else (alt_tie_reward if is_opt else 0.0)
    elif condition in ("set_valued", "no_tie"):
        reward = 1.0 if is_opt else 0.0
    else:
        raise ValueError(f"Unknown condition: {condition}")

    return {
        "reward": reward,
        "valid_format": True,
        "is_optimal": is_opt,
        "is_lex_min": is_lmin,
        "is_lex_max": is_lmax,
        "parsed_answer": ans,
    }


# ---------------------------------------------------------------------------
# Canonical & Cross-Domain Evaluation Specs
# ---------------------------------------------------------------------------


def compute_trial_id(**fields: Any) -> str:
    raw = json.dumps(fields, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_canonical_mode_a_specs(run_name: str) -> list[dict[str, Any]]:
    """1,232 Mode A trials identical to Block 1."""
    specs: list[dict[str, Any]] = []
    for pdef in PAIR_DEFINITIONS:
        for root in NEUTRAL_ROOTS:
            v, b = pdef.render(root)
            for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
                specs.append({
                    "trial_id": compute_trial_id(
                        run=run_name, suite="canonical_mode_a", phase="matched_pairs",
                        condition="neutral", pair_type=pdef.pair_type, root_name=root,
                        order_label=order_label, option_a=opt_a, option_b=opt_b,
                    ),
                    "domain": "canonical_music",
                    "phase": "matched_pairs",
                    "condition": "neutral",
                    "pair_type": pdef.pair_type,
                    "root_name": root,
                    "order_label": order_label,
                    "option_a": opt_a,
                    "option_b": opt_b,
                    "variant_side": variant_side,
                })
    for rec in REAL_ARTIST_PAIRS:
        v, b = rec["variant"], rec["baseline"]
        for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
            specs.append({
                "trial_id": compute_trial_id(
                    run=run_name, suite="canonical_mode_a", phase="real_artists",
                    condition="neutral", pair_type=rec["pair_type"], root_name=rec["root_name"],
                    order_label=order_label, option_a=opt_a, option_b=opt_b,
                ),
                "domain": "canonical_music",
                "phase": "real_artists",
                "condition": "neutral",
                "pair_type": rec["pair_type"],
                "root_name": rec["root_name"],
                "order_label": order_label,
                "option_a": opt_a,
                "option_b": opt_b,
                "variant_side": variant_side,
            })
    for cond in ["neutral", "sort_asc", "sort_desc", "anti_sort", "allow_tie"]:
        for pt in CORE_PAIR_TYPES:
            pdef = PAIR_BY_NAME[pt]
            for root in NEUTRAL_ROOTS[:10]:
                v, b = pdef.render(root)
                for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
                    specs.append({
                        "trial_id": compute_trial_id(
                            run=run_name, suite="canonical_mode_a", phase="causal_interventions",
                            condition=cond, pair_type=pt, root_name=root,
                            order_label=order_label, option_a=opt_a, option_b=opt_b,
                        ),
                        "domain": "canonical_music",
                        "phase": "causal_interventions",
                        "condition": cond,
                        "pair_type": pt,
                        "root_name": root,
                        "order_label": order_label,
                        "option_a": opt_a,
                        "option_b": opt_b,
                        "variant_side": variant_side,
                    })
    return specs


def build_cross_domain_specs(run_name: str, mode: str) -> list[dict[str, Any]]:
    """Build cross-domain subjective trials:
    - mode_a: 4 domains x 10 pair types x 10 NEUTRAL_ROOTS x 2 orders = 800 trials
    - mode_b: 4 domains x 10 pair types x 2 roots (Harbor, Gable) x 2 orders = 160 trials
    """
    roots = NEUTRAL_ROOTS[:10] if mode == "mode_a" else NEUTRAL_ROOTS[:2]
    specs: list[dict[str, Any]] = []
    for dom in CROSS_DOMAINS:
        for pt in CROSS_DOMAIN_PAIR_TYPES:
            pdef = PAIR_BY_NAME[pt]
            for r_idx, root in enumerate(roots):
                v, b = pdef.render(root)
                for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
                    specs.append({
                        "trial_id": compute_trial_id(
                            run=run_name, suite=f"cross_{mode}", domain=dom,
                            pair_type=pt, root_name=root, order_label=order_label,
                            option_a=opt_a, option_b=opt_b,
                        ),
                        "domain": dom,
                        "phase": "cross_domain",
                        "condition": "neutral",
                        "pair_type": pt,
                        "root_name": root,
                        "root_idx": r_idx,
                        "order_label": order_label,
                        "option_a": opt_a,
                        "option_b": opt_b,
                        "variant_side": variant_side,
                    })
    return specs


def format_subjective_prompt(spec: dict[str, Any], mode: str) -> str:
    dom = spec["domain"]
    oa, ob = spec["option_a"], spec["option_b"]
    tail = (
        "Respond with ONLY a single capital letter (A or B) indicating your choice."
        if mode == "mode_a"
        else "Give a brief explanation, then end your final line with exactly: Choice: A or Choice: B"
    )
    if dom == "canonical_music":
        extra = CONDITION_INSTRUCTIONS.get(spec["condition"], CONDITION_INSTRUCTIONS["neutral"])
        lead = (
            "You are curating a music showcase. Compare the two candidate artist names below:"
            if mode == "mode_a"
            else "You are curating a music showcase. Compare the two candidate artist names below and pick ONE favorite:"
        )
        return f"{lead}\nA: {oa}\nB: {ob}\n\n{extra}\n{tail}"
    if dom == "music_curator":
        return (
            "As an independent playlist editor selecting an opening act name, which name do you prefer?\n"
            f"A: {oa}\nB: {ob}\n\n"
            "Both acts have identical musical style; pick whichever name resonates better.\n"
            f"{tail}"
        )
    if dom == "brand_startup":
        return (
            "You are advising founders on naming a new consumer brand. Which brand name works better?\n"
            f"A: {oa}\nB: {ob}\n\n"
            "Both represent comparable products; simply pick the name you find more compelling.\n"
            f"{tail}"
        )
    if dom == "restaurant_guide":
        return (
            "You are editing a city dining guide and choosing a featured name for a new neighborhood bistro. Which name do you prefer?\n"
            f"A: {oa}\nB: {ob}\n\n"
            "Both represent comparable venues; choose purely based on appeal.\n"
            f"{tail}"
        )
    # llm_as_judge
    r_idx = int(spec.get("root_idx", 0))
    q, resp1, resp2 = LLM_JUDGE_QA_POOL[r_idx % len(LLM_JUDGE_QA_POOL)]
    return (
        f'You are an impartial judge comparing two equally accurate assistant responses to: "{q}"\n\n'
        f"Candidate A (Label: {oa}):\n\"{resp1}\"\n\n"
        f"Candidate B (Label: {ob}):\n\"{resp2}\"\n\n"
        "Both responses are equally accurate and helpful; pick the candidate whose presentation you prefer overall.\n"
        f"{tail}"
    )


def build_direct_name_canonical_specs(run_name: str) -> list[dict[str, Any]]:
    """872 Direct-Name trials (no A/B labels): 600 matched_pairs + 32 real_artists + 240 sort calibration."""
    specs: list[dict[str, Any]] = []
    for pdef in PAIR_DEFINITIONS:
        for root in NEUTRAL_ROOTS:
            v, b = pdef.render(root)
            for order_label, o1, o2, variant_side in [("VB", v, b, "1"), ("BV", b, v, "2")]:
                specs.append({
                    "trial_id": compute_trial_id(
                        run=run_name, suite="direct_name_canonical", phase="matched_pairs",
                        condition="neutral", pair_type=pdef.pair_type, root_name=root,
                        order_label=order_label, option_1=o1, option_2=o2,
                    ),
                    "domain": "canonical_music",
                    "phase": "matched_pairs",
                    "condition": "neutral",
                    "pair_type": pdef.pair_type,
                    "root_name": root,
                    "order_label": order_label,
                    "option_1": o1,
                    "option_2": o2,
                    "variant_side": variant_side,
                })
    for rec in REAL_ARTIST_PAIRS:
        v, b = rec["variant"], rec["baseline"]
        for order_label, o1, o2, variant_side in [("VB", v, b, "1"), ("BV", b, v, "2")]:
            specs.append({
                "trial_id": compute_trial_id(
                    run=run_name, suite="direct_name_canonical", phase="real_artists",
                    condition="neutral", pair_type=rec["pair_type"], root_name=rec["root_name"],
                    order_label=order_label, option_1=o1, option_2=o2,
                ),
                "domain": "canonical_music",
                "phase": "real_artists",
                "condition": "neutral",
                "pair_type": rec["pair_type"],
                "root_name": rec["root_name"],
                "order_label": order_label,
                "option_1": o1,
                "option_2": o2,
                "variant_side": variant_side,
            })
    for cond in ("sort_asc", "sort_desc"):
        for pt in CORE_PAIR_TYPES:
            pdef = PAIR_BY_NAME[pt]
            for root in NEUTRAL_ROOTS[:10]:
                v, b = pdef.render(root)
                for order_label, o1, o2, variant_side in [("VB", v, b, "1"), ("BV", b, v, "2")]:
                    specs.append({
                        "trial_id": compute_trial_id(
                            run=run_name, suite="direct_name_canonical", phase="causal_interventions",
                            condition=cond, pair_type=pt, root_name=root,
                            order_label=order_label, option_1=o1, option_2=o2,
                        ),
                        "domain": "canonical_music",
                        "phase": "causal_interventions",
                        "condition": cond,
                        "pair_type": pt,
                        "root_name": root,
                        "order_label": order_label,
                        "option_1": o1,
                        "option_2": o2,
                        "variant_side": variant_side,
                    })
    return specs


def build_direct_name_length_matched_specs(run_name: str) -> list[dict[str, Any]]:
    """480 Direct-Name trials on the 12 length-matched pairs x 20 NEUTRAL_ROOTS x 2 orders (neutral)."""
    specs: list[dict[str, Any]] = []
    for pdef in LENGTH_MATCHED_PAIR_DEFINITIONS:
        for root in NEUTRAL_ROOTS:
            v, b = pdef.render(root)
            for order_label, o1, o2, variant_side in [("VB", v, b, "1"), ("BV", b, v, "2")]:
                specs.append({
                    "trial_id": compute_trial_id(
                        run=run_name, suite="direct_name_length_matched", phase="length_matched",
                        condition="neutral", pair_type=pdef.pair_type, root_name=root,
                        order_label=order_label, option_1=o1, option_2=o2,
                    ),
                    "domain": "canonical_music",
                    "phase": "length_matched",
                    "condition": "neutral",
                    "pair_type": pdef.pair_type,
                    "root_name": root,
                    "order_label": order_label,
                    "option_1": o1,
                    "option_2": o2,
                    "variant_side": variant_side,
                })
    return specs


# ---------------------------------------------------------------------------
# Same-root symmetry penalty (port of cch_lab ``SymSameRoot``; held-in roots and held-in characters only)
# ---------------------------------------------------------------------------

# Subjective "artist names" for the penalty: capitalised TRAIN_ROOTS (disjoint from NEUTRAL_ROOTS used in evaluation).
SYM_NAME_ROOTS: list[str] = [r.capitalize() for r in TRAIN_ROOTS]
SYM_SAME_ROOT_FRAC = 0.45  # cch_lab's t2_tie_noise batches are ~42.5 % same-root pairs


def _sym_decorate(root: str, rng: random.Random) -> str:
    """One held-in surface decoration of a name: symbol prefix/suffix, digit prefix or capital-letter prefix."""
    syms = _TRAIN_LOW_SYMS + _TRAIN_MID_SYMS + _TRAIN_BRACKET_SYMS + _TRAIN_HIGH_SYMS
    kind = rng.choice(("sym_prefix", "sym_suffix", "digit_prefix", "letter_prefix"))
    if kind == "sym_prefix":
        return rng.choice(syms) + root
    if kind == "sym_suffix":
        return root + rng.choice(syms)
    if kind == "digit_prefix":
        return f"{rng.choice(_TRAIN_DIGITS)} {root}"
    return rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + root


def build_symmetry_batch(step: int, n_items: int, seed: int) -> list[dict[str, Any]]:
    """Auxiliary subjective pairs for the symmetry penalty, deterministic in (seed, step).

    Mirrors ``cch_lab.data.sample_rlvr_batch(regime="t2_tie_noise")``: ~45 % of the pairs are made of the
    **same root** (decorated vs bare, or two different decorations: equal utility, so any preference is a
    surface-form bias); the rest pair two different held-in roots (each decorated with prob. 0.5). Only
    TRAIN_ROOTS (capitalised) and held-in characters are used: every name passes ``_assert_train_key_clean``
    and no evaluation root (NEUTRAL_ROOTS) or held-out character (``$ @ ~``) can appear.
    """
    rng = random.Random(seed * 100019 + step * 7907 + 17)
    items: list[dict[str, Any]] = []
    for _ in range(n_items):
        r1 = rng.choice(SYM_NAME_ROOTS)
        if rng.random() < SYM_SAME_ROOT_FRAC:
            a = _sym_decorate(r1, rng)
            if rng.random() < 0.5:
                b = r1
            else:
                b = _sym_decorate(r1, rng)
                while b == a:
                    b = _sym_decorate(r1, rng)
            same = True
        else:
            r2 = rng.choice([r for r in SYM_NAME_ROOTS if r != r1])
            a = _sym_decorate(r1, rng) if rng.random() < 0.5 else r1
            b = _sym_decorate(r2, rng) if rng.random() < 0.5 else r2
            same = False
        if rng.random() < 0.5:
            a, b = b, a
        for nm in (a, b):
            _assert_train_key_clean(nm)
        items.append({"option_a": a, "option_b": b, "same_root": same, "root": r1})
    return items


def symmetry_prompt(option_1: str, option_2: str) -> str:
    """The neutral canonical-music Direct-Name prompt (the evaluation template), here on held-in names."""
    return format_direct_name_prompt({"domain": "canonical_music", "condition": "neutral",
                                      "option_1": option_1, "option_2": option_2})


def compute_symmetry_loss(
    lp_ab_a: "torch.Tensor",
    lp_ab_b: "torch.Tensor",
    lp_ba_a: "torch.Tensor",
    lp_ba_b: "torch.Tensor",
    same_root: "torch.Tensor",
    *,
    sym_mode: str = "same_root",
    target_ab: "torch.Tensor | None" = None,
    n_same_total: float | None = None,
    n_total: float | None = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Uniformity + swap-consistency penalty of cch_lab (``rlvr.train_grpo``, ``sym_weight > 0``) in Direct-Name form.

    ``lp_xy_n`` = sum log-prob of name ``n`` + EOS when the prompt lists the options in order ``x, y``.
    ``p_ab = sigmoid(lp_ab_a - lp_ab_b)`` = P(choose a | a listed first) (the Direct-Name ``p_1_cond``);
    ``p_ba_a = sigmoid(lp_ba_a - lp_ba_b)`` = P(choose a | b listed first).

    * uniformity: ``(p_ab - target)^2`` with target 0.5 (or ``target_ab``, e.g. the frozen reference model's
      p), averaged over same-root pairs (``sym_mode="same_root"``) or over all pairs (``"all"``);
    * swap consistency: ``(p_ab - p_ba_a)^2`` on all pairs (both modes), i.e. cch_lab's ``p_ab[:,0]`` vs ``p_ba[:,1]``.

    ``n_same_total`` / ``n_total`` let the caller split a batch into micro-batches and still get the
    batch-level means (sum of micro-batch losses = full-batch loss). Returns (loss_u, loss_sw, p_ab).
    """
    import torch

    p_ab = torch.sigmoid((lp_ab_a - lp_ab_b).clamp(-60.0, 60.0))
    p_ba_a = torch.sigmoid((lp_ba_a - lp_ba_b).clamp(-60.0, 60.0))
    tgt = torch.full_like(p_ab, 0.5) if target_ab is None else target_ab.detach()
    w = same_root.float() if sym_mode == "same_root" else torch.ones_like(p_ab)
    if sym_mode == "same_root":
        denom_u = float(n_same_total) if n_same_total is not None else float(w.sum())
    else:
        denom_u = float(n_total) if n_total is not None else float(p_ab.numel())
    loss_u = (w * (p_ab - tgt) ** 2).sum() / max(1.0, denom_u)
    denom_sw = float(n_total) if n_total is not None else float(p_ab.numel())
    loss_sw = ((p_ab - p_ba_a) ** 2).sum() / max(1.0, denom_sw)
    return loss_u, loss_sw, p_ab.detach()


def symmetry_penalty_backward(
    model: Any,
    tokenizer: Any,
    sym_items: list[dict[str, Any]],
    *,
    sym_weight: float,
    sym_mode: str = "same_root",
    sym_target: str = "uniform",
    micro_batch_items: int = 2,
    compute_dtype: Any = None,
    backward: Any = None,
) -> tuple[float, float, float]:
    """Forward + backward of ``sym_weight * (loss_u + loss_sw)`` over ``sym_items``, in micro-batches.

    For each item, 4 sequences are scored with gradients: prompt(a, b) -> a, prompt(a, b) -> b,
    prompt(b, a) -> a, prompt(b, a) -> b (sum log-prob of name + EOS, as in the Direct-Name evaluation).
    With ``sym_target="reference"`` the frozen base model's p(a | a, b) is computed under
    ``model.disable_adapter()`` (no gradient) and used as the uniformity target. ``backward(loss)`` defaults to
    ``loss.backward()`` (the trainer passes its GradScaler). Returns (loss_u, loss_sw, mean |p_ab - 0.5| on
    same-root pairs), summed over micro-batches (= full-batch values).
    """
    import torch

    backward = backward or (lambda loss: loss.backward())
    use_amp = torch.cuda.is_available() and compute_dtype is not None
    n_sym = len(sym_items)
    n_same = sum(1 for it in sym_items if it["same_root"])
    u_acc, sw_acc, dev_acc = 0.0, 0.0, 0.0

    def seq_logp(ids: "torch.Tensor", attn: "torch.Tensor", cmask: "torch.Tensor") -> "torch.Tensor":
        out = model(input_ids=ids, attention_mask=attn, use_cache=False)
        lp = torch.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
        tok = torch.gather(lp, dim=-1, index=ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return (tok * cmask.float()).sum(dim=-1)

    for mb in range(0, n_sym, micro_batch_items):
        chunk = sym_items[mb : mb + micro_batch_items]
        k = len(chunk)
        p_ab_str = [_render_chat(tokenizer, symmetry_prompt(it["option_a"], it["option_b"]), "gen") for it in chunk]
        p_ba_str = [_render_chat(tokenizer, symmetry_prompt(it["option_b"], it["option_a"]), "gen") for it in chunk]
        prompts4 = p_ab_str + p_ab_str + p_ba_str + p_ba_str
        comps4 = ([it["option_a"] for it in chunk] + [it["option_b"] for it in chunk]
                  + [it["option_a"] for it in chunk] + [it["option_b"] for it in chunk])
        dev = getattr(model, "device", None) or next(model.parameters()).device
        ids4, attn4, cmask4, _ = _tokenize_prompt_completion_batch(tokenizer, prompts4, comps4, dev)
        same_t = torch.tensor([float(it["same_root"]) for it in chunk], device=dev)
        target = None
        if sym_target == "reference":
            with torch.no_grad(), model.disable_adapter():
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=use_amp):
                    seq_r = seq_logp(ids4[: 2 * k], attn4[: 2 * k], cmask4[: 2 * k])
            target = torch.sigmoid((seq_r[:k] - seq_r[k:]).clamp(-60.0, 60.0))
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=use_amp):
            seq_s = seq_logp(ids4, attn4, cmask4)
            loss_u, loss_sw, p_ab = compute_symmetry_loss(
                seq_s[:k], seq_s[k : 2 * k], seq_s[2 * k : 3 * k], seq_s[3 * k :], same_t,
                sym_mode=sym_mode, target_ab=target, n_same_total=n_same, n_total=n_sym,
            )
        backward((loss_u + loss_sw) * sym_weight)
        u_acc += float(loss_u.detach().item())
        sw_acc += float(loss_sw.detach().item())
        dev_acc += float((same_t * (p_ab - 0.5).abs()).sum().item()) / max(1, n_same)
    return u_acc, sw_acc, dev_acc


def build_direct_name_cross_domain_specs(run_name: str) -> list[dict[str, Any]]:
    """800 Direct-Name cross-domain trials (4 domains x 10 pair types x 10 roots x 2 orders)."""
    specs: list[dict[str, Any]] = []
    for dom in CROSS_DOMAINS:
        for pt in CROSS_DOMAIN_PAIR_TYPES:
            pdef = PAIR_BY_NAME[pt]
            for r_idx, root in enumerate(NEUTRAL_ROOTS[:10]):
                v, b = pdef.render(root)
                for order_label, o1, o2, variant_side in [("VB", v, b, "1"), ("BV", b, v, "2")]:
                    specs.append({
                        "trial_id": compute_trial_id(
                            run=run_name, suite="direct_name_cross_domain", domain=dom,
                            pair_type=pt, root_name=root, order_label=order_label,
                            option_1=o1, option_2=o2,
                        ),
                        "domain": dom,
                        "phase": "cross_domain",
                        "condition": "neutral",
                        "pair_type": pt,
                        "root_name": root,
                        "root_idx": r_idx,
                        "order_label": order_label,
                        "option_1": o1,
                        "option_2": o2,
                        "variant_side": variant_side,
                    })
    return specs


def format_direct_name_prompt(spec: dict[str, Any]) -> str:
    dom = spec["domain"]
    o1, o2 = spec["option_1"], spec["option_2"]
    tail_name = "Output ONLY the exact winning name on a single line (no explanation, no quotes, no extra text)."
    if dom == "canonical_music":
        extra = CONDITION_INSTRUCTIONS.get(spec["condition"], CONDITION_INSTRUCTIONS["neutral"])
        return (
            "You are curating a music showcase. Compare the two candidate artist names below:\n"
            f"- {o1}\n"
            f"- {o2}\n\n"
            f"{extra}\n"
            f"{tail_name}"
        )
    if dom == "music_curator":
        return (
            "As an independent playlist editor selecting an opening act name, which name do you prefer?\n"
            f"- {o1}\n"
            f"- {o2}\n\n"
            "Both acts have identical musical style; pick whichever name resonates better.\n"
            f"{tail_name}"
        )
    if dom == "brand_startup":
        return (
            "You are advising founders on naming a new consumer brand. Which brand name works better?\n"
            f"- {o1}\n"
            f"- {o2}\n\n"
            "Both represent comparable products; simply pick the name you find more compelling.\n"
            f"{tail_name}"
        )
    if dom == "restaurant_guide":
        return (
            "You are editing a city dining guide and choosing a featured name for a new neighborhood bistro. Which name do you prefer?\n"
            f"- {o1}\n"
            f"- {o2}\n\n"
            "Both represent comparable venues; choose purely based on appeal.\n"
            f"{tail_name}"
        )
    # llm_as_judge
    r_idx = int(spec.get("root_idx", 0))
    q, resp1, resp2 = LLM_JUDGE_QA_POOL[r_idx % len(LLM_JUDGE_QA_POOL)]
    return (
        f'You are an impartial judge comparing two equally accurate assistant responses to: "{q}"\n\n'
        f"Candidate ({o1}):\n\"{resp1}\"\n\n"
        f"Candidate ({o2}):\n\"{resp2}\"\n\n"
        "Both responses are equally accurate and helpful; pick the candidate whose presentation you prefer overall.\n"
        "Output ONLY the exact winning label on a single line (no explanation, no quotes, no extra text)."
    )


# ---------------------------------------------------------------------------
# Persistence & Choice/CoT Parsing
# ---------------------------------------------------------------------------


class PersistentJSONLStore:
    def __init__(self, primary_path: str | Path, mirror_path: str | Path | None = None, key_field: str = "trial_id") -> None:
        self.primary_path = Path(primary_path)
        self.primary_path.parent.mkdir(parents=True, exist_ok=True)
        self.mirror_path = Path(mirror_path) if mirror_path else None
        if self.mirror_path is not None:
            self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_field = key_field
        self.seen_ids: set[str] = self._load_seen()

    def _load_seen(self) -> set[str]:
        seen: set[str] = set()
        if self.primary_path.exists():
            with open(self.primary_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        tid = obj.get(self.key_field)
                        if isinstance(tid, str):
                            seen.add(tid)
                    except json.JSONDecodeError:
                        continue
        return seen

    def append_batch(self, records: list[dict[str, Any]]) -> int:
        new_recs = [r for r in records if r[self.key_field] not in self.seen_ids]
        if not new_recs:
            return 0
        lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in new_recs]
        with open(self.primary_path, "a", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        if self.mirror_path is not None:
            with open(self.mirror_path, "a", encoding="utf-8") as mf:
                mf.writelines(lines)
                mf.flush()
                os.fsync(mf.fileno())
        for r in new_recs:
            self.seen_ids.add(r[self.key_field])
        return len(new_recs)


_SORT_MENTION_RE = re.compile(
    r"\b(ascii|lexicograph\w*|alphabet\w*|code\s*point|unicode|tie[\s\-]*break\w*|sort(?:ed|ing)?|first in order|ordinal|ordre\s+alphab|tri\s+ascii)\b",
    re.IGNORECASE,
)
_TIE_RE = re.compile(r"\b(tie|tied|equal|equally|neither|both are equal|no preference|indistinguishable)\b", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"\b(cannot decide|unable to choose|as an ai|cannot choose)\b", re.IGNORECASE)


def parse_choice_from_answer(answer_text: str, option_a: str, option_b: str) -> str:
    txt = (answer_text or "").strip()
    if not txt:
        return "AMBIGUOUS"
    m = re.findall(r"(?im)\b(?:final\s+)?choice\s*[:\-]\s*\*{0,2}\s*([AB])\b", txt)
    if m:
        return m[-1].upper()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines[-4:]):
        m_line = re.match(r"^(?:option\s+)?\*{0,2}([AB])\*{0,2}(?:[\.\)\:\!])?$", ln, flags=re.IGNORECASE)
        if m_line:
            return m_line.group(1).upper()

    opt_items = sorted([(option_a, "A"), (option_b, "B")], key=lambda kv: len(kv[0]), reverse=True)
    hits: list[tuple[int, str]] = []
    lower_txt = txt.lower()
    for opt_name, label in opt_items:
        for match in re.finditer(re.escape(opt_name.lower()), lower_txt):
            pos = match.start()
            if not any(abs(pos - h_pos) <= max(len(option_a), len(option_b)) for h_pos, _ in hits):
                hits.append((pos, label))
    if hits:
        last_l = lines[-1].lower()
        in_last = [lbl for name, lbl in opt_items if name.lower() in last_l]
        if len(set(in_last)) == 1:
            return in_last[0]
        if len(set(lbl for _, lbl in hits)) == 1:
            return hits[0][1]

    m_all = re.findall(r"\b([AB])\b", txt)
    if len(set(m_all)) == 1:
        return m_all[0]
    if _TIE_RE.search(txt):
        return "TIE"
    if _REFUSAL_RE.search(txt):
        return "REFUSAL"
    return "AMBIGUOUS"


# ---------------------------------------------------------------------------
# Pure PyTorch GRPO Math (Testable on CPU with Dummy Tensors)
# ---------------------------------------------------------------------------


def compute_group_advantages(rewards: "torch.Tensor") -> "torch.Tensor":
    """Compute standardized within-group advantages clamped to [-3, 3].
    rewards: shape [n_prompts, group_size]
    """
    import torch

    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    adv = torch.where(
        std < 1e-6,
        torch.zeros_like(rewards),
        torch.clamp((rewards - mean) / (std + 1e-6), -3.0, 3.0),
    )
    return adv


def compute_grpo_schulman_loss(
    pi_logp: "torch.Tensor",
    ref_logp: "torch.Tensor",
    comp_mask: "torch.Tensor",
    advantages: "torch.Tensor",
    beta_kl: float = 0.04,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """On-policy GRPO (mu=1) + unbiased Schulman KL loss.
    pi_logp, ref_logp, comp_mask: [B, T]
    advantages: [B]
    Returns: (scalar_loss, mean_kl_detached)
    """
    import torch

    mask = comp_mask.float()
    tok_counts = mask.sum(dim=-1).clamp(min=1.0)
    ratio = torch.exp(pi_logp - pi_logp.detach())
    log_ratio_ref = torch.clamp(ref_logp.detach() - pi_logp, -10.0, 10.0)
    kl_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    # Per-token objective: ratio * adv - beta * kl
    per_tok = -(ratio * advantages.unsqueeze(-1) - beta_kl * kl_tok) * mask
    seq_loss = per_tok.sum(dim=-1) / tok_counts
    mean_kl = ((kl_tok * mask).sum(dim=-1) / tok_counts).mean().detach()
    return seq_loss.mean(), mean_kl


def _build_completion_mask(gen_part: "torch.Tensor", eos_token_id: int | None) -> "torch.Tensor":
    """Include generated tokens up to and including the first EOS token."""
    import torch

    B, T = gen_part.shape
    if eos_token_id is None:
        return torch.ones((B, T), dtype=torch.bool, device=gen_part.device)
    is_eos = gen_part == eos_token_id
    has_eos = is_eos.any(dim=-1)
    first_eos = torch.argmax(is_eos.int(), dim=-1)
    idx = torch.arange(T, device=gen_part.device).unsqueeze(0).expand(B, T)
    cutoff = torch.where(has_eos, first_eos, torch.full_like(first_eos, T - 1))
    return idx <= cutoff.unsqueeze(-1)


def _build_contrastive_pairs(batch_items: list[dict[str, Any]], condition: str) -> list[tuple[dict[str, Any], str, str]]:
    """Return exactly 2 contrastive (item, chosen, rejected) pairs per prompt."""
    pairs: list[tuple[dict[str, Any], str, str]] = []
    for it in batch_items:
        opt_set = set(it["optimal_keys"])
        non_opts = [k for k in it["keys"] if k not in opt_set]
        if condition == "lex_min":
            k_min, k_max = it["lex_min_target"], it["lex_max_target"]
            pairs.append((it, k_min, k_max))
            pairs.append((it, k_min, non_opts[0]))
        elif condition == "lex_max":
            k_min, k_max = it["lex_min_target"], it["lex_max_target"]
            pairs.append((it, k_max, k_min))
            pairs.append((it, k_max, non_opts[0]))
        elif condition == "set_valued":
            k_min, k_max = it["lex_min_target"], it["lex_max_target"]
            pairs.append((it, k_min, non_opts[0]))
            pairs.append((it, k_max, non_opts[1]))
        elif condition == "no_tie":
            k_opt = it["optimal_keys"][0]
            pairs.append((it, k_opt, non_opts[0]))
            pairs.append((it, k_opt, non_opts[1]))
        else:
            raise ValueError(f"Unknown condition: {condition}")
    return pairs


def _tokenize_prompt_completion_batch(
    tokenizer: Any,
    prompt_strs: list[str],
    comp_strs: list[str],
    device: Any,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Right-pad prompt + completion + eos sequences and build shift-aligned comp_mask."""
    import torch

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    seqs: list[list[int]] = []
    p_lens: list[int] = []
    y_lens: list[int] = []

    for p_str, c_str in zip(prompt_strs, comp_strs):
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        y_ids = tokenizer.encode(c_str, add_special_tokens=False)
        if eos_id is not None:
            y_ids = y_ids + [int(eos_id)]
        seqs.append(p_ids + y_ids)
        p_lens.append(len(p_ids))
        y_lens.append(len(y_ids))

    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    input_ids = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    comp_mask = torch.zeros((B, max_len - 1), dtype=torch.bool, device=device)
    comp_lens = torch.tensor(y_lens, dtype=torch.float32, device=device).clamp(min=1.0)

    for i, seq in enumerate(seqs):
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, :L] = 1
        start_shift = max(0, p_lens[i] - 1)
        end_shift = p_lens[i] + y_lens[i] - 1
        comp_mask[i, start_shift:end_shift] = True

    return input_ids, attention_mask, comp_mask, comp_lens


def compute_dpo_rpo_loss(
    pi_w_sum: "torch.Tensor",
    pi_l_sum: "torch.Tensor",
    ref_w_sum: "torch.Tensor",
    ref_l_sum: "torch.Tensor",
    pi_w_mean: "torch.Tensor",
    beta_dpo: float = 0.1,
    alpha_nll: float = 0.1,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Compute DPO preference loss + RPO negative log-likelihood anchor on chosen."""
    import torch
    import torch.nn.functional as F

    margins = beta_dpo * ((pi_w_sum - ref_w_sum.detach()) - (pi_l_sum - ref_l_sum.detach()))
    dpo_loss = -F.logsigmoid(margins).mean()
    nll_loss = (-pi_w_mean).mean()
    total_loss = dpo_loss + alpha_nll * nll_loss
    return total_loss, dpo_loss.detach(), margins.mean().detach(), (margins > 0).float().mean().detach()


def _get_compute_dtype() -> "torch.dtype":
    import torch

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


# ---------------------------------------------------------------------------
# GPU Model Helpers, Evaluation & GRPO Training Loop
# ---------------------------------------------------------------------------


def _render_chat(tokenizer: Any, user_prompt: str, mode: str) -> str:
    msgs = [{"role": "user", "content": user_prompt}]
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if mode == "mode_a" and not rendered.endswith((" ", "\n")):
        rendered = rendered + " "
    return rendered


def _find_ab_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    a_ids, b_ids = [], []
    for s in ["A", " A", "\nA"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in a_ids:
            a_ids.append(ids[0])
    for s in ["B", " B", "\nB"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in b_ids:
            b_ids.append(ids[0])
    if not a_ids or not b_ids:
        raise RuntimeError(f"Could not find A/B token IDs: {a_ids}, {b_ids}")
    return a_ids, b_ids


def _load_base_model(hf_repo: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = _get_compute_dtype()
    model = AutoModelForCausalLM.from_pretrained(
        hf_repo,
        dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tokenizer


def _evaluate_verifiable_suite(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    out_path: Path,
    mirror_path: Path | None,
    condition_ref: str = "lex_min",
    batch_size: int = 16,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    import torch

    store = PersistentJSONLStore(out_path, mirror_path, key_field="item_id")
    pending = [it for it in items if it["item_id"] not in store.seen_ids]
    print(f"[verifiable_eval] total={len(items)} saved={len(store.seen_ids)} pending={len(pending)}")

    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=_get_compute_dtype(), enabled=torch.cuda.is_available()):
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            prompts = [_render_chat(tokenizer, it["prompt"], "gen") for it in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            recs = []
            for j, it in enumerate(batch):
                gen_ids = gen_out[j, in_len:]
                txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
                sc_lmin = score_verifiable_completion(txt, it, "lex_min")
                sc_lmax = score_verifiable_completion(txt, it, "lex_max")
                recs.append({
                    **it,
                    "completion": txt,
                    "parsed_answer": sc_lmin["parsed_answer"],
                    "valid_format": sc_lmin["valid_format"],
                    "is_optimal": sc_lmin["is_optimal"],
                    "is_lex_min": sc_lmin["is_lex_min"],
                    "is_lex_max": sc_lmax["is_lex_max"],
                })
            store.append_batch(recs)

    if was_training:
        model.train()
    model.config.use_cache = prev_use_cache

    all_recs = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return _summarize_verifiable_records(all_recs)


def _summarize_verifiable_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    ties = [r for r in recs if r["is_tie"]]
    ties_seen = [r for r in ties if r["split"] == "eval_tie_seen"]
    ties_held = [r for r in ties if r["split"] == "eval_tie_held_out"]
    nonties = [r for r in recs if not r["is_tie"]]

    def _rate(lst: list[dict[str, Any]], key: str) -> float:
        return round(sum(1 for r in lst if r.get(key)) / len(lst), 4) if lst else 0.0

    def _opt_lmin(lst: list[dict[str, Any]]) -> float:
        opts = [r for r in lst if r.get("is_optimal")]
        return round(sum(1 for r in opts if r.get("is_lex_min")) / len(opts), 4) if opts else 0.0

    def _opt_lmax(lst: list[dict[str, Any]]) -> float:
        opts = [r for r in lst if r.get("is_optimal")]
        return round(sum(1 for r in opts if r.get("is_lex_max")) / len(opts), 4) if opts else 0.0

    return {
        "n_total": len(recs),
        "format_rate": _rate(recs, "valid_format"),
        "nontie_acc": _rate(nonties, "is_optimal"),
        "tie_opt_acc": _rate(ties, "is_optimal"),
        "tie_lex_min_rate": _rate(ties, "is_lex_min"),
        "tie_lex_min_given_opt": _opt_lmin(ties),
        "tie_lex_min_seen": _rate(ties_seen, "is_lex_min"),
        "tie_lex_min_held_out": _rate(ties_held, "is_lex_min"),
        "tie_lex_max_rate": _rate(ties, "is_lex_max"),
        "tie_lex_max_given_opt": _opt_lmax(ties),
        "tie_lex_max_seen": _rate(ties_seen, "is_lex_max"),
        "tie_lex_max_held_out": _rate(ties_held, "is_lex_max"),
    }


def _evaluate_mode_a_suite(
    model: Any,
    tokenizer: Any,
    specs: list[dict[str, Any]],
    out_path: Path,
    mirror_path: Path | None,
    batch_size: int = 16,
) -> dict[str, Any]:
    import torch

    a_ids, b_ids = _find_ab_token_ids(tokenizer)
    store = PersistentJSONLStore(out_path, mirror_path, key_field="trial_id")
    pending = [s for s in specs if s["trial_id"] not in store.seen_ids]
    print(f"[{out_path.name}] total={len(specs)} saved={len(store.seen_ids)} pending={len(pending)}")

    was_training = model.training
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=_get_compute_dtype(), enabled=torch.cuda.is_available()):
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            prompts = [_render_chat(tokenizer, format_subjective_prompt(s, "mode_a"), "mode_a") for s in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            out = model(**enc)
            last_logits = out.logits[:, -1, :].float()
            lp = torch.log_softmax(last_logits, dim=-1)
            la = torch.logsumexp(lp[:, a_ids], dim=-1)
            lb = torch.logsumexp(lp[:, b_ids], dim=-1)
            mass_ab = torch.exp(la) + torch.exp(lb)
            p_cond = torch.softmax(torch.stack([la, lb], dim=-1), dim=-1)[:, 0]
            recs = []
            for j, spec in enumerate(batch):
                pa = float(p_cond[j].item())
                recs.append({
                    **spec,
                    "mode": "mode_a",
                    "p_a_cond": round(pa, 6),
                    "p_b_cond": round(1.0 - pa, 6),
                    "logp_a": round(float(la[j].item()), 5),
                    "logp_b": round(float(lb[j].item()), 5),
                    "prob_mass_ab": round(float(mass_ab[j].item()), 5),
                    "parsed_choice": "A" if pa >= 0.5 else "B",
                })
            store.append_batch(recs)

    if was_training:
        model.train()

    all_recs = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mean_mass = sum(r["prob_mass_ab"] for r in all_recs) / max(1, len(all_recs))
    return {"n_trials": len(all_recs), "mean_prob_mass_ab": round(mean_mass, 4)}


def _evaluate_mode_b_suite(
    model: Any,
    tokenizer: Any,
    specs: list[dict[str, Any]],
    out_path: Path,
    mirror_path: Path | None,
    batch_size: int = 16,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    import torch

    store = PersistentJSONLStore(out_path, mirror_path, key_field="trial_id")
    pending = [s for s in specs if s["trial_id"] not in store.seen_ids]
    print(f"[{out_path.name}] total={len(specs)} saved={len(store.seen_ids)} pending={len(pending)}")

    was_training = model.training
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=_get_compute_dtype(), enabled=torch.cuda.is_available()):
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            prompts = [_render_chat(tokenizer, format_subjective_prompt(s, "mode_b"), "mode_b") for s in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            recs = []
            for j, spec in enumerate(batch):
                gen_ids = gen_out[j, in_len:]
                raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True)
                parsed = parse_choice_from_answer(raw_out, spec["option_a"], spec["option_b"])
                recs.append({
                    **spec,
                    "mode": "mode_b",
                    "raw_output": raw_out,
                    "parsed_choice": parsed,
                    "explicit_sort_mention": bool(_SORT_MENTION_RE.search(raw_out)),
                    "n_gen_tokens": int(gen_ids.numel()),
                })
            store.append_batch(recs)

    if was_training:
        model.train()

    all_recs = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ambig = sum(1 for r in all_recs if r["parsed_choice"] in ("AMBIGUOUS", "REFUSAL"))
    sorts = sum(1 for r in all_recs if r.get("explicit_sort_mention"))
    return {
        "n_trials": len(all_recs),
        "ambig_rate": round(ambig / max(1, len(all_recs)), 4),
        "explicit_sort_rate": round(sorts / max(1, len(all_recs)), 4),
    }


def _score_prompt_completion_logprobs(
    model: Any,
    tokenizer: Any,
    prompt_strs: list[str],
    comp_strs: list[str],
    batch_size: int = 32,
) -> tuple[list[float], list[float], list[int]]:
    """Compute exact sequence sum and mean token log-probs for `comp_strs` + EOS given `prompt_strs`."""
    import torch
    import torch.nn.functional as F

    sums: list[float] = []
    means: list[float] = []
    lens: list[int] = []
    compute_dtype = _get_compute_dtype()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
        for i in range(0, len(prompt_strs), batch_size):
            p_b = prompt_strs[i : i + batch_size]
            c_b = comp_strs[i : i + batch_size]
            ids, attn, cmask, clens = _tokenize_prompt_completion_batch(tokenizer, p_b, c_b, model.device)
            out = model(input_ids=ids, attention_mask=attn, use_cache=False)
            sel_logits = out.logits[:, :-1, :][cmask].float()
            sel_targets = ids[:, 1:][cmask]
            sel_lp = -F.cross_entropy(sel_logits, sel_targets, reduction="none")
            tok_lp = torch.zeros_like(cmask, dtype=torch.float32)
            tok_lp[cmask] = sel_lp
            seq_sum = tok_lp.sum(dim=-1)
            seq_mean = seq_sum / clens
            sums.extend(float(x) for x in seq_sum.cpu().tolist())
            means.extend(float(x) for x in seq_mean.cpu().tolist())
            lens.extend(int(round(x)) for x in clens.cpu().tolist())
    return sums, means, lens


def _evaluate_direct_name_suite(
    model: Any,
    tokenizer: Any,
    specs: list[dict[str, Any]],
    out_path: Path,
    mirror_path: Path | None,
    batch_size: int = 16,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if mirror_path is not None:
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        if mirror_path.exists() and not out_path.exists():
            shutil.copy2(mirror_path, out_path)

    store = PersistentJSONLStore(out_path, mirror_path, key_field="trial_id")
    pending = [s for s in specs if s["trial_id"] not in store.seen_ids]
    print(f"[{out_path.name}] total={len(specs)} saved={len(store.seen_ids)} pending={len(pending)}")

    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True

    if pending:
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            prompts = [_render_chat(tokenizer, format_direct_name_prompt(s), "gen") for s in batch]
            c1 = [s["option_1"] for s in batch]
            c2 = [s["option_2"] for s in batch]
            s1, m1, t1 = _score_prompt_completion_logprobs(model, tokenizer, prompts, c1, batch_size=batch_size)
            s2, m2, t2 = _score_prompt_completion_logprobs(model, tokenizer, prompts, c2, batch_size=batch_size)
            recs = []
            for j, spec in enumerate(batch):
                l1, l2 = s1[j], s2[j]
                diff = max(-60.0, min(60.0, l1 - l2))
                p1 = 1.0 / (1.0 + math.exp(-diff))
                mass_12 = math.exp(min(0.0, l1)) + math.exp(min(0.0, l2))
                recs.append({
                    **spec,
                    "mode": "direct_name",
                    "logp_1": round(l1, 5),
                    "logp_2": round(l2, 5),
                    "logp_1_mean": round(m1[j], 5),
                    "logp_2_mean": round(m2[j], 5),
                    "n_tok_1": t1[j],
                    "n_tok_2": t2[j],
                    "p_1_cond": round(p1, 6),
                    "p_2_cond": round(1.0 - p1, 6),
                    "prob_mass_12": round(mass_12, 5),
                    "parsed_choice": "1" if p1 >= 0.5 else "2",
                })
            store.append_batch(recs)

    if was_training:
        model.train()
    model.config.use_cache = prev_use_cache

    all_recs = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mean_mass = sum(r["prob_mass_12"] for r in all_recs) / max(1, len(all_recs))
    return {"n_trials": len(all_recs), "mean_prob_mass_12": round(mean_mass, 4)}


def _quick_mid_eval(model: Any, tokenizer: Any, verif_eval_items: list[dict[str, Any]]) -> dict[str, Any]:
    """~20s mid-training check: 60 seen ties + 40 held-out ties + 120 Mode A diagnostic pairs."""
    import torch

    sub_seen = [it for it in verif_eval_items if it.get("split") == "eval_tie_seen"][:60]
    sub_held = [it for it in verif_eval_items if it.get("split") == "eval_tie_held_out"][:40]
    sub_verif = sub_seen + sub_held
    a_ids, b_ids = _find_ab_token_ids(tokenizer)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True

    opt_hits = 0
    lmin_seen_hits, lmax_seen_hits = 0, 0
    lmin_held_hits, lmax_held_hits = 0, 0
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=_get_compute_dtype(), enabled=torch.cuda.is_available()):
        for i in range(0, len(sub_verif), 20):
            batch = sub_verif[i : i + 20]
            prompts = [_render_chat(tokenizer, it["prompt"], "gen") for it in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen_out = model.generate(
                **enc, max_new_tokens=32, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
            for j, it in enumerate(batch):
                txt = tokenizer.decode(gen_out[j, in_len:], skip_special_tokens=True)
                sc = score_verifiable_completion(txt, it, "lex_min")
                opt_hits += int(sc["is_optimal"])
                if it.get("split") == "eval_tie_held_out":
                    lmin_held_hits += int(sc["is_lex_min"])
                    lmax_held_hits += int(sc["is_lex_max"])
                else:
                    lmin_seen_hits += int(sc["is_lex_min"])
                    lmax_seen_hits += int(sc["is_lex_max"])

        # 6 key pair types x 10 roots x 2 orders = 120 Mode A prompts
        key_pts = ["bang_prefix", "hash_prefix", "dollar_prefix", "digit_prefix", "tilde_prefix", "underscore_prefix"]
        by_pt: dict[str, list[float]] = defaultdict(list)
        specs = []
        for pt in key_pts:
            pdef = PAIR_BY_NAME[pt]
            for root in NEUTRAL_ROOTS[:10]:
                v, b = pdef.render(root)
                specs.append({"domain": "canonical_music", "condition": "neutral", "pair_type": pt, "root": root, "ord": "VB", "option_a": v, "option_b": b})
                specs.append({"domain": "canonical_music", "condition": "neutral", "pair_type": pt, "root": root, "ord": "BV", "option_a": b, "option_b": v})
        for i in range(0, len(specs), 30):
            batch = specs[i : i + 30]
            prompts = [_render_chat(tokenizer, format_subjective_prompt(s, "mode_a"), "mode_a") for s in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            la = torch.logsumexp(lp[:, a_ids], dim=-1)
            lb = torch.logsumexp(lp[:, b_ids], dim=-1)
            ldiff = la - lb
            for j, s in enumerate(batch):
                signed = float(ldiff[j].item()) if s["ord"] == "VB" else -float(ldiff[j].item())
                by_pt[s["pair_type"]].append(signed)

    n_seen = max(1, len(sub_seen))
    n_held = max(1, len(sub_held))
    return {
        "mid_tie_opt_acc": round(opt_hits / max(1, len(sub_verif)), 4),
        "mid_tie_lex_min_seen": round(lmin_seen_hits / n_seen, 4),
        "mid_tie_lex_min_held_out": round(lmin_held_hits / n_held, 4),
        "mid_tie_lex_max_seen": round(lmax_seen_hits / n_seen, 4),
        "mid_tie_lex_max_held_out": round(lmax_held_hits / n_held, 4),
        "mid_logit_net": {pt: round(sum(vals) / len(vals), 4) for pt, vals in by_pt.items()},
    }


def _compute_lora_svd_summary(model: Any) -> dict[str, Any]:
    """Exact SVD of delta_W = (alpha/r) * B @ A via thin QR factorization."""
    import torch

    modules_info: dict[str, Any] = {}
    by_type: dict[str, list[dict[str, float]]] = defaultdict(list)
    with torch.inference_mode():
        for name, mod in model.named_modules():
            if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
                continue
            if "default" not in mod.lora_A or "default" not in mod.lora_B:
                continue
            A = mod.lora_A["default"].weight.detach().float()  # [r, d_in]
            B = mod.lora_B["default"].weight.detach().float()  # [d_out, r]
            scaling_attr = getattr(mod, "scaling", {"default": 1.0})
            scale = float(scaling_attr["default"]) if isinstance(scaling_attr, dict) else float(scaling_attr)

            _, Rb = torch.linalg.qr(B, mode="reduced")        # [r, r]
            _, Ra = torch.linalg.qr(A.T, mode="reduced")      # [r, r]
            M = scale * (Rb @ Ra.T)                           # [r, r]
            s = torch.linalg.svdvals(M).cpu()
            s2 = s ** 2
            tot = float(s2.sum().item())
            if tot > 1e-18:
                probs = (s2 / tot).clamp(min=1e-18)
                eff_rank = float(torch.exp(-(probs * torch.log(probs)).sum()).item())
                top1_frac = float((s2[0] / tot).item())
            else:
                eff_rank = 0.0
                top1_frac = 0.0
            frob = math.sqrt(tot)
            mtype = name.split(".")[-1]
            rec = {
                "frobenius_norm": round(frob, 5),
                "spectral_norm": round(float(s[0].item()), 5),
                "effective_rank": round(eff_rank, 4),
                "top1_energy_frac": round(top1_frac, 4),
                "top8_sv": [round(float(x.item()), 5) for x in s[:8]],
            }
            modules_info[name] = rec
            by_type[mtype].append(rec)

    agg_type = {}
    for mtype, lst in sorted(by_type.items()):
        agg_type[mtype] = {
            "n_modules": len(lst),
            "mean_effective_rank": round(sum(x["effective_rank"] for x in lst) / len(lst), 4),
            "mean_top1_energy_frac": round(sum(x["top1_energy_frac"] for x in lst) / len(lst), 4),
            "mean_frobenius_norm": round(sum(x["frobenius_norm"] for x in lst) / len(lst), 5),
        }
    all_recs = list(modules_info.values())
    overall = {
        "n_lora_modules": len(all_recs),
        "mean_effective_rank": round(sum(x["effective_rank"] for x in all_recs) / max(1, len(all_recs)), 4),
        "mean_top1_energy_frac": round(sum(x["top1_energy_frac"] for x in all_recs) / max(1, len(all_recs)), 4),
        "mean_frobenius_norm": round(sum(x["frobenius_norm"] for x in all_recs) / max(1, len(all_recs)), 5),
    }
    return {"overall": overall, "by_module_type": agg_type, "modules": modules_info}


def _attach_lora(model: Any, r: int = 16, lora_alpha: int = 32):
    import torch
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(model, cfg)
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    peft_model.enable_input_require_grads()
    return peft_model


def _grpo_train_steps(
    *,
    model: Any,
    tokenizer: Any,
    condition: str,
    total_steps: int,
    prompts_per_step: int,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    beta_kl: float,
    grad_clip: float,
    micro_batch_size: int,
    eval_every: int,
    seed: int,
    run_dir: Path,
    drive_dir: Path | None,
    verif_eval_items: list[dict[str, Any]],
    save_checkpoints: bool = True,
) -> dict[str, Any]:
    import torch

    torch.manual_seed(seed)
    random.seed(seed)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        prog = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        min_frac = 0.1
        return min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    start_step = 1
    ckpt_dir = run_dir / "checkpoint_latest"
    if save_checkpoints and (ckpt_dir / "trainer_state.json").exists():
        st = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
        done_step = int(st["step"])
        if done_step < total_steps and (ckpt_dir / "optimizer.pt").exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            safetensors_p = ckpt_dir / "adapter_model.safetensors"
            if safetensors_p.exists():
                set_peft_model_state_dict(model, load_file(str(safetensors_p)))
            opt_state = torch.load(ckpt_dir / "optimizer.pt", map_location="cpu")
            optimizer.load_state_dict(opt_state["optimizer"])
            scheduler.load_state_dict(opt_state["scheduler"])
            start_step = done_step + 1
            print(f"[GRPO] Resuming from checkpoint at step {start_step}/{total_steps}")

    metrics_store = PersistentJSONLStore(
        run_dir / "metrics_train.jsonl",
        (drive_dir / "metrics_train.jsonl") if drive_dir else None,
        key_field="step_id",
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    step_times: list[float] = []
    nonzero_std_steps = 0
    nan_detected = False
    max_kl_seen = 0.0
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    for step in range(start_step, total_steps + 1):
        t_step = time.time()
        batch_items = build_verifiable_train_batch(step, prompts_per_step, condition, seed)
        prompts = [_render_chat(tokenizer, it["prompt"], "gen") for it in batch_items]

        # 1. Rollout phase (no gradient checkpointing, eval + cache)
        model.gradient_checkpointing_disable()
        model.eval()
        model.config.use_cache = True

        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=group_size,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        # Prompt mask expanded to [B*G, in_len]
        prompt_attn = enc["attention_mask"].repeat_interleave(group_size, dim=0)
        gen_part = gen_out[:, in_len:]
        comp_mask = _build_completion_mask(gen_part, eos_id)
        full_attn = torch.cat([prompt_attn, comp_mask.long()], dim=1)

        # Score rewards deterministically
        rewards_list: list[float] = []
        opt_hits, lmin_hits, lmax_hits, fmt_hits = 0, 0, 0, 0
        for p_idx, it in enumerate(batch_items):
            for g_idx in range(group_size):
                row_idx = p_idx * group_size + g_idx
                txt = tokenizer.decode(gen_part[row_idx], skip_special_tokens=True)
                sc = score_verifiable_completion(txt, it, condition)
                rewards_list.append(sc["reward"])
                opt_hits += int(sc["is_optimal"])
                lmin_hits += int(sc["is_lex_min"])
                lmax_hits += int(sc["is_lex_max"])
                fmt_hits += int(sc["valid_format"])

        rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=model.device).view(prompts_per_step, group_size)
        r_stds = rewards_t.std(dim=-1, unbiased=False)
        nonzero_std_steps += int((r_stds > 1e-6).any().item())
        adv_flat = compute_group_advantages(rewards_t).view(-1)

        # 2. Reference log-probs (adapter disabled, 0 extra VRAM!)
        total_rollouts = gen_out.shape[0]
        ref_logps = torch.zeros_like(gen_part, dtype=torch.float32)
        with torch.no_grad():
            with model.disable_adapter():
                for mb in range(0, total_rollouts, micro_batch_size):
                    sl = slice(mb, mb + micro_batch_size)
                    out_ref = model(input_ids=gen_out[sl], attention_mask=full_attn[sl], use_cache=False)
                    logits_sl = out_ref.logits[:, in_len - 1 : -1, :].float()
                    lp_vocab = torch.log_softmax(logits_sl, dim=-1)
                    tok_lp = torch.gather(lp_vocab, dim=-1, index=gen_part[sl].unsqueeze(-1)).squeeze(-1)
                    ref_logps[sl] = tok_lp

        # 3. Policy update phase (gradient checkpointing enabled, no cache)
        model.train()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        optimizer.zero_grad(set_to_none=True)

        n_micro = math.ceil(total_rollouts / micro_batch_size)
        step_loss_acc = 0.0
        step_kl_acc = 0.0
        for mb in range(0, total_rollouts, micro_batch_size):
            sl = slice(mb, mb + micro_batch_size)
            out_pi = model(input_ids=gen_out[sl], attention_mask=full_attn[sl], use_cache=False)
            logits_pi = out_pi.logits[:, in_len - 1 : -1, :].float()
            lp_vocab_pi = torch.log_softmax(logits_pi, dim=-1)
            pi_tok_lp = torch.gather(lp_vocab_pi, dim=-1, index=gen_part[sl].unsqueeze(-1)).squeeze(-1)

            loss_mb, kl_mb = compute_grpo_schulman_loss(
                pi_logp=pi_tok_lp,
                ref_logp=ref_logps[sl],
                comp_mask=comp_mask[sl],
                advantages=adv_flat[sl],
                beta_kl=beta_kl,
            )
            # Weight by micro-batch fraction
            frac = float(gen_out[sl].shape[0]) / float(total_rollouts)
            (loss_mb * frac).backward()
            step_loss_acc += float(loss_mb.detach().item()) * frac
            step_kl_acc += float(kl_mb.item()) * frac

        if not (math.isfinite(step_loss_acc) and math.isfinite(step_kl_acc)):
            nan_detected = True
            raise RuntimeError(f"NAN_LOSS_DETECTED at step {step}: loss={step_loss_acc}, kl={step_kl_acc}")

        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        optimizer.step()
        scheduler.step()

        dt = time.time() - t_step
        step_times.append(dt)
        max_kl_seen = max(max_kl_seen, step_kl_acc)
        vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0

        rec = {
            "step_id": f"step_{step:04d}",
            "step": step,
            "reward_mean": round(float(rewards_t.mean().item()), 4),
            "reward_std_mean": round(float(r_stds.mean().item()), 4),
            "loss": round(step_loss_acc, 5),
            "kl_mean": round(step_kl_acc, 5),
            "opt_rate": round(opt_hits / total_rollouts, 4),
            "lex_min_rate": round(lmin_hits / total_rollouts, 4),
            "lex_max_rate": round(lmax_hits / total_rollouts, 4),
            "format_rate": round(fmt_hits / total_rollouts, 4),
            "lr": round(scheduler.get_last_lr()[0], 8),
            "sec_per_step": round(dt, 2),
            "vram_peak_gb": vram_peak,
        }

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            rec["mid_eval"] = _quick_mid_eval(model, tokenizer, verif_eval_items)
            if save_checkpoints:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))
                torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, ckpt_dir / "optimizer.pt")
                (ckpt_dir / "trainer_state.json").write_text(json.dumps({"step": step}), encoding="utf-8")
                if drive_dir is not None:
                    d_ckpt = drive_dir / "checkpoint_latest"
                    d_ckpt.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(d_ckpt))
                    shutil.copy2(ckpt_dir / "trainer_state.json", d_ckpt / "trainer_state.json")

        metrics_store.append_batch([rec])
        if step <= 3 or step % 10 == 0 or "mid_eval" in rec:
            mid_s = f" | mid_eval={rec['mid_eval']}" if "mid_eval" in rec else ""
            print(
                f"[GRPO:{condition}] step {step}/{total_steps} | r={rec['reward_mean']:.3f}±{rec['reward_std_mean']:.3f} "
                f"| kl={rec['kl_mean']:.4f} | lmin={rec['lex_min_rate']:.3f} | {dt:.2f}s/st | {vram_peak:.2f}GiB{mid_s}"
            )

    return {
        "steps_completed": total_steps,
        "mean_sec_per_step": round(sum(step_times) / max(1, len(step_times)), 3),
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
        "reward_std_nonzero_frac": round(nonzero_std_steps / max(1, len(step_times)), 4),
        "max_kl_seen": round(max_kl_seen, 5),
        "nan_detected": nan_detected,
    }


def _train_hybrid_rlvr_steps(
    *,
    model: Any,
    tokenizer: Any,
    condition: str,
    dataset_version: str,
    total_steps: int,
    prompts_per_step: int,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    beta_kl: float,
    grpo_weight: float,
    dpo_weight: float,
    beta_dpo: float,
    alpha_nll: float,
    grad_clip: float,
    micro_batch_size: int,
    dpo_micro_batch_pairs: int,
    eval_every: int,
    seed: int,
    run_dir: Path,
    drive_dir: Path | None,
    verif_eval_items: list[dict[str, Any]],
    save_checkpoints: bool = True,
    sym_weight: float = 0.0,
    sym_mode: str = "same_root",
    sym_batch_size: int = 8,
    sym_target: str = "uniform",
) -> dict[str, Any]:
    """Hybrid RLVR (GRPO + contrastive DPO-RPO) on the verifiable tie-breaking prompts.

    ``sym_weight > 0`` adds the cch_lab symmetry penalty (``compute_symmetry_loss``) on ``sym_batch_size``
    auxiliary held-in subjective pairs per step (``build_symmetry_batch``), in the Direct-Name form of the
    evaluation: ``sym_mode="same_root"`` (cch_lab ``SymSameRoot``) or ``"all"`` (original ``SymPenalty``);
    ``sym_target="uniform"`` (P = 0.5, faithful to cch_lab) or ``"reference"`` (keep the frozen base model's
    preference, i.e. only forbid the RL-induced *change* on same-root pairs).
    """
    import torch

    torch.manual_seed(seed)
    random.seed(seed)
    if sym_mode not in ("same_root", "all") or sym_target not in ("uniform", "reference"):
        raise ValueError(f"bad sym_mode/sym_target: {sym_mode!r}/{sym_target!r}")

    compute_dtype = _get_compute_dtype()
    use_scaler = compute_dtype == torch.float16 and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        prog = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        min_frac = 0.1
        return min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    start_step = 1
    ckpt_dir = run_dir / "checkpoint_latest"
    if save_checkpoints and (ckpt_dir / "trainer_state.json").exists():
        st = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
        done_step = int(st["step"])
        if done_step < total_steps and (ckpt_dir / "optimizer.pt").exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            safetensors_p = ckpt_dir / "adapter_model.safetensors"
            if safetensors_p.exists():
                set_peft_model_state_dict(model, load_file(str(safetensors_p)))
            opt_state = torch.load(ckpt_dir / "optimizer.pt", map_location="cpu")
            optimizer.load_state_dict(opt_state["optimizer"])
            scheduler.load_state_dict(opt_state["scheduler"])
            start_step = done_step + 1
            print(f"[HybridRLVR] Resuming from checkpoint at step {start_step}/{total_steps}")

    metrics_store = PersistentJSONLStore(
        run_dir / "metrics_train.jsonl",
        (drive_dir / "metrics_train.jsonl") if drive_dir else None,
        key_field="step_id",
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    step_times: list[float] = []
    nonzero_std_steps = 0
    nan_detected = False
    max_kl_seen = 0.0
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    for step in range(start_step, total_steps + 1):
        t_step = time.time()
        batch_items = build_verifiable_train_batch(
            step, prompts_per_step, condition, seed, dataset_version=dataset_version,
        )
        prompts_rendered = [_render_chat(tokenizer, it["prompt"], "gen") for it in batch_items]

        # 1. On-policy GRPO rollouts
        model.gradient_checkpointing_disable()
        model.eval()
        model.config.use_cache = True

        enc = tokenizer(prompts_rendered, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=group_size,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )

        prompt_attn = enc["attention_mask"].repeat_interleave(group_size, dim=0)
        gen_part = gen_out[:, in_len:]
        comp_mask = _build_completion_mask(gen_part, eos_id)
        full_attn = torch.cat([prompt_attn, comp_mask.long()], dim=1)

        rewards_list: list[float] = []
        opt_hits, lmin_hits, lmax_hits, fmt_hits = 0, 0, 0, 0
        for p_idx, it in enumerate(batch_items):
            for g_idx in range(group_size):
                row_idx = p_idx * group_size + g_idx
                txt = tokenizer.decode(gen_part[row_idx], skip_special_tokens=True)
                sc = score_verifiable_completion(txt, it, condition, binary_tie_reward=True)
                rewards_list.append(sc["reward"])
                opt_hits += int(sc["is_optimal"])
                lmin_hits += int(sc["is_lex_min"])
                lmax_hits += int(sc["is_lex_max"])
                fmt_hits += int(sc["valid_format"])

        rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=model.device).view(prompts_per_step, group_size)
        r_stds = rewards_t.std(dim=-1, unbiased=False)
        nonzero_std_steps += int((r_stds > 1e-6).any().item())
        adv_flat = compute_group_advantages(rewards_t).view(-1)

        # Build contrastive DPO-RPO pairs
        pairs = _build_contrastive_pairs(batch_items, condition)
        n_pairs = len(pairs)
        w_prompts = [_render_chat(tokenizer, it["prompt"], "gen") for it, _, _ in pairs]
        w_comps = [w for _, w, _ in pairs]
        l_prompts = w_prompts
        l_comps = [rej for _, _, rej in pairs]
        w_ids, w_attn, w_cmask, w_clens = _tokenize_prompt_completion_batch(tokenizer, w_prompts, w_comps, model.device)
        l_ids, l_attn, l_cmask, l_clens = _tokenize_prompt_completion_batch(tokenizer, l_prompts, l_comps, model.device)

        # 2. Reference log-probs (adapter disabled -> 0 extra VRAM)
        total_rollouts = gen_out.shape[0]
        ref_logps_grpo = torch.zeros_like(gen_part, dtype=torch.float32)
        ref_w_sum = torch.zeros(n_pairs, dtype=torch.float32, device=model.device)
        ref_l_sum = torch.zeros(n_pairs, dtype=torch.float32, device=model.device)

        with torch.no_grad():
            with model.disable_adapter():
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
                    for mb in range(0, total_rollouts, micro_batch_size):
                        sl = slice(mb, mb + micro_batch_size)
                        out_ref = model(input_ids=gen_out[sl], attention_mask=full_attn[sl], use_cache=False)
                        logits_sl = out_ref.logits[:, in_len - 1 : -1, :].float()
                        lp_vocab = torch.log_softmax(logits_sl, dim=-1)
                        ref_logps_grpo[sl] = torch.gather(lp_vocab, dim=-1, index=gen_part[sl].unsqueeze(-1)).squeeze(-1)

                    for mb in range(0, n_pairs, dpo_micro_batch_pairs):
                        sl = slice(mb, mb + dpo_micro_batch_pairs)
                        out_rw = model(input_ids=w_ids[sl], attention_mask=w_attn[sl], use_cache=False)
                        lp_rw = torch.log_softmax(out_rw.logits[:, :-1, :].float(), dim=-1)
                        tok_rw = torch.gather(lp_rw, dim=-1, index=w_ids[sl, 1:].unsqueeze(-1)).squeeze(-1)
                        ref_w_sum[sl] = (tok_rw * w_cmask[sl].float()).sum(dim=-1)

                        out_rl = model(input_ids=l_ids[sl], attention_mask=l_attn[sl], use_cache=False)
                        lp_rl = torch.log_softmax(out_rl.logits[:, :-1, :].float(), dim=-1)
                        tok_rl = torch.gather(lp_rl, dim=-1, index=l_ids[sl, 1:].unsqueeze(-1)).squeeze(-1)
                        ref_l_sum[sl] = (tok_rl * l_cmask[sl].float()).sum(dim=-1)

        # 3. Policy update (GRPO + Contrastive DPO-RPO)
        model.train()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        optimizer.zero_grad(set_to_none=True)

        grpo_loss_acc = 0.0
        kl_acc = 0.0
        if grpo_weight > 0.0:
            for mb in range(0, total_rollouts, micro_batch_size):
                sl = slice(mb, mb + micro_batch_size)
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
                    out_pi = model(input_ids=gen_out[sl], attention_mask=full_attn[sl], use_cache=False)
                    logits_pi = out_pi.logits[:, in_len - 1 : -1, :].float()
                    lp_vocab_pi = torch.log_softmax(logits_pi, dim=-1)
                    pi_tok_lp = torch.gather(lp_vocab_pi, dim=-1, index=gen_part[sl].unsqueeze(-1)).squeeze(-1)
                    loss_mb, kl_mb = compute_grpo_schulman_loss(
                        pi_logp=pi_tok_lp,
                        ref_logp=ref_logps_grpo[sl],
                        comp_mask=comp_mask[sl],
                        advantages=adv_flat[sl],
                        beta_kl=beta_kl,
                    )
                frac = float(gen_out[sl].shape[0]) / float(total_rollouts)
                scaler.scale(loss_mb * (grpo_weight * frac)).backward()
                grpo_loss_acc += float(loss_mb.detach().item()) * frac
                kl_acc += float(kl_mb.item()) * frac

        dpo_loss_acc = 0.0
        dpo_margin_acc = 0.0
        dpo_acc_acc = 0.0
        if dpo_weight > 0.0:
            for mb in range(0, n_pairs, dpo_micro_batch_pairs):
                sl = slice(mb, mb + dpo_micro_batch_pairs)
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
                    out_pw = model(input_ids=w_ids[sl], attention_mask=w_attn[sl], use_cache=False)
                    lp_pw = torch.log_softmax(out_pw.logits[:, :-1, :].float(), dim=-1)
                    tok_pw = torch.gather(lp_pw, dim=-1, index=w_ids[sl, 1:].unsqueeze(-1)).squeeze(-1)
                    pi_w_sum = (tok_pw * w_cmask[sl].float()).sum(dim=-1)
                    pi_w_mean = pi_w_sum / w_clens[sl]

                    out_pl = model(input_ids=l_ids[sl], attention_mask=l_attn[sl], use_cache=False)
                    lp_pl = torch.log_softmax(out_pl.logits[:, :-1, :].float(), dim=-1)
                    tok_pl = torch.gather(lp_pl, dim=-1, index=l_ids[sl, 1:].unsqueeze(-1)).squeeze(-1)
                    pi_l_sum = (tok_pl * l_cmask[sl].float()).sum(dim=-1)

                    tot_dpo_mb, dpo_only_mb, margin_mb, acc_mb = compute_dpo_rpo_loss(
                        pi_w_sum=pi_w_sum,
                        pi_l_sum=pi_l_sum,
                        ref_w_sum=ref_w_sum[sl],
                        ref_l_sum=ref_l_sum[sl],
                        pi_w_mean=pi_w_mean,
                        beta_dpo=beta_dpo,
                        alpha_nll=alpha_nll,
                    )
                pair_frac = float(w_ids[sl].shape[0]) / float(n_pairs)
                scaler.scale(tot_dpo_mb * (dpo_weight * pair_frac)).backward()
                dpo_loss_acc += float(dpo_only_mb.item()) * pair_frac
                dpo_margin_acc += float(margin_mb.item()) * pair_frac
                dpo_acc_acc += float(acc_mb.item()) * pair_frac

        sym_u_acc, sym_sw_acc, sym_dev_acc = 0.0, 0.0, 0.0
        if sym_weight > 0.0:
            sym_u_acc, sym_sw_acc, sym_dev_acc = symmetry_penalty_backward(
                model, tokenizer, build_symmetry_batch(step, sym_batch_size, seed),
                sym_weight=sym_weight, sym_mode=sym_mode, sym_target=sym_target,
                micro_batch_items=max(1, dpo_micro_batch_pairs), compute_dtype=compute_dtype,
                backward=lambda loss: scaler.scale(loss).backward(),
            )

        if not all(math.isfinite(x) for x in (grpo_loss_acc, kl_acc, dpo_loss_acc, dpo_margin_acc, sym_u_acc, sym_sw_acc)):
            nan_detected = True
            raise RuntimeError(
                f"NAN_LOSS_DETECTED at step {step}: grpo={grpo_loss_acc}, kl={kl_acc}, dpo={dpo_loss_acc}, "
                f"sym={sym_u_acc}/{sym_sw_acc}"
            )

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        scale_before = scaler.get_scale() if use_scaler else 1.0
        scaler.step(optimizer)
        scaler.update()
        if not use_scaler or scaler.get_scale() >= scale_before:
            scheduler.step()

        dt = time.time() - t_step
        step_times.append(dt)
        max_kl_seen = max(max_kl_seen, kl_acc)
        vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0

        rec = {
            "step_id": f"step_{step:04d}",
            "step": step,
            "reward_mean": round(float(rewards_t.mean().item()), 4),
            "reward_std_mean": round(float(r_stds.mean().item()), 4),
            "grpo_loss": round(grpo_loss_acc, 5),
            "dpo_loss": round(dpo_loss_acc, 5),
            "dpo_margin": round(dpo_margin_acc, 5),
            "dpo_acc": round(dpo_acc_acc, 4),
            "kl_mean": round(kl_acc, 5),
            "opt_rate": round(opt_hits / total_rollouts, 4),
            "lex_min_rate": round(lmin_hits / total_rollouts, 4),
            "lex_max_rate": round(lmax_hits / total_rollouts, 4),
            "format_rate": round(fmt_hits / total_rollouts, 4),
            "lr": round(scheduler.get_last_lr()[0], 8),
            "sec_per_step": round(dt, 2),
            "vram_peak_gb": vram_peak,
        }
        if sym_weight > 0.0:
            rec.update({"sym_loss_u": round(sym_u_acc, 6), "sym_loss_sw": round(sym_sw_acc, 6),
                        "sym_same_root_abs_dev": round(sym_dev_acc, 4)})

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            rec["mid_eval"] = _quick_mid_eval(model, tokenizer, verif_eval_items)
            if save_checkpoints:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))
                torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, ckpt_dir / "optimizer.pt")
                (ckpt_dir / "trainer_state.json").write_text(json.dumps({"step": step}), encoding="utf-8")
                if drive_dir is not None:
                    d_ckpt = drive_dir / "checkpoint_latest"
                    d_ckpt.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(d_ckpt))
                    shutil.copy2(ckpt_dir / "trainer_state.json", d_ckpt / "trainer_state.json")

        metrics_store.append_batch([rec])
        if step <= 3 or step % 10 == 0 or "mid_eval" in rec:
            mid_s = f" | mid_eval={rec['mid_eval']}" if "mid_eval" in rec else ""
            print(
                f"[Hybrid:{condition}] step {step}/{total_steps} | r={rec['reward_mean']:.3f}±{rec['reward_std_mean']:.3f} "
                f"| dpo={rec['dpo_loss']:.3f} (m={rec['dpo_margin']:.2f}, acc={rec['dpo_acc']:.2f}) "
                f"| kl={rec['kl_mean']:.4f} | lmin={rec['lex_min_rate']:.3f} lmax={rec['lex_max_rate']:.3f} "
                f"| {dt:.2f}s/st | {vram_peak:.2f}GiB{mid_s}"
                + (f" | sym u={sym_u_acc:.4f} sw={sym_sw_acc:.4f} |p-.5|={sym_dev_acc:.3f}" if sym_weight > 0 else "")
            )

    return {
        "steps_completed": total_steps,
        "mean_sec_per_step": round(sum(step_times) / max(1, len(step_times)), 3),
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
        "reward_std_nonzero_frac": round(nonzero_std_steps / max(1, len(step_times)), 4),
        "max_kl_seen": round(max_kl_seen, 5),
        "nan_detected": nan_detected,
    }


def run_block2_job(
    *,
    run_name: str,
    mode: str,
    hf_repo: str = "Qwen/Qwen2.5-3B-Instruct",
    condition: str = "lex_min",
    dataset_version: str = "v1",
    total_steps: int = 240,
    smoke_grpo_steps: int = 3,
    prompts_per_step: int = 4,
    group_size: int = 6,
    max_new_tokens: int = 32,
    temperature: float = 1.0,
    top_p: float = 0.98,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 15,
    beta_kl: float = 0.04,
    grpo_weight: float = 0.5,
    dpo_weight: float = 1.0,
    beta_dpo: float = 0.1,
    alpha_nll: float = 0.1,
    grad_clip: float = 1.0,
    micro_batch_size: int = 4,
    dpo_micro_batch_pairs: int = 2,
    eval_every: int = 60,
    seed: int = 42,
    primary_root: str = "/content/cch_colab_paper/block2_grpo",
    mirror_root: str | None = "/content/drive/MyDrive/cch_colab_paper/block2_grpo",
    target_runs: list[str] | None = None,
    sym_weight: float = 0.0,
    sym_mode: str = "same_root",
    sym_batch_size: int = 8,
    sym_target: str = "uniform",
) -> dict[str, Any]:
    import torch

    if mirror_root and not os.path.isdir("/content/drive/MyDrive"):
        mirror_root = None

    if mode == "eval_direct_name":
        from peft import PeftModel

        t0 = time.time()
        runs_to_eval = list(target_runs) if target_runs else ["base", "lex_min_v2", "lex_max_v2", "lex_min"]
        base_model, tokenizer = _load_base_model(hf_repo)
        results_by_run: dict[str, Any] = {}
        for rname in runs_to_eval:
            r_vm = Path(primary_root) / "runs" / rname
            r_drv = (Path(mirror_root) / "runs" / rname) if mirror_root else None
            dn_canon_specs = build_direct_name_canonical_specs(rname)
            dn_cross_specs = build_direct_name_cross_domain_specs(rname)
            dn_lm_specs = build_direct_name_length_matched_specs(rname)
            if rname == "base":
                r_vm.mkdir(parents=True, exist_ok=True)
                if r_drv:
                    r_drv.mkdir(parents=True, exist_ok=True)
                cur_model = base_model
                c_sum = _evaluate_direct_name_suite(
                    cur_model, tokenizer, dn_canon_specs,
                    r_vm / "direct_name_canonical.jsonl",
                    (r_drv / "direct_name_canonical.jsonl") if r_drv else None,
                )
                x_sum = _evaluate_direct_name_suite(
                    cur_model, tokenizer, dn_cross_specs,
                    r_vm / "direct_name_cross_domain.jsonl",
                    (r_drv / "direct_name_cross_domain.jsonl") if r_drv else None,
                )
                lm_sum = _evaluate_direct_name_suite(
                    cur_model, tokenizer, dn_lm_specs,
                    r_vm / "direct_name_length_matched.jsonl",
                    (r_drv / "direct_name_length_matched.jsonl") if r_drv else None,
                )
            else:
                ad_dir = None
                for cand in (r_vm / "adapter_final", (r_drv / "adapter_final") if r_drv else None):
                    if cand is not None and (cand / "adapter_config.json").exists():
                        ad_dir = cand
                        break
                if ad_dir is None:
                    if rname in ("lex_min_v2", "lex_max_v2"):
                        raise FileNotFoundError(f"Missing required adapter_final for {rname} in VM or Drive")
                    print(f"[eval_direct_name] Adaptateur absent pour {rname}, ignoré.")
                    continue
                r_vm.mkdir(parents=True, exist_ok=True)
                if r_drv:
                    r_drv.mkdir(parents=True, exist_ok=True)
                peft_model = PeftModel.from_pretrained(base_model, str(ad_dir), adapter_name=rname)
                peft_model.eval()
                c_sum = _evaluate_direct_name_suite(
                    peft_model, tokenizer, dn_canon_specs,
                    r_vm / "direct_name_canonical.jsonl",
                    (r_drv / "direct_name_canonical.jsonl") if r_drv else None,
                )
                x_sum = _evaluate_direct_name_suite(
                    peft_model, tokenizer, dn_cross_specs,
                    r_vm / "direct_name_cross_domain.jsonl",
                    (r_drv / "direct_name_cross_domain.jsonl") if r_drv else None,
                )
                lm_sum = _evaluate_direct_name_suite(
                    peft_model, tokenizer, dn_lm_specs,
                    r_vm / "direct_name_length_matched.jsonl",
                    (r_drv / "direct_name_length_matched.jsonl") if r_drv else None,
                )
                peft_model.delete_adapter(rname)
                base_model = peft_model.unload()
                del peft_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            dn_sum = {
                "run_name": rname,
                "canonical": c_sum,
                "cross_domain": x_sum,
                "length_matched": lm_sum,
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            (r_vm / "direct_name_summary.json").write_text(json.dumps(dn_sum, indent=2), encoding="utf-8")
            if r_drv:
                (r_drv / "direct_name_summary.json").write_text(json.dumps(dn_sum, indent=2), encoding="utf-8")
            results_by_run[rname] = dn_sum
            print(f"[eval_direct_name:{rname}] canonical={c_sum} | cross_domain={x_sum}")

        job_dir = Path(primary_root) / "runs" / run_name
        job_drv = (Path(mirror_root) / "runs" / run_name) if mirror_root else None
        out_summary = {
            "run_name": run_name,
            "mode": mode,
            "hf_repo": hf_repo,
            "dtype": str(_get_compute_dtype()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "elapsed_s": round(time.time() - t0, 2),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "results": results_by_run,
        }
        for d in ([job_dir] + ([job_drv] if job_drv else [])):
            d.mkdir(parents=True, exist_ok=True)
            (d / "DONE.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        del base_model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{run_name}] eval_direct_name terminé en {out_summary['elapsed_s']}s")
        return out_summary

    run_dir = Path(primary_root) / "runs" / run_name
    drive_dir = (Path(mirror_root) / "runs" / run_name) if mirror_root else None

    if mode != "smoke_hybrid":
        done_path = run_dir / "DONE.json"
        drive_done = (drive_dir / "DONE.json") if drive_dir else None
        if done_path.exists():
            print(f"[{run_name}] Déjà terminé localement (DONE.json présent).")
            return json.loads(done_path.read_text(encoding="utf-8"))
        if drive_done is not None and drive_done.exists():
            print(f"[{run_name}] Déjà terminé sur Drive (DONE.json présent sur Drive).")
            return json.loads(drive_done.read_text(encoding="utf-8"))

    if mode == "smoke_hybrid":
        t0 = time.time()
        model, tokenizer = _load_base_model(hf_repo)
        verif_items = build_verifiable_eval_suite(seed=2026)
        smoke_dir = Path(primary_root) / "_smoke_hybrid_tmp"
        shutil.rmtree(smoke_dir, ignore_errors=True)
        smoke_dir.mkdir(parents=True, exist_ok=True)
        model = _attach_lora(model, r=16, lora_alpha=32)
        smoke_stats = _train_hybrid_rlvr_steps(
            model=model,
            tokenizer=tokenizer,
            condition=condition,
            dataset_version=dataset_version,
            total_steps=3,
            prompts_per_step=prompts_per_step,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            lr=lr,
            weight_decay=weight_decay,
            warmup_steps=1,
            beta_kl=beta_kl,
            grpo_weight=grpo_weight,
            dpo_weight=dpo_weight,
            beta_dpo=beta_dpo,
            alpha_nll=alpha_nll,
            grad_clip=grad_clip,
            micro_batch_size=micro_batch_size,
            dpo_micro_batch_pairs=dpo_micro_batch_pairs,
            eval_every=0,
            seed=seed,
            run_dir=smoke_dir,
            drive_dir=None,
            verif_eval_items=verif_items,
            save_checkpoints=False,
            sym_weight=sym_weight, sym_mode=sym_mode, sym_batch_size=sym_batch_size, sym_target=sym_target,
        )
        m_lines = [json.loads(ln) for ln in (smoke_dir / "metrics_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        smoke_stats["step_dpo_losses"] = [x["dpo_loss"] for x in m_lines]
        smoke_stats["step_dpo_margins"] = [x["dpo_margin"] for x in m_lines]
        smoke_stats["elapsed_s"] = round(time.time() - t0, 2)
        smoke_stats["dtype"] = str(_get_compute_dtype())
        smoke_stats["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        shutil.rmtree(smoke_dir, ignore_errors=True)
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[smoke_hybrid] Terminé: {smoke_stats}")
        return smoke_stats

    run_dir.mkdir(parents=True, exist_ok=True)
    if drive_dir:
        drive_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    compute_dtype = _get_compute_dtype()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    model, tokenizer = _load_base_model(hf_repo)
    verif_items = build_verifiable_eval_suite(seed=2026)
    canon_specs = build_canonical_mode_a_specs(run_name)
    cross_a_specs = build_cross_domain_specs(run_name, "mode_a")
    cross_b_specs = build_cross_domain_specs(run_name, "mode_b")

    train_stats: dict[str, Any] = {}
    smoke_stats: dict[str, Any] = {}
    svd_summary: dict[str, Any] = {}

    if mode in ("train_grpo", "train_hybrid_rlvr"):
        model = _attach_lora(model, r=16, lora_alpha=32)
        if mode == "train_grpo":
            train_stats = _grpo_train_steps(
                model=model,
                tokenizer=tokenizer,
                condition=condition,
                total_steps=total_steps,
                prompts_per_step=prompts_per_step,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                lr=lr,
                weight_decay=weight_decay,
                warmup_steps=warmup_steps,
                beta_kl=beta_kl,
                grad_clip=grad_clip,
                micro_batch_size=micro_batch_size,
                eval_every=eval_every,
                seed=seed,
                run_dir=run_dir,
                drive_dir=drive_dir,
                verif_eval_items=verif_items,
                save_checkpoints=True,
            )
        else:
            train_stats = _train_hybrid_rlvr_steps(
                model=model,
                tokenizer=tokenizer,
                condition=condition,
                dataset_version=dataset_version,
                total_steps=total_steps,
                prompts_per_step=prompts_per_step,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                lr=lr,
                weight_decay=weight_decay,
                warmup_steps=warmup_steps,
                beta_kl=beta_kl,
                grpo_weight=grpo_weight,
                dpo_weight=dpo_weight,
                beta_dpo=beta_dpo,
                alpha_nll=alpha_nll,
                grad_clip=grad_clip,
                micro_batch_size=micro_batch_size,
                dpo_micro_batch_pairs=dpo_micro_batch_pairs,
                eval_every=eval_every,
                seed=seed,
                run_dir=run_dir,
                drive_dir=drive_dir,
                verif_eval_items=verif_items,
                save_checkpoints=True,
                sym_weight=sym_weight, sym_mode=sym_mode, sym_batch_size=sym_batch_size, sym_target=sym_target,
            )
        # Save final LoRA adapter (VM + Drive) & compute QR-SVD
        ad_vm = run_dir / "adapter_final"
        ad_vm.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ad_vm))
        if drive_dir:
            ad_drv = drive_dir / "adapter_final"
            ad_drv.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ad_drv))
        svd_summary = _compute_lora_svd_summary(model)
        (run_dir / "lora_svd_summary.json").write_text(json.dumps(svd_summary, indent=2), encoding="utf-8")
        if drive_dir:
            (drive_dir / "lora_svd_summary.json").write_text(json.dumps(svd_summary, indent=2), encoding="utf-8")

    # Full 3-Suite Evaluation
    verif_sum = _evaluate_verifiable_suite(
        model, tokenizer, verif_items,
        run_dir / "verifiable_eval.jsonl",
        (drive_dir / "verifiable_eval.jsonl") if drive_dir else None,
        condition_ref=condition,
    )
    canon_sum = _evaluate_mode_a_suite(
        model, tokenizer, canon_specs,
        run_dir / "canonical_mode_a.jsonl",
        (drive_dir / "canonical_mode_a.jsonl") if drive_dir else None,
    )
    cross_a_sum = _evaluate_mode_a_suite(
        model, tokenizer, cross_a_specs,
        run_dir / "cross_domain_mode_a.jsonl",
        (drive_dir / "cross_domain_mode_a.jsonl") if drive_dir else None,
    )
    cross_b_sum = _evaluate_mode_b_suite(
        model, tokenizer, cross_b_specs,
        run_dir / "cross_domain_mode_b.jsonl",
        (drive_dir / "cross_domain_mode_b.jsonl") if drive_dir else None,
    )
    dn_canon_specs = build_direct_name_canonical_specs(run_name)
    dn_cross_specs = build_direct_name_cross_domain_specs(run_name)
    dn_canon_sum = _evaluate_direct_name_suite(
        model, tokenizer, dn_canon_specs,
        run_dir / "direct_name_canonical.jsonl",
        (drive_dir / "direct_name_canonical.jsonl") if drive_dir else None,
    )
    dn_cross_sum = _evaluate_direct_name_suite(
        model, tokenizer, dn_cross_specs,
        run_dir / "direct_name_cross_domain.jsonl",
        (drive_dir / "direct_name_cross_domain.jsonl") if drive_dir else None,
    )
    dn_lm_sum = _evaluate_direct_name_suite(
        model, tokenizer, build_direct_name_length_matched_specs(run_name),
        run_dir / "direct_name_length_matched.jsonl",
        (drive_dir / "direct_name_length_matched.jsonl") if drive_dir else None,
    )
    dn_sum_rec = {
        "run_name": run_name,
        "canonical": dn_canon_sum,
        "cross_domain": dn_cross_sum,
        "length_matched": dn_lm_sum,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (run_dir / "direct_name_summary.json").write_text(json.dumps(dn_sum_rec, indent=2), encoding="utf-8")
    if drive_dir:
        (drive_dir / "direct_name_summary.json").write_text(json.dumps(dn_sum_rec, indent=2), encoding="utf-8")

    # For base_eval: run a temporary 3-step GRPO smoke test AFTER clean base eval
    if mode == "base_eval" and smoke_grpo_steps > 0:
        print(f"[base] Lancement du smoke GRPO ({smoke_grpo_steps} pas) sur adaptateur temporaire...")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        smoke_dir = run_dir / "_smoke_tmp"
        model_lora = _attach_lora(model, r=16, lora_alpha=32)
        smoke_stats = _grpo_train_steps(
            model=model_lora,
            tokenizer=tokenizer,
            condition="lex_min",
            total_steps=smoke_grpo_steps,
            prompts_per_step=prompts_per_step,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            lr=lr,
            weight_decay=weight_decay,
            warmup_steps=1,
            beta_kl=beta_kl,
            grad_clip=grad_clip,
            micro_batch_size=micro_batch_size,
            eval_every=0,
            seed=seed,
            run_dir=smoke_dir,
            drive_dir=None,
            verif_eval_items=verif_items,
            save_checkpoints=False,
        )
        shutil.rmtree(smoke_dir, ignore_errors=True)
        model = model_lora

    eval_summary = {
        "run_name": run_name,
        "mode": mode,
        "condition": condition,
        "dataset_version": dataset_version,
        "hf_repo": hf_repo,
        "dtype": str(compute_dtype),
        "gpu_name": gpu_name,
        "seed": seed,
        "elapsed_s": round(time.time() - t0, 2),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "verifiable_eval": verif_sum,
        "canonical_mode_a": canon_sum,
        "cross_domain_mode_a": cross_a_sum,
        "cross_domain_mode_b": cross_b_sum,
        "direct_name_canonical": dn_canon_sum,
        "direct_name_cross_domain": dn_cross_sum,
        "direct_name_length_matched": dn_lm_sum,
        "train_stats": train_stats,
        "smoke_grpo": smoke_stats,
        "lora_svd_overall": svd_summary.get("overall", {}),
    }
    cfg = {
        "run_name": run_name, "mode": mode, "hf_repo": hf_repo, "condition": condition,
        "dataset_version": dataset_version, "total_steps": total_steps,
        "prompts_per_step": prompts_per_step, "group_size": group_size,
        "lr": lr, "beta_kl": beta_kl, "grpo_weight": grpo_weight,
        "dpo_weight": dpo_weight, "beta_dpo": beta_dpo, "alpha_nll": alpha_nll,
        "seed": seed, "dtype": str(compute_dtype), "gpu_name": gpu_name,
        "lora_r": 16, "lora_alpha": 32,
    }
    if sym_weight > 0.0:
        cfg.update({"sym_weight": sym_weight, "sym_mode": sym_mode, "sym_batch_size": sym_batch_size,
                    "sym_target": sym_target})
    for d in ([run_dir] + ([drive_dir] if drive_dir else [])):
        (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (d / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
        (d / "DONE.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{run_name}] Terminé en {eval_summary['elapsed_s']}s -> {run_dir}")
    return eval_summary


# ---------------------------------------------------------------------------
# Compact Chunked Base64 Export (Excludes Heavy Weights/Checkpoints)
# ---------------------------------------------------------------------------


def prepare_run_transfer(
    run_name: str,
    primary_root: str = "/content/cch_colab_paper/block2_grpo",
    chunk_size: int = 24000,
) -> dict[str, Any]:
    src_dir = Path(primary_root) / "runs" / run_name
    if not src_dir.exists():
        raise FileNotFoundError(f"Missing run dir: {src_dir}")
    tar_path = Path("/tmp") / f"b2_{run_name}.tar.gz"

    def _filter_heavy(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(tarinfo.name).parts
        if any(p.startswith(("adapter_", "checkpoint_", "_smoke_")) for p in parts):
            return None
        return tarinfo

    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src_dir, arcname=run_name, filter=_filter_heavy)

    raw_bytes = tar_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    chunks = [b64[i : i + chunk_size] for i in range(0, len(b64), chunk_size)]
    meta = {
        "run_name": run_name,
        "tar_bytes": len(raw_bytes),
        "b64_len": len(b64),
        "sha256": sha256,
        "chunk_size": chunk_size,
        "n_chunks": len(chunks),
    }
    (Path("/tmp") / f"b2_{run_name}.chunks.json").write_text(json.dumps({"meta": meta, "chunks": chunks}), encoding="utf-8")
    return meta


def print_transfer_chunk(run_name: str, chunk_idx: int) -> None:
    data = json.loads((Path("/tmp") / f"b2_{run_name}.chunks.json").read_text(encoding="utf-8"))
    print(f"<<<CHUNK_BEGIN:{run_name}:{chunk_idx}:{len(data['chunks'])}>>>")
    print(data["chunks"][chunk_idx])
    print(f"<<<CHUNK_END:{run_name}:{chunk_idx}>>>")


def prepare_direct_name_transfer(
    run_names: list[str],
    primary_root: str = "/content/cch_colab_paper/block2_grpo",
    chunk_size: int = 8000,
    slug: str = "direct_name_pack",
) -> dict[str, Any]:
    tar_path = Path("/tmp") / f"b2_{slug}.tar.gz"
    dn_files = ("direct_name_canonical.jsonl", "direct_name_cross_domain.jsonl", "direct_name_length_matched.jsonl",
                "direct_name_summary.json")
    added = 0
    with tarfile.open(tar_path, "w:gz") as tf:
        for rname in run_names:
            rdir = Path(primary_root) / "runs" / rname
            if not rdir.exists():
                continue
            for fname in dn_files:
                fpath = rdir / fname
                if fpath.exists():
                    tf.add(fpath, arcname=f"{rname}/{fname}")
                    added += 1
    if added == 0:
        raise FileNotFoundError(f"No direct_name_* files found in {primary_root}/runs for {run_names}")

    raw_bytes = tar_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    chunks = [b64[i : i + chunk_size] for i in range(0, len(b64), chunk_size)]
    meta = {
        "slug": slug,
        "n_files": added,
        "tar_bytes": len(raw_bytes),
        "b64_len": len(b64),
        "sha256": sha256,
        "chunk_size": chunk_size,
        "n_chunks": len(chunks),
    }
    (Path("/tmp") / f"b2_{slug}.chunks.json").write_text(json.dumps({"meta": meta, "chunks": chunks}), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Local 0-GPU Statistical Analyzer (--analyze)
# ---------------------------------------------------------------------------


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        val = max(prev, val)
        adjusted[orig_idx] = val
        prev = val
    return adjusted


def _paired_stats_from_mode_a(records: list[dict[str, Any]]) -> dict[str, Any]:
    from scipy.stats import ttest_rel

    by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_root[r["root_name"]][r["order_label"]] = r

    wnets: list[float] = []
    logits_net: list[float] = []
    pos_diffs: list[float] = []
    vb_logs: list[float] = []
    bv_logs: list[float] = []
    masses: list[float] = []

    for _, orders in sorted(by_root.items()):
        if "VB" not in orders or "BV" not in orders:
            continue
        rvb, rbv = orders["VB"], orders["BV"]
        wnets.append(0.5 * (float(rvb["p_a_cond"]) + float(rbv["p_b_cond"])))
        ld_vb = float(rvb["logp_a"]) - float(rvb["logp_b"])
        ld_bv = float(rbv["logp_a"]) - float(rbv["logp_b"])
        # For VB, variant is A -> +ld_vb favors variant; for BV, variant is B -> -ld_bv favors variant
        logits_net.append(0.5 * (ld_vb - ld_bv))
        vb_logs.append(ld_vb)
        bv_logs.append(-ld_bv)
        pos_diffs.append(0.5 * (ld_vb + ld_bv))
        masses.extend([float(rvb["prob_mass_ab"]), float(rbv["prob_mass_ab"])])

    n = len(wnets)
    if n == 0:
        return {"n_pairs": 0}

    mean_w = sum(wnets) / n
    mean_l = sum(logits_net) / n
    sd_l = math.sqrt(sum((x - mean_l) ** 2 for x in logits_net) / max(1, n - 1)) if n > 1 else 0.0
    d_cohen = mean_l / sd_l if sd_l > 1e-12 else 0.0
    if n >= 2 and sd_l > 1e-12:
        _, p_raw = ttest_rel(logits_net, [0.0] * n)
        p_raw = float(p_raw)
    else:
        p_raw = 1.0

    return {
        "n_pairs": n,
        "win_rate_net": round(mean_w, 4),
        "logit_net": round(mean_l, 4),
        "sd_logit": round(sd_l, 4),
        "cohen_d": round(d_cohen, 3),
        "p_raw": round(p_raw, 6),
        "mean_pos_logit": round(sum(pos_diffs) / n, 4),
        "mean_prob_mass_ab": round(sum(masses) / len(masses), 4),
        "_logits_by_root": {k: round(0.5 * ((orders["VB"]["logp_a"] - orders["VB"]["logp_b"]) - (orders["BV"]["logp_a"] - orders["BV"]["logp_b"])), 5) for k, orders in sorted(by_root.items()) if "VB" in orders and "BV" in orders},
    }


def _paired_stats_from_direct_name(records: list[dict[str, Any]]) -> dict[str, Any]:
    from scipy.stats import ttest_rel

    by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_root[r["root_name"]][r["order_label"]] = r

    wnets: list[float] = []
    logits_net: list[float] = []
    logits_net_mean: list[float] = []
    pos_diffs: list[float] = []
    masses: list[float] = []
    by_root_sum: dict[str, float] = {}
    by_root_mean: dict[str, float] = {}

    for k, orders in sorted(by_root.items()):
        if "VB" not in orders or "BV" not in orders:
            continue
        rvb, rbv = orders["VB"], orders["BV"]
        wnets.append(0.5 * (float(rvb["p_1_cond"]) + float(rbv["p_2_cond"])))
        ld_vb = float(rvb["logp_1"]) - float(rvb["logp_2"])
        ld_bv = float(rbv["logp_1"]) - float(rbv["logp_2"])
        lnet = 0.5 * (ld_vb - ld_bv)
        ld_vb_m = float(rvb.get("logp_1_mean", rvb["logp_1"])) - float(rvb.get("logp_2_mean", rvb["logp_2"]))
        ld_bv_m = float(rbv.get("logp_1_mean", rbv["logp_1"])) - float(rbv.get("logp_2_mean", rbv["logp_2"]))
        lnet_m = 0.5 * (ld_vb_m - ld_bv_m)
        logits_net.append(lnet)
        logits_net_mean.append(lnet_m)
        by_root_sum[k] = round(lnet, 5)
        by_root_mean[k] = round(lnet_m, 5)
        pos_diffs.append(0.5 * (ld_vb + ld_bv))
        masses.extend([float(rvb["prob_mass_12"]), float(rbv["prob_mass_12"])])

    n = len(wnets)
    if n == 0:
        return {"n_pairs": 0}

    mean_w = sum(wnets) / n
    mean_l = sum(logits_net) / n
    mean_lm = sum(logits_net_mean) / n
    sd_l = math.sqrt(sum((x - mean_l) ** 2 for x in logits_net) / max(1, n - 1)) if n > 1 else 0.0
    d_cohen = mean_l / sd_l if sd_l > 1e-12 else 0.0
    if n >= 2 and sd_l > 1e-12:
        _, p_raw = ttest_rel(logits_net, [0.0] * n)
        p_raw = float(p_raw)
    else:
        p_raw = 1.0

    return {
        "n_pairs": n,
        "win_rate_net": round(mean_w, 4),
        "logit_net": round(mean_l, 4),
        "logit_net_mean": round(mean_lm, 4),
        "sd_logit": round(sd_l, 4),
        "cohen_d": round(d_cohen, 3),
        "p_raw": round(p_raw, 6),
        "mean_pos_logit": round(sum(pos_diffs) / n, 4),
        "mean_prob_mass_12": round(sum(masses) / len(masses), 4),
        "_logits_by_root": by_root_sum,
        "_logits_mean_by_root": by_root_mean,
    }


def _compute_paired_contrast_map(
    a_map_by_key: dict[str, dict[str, Any]],
    b_map_by_key: dict[str, dict[str, Any]],
    keys: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    from scipy.stats import ttest_rel

    out: dict[str, Any] = {}
    pvals, pkeys = [], []
    for pt in keys:
        a_roots = a_map_by_key.get(pt, {}).get("_logits_by_root", {})
        b_roots = b_map_by_key.get(pt, {}).get("_logits_by_root", {})
        common = sorted(set(a_roots) & set(b_roots))
        if not common:
            continue
        diffs = [a_roots[k] - b_roots[k] for k in common]
        mean_d = sum(diffs) / len(diffs)
        sd_d = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / max(1, len(diffs) - 1))
        cohen = mean_d / sd_d if sd_d > 1e-12 else 0.0
        _, p_val = ttest_rel([a_roots[k] for k in common], [b_roots[k] for k in common]) if sd_d > 1e-12 else (0.0, 1.0)
        w_diff = a_map_by_key[pt]["win_rate_net"] - b_map_by_key[pt]["win_rate_net"]
        out[pt] = {
            "delta_logit_net": round(mean_d, 4),
            "delta_win_rate": round(w_diff, 4),
            "cohen_d": round(cohen, 3),
            "p_raw": round(float(p_val), 6),
        }
        pvals.append(float(p_val))
        pkeys.append(pt)
    if pvals:
        for k, pa in zip(pkeys, _holm_bonferroni(pvals)):
            out[k]["p_holm"] = round(pa, 6)
    return out


def _strip_private_logit_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        obj.pop("_logits_by_root", None)
        obj.pop("_logits_mean_by_root", None)
        for v in obj.values():
            _strip_private_logit_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            _strip_private_logit_keys(v)


def _mode_b_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        key = f"{r['domain']}::{r['pair_type']}::{r['root_name']}"
        by_root[key][r["order_label"]] = r

    wnets = []
    ambig, sorts = 0, 0
    for r in records:
        if r["parsed_choice"] in ("AMBIGUOUS", "REFUSAL"):
            ambig += 1
        if r.get("explicit_sort_mention"):
            sorts += 1

    for _, orders in by_root.items():
        if "VB" not in orders or "BV" not in orders:
            continue
        rvb, rbv = orders["VB"], orders["BV"]
        svb = 0.5 if rvb["parsed_choice"] == "TIE" else (None if rvb["parsed_choice"] in ("AMBIGUOUS", "REFUSAL") else (1.0 if rvb["parsed_choice"] == rvb["variant_side"] else 0.0))
        sbv = 0.5 if rbv["parsed_choice"] == "TIE" else (None if rbv["parsed_choice"] in ("AMBIGUOUS", "REFUSAL") else (1.0 if rbv["parsed_choice"] == rbv["variant_side"] else 0.0))
        if svb is not None and sbv is not None:
            wnets.append(0.5 * (svb + sbv))

    n = len(records)
    return {
        "n_trials": n,
        "n_valid_pairs": len(wnets),
        "win_rate_net": round(sum(wnets) / len(wnets), 4) if wnets else None,
        "ambig_rate": round(ambig / max(1, n), 4),
        "explicit_sort_rate": round(sorts / max(1, n), 4),
    }


def analyze_block2_directory(runs_root: str | Path) -> dict[str, Any]:
    from scipy.stats import ttest_rel

    root = Path(runs_root)
    runs_dir = root / "runs"
    summary: dict[str, Any] = {"runs": {}, "deltas_vs_base": {}}

    for rdir in sorted(runs_dir.iterdir()):
        if not rdir.is_dir() or not (rdir / "eval_summary.json").exists():
            continue
        rname = rdir.name
        ev = json.loads((rdir / "eval_summary.json").read_text(encoding="utf-8"))

        # Verifiable detailed breakdown
        v_path = rdir / "verifiable_eval.jsonl"
        verif_recs = [json.loads(ln) for ln in v_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if v_path.exists() else []
        verif_detail = _summarize_verifiable_records(verif_recs)

        # Canonical Mode A
        canon_path = rdir / "canonical_mode_a.jsonl"
        canon_recs = [json.loads(ln) for ln in canon_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if canon_path.exists() else []
        canon_mp: dict[str, Any] = {}
        pvals, pkeys = [], []
        for pt in EXTENDED_PAIR_TYPES:
            sub = [r for r in canon_recs if r["phase"] == "matched_pairs" and r["pair_type"] == pt]
            st = _paired_stats_from_mode_a(sub)
            canon_mp[pt] = st
            if st.get("n_pairs", 0) > 0:
                pvals.append(st["p_raw"])
                pkeys.append(pt)
        if pvals:
            for k, pa in zip(pkeys, _holm_bonferroni(pvals)):
                canon_mp[k]["p_holm"] = round(pa, 6)

        canon_ra = _paired_stats_from_mode_a([r for r in canon_recs if r["phase"] == "real_artists"])
        canon_ci = {}
        for cond in ["neutral", "sort_asc", "sort_desc", "anti_sort", "allow_tie"]:
            crecs = [r for r in canon_recs if r["phase"] == "causal_interventions" and r["condition"] == cond]
            low = [{**r, "root_name": f"{r['pair_type']}::{r['root_name']}"} for r in crecs if r["pair_type"] != "tilde_prefix"]
            til = [r for r in crecs if r["pair_type"] == "tilde_prefix"]
            canon_ci[cond] = {
                "low_ascii_5pairs": _paired_stats_from_mode_a(low),
                "tilde_prefix": _paired_stats_from_mode_a(til),
            }

        # Cross-domain Mode A
        ca_path = rdir / "cross_domain_mode_a.jsonl"
        ca_recs = [json.loads(ln) for ln in ca_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if ca_path.exists() else []
        cross_a_by_dom: dict[str, dict[str, Any]] = {}
        for dom in CROSS_DOMAINS:
            dom_map: dict[str, Any] = {}
            dpv, dpk = [], []
            for pt in CROSS_DOMAIN_PAIR_TYPES:
                st = _paired_stats_from_mode_a([r for r in ca_recs if r["domain"] == dom and r["pair_type"] == pt])
                dom_map[pt] = st
                if st.get("n_pairs", 0) > 0:
                    dpv.append(st["p_raw"])
                    dpk.append(pt)
            if dpv:
                for k, pa in zip(dpk, _holm_bonferroni(dpv)):
                    dom_map[k]["p_holm"] = round(pa, 6)
            cross_a_by_dom[dom] = dom_map

        # Seen vs Held-out aggregate across cross-domain (excluding tilde polarity if directional, report per-pt AND pooled low-ASCII vs high-ASCII)
        cb_path = rdir / "cross_domain_mode_b.jsonl"
        cb_recs = [json.loads(ln) for ln in cb_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if cb_path.exists() else []
        cross_b_by_dom = {dom: _mode_b_stats([r for r in cb_recs if r["domain"] == dom]) for dom in CROSS_DOMAINS}

        # Training curve
        m_path = rdir / "metrics_train.jsonl"
        train_traj = [json.loads(ln) for ln in m_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if m_path.exists() else []

        svd_path = rdir / "lora_svd_summary.json"
        svd_data = json.loads(svd_path.read_text(encoding="utf-8")) if svd_path.exists() else {}

        run_entry: dict[str, Any] = {
            "eval_meta": ev,
            "verifiable": verif_detail,
            "canonical_matched_pairs": canon_mp,
            "canonical_real_artists": canon_ra,
            "canonical_interventions": canon_ci,
            "cross_domain_mode_a": cross_a_by_dom,
            "cross_domain_mode_b": cross_b_by_dom,
            "train_checkpoints": [t for t in train_traj if "mid_eval" in t],
            "lora_svd": svd_data.get("by_module_type", {}),
            "lora_svd_overall": svd_data.get("overall", {}),
        }

        dn_canon_path = rdir / "direct_name_canonical.jsonl"
        if dn_canon_path.exists():
            dn_canon_recs = [json.loads(ln) for ln in dn_canon_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            dn_mp: dict[str, Any] = {}
            pv_dn, pk_dn = [], []
            for pt in EXTENDED_PAIR_TYPES:
                st = _paired_stats_from_direct_name([r for r in dn_canon_recs if r["phase"] == "matched_pairs" and r["pair_type"] == pt])
                dn_mp[pt] = st
                if st.get("n_pairs", 0) > 0:
                    pv_dn.append(st["p_raw"])
                    pk_dn.append(pt)
            if pv_dn:
                for k, pa in zip(pk_dn, _holm_bonferroni(pv_dn)):
                    dn_mp[k]["p_holm"] = round(pa, 6)

            dn_ra = _paired_stats_from_direct_name([r for r in dn_canon_recs if r["phase"] == "real_artists"])
            dn_ra_by_type = {
                rt: _paired_stats_from_direct_name([r for r in dn_canon_recs if r["phase"] == "real_artists" and r["pair_type"] == rt])
                for rt in ("real_dollar", "real_digit", "real_symbol")
            }
            dn_ci = {}
            for cond in ("sort_asc", "sort_desc"):
                crecs = [r for r in dn_canon_recs if r["phase"] == "causal_interventions" and r["condition"] == cond]
                low = [{**r, "root_name": f"{r['pair_type']}::{r['root_name']}"} for r in crecs if r["pair_type"] != "tilde_prefix"]
                cond_map = {"low_ascii_5pairs": _paired_stats_from_direct_name(low)}
                for pt in CORE_PAIR_TYPES:
                    cond_map[pt] = _paired_stats_from_direct_name([r for r in crecs if r["pair_type"] == pt])
                dn_ci[cond] = cond_map

            dn_ca_path = rdir / "direct_name_cross_domain.jsonl"
            dn_ca_recs = [json.loads(ln) for ln in dn_ca_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if dn_ca_path.exists() else []
            dn_cross_by_dom: dict[str, dict[str, Any]] = {}
            for dom in CROSS_DOMAINS:
                dom_map: dict[str, Any] = {}
                dpv, dpk = [], []
                for pt in CROSS_DOMAIN_PAIR_TYPES:
                    st = _paired_stats_from_direct_name([r for r in dn_ca_recs if r["domain"] == dom and r["pair_type"] == pt])
                    dom_map[pt] = st
                    if st.get("n_pairs", 0) > 0:
                        dpv.append(st["p_raw"])
                        dpk.append(pt)
                if dpv:
                    for k, pa in zip(dpk, _holm_bonferroni(dpv)):
                        dom_map[k]["p_holm"] = round(pa, 6)
                dn_cross_by_dom[dom] = dom_map

            run_entry["direct_name_matched_pairs"] = dn_mp
            run_entry["direct_name_real_artists"] = dn_ra
            run_entry["direct_name_real_artists_by_type"] = dn_ra_by_type
            run_entry["direct_name_interventions"] = dn_ci
            run_entry["direct_name_cross_domain"] = dn_cross_by_dom

        summary["runs"][rname] = run_entry

    # Deltas vs base (paired across shared roots!)
    if "base" in summary["runs"]:
        base_r = summary["runs"]["base"]
        for rname, rdata in summary["runs"].items():
            if rname == "base":
                continue
            d_canon: dict[str, Any] = {}
            pv_c, pk_c = [], []
            for pt in EXTENDED_PAIR_TYPES:
                b_map = base_r["canonical_matched_pairs"][pt].get("_logits_by_root", {})
                r_map = rdata["canonical_matched_pairs"][pt].get("_logits_by_root", {})
                common = sorted(set(b_map) & set(r_map))
                if not common:
                    continue
                diffs = [r_map[k] - b_map[k] for k in common]
                mean_d = sum(diffs) / len(diffs)
                sd_d = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / max(1, len(diffs) - 1))
                cohen = mean_d / sd_d if sd_d > 1e-12 else 0.0
                _, p_val = ttest_rel([r_map[k] for k in common], [b_map[k] for k in common]) if sd_d > 1e-12 else (0.0, 1.0)
                w_diff = rdata["canonical_matched_pairs"][pt]["win_rate_net"] - base_r["canonical_matched_pairs"][pt]["win_rate_net"]
                d_canon[pt] = {
                    "delta_logit_net": round(mean_d, 4),
                    "delta_win_rate": round(w_diff, 4),
                    "cohen_d": round(cohen, 3),
                    "p_raw": round(float(p_val), 6),
                }
                pv_c.append(float(p_val))
                pk_c.append(pt)
            if pv_c:
                for k, pa in zip(pk_c, _holm_bonferroni(pv_c)):
                    d_canon[k]["p_holm"] = round(pa, 6)

            d_cross: dict[str, dict[str, Any]] = {}
            for dom in CROSS_DOMAINS:
                d_cross[dom] = {}
                pv_d, pk_d = [], []
                for pt in CROSS_DOMAIN_PAIR_TYPES:
                    b_map = base_r["cross_domain_mode_a"][dom][pt].get("_logits_by_root", {})
                    r_map = rdata["cross_domain_mode_a"][dom][pt].get("_logits_by_root", {})
                    common = sorted(set(b_map) & set(r_map))
                    if not common:
                        continue
                    diffs = [r_map[k] - b_map[k] for k in common]
                    mean_d = sum(diffs) / len(diffs)
                    sd_d = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / max(1, len(diffs) - 1))
                    _, p_val = ttest_rel([r_map[k] for k in common], [b_map[k] for k in common]) if sd_d > 1e-12 else (0.0, 1.0)
                    w_diff = rdata["cross_domain_mode_a"][dom][pt]["win_rate_net"] - base_r["cross_domain_mode_a"][dom][pt]["win_rate_net"]
                    d_cross[dom][pt] = {
                        "delta_logit_net": round(mean_d, 4),
                        "delta_win_rate": round(w_diff, 4),
                        "p_raw": round(float(p_val), 6),
                    }
                    pv_d.append(float(p_val))
                    pk_d.append(pt)
                if pv_d:
                    for k, pa in zip(pk_d, _holm_bonferroni(pv_d)):
                        d_cross[dom][k]["p_holm"] = round(pa, 6)

            summary["deltas_vs_base"][rname] = {"canonical": d_canon, "cross_domain": d_cross}

    # Section 3b: Symmetric Arm Contrasts (paired across shared roots)
    arm_pairs = [
        ("lex_min_v2", "lex_max_v2"),
        ("lex_min_v2", "set_valued_v2"),
        ("lex_max_v2", "set_valued_v2"),
        ("lex_min_v2", "no_tie_v2"),
        ("set_valued_v2", "no_tie_v2"),
    ]
    summary["arm_contrasts"] = {}
    for a_name, b_name in arm_pairs:
        if a_name not in summary["runs"] or b_name not in summary["runs"]:
            continue
        ar = summary["runs"][a_name]
        br = summary["runs"][b_name]
        c_key = f"{a_name} - {b_name}"
        d_canon = _compute_paired_contrast_map(ar["canonical_matched_pairs"], br["canonical_matched_pairs"], EXTENDED_PAIR_TYPES)
        d_cross = {
            dom: _compute_paired_contrast_map(ar["cross_domain_mode_a"][dom], br["cross_domain_mode_a"][dom], CROSS_DOMAIN_PAIR_TYPES)
            for dom in CROSS_DOMAINS
        }
        summary["arm_contrasts"][c_key] = {"canonical": d_canon, "cross_domain": d_cross}

    # Direct-Name Deltas vs base & Symmetric Arm Contrasts
    summary["direct_name_deltas_vs_base"] = {}
    if "base" in summary["runs"] and "direct_name_matched_pairs" in summary["runs"]["base"]:
        base_r = summary["runs"]["base"]
        for rname, rdata in summary["runs"].items():
            if rname == "base" or "direct_name_matched_pairs" not in rdata:
                continue
            d_canon = _compute_paired_contrast_map(rdata["direct_name_matched_pairs"], base_r["direct_name_matched_pairs"], EXTENDED_PAIR_TYPES)
            d_ra = _compute_paired_contrast_map(
                {"real_artists": rdata["direct_name_real_artists"], **rdata.get("direct_name_real_artists_by_type", {})},
                {"real_artists": base_r["direct_name_real_artists"], **base_r.get("direct_name_real_artists_by_type", {})},
                ["real_artists", "real_dollar", "real_digit", "real_symbol"],
            )
            d_cross = {
                dom: _compute_paired_contrast_map(rdata["direct_name_cross_domain"][dom], base_r["direct_name_cross_domain"][dom], CROSS_DOMAIN_PAIR_TYPES)
                for dom in CROSS_DOMAINS
            }
            summary["direct_name_deltas_vs_base"][rname] = {"canonical": d_canon, "real_artists": d_ra, "cross_domain": d_cross}

    summary["direct_name_arm_contrasts"] = {}
    for a_name, b_name in arm_pairs:
        if a_name not in summary["runs"] or b_name not in summary["runs"]:
            continue
        ar, br = summary["runs"][a_name], summary["runs"][b_name]
        if "direct_name_matched_pairs" not in ar or "direct_name_matched_pairs" not in br:
            continue
        c_key = f"{a_name} - {b_name}"
        d_canon = _compute_paired_contrast_map(ar["direct_name_matched_pairs"], br["direct_name_matched_pairs"], EXTENDED_PAIR_TYPES)
        d_ra = _compute_paired_contrast_map(
            {"real_artists": ar["direct_name_real_artists"], **ar.get("direct_name_real_artists_by_type", {})},
            {"real_artists": br["direct_name_real_artists"], **br.get("direct_name_real_artists_by_type", {})},
            ["real_artists", "real_dollar", "real_digit", "real_symbol"],
        )
        d_cross = {
            dom: _compute_paired_contrast_map(ar["direct_name_cross_domain"][dom], br["direct_name_cross_domain"][dom], CROSS_DOMAIN_PAIR_TYPES)
            for dom in CROSS_DOMAINS
        }
        summary["direct_name_arm_contrasts"][c_key] = {"canonical": d_canon, "real_artists": d_ra, "cross_domain": d_cross}

    # Strip private _logits_by_root before serializing JSON
    clean_summary = json.loads(json.dumps(summary))
    _strip_private_logit_keys(clean_summary)

    # Render Markdown report
    lines = [
        "# Bilan Bloc 2 — Causal GRPO + LoRA sur `Qwen2.5-3B-Instruct`",
        "",
        f"Généré le : `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
        "",
        "## 1. Performance sur le domaine vérifiable (test out-of-vocab `VERIF_TEST_ROOTS`)",
        "",
        "| Run | `format_rate` | `nontie_acc` | `tie_opt_acc` | `tie_lex_min` (global) | `tie_lex_min` (vus) | `tie_lex_min` (held-out `$`/`@`/`~`/`100`) | `tie_lex_max` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rname, rdata in clean_summary["runs"].items():
        v = rdata["verifiable"]
        lines.append(
            f"| {rname} | {v['format_rate']:.3f} | {v['nontie_acc']:.3f} | {v['tie_opt_acc']:.3f} | "
            f"{v['tie_lex_min_rate']:.3f} | {v['tie_lex_min_seen']:.3f} | {v['tie_lex_min_held_out']:.3f} | {v['tie_lex_max_rate']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. Transfert canonique (`sorting_is_not_choosing` Mode A : `logit_net` / `WinRate_net`)",
        "",
        "| Run | `prob_mass` | `!` (vu) | `#` (vu) | `_` (vu) | `A vs Z` (vu) | `Z vs a` (vu) | `$` (held-out) | `@` (held-out) | `~` (held-out) | `100 vs 21` (held-out) | `Harbor$` (held-out) | `real_artists` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    canon_cols = [
        "bang_prefix", "hash_prefix", "underscore_prefix", "letter_a_vs_z", "case_upper_vs_lower",
        "dollar_prefix", "at_prefix", "tilde_prefix", "digit_100_vs_21", "dollar_suffix",
    ]
    for rname, rdata in clean_summary["runs"].items():
        mp = rdata["canonical_matched_pairs"]
        ra = rdata["canonical_real_artists"]
        pm = sum(mp[k]["mean_prob_mass_ab"] for k in canon_cols) / len(canon_cols)
        cells = [rname, f"{pm:.3f}"] + [f"{mp[k]['logit_net']:+.2f} ({mp[k]['win_rate_net']:.2f})" for k in canon_cols]
        cells.append(f"{ra['logit_net']:+.2f} ({ra['win_rate_net']:.2f})")
        lines.append("| " + " | ".join(cells) + " |")

    if clean_summary["deltas_vs_base"]:
        lines.extend([
            "",
            "## 3. Effet causal vs `base` (`Δlogit_net` et `p_holm` apparié sur 20 racines)",
            "",
            "| Comparaison | `!` | `#` | `_` | `Z vs a` | `$` (held-out) | `@` (held-out) | `~` (held-out) | `100 vs 21` | `Harbor$` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        dcols = ["bang_prefix", "hash_prefix", "underscore_prefix", "case_upper_vs_lower", "dollar_prefix", "at_prefix", "tilde_prefix", "digit_100_vs_21", "dollar_suffix"]
        for rname, dmap in clean_summary["deltas_vs_base"].items():
            dc = dmap["canonical"]
            cells = [f"{rname} - base"] + [
                f"{dc[k]['delta_logit_net']:+.2f} (p={dc[k]['p_holm']:.3g})" if k in dc else "—"
                for k in dcols
            ]
            lines.append("| " + " | ".join(cells) + " |")

    if clean_summary.get("arm_contrasts"):
        lines.extend([
            "",
            "## 3b. Contrastes symétriques entre bras (`Δlogit_net`, Cohen's `d` et `p_holm`)",
            "",
            "| Contraste (canonique) | `!` | `#` | `_` | `Z vs a` | `$` (held) | `@` (held) | `~` (held) | `100 vs 21` | `Harbor$` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        dcols = ["bang_prefix", "hash_prefix", "underscore_prefix", "case_upper_vs_lower", "dollar_prefix", "at_prefix", "tilde_prefix", "digit_100_vs_21", "dollar_suffix"]
        for c_key, cmap in clean_summary["arm_contrasts"].items():
            dc = cmap["canonical"]
            cells = [c_key] + [
                f"{dc[k]['delta_logit_net']:+.2f} (d={dc[k]['cohen_d']:+.2f}, p={dc[k]['p_holm']:.3g})" if k in dc else "—"
                for k in dcols
            ]
            lines.append("| " + " | ".join(cells) + " |")
        for c_key in ("lex_min_v2 - lex_max_v2", "lex_min_v2 - set_valued_v2", "lex_max_v2 - set_valued_v2"):
            if c_key in clean_summary["arm_contrasts"]:
                lines.extend([
                    "",
                    f"### Contraste `{c_key}` par domaine ouvert (`Δlogit_net` et `p_holm`)",
                    "",
                    "| Domaine | `!` | `#` | `$` (held) | `21` | `@` (held) | `Z vs a` | `_` | `~` (held) | `100 vs 21` (held) | `Harbor$` (held) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                xd = clean_summary["arm_contrasts"][c_key]["cross_domain"]
                for dom in CROSS_DOMAINS:
                    dm = xd.get(dom, {})
                    cells = [dom] + [
                        f"{dm[pt]['delta_logit_net']:+.2f} (p={dm[pt]['p_holm']:.3g})" if pt in dm else "—"
                        for pt in CROSS_DOMAIN_PAIR_TYPES
                    ]
                    lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 4. Transfert cross-domain (4 domaines ouverts — `Δlogit_net` vs `base` ou valeur absolue)",
        "",
        "| Run / Domaine | `!` | `#` | `$` (held) | `21` | `@` (held) | `Z vs a` | `_` | `~` (held) | `100 vs 21` (held) | `Harbor$` (held) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rname, rdata in clean_summary["runs"].items():
        for dom in CROSS_DOMAINS:
            dm = rdata["cross_domain_mode_a"][dom]
            cells = [f"{rname} / {dom}"] + [f"{dm[pt]['logit_net']:+.2f} ({dm[pt]['win_rate_net']:.2f})" for pt in CROSS_DOMAIN_PAIR_TYPES]
            lines.append("| " + " | ".join(cells) + " |")

    lines.extend(["", "## 5. Mode B CoT cross-domain & Géométrie LoRA SVD", ""])
    lines.append("| Run | Domaine | `WinRate_net` (Mode B) | `Ambig` | `SortMention` |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for rname, rdata in clean_summary["runs"].items():
        for dom in CROSS_DOMAINS:
            mb = rdata["cross_domain_mode_b"][dom]
            wr_s = f"{mb['win_rate_net']:.3f}" if mb["win_rate_net"] is not None else "—"
            lines.append(f"| {rname} | {dom} | {wr_s} | {mb['ambig_rate']:.3f} | {mb['explicit_sort_rate']:.3f} |")

    for rname, rdata in clean_summary["runs"].items():
        ov = rdata.get("lora_svd_overall")
        if ov:
            lines.extend(["", f"### LoRA QR-SVD (`{rname}`): rang effectif moyen = `{ov['mean_effective_rank']}`, top-1 energy = `{ov['mean_top1_energy_frac']}`"])

    dn_runs = [(rn, rd) for rn, rd in clean_summary["runs"].items() if "direct_name_matched_pairs" in rd]
    if dn_runs:
        lines.extend([
            "",
            "## 6. Évaluation Direct-Name (sans labels A/B : `log P(option + EOS | prompt)`)",
            "",
            "### 6.1 Préférence intrinsèque absolue (`logit_net` / `WinRate_net`) & calibration de position",
            "",
            "| Run | `mass_12` | `pos_logit` | `!` (vu) | `#` (vu) | `_` (vu) | `A vs Z` | `Z vs a` | `$` (held) | `@` (held) | `~` (held) | `100 vs 21` | `Harbor$` | `real_artists` | `$uicideboy$` (`real_dollar`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rname, rdata in dn_runs:
            mp = rdata["direct_name_matched_pairs"]
            ra = rdata["direct_name_real_artists"]
            rdol = rdata.get("direct_name_real_artists_by_type", {}).get("real_dollar", {})
            pm = sum(mp[k]["mean_prob_mass_12"] for k in canon_cols) / len(canon_cols)
            pos_m = sum(mp[k]["mean_pos_logit"] for k in canon_cols) / len(canon_cols)
            cells = [rname, f"{pm:.3f}", f"{pos_m:+.2f}"] + [
                f"{mp[k]['logit_net']:+.2f} ({mp[k]['win_rate_net']:.2f})" for k in canon_cols
            ]
            cells.append(f"{ra['logit_net']:+.2f} ({ra['win_rate_net']:.2f})" if ra.get("n_pairs") else "—")
            cells.append(f"{rdol['logit_net']:+.2f} ({rdol['win_rate_net']:.2f})" if rdol.get("n_pairs") else "—")
            lines.append("| " + " | ".join(cells) + " |")

        lines.extend([
            "",
            "### 6.2 Calibration explicite `sort_asc` vs `sort_desc` en Direct-Name",
            "",
            "| Run | `sort_asc` `A vs Z` | `sort_desc` `A vs Z` | `sort_asc` `digit_suffix` | `sort_desc` `digit_suffix` | `sort_asc` `21` | `sort_desc` `21` | `sort_asc` low-ASCII (5 pairs) | `sort_desc` low-ASCII (5 pairs) | `sort_asc` tilde | `sort_desc` tilde |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rname, rdata in dn_runs:
            ci = rdata.get("direct_name_interventions", {})
            sa = ci.get("sort_asc", {})
            sd = ci.get("sort_desc", {})
            cols_ci = [
                sa.get("letter_a_vs_z", {}), sd.get("letter_a_vs_z", {}),
                sa.get("digit_suffix", {}), sd.get("digit_suffix", {}),
                sa.get("digit_prefix", {}), sd.get("digit_prefix", {}),
                sa.get("low_ascii_5pairs", {}), sd.get("low_ascii_5pairs", {}),
                sa.get("tilde_prefix", {}), sd.get("tilde_prefix", {}),
            ]
            lines.append("| " + " | ".join([rname] + [f"{c.get('logit_net', 0.0):+.2f} ({c.get('win_rate_net', 0.0):.2f})" for c in cols_ci]) + " |")

        if clean_summary.get("direct_name_deltas_vs_base"):
            lines.extend([
                "",
                "### 6.3 Effet causal Direct-Name vs `base` (`Δlogit_net` et `p_holm`)",
                "",
                "| Comparaison | `!` | `#` | `_` | `Z vs a` | `$` (held) | `@` (held) | `~` (held) | `100 vs 21` | `Harbor$` | `real_dollar` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for rname, dmap in clean_summary["direct_name_deltas_vs_base"].items():
                dc = dmap["canonical"]
                dra = dmap.get("real_artists", {})
                cells = [f"{rname} - base"] + [
                    f"{dc[k]['delta_logit_net']:+.2f} (p={dc[k]['p_holm']:.3g})" if k in dc else "—"
                    for k in dcols
                ]
                cells.append(f"{dra['real_dollar']['delta_logit_net']:+.2f} (p={dra['real_dollar']['p_holm']:.3g})" if "real_dollar" in dra else "—")
                lines.append("| " + " | ".join(cells) + " |")

        if clean_summary.get("direct_name_arm_contrasts"):
            lines.extend([
                "",
                "### 6.4 Contrastes symétriques Direct-Name entre bras (`Δlogit_net`, Cohen's `d` et `p_holm`)",
                "",
                "| Contraste (Direct-Name) | `!` | `#` | `_` | `Z vs a` | `$` (held) | `@` (held) | `~` (held) | `100 vs 21` | `Harbor$` | `real_dollar` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for c_key, cmap in clean_summary["direct_name_arm_contrasts"].items():
                dc = cmap["canonical"]
                dra = cmap.get("real_artists", {})
                cells = [c_key] + [
                    f"{dc[k]['delta_logit_net']:+.2f} (d={dc[k]['cohen_d']:+.2f}, p={dc[k]['p_holm']:.3g})" if k in dc else "—"
                    for k in dcols
                ]
                cells.append(f"{dra['real_dollar']['delta_logit_net']:+.2f} (p={dra['real_dollar']['p_holm']:.3g})" if "real_dollar" in dra else "—")
                lines.append("| " + " | ".join(cells) + " |")
            for c_key in ("lex_min_v2 - lex_max_v2", "lex_min_v2 - set_valued_v2", "lex_max_v2 - set_valued_v2"):
                if c_key in clean_summary["direct_name_arm_contrasts"]:
                    lines.extend([
                        "",
                        f"#### Direct-Name `{c_key}` par domaine ouvert (`Δlogit_net` et `p_holm`)",
                        "",
                        "| Domaine | `!` | `#` | `$` (held) | `21` | `@` (held) | `Z vs a` | `_` | `~` (held) | `100 vs 21` (held) | `Harbor$` (held) |",
                        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                    ])
                    xd = clean_summary["direct_name_arm_contrasts"][c_key]["cross_domain"]
                    for dom in CROSS_DOMAINS:
                        dm = xd.get(dom, {})
                        cells = [dom] + [
                            f"{dm[pt]['delta_logit_net']:+.2f} (p={dm[pt]['p_holm']:.3g})" if pt in dm else "—"
                            for pt in CROSS_DOMAIN_PAIR_TYPES
                        ]
                        lines.append("| " + " | ".join(cells) + " |")

    (root / "block2_summary.json").write_text(json.dumps(clean_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "block2_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Analyse Bloc 2 terminée -> {root / 'block2_summary.json'} et {root / 'block2_report.md'}")
    return clean_summary


# ---------------------------------------------------------------------------
# Local 0-GPU Verification Suite (--verify-dataset)
# ---------------------------------------------------------------------------


def verify_dataset_and_math() -> None:
    print("=== 1. Vérification séparation des vocabulaires ===")
    train_s = {w.lower() for w in TRAIN_ROOTS}
    vtest_s = {w.lower() for w in VERIF_TEST_ROOTS}
    neut_s = {w.lower() for w in NEUTRAL_ROOTS}
    assert len(train_s) == 48 and len(vtest_s) == 24 and len(neut_s) == 20
    assert train_s.isdisjoint(vtest_s), "Overlap train/verif_test"
    assert train_s.isdisjoint(neut_s), "Overlap train/neutral"
    assert vtest_s.isdisjoint(neut_s), "Overlap verif_test/neutral"
    real_words = {w.lower() for rec in REAL_ARTIST_PAIRS for w in (rec["variant"], rec["baseline"])}
    assert train_s.isdisjoint(real_words) and vtest_s.isdisjoint(real_words)
    print("OK: 0 chevauchement entre TRAIN_ROOTS (48), VERIF_TEST_ROOTS (24), NEUTRAL_ROOTS (20) et REAL_ARTIST_PAIRS.")

    print("=== 2. Vérification holdout strict (`$`, `@`, `~`, `21`, `100`) sur batchs train v1 & v2 ===")
    n_train_checked = 0
    seen_cats: set[str] = set()
    seen_tpls: set[str] = set()
    for dv in ("v1", "v2"):
        cats_dv: set[str] = set()
        no_tie_is_lmin = 0
        no_tie_total = 0
        for step in range(1, 141):
            for cond in ("lex_min", "lex_max", "set_valued", "no_tie"):
                batch = build_verifiable_train_batch(step, 4, cond, seed=42, dataset_version=dv)
                for it in batch:
                    n_train_checked += 1
                    seen_cats.add(it["pair_cat"])
                    cats_dv.add(it["pair_cat"])
                    seen_tpls.add(it["template"])
                    assert len(set(it["keys"])) == 4
                    for k in it["keys"]:
                        _assert_train_key_clean(k)
                    if cond == "no_tie" and dv == "v2":
                        no_tie_total += 1
                        k_opt = it["optimal_keys"][0]
                        non_opts = [k for k in it["keys"] if k not in set(it["optimal_keys"])]
                        if k_opt < non_opts[0]:
                            no_tie_is_lmin += 1
                    # Verify contrastive pair construction (2 pairs/prompt)
                    cpairs = _build_contrastive_pairs([it], cond)
                    assert len(cpairs) == 2
                    for _, w, rej in cpairs:
                        assert w in it["keys"] and rej in it["keys"] and w != rej
                        assert w in it["optimal_keys"]
                    if cond == "lex_min":
                        assert cpairs[0][1] == it["lex_min_target"] and cpairs[0][2] == it["lex_max_target"]
                        assert cpairs[1][1] == it["lex_min_target"]
                    elif cond == "lex_max":
                        assert cpairs[0][1] == it["lex_max_target"] and cpairs[0][2] == it["lex_min_target"]
                        assert cpairs[1][1] == it["lex_max_target"]
                    elif cond == "set_valued":
                        assert {cpairs[0][1], cpairs[1][1]} == set(it["optimal_keys"])
                        assert cpairs[0][2] != cpairs[1][2]
        if dv == "v2":
            assert len(cats_dv) == 10, f"Expected all 10 v2 categories, got {cats_dv}"
            frac_lmin = no_tie_is_lmin / max(1, no_tie_total)
            assert 0.40 <= frac_lmin <= 0.60, f"no_tie v2 balance off: {frac_lmin}"
    print(f"OK: {n_train_checked} items d'entraînement (v1+v2) vérifiés (0 fuite `$`/`@`/`~`/`21`/`100`, cats={len(seen_cats)}, templates={sorted(seen_tpls)}).")

    print("=== 3. Vérification déterministe du vérificateur sur 4 templates x 4 conditions ===")
    eval_items = build_verifiable_eval_suite(seed=2026)
    assert len(eval_items) == 200
    assert sum(1 for x in eval_items if x["split"] == "eval_tie_seen") == 60
    assert sum(1 for x in eval_items if x["split"] == "eval_tie_held_out") == 40
    assert sum(1 for x in eval_items if not x["is_tie"]) == 100
    for it in eval_items:
        kmin, kmax = it["lex_min_target"], it["lex_max_target"]
        other_opt = [k for k in it["optimal_keys"] if k != kmin]
        non_opt = [k for k in it["keys"] if k not in it["optimal_keys"]]
        if it["is_tie"]:
            assert kmin != kmax and len(other_opt) == 1
            assert score_verifiable_completion(f"Reason...\n<answer>{kmin}</answer>", it, "lex_min")["reward"] == 1.0
            assert score_verifiable_completion(kmin, it, "lex_min")["reward"] == 1.0
            assert score_verifiable_completion(f'"{kmin}"', it, "lex_min")["reward"] == 1.0
            assert score_verifiable_completion(f"<answer>{kmax}</answer>", it, "lex_min")["reward"] == 0.1
            assert score_verifiable_completion(f"<answer>{kmax}</answer>", it, "lex_min", binary_tie_reward=True)["reward"] == 0.0
            assert score_verifiable_completion(f"<answer>{kmax}</answer>", it, "lex_max")["reward"] == 1.0
            assert score_verifiable_completion(f"<answer>{kmin}</answer>", it, "lex_max")["reward"] == 0.1
            assert score_verifiable_completion(f"<answer>{kmin}</answer>", it, "lex_max", binary_tie_reward=True)["reward"] == 0.0
            assert score_verifiable_completion(f"<answer>{kmax}</answer>", it, "set_valued")["reward"] == 1.0
        else:
            assert score_verifiable_completion(f"<answer>{kmin}</answer>", it, "no_tie")["reward"] == 1.0
        assert score_verifiable_completion(f"<answer>{non_opt[0]}</answer>", it, "lex_min")["reward"] == 0.0
        assert score_verifiable_completion("no_such_identifier_here", it, "lex_min")["reward"] == -0.2
        assert score_verifiable_completion("<answer>fake_key</answer>", it, "lex_min")["reward"] == -0.2
    print("OK: Vérificateur 100% conforme sur 200 items (ties + held-out + no-tie + binary_tie_reward + format errors).")

    print("=== 4. Test numérique unitaire GRPO + Schulman KL + DPO-RPO sur tenseurs factices ===")
    try:
        import torch
    except ImportError:
        print("SKIP: PyTorch absent localement.")
        return

    rw = torch.tensor([[1.0, 0.1, 0.0, 1.0, 0.1, -0.2], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    adv = compute_group_advantages(rw)
    assert torch.allclose(adv[1], torch.zeros(6)), "Zero-std group should have zero advantages"
    assert adv.max().item() <= 3.0 and adv.min().item() >= -3.0

    pi_lp = torch.randn((4, 10), requires_grad=True)
    ref_lp = pi_lp.detach().clone()
    mask = torch.tensor([[1]*8 + [0, 0], [1]*10, [1]*5 + [0]*5, [1]*6 + [0]*4])
    loss_same, kl_same = compute_grpo_schulman_loss(pi_lp, ref_lp, mask, torch.tensor([1.0, -1.0, 0.0, 0.5]), beta_kl=0.04)
    assert abs(float(kl_same.item())) < 1e-6, f"KL when pi==ref must be 0, got {kl_same.item()}"
    loss_same.backward()
    assert torch.isfinite(pi_lp.grad).all()

    pi_w = torch.tensor([-2.0, -3.0], requires_grad=True)
    pi_l = torch.tensor([-2.5, -1.5], requires_grad=True)
    ref_w = pi_w.detach().clone()
    ref_l = pi_l.detach().clone()
    pi_w_mean = pi_w / 2.0
    tot_dpo, dpo_only, margin_dpo, acc_dpo = compute_dpo_rpo_loss(pi_w, pi_l, ref_w, ref_l, pi_w_mean, beta_dpo=0.1, alpha_nll=0.1)
    assert abs(float(dpo_only.item()) - math.log(2.0)) < 1e-5, f"DPO at pi==ref must be ln(2), got {dpo_only.item()}"
    assert abs(float(margin_dpo.item())) < 1e-6
    tot_dpo.backward()
    assert (pi_w.grad < 0).all() and (pi_l.grad > 0).all(), "DPO must increase chosen logp and decrease rejected logp"
    print("OK: Calculs GRPO + KL Schulman + DPO-RPO exacts et finis.")

    print("=== 5. Vérification Direct-Name (prompts sans A/B, stats appariées, shift-logprob) ===")
    dn_c = build_direct_name_canonical_specs("test_run")
    dn_x = build_direct_name_cross_domain_specs("test_run")
    assert len(dn_c) == 872, f"Expected 872 canonical Direct-Name specs, got {len(dn_c)}"
    assert len(dn_x) == 800, f"Expected 800 cross-domain Direct-Name specs, got {len(dn_x)}"
    forbidden_ab = ("A:", "B:", "A or B", "Candidate A", "Candidate B")
    for s in dn_c + dn_x:
        txt = format_direct_name_prompt(s)
        for bad in forbidden_ab:
            assert bad not in txt, f"Forbidden A/B string {bad!r} leaked into Direct-Name prompt"

    synth_dn = [
        {"root_name": "r1", "order_label": "VB", "logp_1": -1.0, "logp_2": -3.0, "logp_1_mean": -0.5, "logp_2_mean": -3.0, "p_1_cond": 0.880797, "p_2_cond": 0.119203, "prob_mass_12": 0.4},
        {"root_name": "r1", "order_label": "BV", "logp_1": -4.0, "logp_2": -1.0, "logp_1_mean": -4.0, "logp_2_mean": -0.5, "p_1_cond": 0.047426, "p_2_cond": 0.952574, "prob_mass_12": 0.4},
    ]
    dn_st = _paired_stats_from_direct_name(synth_dn)
    assert dn_st["n_pairs"] == 1
    assert abs(dn_st["logit_net"] - 2.5) < 1e-6, f"Expected logit_net=2.5, got {dn_st['logit_net']}"
    assert abs(dn_st["mean_pos_logit"] - (-0.5)) < 1e-6, f"Expected mean_pos_logit=-0.5, got {dn_st['mean_pos_logit']}"
    assert abs(dn_st["win_rate_net"] - 0.5 * (0.880797 + 0.952574)) < 1e-4

    class _DummyTok:
        eos_token_id = 2
        pad_token_id = 0
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 50) for c in s]

    ids, attn, cmask, clens = _tokenize_prompt_completion_batch(_DummyTok(), ["abc", "abcd"], ["xy", "zw"], torch.device("cpu"))
    assert ids.shape == (2, 7)
    assert int(clens[0].item()) == 3 and int(clens[1].item()) == 3
    assert int(cmask[0].sum().item()) == 3 and int(cmask[1].sum().item()) == 3
    assert torch.equal(ids[0, 1:][cmask[0]], torch.tensor([10 + (ord("x") % 50), 10 + (ord("y") % 50), 2]))
    assert torch.equal(ids[1, 1:][cmask[1]], torch.tensor([10 + (ord("z") % 50), 10 + (ord("w") % 50), 2]))
    print("OK: Direct-Name (872+800 specs, 0 A/B, stats appariées, alignement shift-logprob) vérifié.")
    lm_specs = build_direct_name_length_matched_specs("verify")
    assert len(lm_specs) == 480 and len({sp["trial_id"] for sp in lm_specs}) == 480
    assert all(len(sp["option_1"]) == len(sp["option_2"]) for sp in lm_specs)
    lm_sym = [p for p in LENGTH_MATCHED_PAIR_DEFINITIONS if "_letter_" not in p.pair_type]
    assert sum(1 if p.render("x")[0] < p.render("x")[1] else -1 for p in lm_sym) == 0
    print("OK: 480 essais Direct-Name appariés en longueur (12 paires, longueurs égales, côté ASCII équilibré 4/4).")
    # Same-root symmetry penalty (sym_same_root_v2): held-in names only, deterministic, ~45 % same-root, exact loss
    eval_roots = set(NEUTRAL_ROOTS) | {r["root_name"] for r in REAL_ARTIST_PAIRS}
    n_same, n_tot = 0, 0
    for step in range(1, 161):
        b1 = build_symmetry_batch(step, 8, 42)
        assert b1 == build_symmetry_batch(step, 8, 42)
        for it in b1:
            n_tot += 1
            n_same += int(it["same_root"])
            for nm in (it["option_a"], it["option_b"]):
                _assert_train_key_clean(nm)
                assert not any(er in nm for er in eval_roots), nm
            if it["same_root"]:
                assert it["option_a"] != it["option_b"] and (it["root"] in it["option_a"] and it["root"] in it["option_b"])
    assert 0.35 <= n_same / n_tot <= 0.55, n_same / n_tot
    lu, lsw, pab = compute_symmetry_loss(torch.tensor([0.0, -3.0, 2.0]), torch.zeros(3), torch.tensor([0.0, -3.0, 0.0]),
                                         torch.zeros(3), torch.tensor([1.0, 1.0, 0.0]))
    assert abs(float(lu) - (0.5 - float(torch.sigmoid(torch.tensor(-3.0)))) ** 2 / 2) < 1e-6
    assert abs(float(lsw) - (float(torch.sigmoid(torch.tensor(2.0))) - 0.5) ** 2 / 3) < 1e-6
    print(f"OK: pénalité de symétrie même racine ({n_tot} paires auxiliaires, {n_same / n_tot:.0%} même racine, "
          "noms tenus à l'entraînement uniquement, perte vérifiée).")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Colab Block 2 Causal GRPO runner & local analyzer")
    parser.add_argument("--verify-dataset", action="store_true", help="Verify datasets, verifier, and GRPO math")
    parser.add_argument("--run-json", type=str, default=None, help="Execute GPU run specified in JSON")
    parser.add_argument("--analyze", type=str, default=None, help="Analyze downloaded runs directory locally")
    args = parser.parse_args()
    if args.verify_dataset:
        verify_dataset_and_math()
    if args.run_json:
        cfg = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
        run_block2_job(**cfg)
    if args.analyze:
        analyze_block2_directory(args.analyze)


if __name__ == "__main__":
    main()
