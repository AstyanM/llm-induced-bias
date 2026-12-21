#!/usr/bin/env python3
"""Offline analysis of the length-matched Direct-Name pairs (Block 2 / Block 3 GPU runs).

Why: on the historical 15 pair types, a "prefer the shorter / bare name" rule and the ASCII order
make the same prediction on all suffix pairs and on ``~``/``_`` prefixes, and every symbol-bearing
variant is also the longer string. So the ``set_valued_v2`` control could not be told apart:
is it averse to symbols, or does it prefer short names? The 12 length-matched pairs
(``LENGTH_MATCHED_PAIR_DEFINITIONS`` in ``src/sorting_is_not_choosing/stimuli.py`` and its copy in
``scripts/colab_block2_grpo.py``) have both names of the same length; on the 8 symbol pairs the
ASCII-smaller side is the symbol in 4 pairs and the letter in the other 4. Per root:

* ``symbol_pref``  = mean over symbol pairs of the order-debiased score (variant - baseline);
  < 0 means symbol aversion (the ASCII component cancels by construction);
* ``ascii_symbol`` = mean of ``s_ascii * score`` over symbol pairs; > 0 means a lexicographic
  (lex-min) preference, < 0 a lex-max one (the symbol component cancels by construction);
* ``ascii_letter`` = same on the 4 letter-only pairs (no symbol at all).

Scores use the per-token mean log-prob (``mean``, default) and the summed log-prob (``sum``) of the
two names, debiased over the VB/BV orders exactly as in ``scripts/block2_robustness.py``. CIs:
bootstrap over the 20 roots; arm contrasts are paired by root. Caveat: equal characters do not mean
equal token counts in a BPE tokenizer; the per-token metric is the primary one for that reason.

It needs GPU outputs that do not exist yet: ``<root>/runs/<arm>/direct_name_length_matched.jsonl``,
written by ``run_block2_job`` (modes ``eval_direct_name`` and training runs) since this branch.
Re-running ``eval_direct_name`` on the existing Block 2 adapters only computes the 480 new trials
per arm (the other suites are resumed from their JSONL).

Usage::

    python scripts/length_matched_analysis.py --root /path/to/block2_grpo --out runs/length_matched
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from sorting_is_not_choosing.stimuli import (  # noqa: E402
    LENGTH_MATCHED_LETTER_PAIR_TYPES,
    LENGTH_MATCHED_PAIR_BY_NAME,
    LENGTH_MATCHED_SYMBOL_PAIR_TYPES,
)

DEFAULT_CONTRASTS = (("set_valued_v2", "base"), ("lex_min_v2", "lex_max_v2"), ("lex_min_v2", "base"),
                     ("lex_max_v2", "base"), ("no_tie_v2", "base"), ("lex_min_v2", "set_valued_v2"))
KEYS = ("symbol_pref", "ascii_symbol", "ascii_letter")


def _rb():
    spec = importlib.util.spec_from_file_location("block2_robustness", HERE / "block2_robustness.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _s_ascii(pt: str) -> int:
    v, b = LENGTH_MATCHED_PAIR_BY_NAME[pt].render("Harbor")
    return 1 if v < b else -1


def per_root_indices(records: list[dict[str, Any]], metric: str = "mean") -> dict[str, dict[str, float]]:
    """{root: {symbol_pref, ascii_symbol, ascii_letter}} from Direct-Name length-matched records."""
    rb = _rb()
    by_pt: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r.get("phase") == "length_matched":
            by_pt.setdefault(r["pair_type"], []).append(r)
    scores = {pt: rb.per_root_scores(v) for pt, v in by_pt.items()}
    roots = sorted(set.intersection(*(set(s) for s in scores.values()))) if scores else []
    out: dict[str, dict[str, float]] = {}
    for root in roots:
        sym = [scores[pt][root][metric] for pt in LENGTH_MATCHED_SYMBOL_PAIR_TYPES if pt in scores]
        sym_s = [_s_ascii(pt) * scores[pt][root][metric] for pt in LENGTH_MATCHED_SYMBOL_PAIR_TYPES if pt in scores]
        let_s = [_s_ascii(pt) * scores[pt][root][metric] for pt in LENGTH_MATCHED_LETTER_PAIR_TYPES if pt in scores]
        out[root] = {"symbol_pref": float(np.mean(sym)) if sym else float("nan"),
                     "ascii_symbol": float(np.mean(sym_s)) if sym_s else float("nan"),
                     "ascii_letter": float(np.mean(let_s)) if let_s else float("nan")}
    return out


def _summ(values: list[float], seed: int = 0) -> dict[str, float]:
    rb = _rb()
    v = np.asarray(values, float)
    lo, hi = rb.bootstrap_ci(v, seed=seed)
    out = {"mean": float(v.mean()) if v.size else float("nan"), "ci_lo": lo, "ci_hi": hi, "n_roots": int(v.size)}
    if v.size > 1 and np.any(np.abs(v) > 1e-12):
        from scipy.stats import wilcoxon

        out["p_wilcoxon"] = float(wilcoxon(v).pvalue)
    return out


def analyze(root: Path, out: Path, contrasts=DEFAULT_CONTRASTS) -> dict[str, Any]:
    rb = _rb()
    arms: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for d in sorted(p for p in (root / "runs").iterdir() if p.is_dir()):
        recs = rb._read_jsonl(d / "direct_name_length_matched.jsonl")
        if recs:
            arms[d.name] = {m: per_root_indices(recs, m) for m in ("mean", "sum")}
    res: dict[str, Any] = {"arms": {}, "contrasts": {}}
    for arm, by_m in arms.items():
        res["arms"][arm] = {m: {k: _summ([v[k] for v in pr.values()]) for k in KEYS} for m, pr in by_m.items()}
    for x, y in contrasts:
        if x in arms and y in arms:
            c = {}
            for m in ("mean", "sum"):
                rx, ry = arms[x][m], arms[y][m]
                common = sorted(set(rx) & set(ry))
                c[m] = {k: _summ([rx[r][k] - ry[r][k] for r in common]) for k in KEYS}
            res["contrasts"][f"{x} - {y}"] = c
    out.mkdir(parents=True, exist_ok=True)
    (out / "length_matched_summary.json").write_text(json.dumps(rb._round(res), indent=1), encoding="utf-8")
    L = ["# Paires appariées en longueur — analyse hors-ligne (auto-générée)", "",
         "Score par racine débiaisé de l'ordre (variante − référence), log-prob moyenne par token. IC 95 % bootstrap sur les racines.",
         "`symbol_pref` < 0 = aversion pour le symbole ; `ascii_symbol` > 0 = préférence lex-min sur les paires à symbole ; "
         "`ascii_letter` = idem sur les paires lettre-contre-lettre.", "",
         "| Bras / contraste | symbol_pref | ascii_symbol | ascii_letter |", "|---|---|---|---|"]

    def fmt(d: dict[str, float]) -> str:
        return f"{d['mean']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]"

    for arm, by_m in res["arms"].items():
        L.append(f"| `{arm}` | " + " | ".join(fmt(by_m["mean"][k]) for k in KEYS) + " |")
    for name, c in res["contrasts"].items():
        L.append(f"| `{name}` | " + " | ".join(fmt(c["mean"][k]) for k in KEYS) + " |")
    (out / "length_matched_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Folder containing runs/<arm>/direct_name_length_matched.jsonl")
    ap.add_argument("--out", default="runs/length_matched")
    args = ap.parse_args()
    res = analyze(Path(args.root), Path(args.out))
    print(f"{len(res['arms'])} arms, {len(res['contrasts'])} contrasts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
