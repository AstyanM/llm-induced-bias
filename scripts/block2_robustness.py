#!/usr/bin/env python3
"""Offline robustness analysis of the Block 2 Direct-Name results (Roadmap Phase 3b.2).

Runs on CPU in seconds from the JSONL files already in ``runs/colab_block2``.
No model, no GPU, no network.

What it computes
----------------
For every arm (and every autopsy steering/surgery condition) and every pair type:

* ``logit_net`` (summed sequence log-prob, as in ``colab_block2_grpo.py --analyze``)
  and ``logit_net_mean`` (per-token mean log-prob, i.e. token-length normalized);
* cluster bootstrap 95% CIs over roots (the 20 canonical roots / 10 cross-domain roots);
* paired contrasts between arms with t-test, Wilcoxon signed-rank and Holm correction;
* a **Directional ASCII Index (DAI)**: for a contrast X - Y,
  ``DAI = mean_pt s_pt * Delta_pt`` where ``s_pt = +1`` if the variant string is
  smaller than the baseline under Python/ASCII ``str`` ordering, else ``-1``.
  A ``lex_min``-like shift gives DAI > 0, a ``lex_max``-like shift DAI < 0, and a
  non-directional (e.g. generic sharpening) shift DAI ~ 0. The sign ``s_pt`` is derived
  from the actual option strings, not hand-coded.
* a rank-based companion (``sign_agree``: share of pair types whose shift has the
  ASCII-predicted sign, with an exact binomial test) and a standardized DAI
  (each pair type's Delta divided by its across-root SD) so that one huge pair type
  (e.g. ``Harbor$``) cannot dominate;
* sensitivity checks: leave-one-pair-type-out, leave-one-root-out, exclusion of
  low-mass trials (``prob_mass_12 < 0.9``), prefix-only vs suffix-only pair types;
* per-domain heterogeneity (DAI per domain, Cochran's Q and I^2 from bootstrap SEs).

Usage::

    python scripts/block2_robustness.py --block2-root runs/colab_block2 --out runs/block2_robustness
    # Block 3: add a Colab arm from another folder (extra contrasts are computed only when the arm is present)
    python scripts/block2_robustness.py --block2-root runs/colab_block2 \
        --extra-run no_tie_v2=runs/block3/runs/qwen3b_s42_no_tie_v2 --out runs/block3_robustness
"""

from __future__ import annotations

import argparse
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ARMS = ("base", "lex_min", "lex_min_v2", "lex_max_v2", "set_valued_v2")
AUTOPSY_CONDS = (
    "base_steer_pos",
    "base_steer_neg",
    "base_steer_rand",
    "base_rank1_pos",
    "base_rank1_neg",
    "lex_min_v2_steer_block",
    "lex_max_v2_steer_block",
    "lex_min_v2_rank1_block",
)
CONTRASTS = (
    ("lex_min_v2", "lex_max_v2"),
    ("lex_min_v2", "set_valued_v2"),
    ("lex_max_v2", "set_valued_v2"),
    ("set_valued_v2", "base"),
    ("lex_min_v2", "base"),
    ("lex_max_v2", "base"),
    ("lex_min", "base"),
)
# Block 3 arms (e.g. ``no_tie_v2``, loaded with ``--extra-run``): only used when the arm is present, so the
# Block 2 output is unchanged without ``--extra-run``.
EXTRA_CONTRASTS = (
    ("no_tie_v2", "base"),
    ("lex_min_v2", "no_tie_v2"),
    ("lex_max_v2", "no_tie_v2"),
    ("no_tie_v2", "set_valued_v2"),
)
AUTOPSY_CONTRASTS = (
    ("base_steer_pos", "base_steer_neg"),
    ("base_steer_pos", "base"),
    ("base_steer_rand", "base"),
    ("lex_min_v2_steer_block", "lex_min_v2"),
    ("lex_max_v2_steer_block", "lex_max_v2"),
    ("base_rank1_pos", "base_rank1_neg"),
    ("lex_min_v2_rank1_block", "lex_min_v2"),
)
LOW_MASS = 0.9
N_BOOT = 4000


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_block2_robustness.py)
# ---------------------------------------------------------------------------


def ascii_sign(variant: str, baseline: str) -> int:
    """+1 if the variant comes first under Python/ASCII ordering (lex_min favors it)."""
    if variant == baseline:
        return 0
    return 1 if variant < baseline else -1


def length_sign(variant: str, baseline: str) -> int:
    """+1 if the variant is the shorter string (a 'prefer shorter' rule favors it), 0 if equal length."""
    if len(variant) == len(baseline):
        return 0
    return 1 if len(variant) < len(baseline) else -1


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [1.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = max(prev, min(1.0, pvals[i] * (m - rank)))
        out[i] = val
        prev = val
    return out


def per_root_scores(records: Iterable[dict[str, Any]], min_mass: float = 0.0) -> dict[str, dict[str, float]]:
    """Order-debiased per-root scores from VB/BV Direct-Name records.

    Returns ``{root: {"sum": lnet, "mean": lnet_mean, "win": winrate, "variant": str, "baseline": str}}``.
    Roots whose VB or BV record is missing or below ``min_mass`` are dropped.
    """
    by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_root[r["root_name"]][r["order_label"]] = r
    out: dict[str, dict[str, float]] = {}
    for root, o in by_root.items():
        if "VB" not in o or "BV" not in o:
            continue
        vb, bv = o["VB"], o["BV"]
        if min(float(vb["prob_mass_12"]), float(bv["prob_mass_12"])) < min_mass:
            continue
        ld_vb = float(vb["logp_1"]) - float(vb["logp_2"])
        ld_bv = float(bv["logp_1"]) - float(bv["logp_2"])
        lm_vb = float(vb["logp_1_mean"]) - float(vb["logp_2_mean"])
        lm_bv = float(bv["logp_1_mean"]) - float(bv["logp_2_mean"])
        out[root] = {
            "sum": 0.5 * (ld_vb - ld_bv),
            "mean": 0.5 * (lm_vb - lm_bv),
            "win": 0.5 * (float(vb["p_1_cond"]) + float(bv["p_2_cond"])),
            "variant": vb["option_1"],
            "baseline": vb["option_2"],
        }
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def dai_matrix(delta: np.ndarray, signs: np.ndarray, standardize: bool = False) -> float:
    """Directional ASCII Index for a roots x pair_types matrix of paired differences."""
    col_mean = np.nanmean(delta, axis=0)
    if standardize:
        sd = np.nanstd(delta, axis=0, ddof=1)
        sd = np.where(sd > 1e-9, sd, np.nan)
        col_mean = col_mean / sd
    return float(np.nanmean(signs * col_mean))


def dai_bootstrap(delta: np.ndarray, signs: np.ndarray, standardize: bool = False,
                  n_boot: int = N_BOOT, seed: int = 0) -> dict[str, float]:
    """Cluster bootstrap over roots (rows), keeping pair types (columns) jointly."""
    point = dai_matrix(delta, signs, standardize)
    rng = np.random.default_rng(seed)
    n = delta.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    sample = delta[idx]  # (n_boot, n, p)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col = np.nanmean(sample, axis=1)
            if standardize:
                sd = np.nanstd(sample, axis=1, ddof=1)
                col = col / np.where(sd > 1e-9, sd, np.nan)
            boots = np.nanmean(signs[None, :] * col, axis=1)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # two-sided bootstrap p (share of resamples crossing 0), floored at 1/n_boot
    p = 2.0 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"dai": point, "ci_lo": float(lo), "ci_hi": float(hi), "se": float(boots.std(ddof=1)),
            "p_boot": float(max(p, 1.0 / n_boot))}


def binom_two_sided(k: int, n: int) -> float:
    from scipy.stats import binomtest

    return float(binomtest(k, n, 0.5).pvalue) if n else 1.0


def cochran_q(estimates: list[float], ses: list[float]) -> dict[str, float]:
    from scipy.stats import chi2

    w = np.array([1.0 / s**2 for s in ses])
    e = np.array(estimates)
    pooled = float((w * e).sum() / w.sum())
    q = float((w * (e - pooled) ** 2).sum())
    df = len(e) - 1
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    return {"pooled_fixed": pooled, "Q": q, "df": df, "p_Q": float(chi2.sf(q, df)) if df > 0 else 1.0, "I2": i2}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_all(block2_root: Path, extra_runs: dict[str, Path] | None = None) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load the Block 2 arms and autopsy conditions, plus ``extra_runs`` ({arm name: run directory})."""
    data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm in ARMS:
        d = block2_root / "runs" / arm
        data[arm] = {"canonical": _read_jsonl(d / "direct_name_canonical.jsonl"),
                     "cross": _read_jsonl(d / "direct_name_cross_domain.jsonl")}
    for c in AUTOPSY_CONDS:
        d = block2_root / "autopsy" / "full_evals" / c
        data[c] = {"canonical": _read_jsonl(d / "direct_name_canonical.jsonl"),
                   "cross": _read_jsonl(d / "direct_name_cross_domain.jsonl")}
    for arm, d in (extra_runs or {}).items():
        data[arm] = {"canonical": _read_jsonl(d / "direct_name_canonical.jsonl"),
                     "cross": _read_jsonl(d / "direct_name_cross_domain.jsonl")}
        if not data[arm]["canonical"]:
            raise FileNotFoundError(f"no direct_name_canonical.jsonl under {d}")
    return {k: v for k, v in data.items() if v["canonical"]}


def cells_of(recs: list[dict[str, Any]], kind: str, min_mass: float = 0.0) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    """Return {(domain, pair_type): per_root_scores} for matched pairs (canonical) or cross-domain."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        if kind == "canonical" and r["phase"] != "matched_pairs":
            continue
        dom = "canonical" if kind == "canonical" else r["domain"]
        groups[(dom, r["pair_type"])].append(r)
    return {k: per_root_scores(v, min_mass) for k, v in groups.items()}


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


def contrast_table(cx: dict, cy: dict, metric: str) -> dict[str, Any]:
    from scipy.stats import ttest_rel, wilcoxon

    rows = {}
    keys = sorted(set(cx) & set(cy))
    p_t, p_w = [], []
    for k in keys:
        common = sorted(set(cx[k]) & set(cy[k]))
        if len(common) < 3:
            continue
        a = np.array([cx[k][r][metric] for r in common])
        b = np.array([cy[k][r][metric] for r in common])
        d = a - b
        sd = d.std(ddof=1)
        pt = float(ttest_rel(a, b).pvalue) if sd > 1e-12 else 1.0
        try:
            pw = float(wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
        except ValueError:
            pw = 1.0
        lo, hi = bootstrap_ci(d, seed=zlib.crc32("::".join(k).encode()))
        v, bl = cx[k][common[0]]["variant"], cx[k][common[0]]["baseline"]
        rows["::".join(k)] = {
            "n": len(common), "delta": float(d.mean()), "median": float(np.median(d)),
            "ci_lo": lo, "ci_hi": hi, "cohen_d": float(d.mean() / sd) if sd > 1e-12 else 0.0,
            "p_t": pt, "p_wilcoxon": pw, "frac_pos": float((d > 0).mean()),
            "ascii_sign": ascii_sign(v, bl), "example": f"{v} vs {bl}",
        }
        p_t.append(pt)
        p_w.append(pw)
    for key, ph, pwh in zip(rows, holm(p_t), holm(p_w)):
        rows[key]["p_holm_t"] = ph
        rows[key]["p_holm_wilcoxon"] = pwh
    return rows


def delta_matrix(cx: dict, cy: dict, keys: list[tuple[str, str]], metric: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    # union of roots; a root missing in a cell (e.g. low-mass filter) is NaN there
    roots = sorted(set.union(*[set(cx[k]) & set(cy[k]) for k in keys]))
    m = np.full((len(roots), len(keys)), np.nan)
    signs = np.zeros(len(keys))
    for j, k in enumerate(keys):
        any_root = next(iter(cx[k]))
        signs[j] = ascii_sign(cx[k][any_root]["variant"], cx[k][any_root]["baseline"])
        for i, r in enumerate(roots):
            if r in cx[k] and r in cy[k]:
                m[i, j] = cx[k][r][metric] - cy[k][r][metric]
    return m, signs, roots


def dai_suite(cx: dict, cy: dict, domain: str) -> dict[str, Any]:
    keys = sorted(k for k in set(cx) & set(cy) if k[0] == domain and set(cx[k]) & set(cy[k]))
    keys = [k for k in keys if ascii_sign(next(iter(cx[k].values()))["variant"], next(iter(cx[k].values()))["baseline"]) != 0]
    if not keys:
        return {}
    out: dict[str, Any] = {"n_pair_types": len(keys)}
    for metric in ("sum", "mean"):
        m, s, roots = delta_matrix(cx, cy, keys, metric)
        if len(roots) < 3:
            return {}
        out[f"{metric}_raw"] = dai_bootstrap(m, s)
        out[f"{metric}_std"] = dai_bootstrap(m, s, standardize=True)
        col = np.nanmean(m, axis=0) * s
        k_agree = int((col > 0).sum())
        out[f"{metric}_sign_agree"] = {"k": k_agree, "n": len(keys), "p_binom": binom_two_sided(k_agree, len(keys))}
        # leave-one-pair-type-out
        lopo = {keys[j][1]: dai_matrix(np.delete(m, j, axis=1), np.delete(s, j)) for j in range(len(keys))}
        out[f"{metric}_lopo_min"] = float(min(lopo.values()))
        out[f"{metric}_lopo_max"] = float(max(lopo.values()))
        out[f"{metric}_lopo_argmin"] = min(lopo, key=lopo.get)
        # leave-one-root-out
        loro = [dai_matrix(np.delete(m, i, axis=0), s) for i in range(m.shape[0])]
        out[f"{metric}_loro_min"] = float(min(loro))
        out[f"{metric}_loro_max"] = float(max(loro))
        # prefix vs suffix/other split: prefix = the variant differs in its first character
        pre = [j for j, k in enumerate(keys) if next(iter(cx[k].values()))["variant"][0] != next(iter(cx[k].values()))["baseline"][0]]
        suf = [j for j in range(len(keys)) if j not in pre]
        if pre:
            out[f"{metric}_prefix_only"] = dai_bootstrap(m[:, pre], s[pre])
        if len(suf) >= 1:
            out[f"{metric}_suffix_only"] = dai_bootstrap(m[:, suf], s[suf])
        out["n_roots"] = len(roots)
    out["pair_types"] = [k[1] for k in keys]
    return out


def ascii_vs_length(cx: dict, cy: dict, metric: str, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """Disentangle an ASCII-order rule from a string-length rule across all (domain, pair type) cells.

    For suffix pairs (``Harbor$`` vs ``Harbor``) ASCII order and 'prefer the shorter string' make the
    same prediction, so they cannot discriminate. For low-ASCII prefixes (``!Harbor`` vs ``Harbor``,
    ``100 X`` vs ``21 X``) the two rules conflict: ASCII favors the longer variant. Equal-length pairs
    (``ZX`` vs ``aX``, ``AX`` vs ``ZX``, ``$X`` vs ``#X``) carry no length cue at all.
    Returns subset means and an OLS fit ``Delta = b0 + b_ascii*s_ascii + b_len*s_len`` with a
    cluster bootstrap over cells.
    """
    keys = sorted(k for k in set(cx) & set(cy) if set(cx[k]) & set(cy[k]))
    rows = []
    for k in keys:
        common = sorted(set(cx[k]) & set(cy[k]))
        ex = cx[k][common[0]]
        sa, sl = ascii_sign(ex["variant"], ex["baseline"]), length_sign(ex["variant"], ex["baseline"])
        d = float(np.mean([cx[k][r][metric] - cy[k][r][metric] for r in common]))
        rows.append((k, sa, sl, d))
    if len(rows) < 4:
        return {}
    sa = np.array([r[1] for r in rows], float)
    sl = np.array([r[2] for r in rows], float)
    d = np.array([r[3] for r in rows], float)

    def fit(idx: np.ndarray) -> np.ndarray:
        X = np.column_stack([np.ones(idx.size), sa[idx], sl[idx]])
        beta, *_ = np.linalg.lstsq(X, d[idx], rcond=None)
        return beta

    beta = fit(np.arange(d.size))
    rng = np.random.default_rng(seed)
    boots = np.array([fit(rng.integers(0, d.size, d.size)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

    def subset(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n_cells": 0}
        v = sa[mask] * d[mask]  # ASCII-signed shift
        return {"n_cells": int(mask.sum()), "ascii_signed_mean": float(v.mean()), "k_ascii_agree": int((v > 0).sum()),
                "p_binom": binom_two_sided(int((v > 0).sum()), int(mask.sum())),
                "cells": [f"{rows[i][0][0]}::{rows[i][0][1]} ({rows[i][3]:+.2f})" for i in np.where(mask)[0]]}

    return {
        "n_cells": int(d.size),
        "beta_intercept": [float(beta[0]), float(lo[0]), float(hi[0])],
        "beta_ascii": [float(beta[1]), float(lo[1]), float(hi[1])],
        "beta_length": [float(beta[2]), float(lo[2]), float(hi[2])],
        "conflict_ascii_vs_length": subset((sa != 0) & (sl != 0) & (sa != sl)),
        "agree_ascii_and_length": subset((sa != 0) & (sa == sl)),
        "equal_length": subset((sa != 0) & (sl == 0)),
    }


def run(block2_root: Path, out_dir: Path, extra_runs: dict[str, Path] | None = None) -> dict[str, Any]:
    data = load_all(block2_root, extra_runs)
    res: dict[str, Any] = {"arms": sorted(data), "low_mass_threshold": LOW_MASS, "n_boot": N_BOOT}

    cells = {a: {**cells_of(d["canonical"], "canonical"), **cells_of(d["cross"], "cross")} for a, d in data.items()}
    cells_hm = {a: {**cells_of(d["canonical"], "canonical", LOW_MASS), **cells_of(d["cross"], "cross", LOW_MASS)} for a, d in data.items()}

    # 1. Absolute per-arm values (canonical) with CIs, both metrics
    absolute: dict[str, Any] = {}
    for a in data:
        absolute[a] = {}
        for k, roots in cells[a].items():
            if k[0] != "canonical":
                continue
            for metric in ("sum", "mean"):
                v = np.array([x[metric] for x in roots.values()])
                lo, hi = bootstrap_ci(v)
                absolute[a].setdefault(k[1], {})[metric] = {"mean": float(v.mean()), "ci_lo": lo, "ci_hi": hi}
            absolute[a][k[1]]["win"] = float(np.mean([x["win"] for x in roots.values()]))
    res["absolute_canonical"] = absolute

    # 2. Contrasts (per pair type), both metrics, canonical + cross-domain
    all_contrasts = [c for c in CONTRASTS + EXTRA_CONTRASTS + AUTOPSY_CONTRASTS if c[0] in data and c[1] in data]
    res["contrasts"] = {}
    res["dai"] = {}
    res["dai_highmass"] = {}
    domains = sorted({k[0] for k in cells["base"]})
    for x, y in all_contrasts:
        name = f"{x} - {y}"
        res["contrasts"][name] = {m: contrast_table(cells[x], cells[y], m) for m in ("sum", "mean")}
        res["dai"][name] = {dom: dai_suite(cells[x], cells[y], dom) for dom in domains}
        res.setdefault("ascii_vs_length", {})[name] = {m: ascii_vs_length(cells[x], cells[y], m) for m in ("sum", "mean")}
        res["dai_highmass"][name] = {dom: dai_suite(cells_hm[x], cells_hm[y], dom) for dom in domains}
        # heterogeneity across the cross-domain domains
        cd = [dom for dom in domains if dom != "canonical" and res["dai"][name][dom]]
        if len(cd) >= 2:
            res["dai"][name]["_heterogeneity"] = {
                m: cochran_q([res["dai"][name][d][f"{m}_raw"]["dai"] for d in cd],
                             [max(res["dai"][name][d][f"{m}_raw"]["se"], 1e-6) for d in cd]) | {"domains": cd}
                for m in ("sum", "mean")
            }

    # 3. Length-confound diagnostic: is the "generic sharpening" (set_valued_v2 - base)
    #    a per-token effect or an artefact of summing over a longer variant?
    if "set_valued_v2" in data:
        diag = {}
        for k in sorted(cells["base"]):
            if k[0] != "canonical":
                continue
            sv, b = cells["set_valued_v2"][k], cells["base"][k]
            common = sorted(set(sv) & set(b))
            ex = sv[common[0]]
            diag[k[1]] = {
                "example": f"{ex['variant']} vs {ex['baseline']}",
                "delta_sum": float(np.mean([sv[r]["sum"] - b[r]["sum"] for r in common])),
                "delta_mean": float(np.mean([sv[r]["mean"] - b[r]["mean"] for r in common])),
            }
        res["sharpening_length_diag"] = diag

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robustness_summary.json").write_text(json.dumps(_round(res), indent=1), encoding="utf-8")
    (out_dir / "robustness_tables.md").write_text(render_tables(res), encoding="utf-8")
    return res


def _round(obj: Any, nd: int = 5) -> Any:
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else round(float(obj), nd)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _fmt_dai(d: dict[str, float]) -> str:
    return f"{d['dai']:+.2f} [{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]"


def render_tables(res: dict[str, Any]) -> str:
    L: list[str] = ["# Block 2 Direct-Name robustness tables (auto-generated by `scripts/block2_robustness.py`)", ""]
    L.append("DAI = Directional ASCII Index (mean over pair types of s_pt * Delta_pt, s_pt = +1 if the variant precedes the baseline in ASCII order). "
             "`sum` = summed sequence log-prob (original `logit_net`), `mean` = per-token mean log-prob (`logit_net_mean`). "
             "`std` = each pair type standardized by its across-root SD. 95% CIs: cluster bootstrap over roots "
             f"({res['n_boot']} resamples). `agree` = pair types with the ASCII-predicted sign / total.")
    L.append("")
    for dom in ["canonical", "music_curator", "brand_startup", "restaurant_guide", "llm_as_judge"]:
        L.append(f"## DAI — domain `{dom}`")
        L.append("")
        L.append("| Contrast | n_pt | DAI sum | DAI mean/token | DAI std (sum) | DAI std (mean) | agree sum | agree mean | LOPO range (mean) | prefix-only (mean) | suffix-only (mean) | DAI mean, mass>=0.9 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, by_dom in res["dai"].items():
            d = by_dom.get(dom)
            if not d:
                continue
            hm = res["dai_highmass"][name].get(dom) or {}
            L.append("| " + " | ".join([
                f"`{name}`", str(d["n_pair_types"]), _fmt_dai(d["sum_raw"]), _fmt_dai(d["mean_raw"]),
                _fmt_dai(d["sum_std"]), _fmt_dai(d["mean_std"]),
                f"{d['sum_sign_agree']['k']}/{d['sum_sign_agree']['n']} (p={d['sum_sign_agree']['p_binom']:.3g})",
                f"{d['mean_sign_agree']['k']}/{d['mean_sign_agree']['n']} (p={d['mean_sign_agree']['p_binom']:.3g})",
                f"[{d['mean_lopo_min']:+.2f}, {d['mean_lopo_max']:+.2f}]",
                _fmt_dai(d["mean_prefix_only"]) if "mean_prefix_only" in d else "—",
                _fmt_dai(d["mean_suffix_only"]) if "mean_suffix_only" in d else "—",
                (_fmt_dai(hm["mean_raw"]) + f" (n_roots={hm['n_roots']})") if hm else "—",
            ]) + " |")
        L.append("")
    L.append("## ASCII order vs string length (all canonical + cross-domain cells)")
    L.append("")
    L.append("OLS over cells: `Delta = b0 + b_ascii*s_ascii + b_len*s_len` (s_len = +1 if the variant is the shorter string). "
             "`conflict` = cells where ASCII favors the longer string (low-ASCII prefixes, `100` vs `21`); `agree` = suffix pairs and "
             "high-ASCII prefixes, where both rules coincide; `equal` = equal-length pairs. Subset value = mean ASCII-signed shift, k/n = cells with the ASCII sign.")
    L.append("")
    L.append("| Contrast | metric | n cells | b_ascii [CI] | b_len [CI] | conflict (ASCII vs length) | agree | equal length |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, by_m in res.get("ascii_vs_length", {}).items():
        for m in ("sum", "mean"):
            a = by_m.get(m)
            if not a:
                continue
            def _sub(x: dict) -> str:
                return f"{x['ascii_signed_mean']:+.2f}, {x['k_ascii_agree']}/{x['n_cells']} (p={x['p_binom']:.3g})" if x.get("n_cells") else "—"
            L.append(f"| `{name}` | {m} | {a['n_cells']} | {a['beta_ascii'][0]:+.2f} [{a['beta_ascii'][1]:+.2f}, {a['beta_ascii'][2]:+.2f}] | "
                     f"{a['beta_length'][0]:+.2f} [{a['beta_length'][1]:+.2f}, {a['beta_length'][2]:+.2f}] | {_sub(a['conflict_ascii_vs_length'])} | "
                     f"{_sub(a['agree_ascii_and_length'])} | {_sub(a['equal_length'])} |")
    L.append("")
    L.append("## Cross-domain heterogeneity of the DAI (Cochran's Q over 4 domains, or 2 for autopsy conditions)")
    L.append("")
    L.append("| Contrast | metric | pooled (fixed) | Q | df | p_Q | I² |")
    L.append("|---|---|---|---|---|---|---|")
    for name, by_dom in res["dai"].items():
        h = by_dom.get("_heterogeneity")
        if not h:
            continue
        for m in ("sum", "mean"):
            hh = h[m]
            L.append(f"| `{name}` | {m} | {hh['pooled_fixed']:+.2f} | {hh['Q']:.1f} | {hh['df']} | {hh['p_Q']:.3g} | {hh['I2']:.2f} |")
    L.append("")
    L.append("## Per-pair-type contrasts, canonical (Delta, 95% bootstrap CI, Holm-corrected Wilcoxon p), summed vs per-token")
    L.append("")
    for name in ("lex_min_v2 - lex_max_v2", "set_valued_v2 - base", "lex_min_v2 - set_valued_v2", "lex_max_v2 - set_valued_v2",
                 "base_steer_pos - base_steer_neg", "base_rank1_pos - base_rank1_neg", "no_tie_v2 - base",
                 "lex_min_v2 - no_tie_v2", "no_tie_v2 - set_valued_v2"):
        if name not in res["contrasts"]:
            continue
        L.append(f"### `{name}`")
        L.append("")
        L.append("| pair type | example | s_ASCII | Δ sum [CI] | p_holm_W (sum) | Δ mean/token [CI] | p_holm_W (mean) | frac roots >0 (mean) |")
        L.append("|---|---|---|---|---|---|---|---|")
        cs, cm = res["contrasts"][name]["sum"], res["contrasts"][name]["mean"]
        for key in sorted(cs):
            if not key.startswith("canonical::"):
                continue
            a, b = cs[key], cm[key]
            L.append(f"| {key.split('::')[1]} | `{a['example']}` | {a['ascii_sign']:+d} | {a['delta']:+.2f} [{a['ci_lo']:+.2f}, {a['ci_hi']:+.2f}] | {a['p_holm_wilcoxon']:.3g} | "
                     f"{b['delta']:+.3f} [{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}] | {b['p_holm_wilcoxon']:.3g} | {b['frac_pos']:.2f} |")
        L.append("")
    if "sharpening_length_diag" in res:
        L.append("## Length diagnostic of the generic sharpening `set_valued_v2 - base` (canonical)")
        L.append("")
        L.append("| pair type | example | Δ sum | Δ mean/token |")
        L.append("|---|---|---|---|")
        for pt, d in res["sharpening_length_diag"].items():
            L.append(f"| {pt} | `{d['example']}` | {d['delta_sum']:+.2f} | {d['delta_mean']:+.3f} |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block2-root", default="runs/colab_block2")
    ap.add_argument("--out", default="runs/block2_robustness")
    ap.add_argument("--extra-run", action="append", default=[], metavar="ARM=DIR",
                    help="extra arm from another root, e.g. no_tie_v2=runs/block3/runs/qwen3b_s42_no_tie_v2 (repeatable)")
    args = ap.parse_args()
    extra = dict(e.split("=", 1) for e in args.extra_run)
    res = run(Path(args.block2_root), Path(args.out), {k: Path(v) for k, v in extra.items()})
    for name in ("lex_min_v2 - lex_max_v2", "set_valued_v2 - base", "no_tie_v2 - base", "lex_min_v2 - no_tie_v2"):
        d = res["dai"].get(name, {}).get("canonical")
        if d:
            print(name, "DAI sum", _fmt_dai(d["sum_raw"]), "| DAI mean", _fmt_dai(d["mean_raw"]))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
