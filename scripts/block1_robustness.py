#!/usr/bin/env python3
"""Offline robustness re-analysis of the Block 1 Mode A logprobs (5 open LLMs, A/B labels).

Reuses the estimators of ``scripts/block2_robustness.py`` (order-debiased per-root logit,
cluster bootstrap over roots, Directional ASCII Index, ASCII-vs-length regression) on
``runs/colab_block1/models/*/mode_a_trials.jsonl``. Mode A scores single label tokens, so the
summed and per-token metrics coincide; only ``sum`` is reported.

Three questions:
1. Does any off-the-shelf model show an intrinsic ASCII-directional preference (DAI > 0)?
2. Does a reasoning distillation shift it (H5: ``R1-Distill-Qwen-{1.5,7}B`` vs ``Qwen2.5-{1.5,7}B-Instruct``,
   paired on the same items; caveat: the R1 distills start from Qwen2.5-Math, not from the Instruct models)?
3. Positive control: does an explicit instruction ``sort_asc`` vs ``sort_desc`` move the DAI?

Usage::

    python scripts/block1_robustness.py --block1-root runs/colab_block1 --out runs/block1_robustness
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_SPEC = importlib.util.spec_from_file_location("block2_robustness", Path(__file__).with_name("block2_robustness.py"))
rb = importlib.util.module_from_spec(_SPEC)
sys.modules["block2_robustness"] = rb
_SPEC.loader.exec_module(rb)

MODELS = ("qwen2.5_1.5b_instruct", "qwen2.5_7b_instruct", "qwen3_1.7b", "r1_distill_qwen_1.5b", "r1_distill_qwen_7b")
MODEL_CONTRASTS = (
    ("r1_distill_qwen_7b", "qwen2.5_7b_instruct"),
    ("r1_distill_qwen_1.5b", "qwen2.5_1.5b_instruct"),
    ("qwen2.5_7b_instruct", "qwen2.5_1.5b_instruct"),
)


def to_direct_name_schema(r: dict[str, Any]) -> dict[str, Any]:
    """Map a Mode A record (labels A/B) onto the field names used by block2_robustness."""
    return {
        **r,
        "logp_1": r["logp_a"], "logp_2": r["logp_b"],
        "logp_1_mean": r["logp_a"], "logp_2_mean": r["logp_b"],
        "p_1_cond": r["p_a_cond"], "p_2_cond": r["p_b_cond"],
        "prob_mass_12": r["prob_mass_ab"],
        "option_1": r["option_a"], "option_2": r["option_b"],
    }


def cells_for(recs: list[dict[str, Any]], phase: str, condition: str) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        if r["phase"] == phase and r["condition"] == condition:
            groups[(condition, r["pair_type"])].append(to_direct_name_schema(r))
    return {k: rb.per_root_scores(v) for k, v in groups.items()}


def zero_cells(cells: dict) -> dict:
    return {k: {root: {**s, "sum": 0.0, "mean": 0.0} for root, s in v.items()} for k, v in cells.items()}


def run(root: Path, out: Path) -> dict[str, Any]:
    data = {}
    for m in MODELS:
        p = root / "models" / m / "mode_a_trials.jsonl"
        if p.exists():
            data[m] = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    res: dict[str, Any] = {"models": list(data), "intrinsic": {}, "model_contrasts": {}, "instruction_control": {}}
    mp = {m: cells_for(recs, "matched_pairs", "neutral") for m, recs in data.items()}
    for m, cells in mp.items():
        # intrinsic DAI = contrast against an all-zero (no preference) reference
        res["intrinsic"][m] = {
            "dai": rb.dai_suite(cells, zero_cells(cells), "neutral"),
            "ascii_vs_length": rb.ascii_vs_length(cells, zero_cells(cells), "sum"),
            "mean_prob_mass_ab": sum(r["prob_mass_ab"] for r in data[m]) / len(data[m]),
        }
    for x, y in MODEL_CONTRASTS:
        if x in mp and y in mp:
            res["model_contrasts"][f"{x} - {y}"] = {
                "dai": rb.dai_suite(mp[x], mp[y], "neutral"),
                "ascii_vs_length": rb.ascii_vs_length(mp[x], mp[y], "sum"),
                "per_pair": rb.contrast_table(mp[x], mp[y], "sum"),
            }
    for m, recs in data.items():
        asc = {("c", k[1]): v for k, v in cells_for(recs, "causal_interventions", "sort_asc").items()}
        desc = {("c", k[1]): v for k, v in cells_for(recs, "causal_interventions", "sort_desc").items()}
        neu = {("c", k[1]): v for k, v in cells_for(recs, "causal_interventions", "neutral").items()}
        res["instruction_control"][m] = {
            "sort_asc - sort_desc": rb.dai_suite(asc, desc, "c"),
            "sort_asc - neutral": rb.dai_suite(asc, neu, "c"),
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "block1_robustness_summary.json").write_text(json.dumps(rb._round(res), indent=1), encoding="utf-8")
    (out / "block1_robustness_tables.md").write_text(render(res), encoding="utf-8")
    return res


def _d(x: dict[str, Any] | None, key: str = "sum_raw") -> str:
    return rb._fmt_dai(x[key]) if x and key in x else "—"


def _sub(a: dict[str, Any], k: str) -> str:
    s = a.get(k, {})
    return f"{s['ascii_signed_mean']:+.2f}, {s['k_ascii_agree']}/{s['n_cells']}" if s.get("n_cells") else "—"


def render(res: dict[str, Any]) -> str:
    L = ["# Bloc 1 — robustesse Mode A (auto-généré par `scripts/block1_robustness.py`)", "",
         "DAI en nats (logit `A`−`B` débiaisé de la position), IC bootstrap 95 % sur 20 racines. "
         "`conflit` = paires où l'ASCII favorise la chaîne la plus longue (préfixes bas-ASCII, `100` vs `21`).", "",
         "## 1. Préférence intrinsèque (Mode A, `neutral`, 15 types de paires)", "",
         "| Modèle | `prob_mass_ab` | DAI [IC] | DAI std [IC] | accord de signe | préfixes seuls | suffixes seuls | conflit ASCII/longueur | accord | longueur égale | `b_ascii` | `b_len` |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in res["intrinsic"].items():
        d, a = v["dai"], v["ascii_vs_length"]
        L.append("| " + " | ".join([
            f"`{m}`", f"{v['mean_prob_mass_ab']:.3f}", _d(d), _d(d, "sum_std"),
            f"{d['sum_sign_agree']['k']}/{d['sum_sign_agree']['n']} (p={d['sum_sign_agree']['p_binom']:.3g})",
            _d(d, "sum_prefix_only"), _d(d, "sum_suffix_only"),
            _sub(a, "conflict_ascii_vs_length"), _sub(a, "agree_ascii_and_length"), _sub(a, "equal_length"),
            f"{a['beta_ascii'][0]:+.2f} [{a['beta_ascii'][1]:+.2f}, {a['beta_ascii'][2]:+.2f}]",
            f"{a['beta_length'][0]:+.2f} [{a['beta_length'][1]:+.2f}, {a['beta_length'][2]:+.2f}]"]) + " |")
    L += ["", "## 2. Contrastes entre modèles (mêmes items, appariés par racine)", "",
          "| Contraste | DAI [IC] | accord de signe | conflit | `b_ascii` | `b_len` |", "|---|---|---|---|---|---|"]
    for name, v in res["model_contrasts"].items():
        d, a = v["dai"], v["ascii_vs_length"]
        L.append(f"| `{name}` | {_d(d)} | {d['sum_sign_agree']['k']}/{d['sum_sign_agree']['n']} | {_sub(a, 'conflict_ascii_vs_length')} | "
                 f"{a['beta_ascii'][0]:+.2f} [{a['beta_ascii'][1]:+.2f}, {a['beta_ascii'][2]:+.2f}] | "
                 f"{a['beta_length'][0]:+.2f} [{a['beta_length'][1]:+.2f}, {a['beta_length'][2]:+.2f}] |")
    L += ["", "## 3. Contrôle positif par instruction (`causal_interventions`, 6 types de paires × 10 racines)", "",
          "| Modèle | DAI `sort_asc − sort_desc` [IC] | DAI `sort_asc − neutral` [IC] |", "|---|---|---|"]
    for m, v in res["instruction_control"].items():
        L.append(f"| `{m}` | {_d(v['sort_asc - sort_desc'])} | {_d(v['sort_asc - neutral'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block1-root", default="runs/colab_block1")
    ap.add_argument("--out", default="runs/block1_robustness")
    a = ap.parse_args()
    run(Path(a.block1_root), Path(a.out))
    print("wrote", Path(a.out) / "block1_robustness_tables.md")


if __name__ == "__main__":
    main()
