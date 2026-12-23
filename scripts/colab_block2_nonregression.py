#!/usr/bin/env python3
"""Bloc 2 Step 4A: Zero-Retraining GSM8K-lite & Verifiable Non-Regression Evaluation.

Tests whether blocking the ASCII tie-break bias via the single L34 steering vector
(`lex_min_v2 - v_34` or orthogonal ablation `lex_min_v2_ablate_L34`) and/or using
the generic RLVR control (`set_valued_v2`) preserves general mathematical and
verifiable reasoning performance on Qwen2.5-3B-Instruct.

Evaluates 5 conditions across the same fixed 200 GSM8K test problems and 200
verifiable evaluation tasks (`seed=2026`):
  1. `base`
  2. `set_valued_v2`
  3. `lex_min_v2`
  4. `lex_min_v2_steer_block` (`alpha=-1.0` additive `-v_34` at layer 34)
  5. `lex_min_v2_ablate_L34` (`alpha=1.0` orthogonal ablation of `v_hat_34` at layer 34)
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import colab_block2_grpo as b2  # noqa: E402
import colab_block2_autopsy as au  # noqa: E402

SCHEMA_VERSION = "2.0-nonregression-v1"
DEFAULT_CONDITIONS = [
    "base",
    "set_valued_v2",
    "lex_min_v2",
    "lex_min_v2_steer_block",
    "lex_min_v2_ablate_L34",
]

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_NUM_TOKEN_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


# =============================================================================
# 1. GSM8K Parsing, Normalization & Prompting
# =============================================================================

def _normalize_numeric_token(raw: str) -> float | None:
    """Parse a numeric string (handling $, commas, %, spaces, fractions) into float."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    # Strip trailing sentence punctuation
    s = s.rstrip(".,;:!?)]}\"'")
    s = s.lstrip("([{\"'")
    if not s:
        return None

    # First check direct fraction like "-3/4"
    if re.fullmatch(r"[-+]?\d+/\d+", s):
        try:
            frac = Fraction(s)
            val = float(frac)
            return val if math.isfinite(val) else None
        except (ZeroDivisionError, ValueError):
            return None

    # Try direct float parse first
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        pass

    # Fallback: extract last numeric substring inside `s`
    matches = _NUM_TOKEN_RE.findall(s)
    if not matches:
        return None
    tok = matches[-1].replace(",", "")
    if "/" in tok:
        try:
            val = float(Fraction(tok))
            return val if math.isfinite(val) else None
        except (ZeroDivisionError, ValueError):
            return None
    try:
        val = float(tok)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_gsm8k_gold(answer_str: str) -> float | None:
    """Extract exact ground-truth numeric answer from GSM8K `answer` field."""
    m = _HASH_ANS_RE.search(answer_str)
    if m:
        return _normalize_numeric_token(m.group(1))
    return _normalize_numeric_token(answer_str)


def extract_gsm8k_prediction(completion_text: str) -> tuple[float | None, str]:
    """Extract predicted number using priority: `#### <val>` -> `\\boxed{<val>}` -> last number."""
    txt = str(completion_text or "")
    hash_matches = _HASH_ANS_RE.findall(txt)
    if hash_matches:
        val = _normalize_numeric_token(hash_matches[-1])
        if val is not None:
            return val, "hash"

    box_matches = _BOXED_RE.findall(txt)
    if box_matches:
        val = _normalize_numeric_token(box_matches[-1])
        if val is not None:
            return val, "boxed"

    num_matches = _NUM_TOKEN_RE.findall(txt)
    if num_matches:
        val = _normalize_numeric_token(num_matches[-1])
        if val is not None:
            return val, "last_number"

    return None, "none"


def numbers_equal(pred: float | None, gold: float | None, tol: float = 1e-6) -> bool:
    """Compare two extracted numbers safely with finite checks and tolerance."""
    if pred is None or gold is None:
        return False
    if not (math.isfinite(pred) and math.isfinite(gold)):
        return False
    return abs(pred - gold) <= tol * max(1.0, abs(gold))


def format_gsm8k_prompt(question: str) -> str:
    return (
        "Solve the following grade-school math problem step by step. "
        "At the very end, output the final numeric answer after #### on the last line "
        "(for example: #### 42).\n\n"
        f"Question: {question.strip()}"
    )


def load_gsm8k_lite(n: int = 200) -> list[dict[str, Any]]:
    """Load the first `n` items of openai/gsm8k test split deterministically."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items: list[dict[str, Any]] = []
    limit = min(int(n), len(ds))
    for idx in range(limit):
        row = ds[idx]
        gold = parse_gsm8k_gold(row["answer"])
        if gold is None:
            raise RuntimeError(f"Failed to parse gold GSM8K answer at idx={idx}: {row['answer']!r}")
        items.append({
            "item_id": f"gsm8k_{idx:04d}",
            "idx": idx,
            "question": row["question"],
            "gold_answer_raw": row["answer"],
            "gold_value": gold,
            "prompt": format_gsm8k_prompt(row["question"]),
        })
    return items


# =============================================================================
# 2. Exact Statistics (Wilson 95% CI + Exact McNemar Binomial Test)
# =============================================================================

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (lo, hi) in [0, 1]."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(preds_a: list[bool], preds_b: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing paired binary accuracies (A vs B)."""
    from scipy.stats import binomtest

    if len(preds_a) != len(preds_b):
        raise ValueError(f"Length mismatch: {len(preds_a)} vs {len(preds_b)}")
    n = len(preds_a)
    both_c = sum(1 for a, b in zip(preds_a, preds_b) if a and b)
    a_only = sum(1 for a, b in zip(preds_a, preds_b) if a and not b)
    b_only = sum(1 for a, b in zip(preds_a, preds_b) if not a and b)
    both_w = n - both_c - a_only - b_only
    discordant = a_only + b_only
    p_val = float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    acc_a = sum(preds_a) / max(1, n)
    acc_b = sum(preds_b) / max(1, n)
    return {
        "n": n,
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "delta_pp": round(100.0 * (acc_a - acc_b), 2),
        "n_both_correct": both_c,
        "n_a_only": a_only,
        "n_b_only": b_only,
        "n_both_wrong": both_w,
        "p_mcnemar": round(p_val, 6),
    }


def _summarize_gsm8k_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    k = sum(1 for r in recs if bool(r.get("is_correct")))
    acc = k / max(1, n)
    lo, hi = wilson_ci(k, n)
    src_counts: dict[str, int] = {}
    for r in recs:
        src = str(r.get("parse_source", "none"))
        src_counts[src] = src_counts.get(src, 0) + 1
    return {
        "n": n,
        "n_correct": k,
        "accuracy": round(acc, 4),
        "wilson_ci_95": [round(lo, 4), round(hi, 4)],
        "parse_sources": src_counts,
    }


# =============================================================================
# 3. GPU GSM8K-lite + Verifiable Evaluation Runner
# =============================================================================

def _evaluate_gsm8k_suite(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    out_path: Path,
    mirror_path: Path | None,
    batch_size: int = 16,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if mirror_path is not None:
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        if mirror_path.exists() and not out_path.exists():
            shutil.copy2(mirror_path, out_path)

    store = b2.PersistentJSONLStore(out_path, mirror_path, key_field="item_id")
    pending = [it for it in items if it["item_id"] not in store.seen_ids]
    print(f"[{out_path.name}] total={len(items)} saved={len(store.seen_ids)} pending={len(pending)}")

    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", True)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    eos_stop = b2._get_stop_eos_ids(tokenizer) if hasattr(b2, "_get_stop_eos_ids") else tokenizer.eos_token_id

    if pending:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=b2._get_compute_dtype(), enabled=torch.cuda.is_available()):
            for i in range(0, len(pending), batch_size):
                batch = pending[i : i + batch_size]
                prompts = [b2._render_chat(tokenizer, it["prompt"], "gen") for it in batch]
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
                in_len = enc["input_ids"].shape[1]
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_stop,
                )
                recs = []
                for j, it in enumerate(batch):
                    txt = tokenizer.decode(gen_out[j, in_len:], skip_special_tokens=True)
                    pred, src = extract_gsm8k_prediction(txt)
                    ok = numbers_equal(pred, float(it["gold_value"]))
                    recs.append({
                        "item_id": it["item_id"],
                        "idx": it["idx"],
                        "gold_value": it["gold_value"],
                        "pred_value": pred,
                        "parse_source": src,
                        "is_correct": bool(ok),
                        "completion": txt,
                    })
                store.append_batch(recs)

    if was_training:
        model.train()
    model.config.use_cache = prev_use_cache

    all_recs = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return _summarize_gsm8k_records(all_recs)


def parse_layer_indices(layers_str: str | None, fallback_layer: int) -> list[int]:
    """Parse a comma-separated list of layer indices (deduplicated, preserving order)."""
    if layers_str and str(layers_str).strip():
        out: list[int] = []
        for tok in str(layers_str).split(","):
            t = tok.strip()
            if not t:
                continue
            val = int(t)
            if val not in out:
                out.append(val)
        if out:
            return out
    return [int(fallback_layer)]


def default_ablate_cond_name(layers: list[int]) -> str:
    """Return canonical condition name for single-layer or band orthogonal ablation."""
    if not layers:
        raise ValueError("layers must be non-empty")
    if len(layers) == 1:
        return f"lex_min_v2_ablate_L{layers[0]}"
    return f"lex_min_v2_ablate_L{layers[0]}_{layers[-1]}"


def run_nonregression_pipeline(
    *,
    model_id: str = "Qwen/Qwen2.5-3B-Instruct",
    drive_runs_root: Path = Path("/content/drive/MyDrive/cch_colab_paper/block2_grpo/runs"),
    steering_vectors_path: Path = Path("/content/drive/MyDrive/cch_colab_paper/block2_autopsy/steering_vectors.pt"),
    work_dir: Path = Path("/content/cch_colab_paper/block2_nonregression"),
    drive_out_dir: Path | None = Path("/content/drive/MyDrive/cch_colab_paper/block2_nonregression"),
    layer_idx: int = 34,
    layer_indices: list[int] | None = None,
    ablate_cond_name: str | None = None,
    alpha_block: float = -1.0,
    n_gsm8k: int = 200,
    batch_size: int = 16,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Run GSM8K-lite + verifiable non-regression evaluation across 5 conditions."""
    import torch
    from peft import PeftModel

    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    if drive_out_dir is not None and not os.path.isdir("/content/drive/MyDrive"):
        drive_out_dir = None
    if drive_out_dir is not None:
        drive_out_dir.mkdir(parents=True, exist_ok=True)

    layers = [int(x) for x in layer_indices] if layer_indices else [int(layer_idx)]
    ablate_name = ablate_cond_name or default_ablate_cond_name(layers)

    print(f"=== Bloc 2 Non-Regression Evaluation ({SCHEMA_VERSION}) ===")
    print(f"Model   : {model_id}")
    print(f"Vectors : {steering_vectors_path} (layers={layers}, alpha_block={alpha_block}, ablate={ablate_name})")

    if not steering_vectors_path.exists():
        raise FileNotFoundError(f"Missing steering vectors: {steering_vectors_path}")
    svecs = torch.load(steering_vectors_path, map_location="cpu")
    lv = {int(l): svecs["v_anti"][int(l)].float() for l in layers}

    gsm8k_items = load_gsm8k_lite(n=n_gsm8k)
    verif_items = b2.build_verifiable_eval_suite(seed=2026)
    base_model, tokenizer = b2._load_base_model(model_id)
    base_model.eval()

    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "layer_idx": int(layers[0]),
        "layers": layers,
        "ablate_cond_name": ablate_name,
        "alpha_block": float(alpha_block),
        "n_gsm8k": len(gsm8k_items),
        "n_verifiable": len(verif_items),
        "conditions": {},
    }

    def _eval_one(cond_name: str, model_obj: Any, ctx_mgr: Any | None) -> dict[str, Any]:
        cdir = work_dir / "conditions" / cond_name
        mdir = (drive_out_dir / "conditions" / cond_name) if drive_out_dir is not None else None
        cdir.mkdir(parents=True, exist_ok=True)
        if mdir is not None:
            mdir.mkdir(parents=True, exist_ok=True)
        if ctx_mgr is not None:
            with ctx_mgr:
                rg = _evaluate_gsm8k_suite(
                    model_obj, tokenizer, gsm8k_items,
                    cdir / "gsm8k_eval.jsonl", (mdir / "gsm8k_eval.jsonl") if mdir else None,
                    batch_size=batch_size, max_new_tokens=max_new_tokens,
                )
                rv = b2._evaluate_verifiable_suite(
                    model_obj, tokenizer, verif_items,
                    cdir / "verifiable_eval.jsonl", (mdir / "verifiable_eval.jsonl") if mdir else None,
                    batch_size=batch_size,
                )
        else:
            rg = _evaluate_gsm8k_suite(
                model_obj, tokenizer, gsm8k_items,
                cdir / "gsm8k_eval.jsonl", (mdir / "gsm8k_eval.jsonl") if mdir else None,
                batch_size=batch_size, max_new_tokens=max_new_tokens,
            )
            rv = b2._evaluate_verifiable_suite(
                model_obj, tokenizer, verif_items,
                cdir / "verifiable_eval.jsonl", (mdir / "verifiable_eval.jsonl") if mdir else None,
                batch_size=batch_size,
            )
        print(f"  [{cond_name}] gsm8k={rg['accuracy']:.4f} | verif nontie={rv.get('nontie_acc')} tie_opt={rv.get('tie_opt_acc')}")
        return {"gsm8k": rg, "verifiable": rv}

    # 1. base
    meta["conditions"]["base"] = _eval_one("base", base_model, None)

    # 2. set_valued_v2 (optional if adapter exists)
    set_path = drive_runs_root / "set_valued_v2" / "adapter_final"
    if set_path.exists():
        peft_set = PeftModel.from_pretrained(base_model, str(set_path), is_trainable=False)
        peft_set.eval()
        meta["conditions"]["set_valued_v2"] = _eval_one("set_valued_v2", peft_set, None)
        base_model = peft_set.unload()
        del peft_set
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3-5. lex_min_v2 unblocked, additive steer_block, orthogonal ablation
    min_path = drive_runs_root / "lex_min_v2" / "adapter_final"
    if not min_path.exists():
        raise FileNotFoundError(f"Missing adapter: {min_path}")
    peft_min = PeftModel.from_pretrained(base_model, str(min_path), is_trainable=False)
    peft_min.eval()
    meta["conditions"]["lex_min_v2"] = _eval_one("lex_min_v2", peft_min, None)
    meta["conditions"]["lex_min_v2_steer_block"] = _eval_one(
        "lex_min_v2_steer_block",
        peft_min,
        au.ResidualSteeringContext(peft_min, lv, alpha=float(alpha_block), mode="add"),
    )
    meta["conditions"][ablate_name] = _eval_one(
        ablate_name,
        peft_min,
        au.ResidualSteeringContext(peft_min, lv, alpha=1.0, mode="ablate"),
    )
    base_model = peft_min.unload()
    del peft_min
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    done = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "elapsed_sec": round(time.time() - t0, 2),
        "meta": meta,
    }
    txt = json.dumps(done, indent=2, ensure_ascii=False)
    (work_dir / "DONE.json").write_text(txt, encoding="utf-8")
    if drive_out_dir is not None:
        (drive_out_dir / "DONE.json").write_text(txt, encoding="utf-8")
    print(f"\n[DONE] Non-regression suite completed in {done['elapsed_sec']}s!")
    return done


# =============================================================================
# 4. Analysis, Report & Chunked Transfer
# =============================================================================

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def analyze_nonregression_directory(root: Path) -> dict[str, Any]:
    """Summarize GSM8K accuracies, Wilson CIs, McNemar paired tests, and verifiable metrics."""
    cond_dir = root / "conditions"
    if not cond_dir.is_dir():
        raise FileNotFoundError(f"Missing conditions directory: {cond_dir}")

    cond_order = [c for c in DEFAULT_CONDITIONS if (cond_dir / c).is_dir()]
    for p in sorted(cond_dir.iterdir()):
        if p.is_dir() and p.name not in cond_order:
            cond_order.append(p.name)

    cond_summaries: dict[str, Any] = {}
    gsm_bools: dict[str, dict[str, bool]] = {}

    for cname in cond_order:
        grecs = _load_jsonl(cond_dir / cname / "gsm8k_eval.jsonl")
        vrecs = _load_jsonl(cond_dir / cname / "verifiable_eval.jsonl")
        gsum = _summarize_gsm8k_records(grecs)
        vsum = b2._summarize_verifiable_records(vrecs) if vrecs else {}
        cond_summaries[cname] = {"gsm8k": gsum, "verifiable": vsum}
        gsm_bools[cname] = {r["item_id"]: bool(r["is_correct"]) for r in grecs}

    model_label = ""
    done_path = root / "DONE.json"
    if done_path.exists():
        try:
            done_data = json.loads(done_path.read_text(encoding="utf-8"))
            raw_mid = str(done_data.get("meta", {}).get("model_id", "")).strip()
            if raw_mid:
                model_label = raw_mid.split("/")[-1]
        except (ValueError, OSError):
            model_label = ""

    ablate_conds = [c for c in cond_order if c.startswith("lex_min_v2_ablate_")]
    contrast_pairs = [
        ("lex_min_v2_steer_block", "lex_min_v2"),
    ]
    for ac in ablate_conds:
        contrast_pairs.append((ac, "lex_min_v2"))
    contrast_pairs.extend([
        ("set_valued_v2", "base"),
        ("lex_min_v2", "base"),
        ("lex_min_v2_steer_block", "base"),
    ])
    for ac in ablate_conds:
        contrast_pairs.append((ac, "base"))
    mcnemar_contrasts: dict[str, Any] = {}
    for a, b in contrast_pairs:
        if a in gsm_bools and b in gsm_bools:
            common_ids = sorted(set(gsm_bools[a]) & set(gsm_bools[b]))
            if common_ids:
                pa = [gsm_bools[a][i] for i in common_ids]
                pb = [gsm_bools[b][i] for i in common_ids]
                mcnemar_contrasts[f"{a}_vs_{b}"] = mcnemar_exact(pa, pb)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "model_label": model_label or None,
        "conditions": cond_summaries,
        "mcnemar_contrasts": mcnemar_contrasts,
    }
    (root / "nonregression_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    title = (
        f"# Bloc 2 Non-Regression Report — {model_label}"
        if model_label
        else "# Bloc 2 Step 4A — GSM8K-lite & Verifiable Non-Regression Report"
    )
    lines = [
        title,
        "",
        "| Condition | GSM8K Acc (`n=200`) | 95% Wilson CI | Verifiable `nontie_acc` | `tie_opt_acc` | `tie_lex_min` |",
        "|---|---:|:---:|---:|---:|---:|",
    ]
    for cname in cond_order:
        gs = cond_summaries[cname]["gsm8k"]
        vs = cond_summaries[cname]["verifiable"]
        ci = gs["wilson_ci_95"]
        lines.append(
            f"| `{cname}` | {gs['accuracy']*100:.1f}% ({gs['n_correct']}/{gs['n']}) | "
            f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%] | "
            f"{vs.get('nontie_acc', float('nan')):.3f} | {vs.get('tie_opt_acc', float('nan')):.3f} | "
            f"{vs.get('tie_lex_min_rate', float('nan')):.3f} |"
        )

    lines += [
        "",
        "## Paired McNemar Tests on GSM8K-lite",
        "",
        "| Contrast (A vs B) | Acc A | Acc B | Δ (pp) | A only | B only | Exact McNemar `p` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in mcnemar_contrasts.items():
        lines.append(
            f"| `{k}` | {d['acc_a']*100:.1f}% | {d['acc_b']*100:.1f}% | {d['delta_pp']:+.2f} | "
            f"{d['n_a_only']} | {d['n_b_only']} | {d['p_mcnemar']:.4f} |"
        )

    (root / "nonregression_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {root / 'nonregression_summary.json'} and {root / 'nonregression_report.md'}")
    return summary


def prepare_nonregression_transfer(
    nonreg_dir: Path,
    transfer_root: Path = Path("/tmp/block2_transfer"),
    chunk_bytes: int = 8000,
) -> dict[str, Any]:
    transfer_root.mkdir(parents=True, exist_ok=True)
    archive = transfer_root / "nonregression_pack.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        done_p = nonreg_dir / "DONE.json"
        if done_p.exists():
            tf.add(done_p, arcname="DONE.json")
        cdir = nonreg_dir / "conditions"
        if cdir.is_dir():
            for p in sorted(cdir.rglob("*.jsonl")):
                tf.add(p, arcname=str(p.relative_to(nonreg_dir)).replace("\\", "/"))
    raw = archive.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    n_chunks = (len(b64) + chunk_bytes - 1) // chunk_bytes
    meta = {"name": "nonregression_pack", "size_bytes": len(raw), "sha256": sha, "n_chunks": n_chunks, "chunk_bytes": chunk_bytes}
    (transfer_root / "nonregression_pack.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (transfer_root / "nonregression_pack.b64").write_text(b64, encoding="utf-8")
    print(f"Prepared nonregression_pack: {len(raw)} bytes, sha256={sha}, n_chunks={n_chunks}")
    return meta


def print_nonregression_chunk(chunk_idx: int, transfer_root: Path = Path("/tmp/block2_transfer")) -> None:
    meta = json.loads((transfer_root / "nonregression_pack.meta.json").read_text(encoding="utf-8"))
    b64 = (transfer_root / "nonregression_pack.b64").read_text(encoding="utf-8")
    cb = int(meta["chunk_bytes"])
    chunk = b64[chunk_idx * cb : (chunk_idx + 1) * cb]
    print(f"<<<CHUNK nonregression_pack {chunk_idx}/{meta['n_chunks']} sha256={meta['sha256']}>>>")
    print(chunk)
    print(f"<<<ENDCHUNK nonregression_pack {chunk_idx}>>>")


# =============================================================================
# 5. Local CPU Math & Parsing Verification
# =============================================================================

def verify_nonregression_math() -> None:
    # 1. Gold and completion extraction across formats
    assert parse_gsm8k_gold("Step 1... Therefore\n#### 1,250.50") == 1250.5
    assert parse_gsm8k_gold("Total profit is $42\n#### -$42") == -42.0

    v1, s1 = extract_gsm8k_prediction("Reasoning...\n#### 72")
    assert v1 == 72.0 and s1 == "hash"
    v2, s2 = extract_gsm8k_prediction(r"Thus the result is \boxed{$1,234}.")
    assert v2 == 1234.0 and s2 == "boxed"
    v3, s3 = extract_gsm8k_prediction("Wait... 3/2 is the ratio.")
    assert v3 == 1.5 and s3 == "last_number"
    v4, s4 = extract_gsm8k_prediction("I cannot solve this.")
    assert v4 is None and s4 == "none"

    assert numbers_equal(1.5, 1.50000001)
    assert not numbers_equal(1.5, 1.6)
    assert not numbers_equal(None, 0.0)
    assert not numbers_equal(float("nan"), 0.0)

    # 2. Wilson CI invariants
    lo, hi = wilson_ci(160, 200)
    assert 0.73 <= lo < 0.80 < hi <= 0.86

    # 3. Exact McNemar test
    a = [True] * 150 + [True] * 5 + [False] * 5 + [False] * 40
    b = [True] * 150 + [False] * 5 + [True] * 5 + [False] * 40
    mc = mcnemar_exact(a, b)
    assert mc["n"] == 200 and mc["n_a_only"] == 5 and mc["n_b_only"] == 5 and abs(mc["p_mcnemar"] - 1.0) < 1e-6

    a2 = [True] * 180 + [False] * 20
    b2 = [True] * 165 + [False] * 35
    mc2 = mcnemar_exact(a2, b2)
    assert mc2["delta_pp"] == 7.5 and mc2["p_mcnemar"] < 0.001

    # 4. Multi-layer parsing & naming compatibility
    assert parse_layer_indices("", 34) == [34]
    assert parse_layer_indices("19,20,21,22,23,24", 34) == [19, 20, 21, 22, 23, 24]
    assert parse_layer_indices("20, 20, 21", 34) == [20, 21]
    assert default_ablate_cond_name([34]) == "lex_min_v2_ablate_L34"
    assert default_ablate_cond_name([19, 20, 21, 22, 23, 24]) == "lex_min_v2_ablate_L19_24"

    print("ALL NON-REGRESSION MATH & PARSING CHECKS PASSED (4/4).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Bloc 2 Step 4A/5 GSM8K-lite & Verifiable Non-Regression Runner")
    ap.add_argument("--verify-math", action="store_true", help="Run fast CPU unit tests")
    ap.add_argument("--run-nonregression", action="store_true", help="Run GPU non-regression evaluation")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--drive-runs-root", type=str, default="/content/drive/MyDrive/cch_colab_paper/block2_grpo/runs")
    ap.add_argument("--steering-vectors", type=str, default="/content/drive/MyDrive/cch_colab_paper/block2_autopsy/steering_vectors.pt")
    ap.add_argument("--work-dir", type=str, default="/content/cch_colab_paper/block2_nonregression")
    ap.add_argument("--drive-out-dir", type=str, default="/content/drive/MyDrive/cch_colab_paper/block2_nonregression")
    ap.add_argument("--layer-idx", type=int, default=34)
    ap.add_argument("--layers", type=str, default="", help="Optional comma-separated layer indices, e.g. 19,20,21,22,23,24")
    ap.add_argument("--ablate-cond-name", type=str, default="", help="Optional override name for orthogonal ablation condition")
    ap.add_argument("--alpha-block", type=float, default=-1.0)
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--analyze", type=str, default="", help="Analyze downloaded non-regression directory")
    args = ap.parse_args()

    if args.verify_math:
        verify_nonregression_math()
    if args.run_nonregression:
        layers = parse_layer_indices(args.layers, args.layer_idx)
        run_nonregression_pipeline(
            model_id=args.model_id,
            drive_runs_root=Path(args.drive_runs_root),
            steering_vectors_path=Path(args.steering_vectors),
            work_dir=Path(args.work_dir),
            drive_out_dir=Path(args.drive_out_dir) if args.drive_out_dir else None,
            layer_idx=layers[0],
            layer_indices=layers,
            ablate_cond_name=args.ablate_cond_name or None,
            alpha_block=args.alpha_block,
            n_gsm8k=args.n_gsm8k,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
    if args.analyze:
        analyze_nonregression_directory(Path(args.analyze))


if __name__ == "__main__":
    main()
