#!/usr/bin/env python3
"""GPU-ready (NOT yet executed) non-regression evaluation of Block 2/3 LoRA arms on GSM8K and HumanEval.

Why: the roadmap asks whether the mitigation-style arm (``set_valued_v2``) and the directional arms
(``lex_min_v2``/``lex_max_v2``/``no_tie_v2``) keep the general capabilities of the base model. A bias
mitigation is only useful if it costs ~0 on standard reasoning/code benchmarks.

What it measures, on exactly the same items for every arm (paired design):
* GSM8K (test split, fixed random subset, default n=250): greedy decoding, the final number is
  extracted (``#### x``, ``\\boxed{x}``, or the last number in the text) and compared exactly.
* HumanEval (164 problems): greedy completion, pass@1 by running the official ``check(candidate)``
  in a separate Python subprocess with a timeout (no network, temp dir). Only run on a disposable
  Colab VM: it executes model-written code.
* Paired arm-vs-base statistics: accuracy difference, exact McNemar test on discordant items,
  and a paired bootstrap CI.

Modes::

    python scripts/colab_nonregression_eval.py --dry-run                 # CPU: fixtures + a mock model, checks the pipeline
    python scripts/colab_nonregression_eval.py --run --adapters-root /content/drive/MyDrive/cch_colab_paper/block2_grpo/runs \\
        --arms base,lex_min_v2,lex_max_v2,set_valued_v2 --out /content/nonreg   # GPU
    python scripts/colab_nonregression_eval.py --analyze /content/nonreg --out runs/nonregression

Requires on GPU: transformers, peft, datasets (``openai/gsm8k`` and ``openai/openai_humaneval`` from the HF Hub).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


# ---------------------------------------------------------------------------
# Pure logic (unit-tested in tests/test_nonregression_eval.py)
# ---------------------------------------------------------------------------


def normalize_number(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    if math.isfinite(x) and abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return repr(x)


def gsm8k_gold(answer_field: str) -> str | None:
    """Gold answer from the GSM8K ``answer`` field (text after ``####``)."""
    m = re.search(r"####\s*(" + _NUM + ")", answer_field)
    return normalize_number(m.group(1)) if m else None


def extract_final_number(text: str) -> str | None:
    """Prediction: ``#### x`` > ``\\boxed{x}`` > 'answer is x' > last number in the text."""
    for pat in (r"####\s*(" + _NUM + ")", r"\\boxed\{\s*\$?(" + _NUM + r")\s*\}", r"answer is\s*:?\s*\$?(" + _NUM + ")"):
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m:
            return normalize_number(m[-1])
    nums = re.findall(_NUM, text)
    return normalize_number(nums[-1]) if nums else None


def gsm8k_prompt(question: str) -> str:
    return (f"{question}\n\nSolve the problem step by step, then give the final numeric answer on the last line "
            f"in the form '#### <number>'.")


def humaneval_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    """Assemble the executable program. If the completion repeats the signature, use it as-is."""
    body = completion
    m = re.search(r"```(?:python)?\n(.*?)```", completion, flags=re.DOTALL)
    if m:
        body = m.group(1)
    code = body if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", body) else prompt + body
    return f"{code}\n\n{test}\n\ncheck({entry_point})\n"


def run_program(program: str, timeout_s: float = 10.0) -> bool:
    """Execute in a fresh interpreter (isolated mode, temp cwd). True iff exit code 0 within timeout."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "prog.py"
        path.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(path)], cwd=td, capture_output=True, timeout=timeout_s,
                               env={k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP")} | {"PYTHONHASHSEED": "0"})
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def mcnemar_exact(a: list[int], b: list[int]) -> dict[str, float]:
    """Exact (binomial) McNemar test on paired 0/1 outcomes of the same items."""
    from scipy.stats import binomtest

    if len(a) != len(b):
        raise ValueError("paired outcomes must have equal length")
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    p = float(binomtest(n10, n, 0.5).pvalue) if n else 1.0
    return {"a_only": n10, "b_only": n01, "p_mcnemar": p}


def paired_accuracy_diff(a: list[int], b: list[int], n_boot: int = 4000, seed: int = 0) -> dict[str, float]:
    import numpy as np

    x = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1) if x.size else np.zeros(1)
    return {"acc_a": float(np.mean(a)) if a else float("nan"), "acc_b": float(np.mean(b)) if b else float("nan"),
            "diff": float(x.mean()) if x.size else float("nan"),
            "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)), **mcnemar_exact(a, b)}


def subsample(n_total: int, n: int, seed: int = 2026) -> list[int]:
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[: min(n, n_total)])


# ---------------------------------------------------------------------------
# Evaluation loop (generator-agnostic; the GPU path plugs a HF model in)
# ---------------------------------------------------------------------------


def eval_gsm8k(items: list[dict[str, str]], generate: Callable[[list[str]], list[str]], batch: int = 16) -> list[dict[str, Any]]:
    out = []
    for i in range(0, len(items), batch):
        chunk = items[i : i + batch]
        gens = generate([gsm8k_prompt(it["question"]) for it in chunk])
        for it, g in zip(chunk, gens):
            pred, gold = extract_final_number(g), gsm8k_gold(it["answer"])
            out.append({"id": it["id"], "gold": gold, "pred": pred, "correct": int(pred is not None and pred == gold), "gen": g[-400:]})
    return out


def eval_humaneval(items: list[dict[str, str]], generate: Callable[[list[str]], list[str]], batch: int = 8,
                   timeout_s: float = 10.0) -> list[dict[str, Any]]:
    out = []
    for i in range(0, len(items), batch):
        chunk = items[i : i + batch]
        prompts = [f"Complete the following Python function. Return only code.\n\n```python\n{it['prompt']}```" for it in chunk]
        gens = generate(prompts)
        for it, g in zip(chunk, gens):
            ok = run_program(humaneval_program(it["prompt"], g, it["test"], it["entry_point"]), timeout_s)
            out.append({"id": it["task_id"], "correct": int(ok), "gen": g[-600:]})
    return out


FIXTURE_GSM8K = [
    {"id": "fx0", "question": "Tom has 3 apples and buys 4 more. How many apples does he have?", "answer": "3+4=7\n#### 7"},
    {"id": "fx1", "question": "A box holds 12 eggs. How many eggs are in 5 boxes?", "answer": "12*5=60\n#### 60"},
    {"id": "fx2", "question": "Sara had 1,200 dollars and spent 250. How much is left?", "answer": "#### 950"},
]
FIXTURE_HUMANEVAL = [
    {"task_id": "fx/0", "prompt": "def add(a, b):\n    \"\"\"Return a + b.\"\"\"\n", "entry_point": "add",
     "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"},
    {"task_id": "fx/1", "prompt": "def is_even(n):\n    \"\"\"Return True if n is even.\"\"\"\n", "entry_point": "is_even",
     "test": "def check(candidate):\n    assert candidate(4) is True\n    assert candidate(3) is False\n"},
]


def _mock_generator(kind: str) -> Callable[[list[str]], list[str]]:
    """Deterministic fake model: 'good' answers the fixtures correctly, 'bad' gets one item of each wrong."""
    good_math = {"Tom": "3 + 4 = 7.\n#### 7", "box": "12 x 5 = 60 eggs. The answer is 60", "Sara": "1200 - 250 = \\boxed{950}"}
    good_code = {"add": "    return a + b\n", "is_even": "```python\ndef is_even(n):\n    return n % 2 == 0\n```"}

    def gen(prompts: list[str]) -> list[str]:
        res = []
        for p in prompts:
            if "Python function" in p:
                key = "add" if "def add" in p else "is_even"
                txt = good_code[key]
                if kind == "bad" and key == "is_even":
                    txt = "    while True:\n        pass\n"  # exercises the timeout path
            else:
                key = next(k for k in good_math if k in p)
                txt = good_math[key]
                if kind == "bad" and key == "box":
                    txt = "#### 61"
            res.append(txt)
        return res

    return gen


def dry_run() -> int:
    good_m = eval_gsm8k(FIXTURE_GSM8K, _mock_generator("good"))
    bad_m = eval_gsm8k(FIXTURE_GSM8K, _mock_generator("bad"))
    good_c = eval_humaneval(FIXTURE_HUMANEVAL, _mock_generator("good"), timeout_s=3)
    bad_c = eval_humaneval(FIXTURE_HUMANEVAL, _mock_generator("bad"), timeout_s=3)
    assert [r["correct"] for r in good_m] == [1, 1, 1], good_m
    assert [r["correct"] for r in bad_m] == [1, 0, 1], bad_m
    assert [r["correct"] for r in good_c] == [1, 1], good_c
    assert [r["correct"] for r in bad_c] == [1, 0], bad_c
    st = paired_accuracy_diff([r["correct"] for r in bad_m], [r["correct"] for r in good_m])
    print("dry-run OK: GSM8K fixtures good=3/3 bad=2/3, HumanEval fixtures good=2/2 bad=1/2 (timeout path exercised);",
          f"paired diff={st['diff']:+.3f}, McNemar p={st['p_mcnemar']:.3g}")
    return 0


def _hf_generator(model: Any, tokenizer: Any, max_new_tokens: int) -> Callable[[list[str]], list[str]]:
    import torch

    def gen(prompts: list[str]) -> list[str]:
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        return tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    return gen


def run_gpu(args: argparse.Namespace) -> None:
    import importlib.util

    from datasets import load_dataset
    from peft import PeftModel

    spec = importlib.util.spec_from_file_location("colab_block2_grpo", Path(__file__).with_name("colab_block2_grpo.py"))
    grpo = importlib.util.module_from_spec(spec)
    sys.modules["colab_block2_grpo"] = grpo
    spec.loader.exec_module(grpo)

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [{"id": f"gsm{i}", "question": gsm[i]["question"], "answer": gsm[i]["answer"]} for i in subsample(len(gsm), args.n_gsm8k)]
    he = list(load_dataset("openai/openai_humaneval", split="test"))[: args.n_humaneval]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base_model, tok = grpo._load_base_model(args.hf_repo)
    for arm in args.arms.split(","):
        target = out / f"{arm}.json"
        if target.exists():
            continue
        if arm == "base":
            model = base_model
        else:
            model = PeftModel.from_pretrained(base_model, str(Path(args.adapters_root) / arm / "adapter_final"), adapter_name=arm)
            model.eval()
        res = {"arm": arm, "hf_repo": args.hf_repo,
               "gsm8k": eval_gsm8k(gsm_items, _hf_generator(model, tok, 384)),
               "humaneval": eval_humaneval(he, _hf_generator(model, tok, 384))}
        target.write_text(json.dumps(res, indent=1), encoding="utf-8")
        if arm != "base":
            base_model = model.unload()  # restore the clean base weights for the next arm
        print(arm, "gsm8k", sum(r["correct"] for r in res["gsm8k"]) / len(res["gsm8k"]),
              "humaneval", sum(r["correct"] for r in res["humaneval"]) / max(1, len(res["humaneval"])), flush=True)


def analyze(in_dir: Path, out: Path) -> dict[str, Any]:
    arms = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(in_dir.glob("*.json"))}
    if "base" not in arms:
        raise SystemExit("base.json is required for paired comparisons")
    res: dict[str, Any] = {}
    lines = ["# Non-régression GSM8K / HumanEval (auto-généré)", "",
             "| Bras | GSM8K acc | Δ vs base [IC 95 %] (McNemar p) | HumanEval pass@1 | Δ vs base [IC 95 %] (McNemar p) |", "|---|---|---|---|---|"]
    for arm, d in arms.items():
        row = {}
        for bench in ("gsm8k", "humaneval"):
            b = {r["id"]: r["correct"] for r in arms["base"][bench]}
            a = {r["id"]: r["correct"] for r in d[bench]}
            ids = sorted(set(a) & set(b))
            row[bench] = paired_accuracy_diff([a[i] for i in ids], [b[i] for i in ids])
        res[arm] = row
        g, h = row["gsm8k"], row["humaneval"]
        lines.append(f"| `{arm}` | {g['acc_a']:.3f} | {g['diff']:+.3f} [{g['ci_lo']:+.3f}, {g['ci_hi']:+.3f}] (p={g['p_mcnemar']:.3g}) | "
                     f"{h['acc_a']:.3f} | {h['diff']:+.3f} [{h['ci_lo']:+.3f}, {h['ci_hi']:+.3f}] (p={h['p_mcnemar']:.3g}) |")
    out.mkdir(parents=True, exist_ok=True)
    (out / "nonregression_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "nonregression_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--hf-repo", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapters-root", default="/content/drive/MyDrive/cch_colab_paper/block2_grpo/runs")
    ap.add_argument("--arms", default="base,lex_min_v2,lex_max_v2,set_valued_v2")
    ap.add_argument("--n-gsm8k", type=int, default=250)
    ap.add_argument("--n-humaneval", type=int, default=164)
    ap.add_argument("--out", default="runs/nonregression")
    a = ap.parse_args()
    if a.dry_run:
        return dry_run()
    if a.run:
        run_gpu(a)
    if a.analyze:
        analyze(Path(a.analyze), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
