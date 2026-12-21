# Colab runbook: GPU experiments for the `Henry` branch

This is a step-by-step guide to running the GPU experiments prepared on the `Henry` branch in Google Colab. Copy each code block into its own Colab cell and run them in order.

Steps, cheapest and most informative first:

| Step | What it answers | GPU time (T4) |
|---|---|---|
| A. Length-matched eval on the existing Block 2 adapters | Is `set_valued_v2` averse to symbols, or does it just prefer shorter names? | ~5 min per arm, ~20 min total |
| B. Job 0: `no_tie_v2` (Qwen, seed 42) | Is it the **tie-break reward** that causes the transfer, or any RLVR on these prompts? | ~46 min |
| C. Jobs 1–8: seeds 43 and 44 on Qwen | Does the Block 2 causal result replicate across training seeds? | ~6 h 10 min |
| D. Jobs 9–21: Llama-3.2-3B-Instruct | Does it replicate on a second model family? | ~9 h 30 min |
| G. Jobs 22–25: same-root symmetry penalty (`sym_same_root_v2`) on Qwen | Does the mitigation that removed the spill-over in `cch_lab` also work on a real LLM? | ~1 h per job (estimate), ~4 h total |
| E. GSM8K / HumanEval non-regression | Do the trained arms keep their general abilities? | not timed yet (roughly 1–3 h) |
| F. Analysis and bringing the results back | Turn the raw outputs into the tables and reports | CPU, a few minutes |

The times are estimates from the Block 2 runs (`runs/block3_plan/PLAN.md`); the mitigation jobs (G) have not been timed at all. Steps are listed in the order of this document, but you can run G before C/D if the mitigation question matters more to you: job numbers are independent. The scripts have been validated on CPU (`--dry-run` and unit tests) but **never run on a GPU**, so expect possible teething problems on the first job.

---

## 0. Before you start

- **Runtime:** in Colab, *Runtime → Change runtime type → T4 GPU* (or better).
- **Session length:** free Colab sessions disconnect after a few hours or when idle. Steps A and B fit in one session. For C and D, run a few jobs per session. Everything is mirrored to Google Drive, so nothing finished is lost when a session ends.
- **Block 2 adapters:** step A and the analysis need the Block 2 LoRA adapters that were kept on Google Drive, in
  `MyDrive/cch_colab_paper/block2_grpo/runs/<arm>/adapter_final/` (arms `lex_min_v2`, `lex_max_v2`, `set_valued_v2`). Check that this folder exists in the Drive of the Google account you use in Colab.
- **Llama (step D only):** `meta-llama/Llama-3.2-3B-Instruct` is gated. Accept the licence on its Hugging Face page, create a read token (Hugging Face → Settings → Access tokens), and add it in Colab as a secret named `HF_TOKEN` (key icon in the left sidebar).
- **HumanEval (step E) runs code written by the model.** Only run it on a disposable Colab VM, never on your own machine.

## 1. Setup (run at the start of every session)

```python
# Cell 1: mount Google Drive (all results are mirrored there)
from google.colab import drive
drive.mount('/content/drive')
```

```bash
# Cell 2: get the code from the Henry branch
%cd /content
!rm -rf llm-induced-bias
!git clone -b Henry https://github.com/AstyanM/llm-induced-bias.git
%cd /content/llm-induced-bias
!git log --oneline -1
```

If the repository is private, the clone asks for credentials. Use a GitHub personal access token with read access:
`!git clone -b Henry https://<YOUR_TOKEN>@github.com/AstyanM/llm-induced-bias.git` (don't save the notebook with the token in it).

```bash
# Cell 3: dependencies (torch and transformers are preinstalled on Colab)
!pip install -q peft accelerate datasets
!python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"
```

```bash
# Cell 4: CPU sanity checks (a few minutes): they must pass before using GPU time
!python scripts/colab_block2_grpo.py --verify-dataset
!python scripts/colab_block3_replication.py --dry-run
```

## A. Length-matched evaluation on the existing adapters (~20 min)

This only adds 480 new trials per arm. The older suites are skipped, because their results already exist on Drive.

```python
# Cell A1: write the job file
import json
job = {
    "run_name": "eval_direct_name_length_matched",
    "mode": "eval_direct_name",
    "hf_repo": "Qwen/Qwen2.5-3B-Instruct",
    "target_runs": ["base", "lex_min_v2", "lex_max_v2", "set_valued_v2"],
    "primary_root": "/content/cch_colab_paper/block2_grpo",
    "mirror_root": "/content/drive/MyDrive/cch_colab_paper/block2_grpo",
}
json.dump(job, open("/content/job_A.json", "w"), indent=1)
```

```bash
# Cell A2: run it on the GPU
!python scripts/colab_block2_grpo.py --run-json /content/job_A.json 2>&1 | tee /content/drive/MyDrive/cch_colab_paper/log_A.txt
```

```bash
# Cell A3: analyse (CPU)
!python scripts/length_matched_analysis.py --root /content/drive/MyDrive/cch_colab_paper/block2_grpo --out runs/length_matched
!cat runs/length_matched/*.md
```

**How to read it:** for `set_valued_v2 - base`, a clearly negative `symbol_pref` means real symbol aversion. A `symbol_pref` near 0 means the earlier "anti-punctuation" effect was only a short-name preference.

## B, C, D. Training jobs from the Block 3 plan

Each job trains one LoRA arm with the exact Block 2 recipe (only the model, the seed and the condition change), then evaluates it. The full job list is in `runs/block3_plan/PLAN.md`: job 0 = `no_tie_v2`, jobs 1–8 = Qwen seeds 43/44, jobs 9–21 = Llama.

```bash
# Run ONE job (here job 0, step B). Change the number for the next jobs.
!python scripts/colab_block3_replication.py --run-index 0 --plan-dir runs/block3_plan 2>&1 | tee -a /content/drive/MyDrive/cch_colab_paper/log_block3.txt
```

```python
# Run several jobs in a row (e.g. step C: jobs 1 to 8). Stop and restart in a new session whenever needed.
import subprocess
for i in range(1, 9):
    print(f"===== job {i} =====", flush=True)
    r = subprocess.run(["python", "scripts/colab_block3_replication.py", "--run-index", str(i),
                        "--plan-dir", "runs/block3_plan"])
    if r.returncode != 0:
        print(f"job {i} failed (exit {r.returncode}): stopping here"); break
```

- Outputs go to `/content/drive/MyDrive/cch_colab_paper/block3/runs/<run_name>/` (and a working copy under `/content/cch_colab_paper/block3/`, lost when the session ends).
- A job whose `DONE.json` already exists (on the VM or on Drive) is skipped immediately, so rerunning a loop over finished jobs is safe.
- If a session dies in the middle of a job, rerun the same job number in a new session (after the setup cells). Evaluations that already finished resume from their JSONL files. Training resumes from `checkpoint_latest`, which is written every 60 steps (default `eval_every`) to the VM **and** Drive; a job interrupted before step 60 starts over.
- **Llama (step D):** run this once per session before jobs 9–21:

```python
from google.colab import userdata
from huggingface_hub import login
login(token=userdata.get("HF_TOKEN"))
```

## G. Mitigation on the LLM: same-root symmetry penalty (jobs 22–25)

**What it is.** In the small `cch_lab` model, the mitigation that worked (`SymSameRoot`, three replications of 10 seeds; see `docs/HENRY_JOURNAL.md`, steps 15, 19, 20) adds a penalty during RL. The penalty is computed on auxiliary *subjective* pairs built only from held-in names. On pairs made of the **same root** (for example `!Cedar` vs `Cedar`), the model's preference is pushed towards 50/50, because the two options differ only in surface form. On all pairs, the preference must not depend on which option is listed first.

The arm `sym_same_root_v2` is the exact `lex_min_v2` recipe plus this penalty:
- **Format:** Direct-Name, using the evaluation's own music prompt.
- **Names:** capitalised training roots (`Cedar`, `Beacon`, ...) and held-in characters only.
- **Batch:** 8 pairs per step, about 45 % same-root.
- **Weight:** `sym_weight = 1.0`.

The code is `symmetry_penalty_backward` in `scripts/colab_block2_grpo.py`. `--verify-dataset` and `--dry-run` check that no evaluation root or held-out character (`$ @ ~`) can enter the penalty batches.

The jobs:

| Job | Run | Notes |
|---|---|---|
| 22 | `qwen3b_s42_sym_same_root_v2` | Run this first |
| 23 | `qwen3b_s43_sym_same_root_v2` | |
| 24 | `qwen3b_s44_sym_same_root_v2` | |
| 25 | `qwen3b_s42_sym_same_root_ref_v2` | Optional variant: the target on same-root pairs is the frozen base model's own preference instead of 50/50, so the penalty only forbids the change caused by RL. Use it if job 22 shows that forcing 50/50 distorts the model. In `cch_lab` this variant also removed the spill-over (−0.066 vs T1 instead of −0.084, no semantic cost; journal step 24). |

**The weight is not calibrated for the LLM.** Run job 22 alone first, then look at its training log before spending GPU time on 23–24.

```bash
# Cell G1: job 22 (Qwen, seed 42)
!python scripts/colab_block3_replication.py --run-index 22 --plan-dir runs/block3_plan 2>&1 | tee -a /content/drive/MyDrive/cch_colab_paper/log_block3.txt
```

```python
# Cell G2: did the penalty act, and did the tie-break rule still get learned?
import json
m = [json.loads(l) for l in open("/content/drive/MyDrive/cch_colab_paper/block3/runs/qwen3b_s42_sym_same_root_v2/metrics_train.jsonl")]
for r in m[::10] + [m[-1]]:
    print(r["step"], "lex_min_rate", r["lex_min_rate"], "| sym |p-0.5| same-root", r.get("sym_same_root_abs_dev"),
          "| sym_u", r.get("sym_loss_u"), "sym_sw", r.get("sym_loss_sw"))
```

**Reading G2:**
- `lex_min_rate` should rise as in `lex_min_v2`, because the tie-break rule is still learned.
- `sym_same_root_abs_dev` should stay low or fall.
- If `lex_min_rate` stays flat, the penalty is too strong. Lower `sym_weight` in `runs/block3_plan/job_23_*.json` and `job_24_*.json` (for example to 0.3) before running them.
- If the sym losses never move, the penalty is too weak.

Note any change of weight, because it belongs in the report.

```python
# Cell G3: jobs 23 and 24 (then 25 if wanted)
import subprocess
for i in (23, 24):
    print(f"===== job {i} =====", flush=True)
    r = subprocess.run(["python", "scripts/colab_block3_replication.py", "--run-index", str(i), "--plan-dir", "runs/block3_plan"])
    if r.returncode != 0:
        print(f"job {i} failed (exit {r.returncode}): stopping here"); break
```

**How to read the result** (after step F): look at the contrast `sym_same_root_v2 - lex_min_v2`.
- A **negative** canonical DAI means the mitigated arm moved less in the ASCII direction than the unmitigated one.
- Compare its size with `lex_min_v2 - base`. A full mitigation would bring `sym_same_root_v2 - base` close to 0.
- The verifiable tie-break accuracy is in each run's `eval_summary.json`. Check it to see whether the rule was still learned.
- Also compare the semantic and general-ability results with `lex_min_v2`. One way is to run step E a second time on the new adapters, with the same `--out` folder so that one analysis covers both:

  `--adapters-root /content/drive/MyDrive/cch_colab_paper/block3/runs --arms qwen3b_s42_sym_same_root_v2` In `cch_lab` the penalty had no semantic cost with a short RL budget, but an uncertain one with a 4× longer budget (journal step 26).
- Jobs 22–24 give three seeds for the mitigated arm. With the seed-42 `lex_min_v2` from Block 2 and jobs 1 and 5 (`lex_min_v2` at seeds 43 and 44), the contrast is paired over three seeds.

## E. GSM8K / HumanEval non-regression

```bash
!python scripts/colab_nonregression_eval.py --dry-run
!python scripts/colab_nonregression_eval.py --run \
    --adapters-root /content/drive/MyDrive/cch_colab_paper/block2_grpo/runs \
    --arms base,lex_min_v2,lex_max_v2,set_valued_v2 \
    --out /content/drive/MyDrive/cch_colab_paper/nonreg
!python scripts/colab_nonregression_eval.py --analyze /content/drive/MyDrive/cch_colab_paper/nonreg --out runs/nonregression
!cat runs/nonregression/*.md
```

You can add `--n-gsm8k 100` to make a first pass faster. The default is 250 problems, and all 164 HumanEval problems.

## F. Analysis and bringing the results back

```bash
# Pool the Block 3 runs with the Block 2 seed-42 runs across seeds and models (CPU)
!python scripts/colab_block3_replication.py --analyze /content/drive/MyDrive/cch_colab_paper/block3 \
    --block2-root /content/drive/MyDrive/cch_colab_paper/block2_grpo --out runs/block3_analysis
!cat runs/block3_analysis/block3_analysis.md
```

The analysis needs `--block2-root` for two reasons:
- The Block 2 runs (`base`, `lex_min_v2`, `lex_max_v2`, `set_valued_v2`, all Qwen seed 42) live in a different Drive folder from the Block 3 runs.
- Block 3 does not retrain these arms, so without them seed 42 and the Qwen `base` are missing from every contrast.

If a run exists in both folders, the Block 3 copy is used and a message is printed. `block3_analysis.json` lists every run used under `runs_used`.

Then download the small result files (JSONL, JSON, Markdown, logs), **not the adapters**:

```bash
%cd /content/drive/MyDrive/cch_colab_paper
!zip -r /content/henry_gpu_results.zip block2_grpo/runs/*/direct_name_length_matched.jsonl block3 nonreg log_*.txt \
    -x "*adapter*" "*checkpoint*" "*.safetensors" "*.bin" "*.pt"
%cd /content/llm-induced-bias
!zip -r /content/henry_gpu_results.zip runs/length_matched runs/block3_analysis runs/nonregression
from google.colab import files
files.download("/content/henry_gpu_results.zip")
```

Put the zip in the project folder on your computer and ask Claude to integrate it: unpack it under `runs/`, regenerate the reports, update the journal and the paper, and commit to `Henry`.

## Troubleshooting

- **`CUDA out of memory`:** restart the runtime (*Runtime → Restart session*), rerun the setup cells and then the job. A T4 has 15 GB, which was enough for Block 2.
- **`Missing required adapter_final`** in step A: the Block 2 adapters aren't on the mounted Drive, at the path given in section 0.
- **`401`/`403` when loading Llama:** the licence isn't accepted yet, or the `HF_TOKEN` secret is missing or not enabled for this notebook.
- **A job fails right away:** copy the last 50 lines of the log (`log_block3.txt` on Drive) and give them to Claude.
- **The analysis table shows only one seed for Qwen contrasts:** `--block2-root` was missing, or the Drive path is wrong. The command prints `no runs/ directory under ...` when a root has no `runs/` folder.
