#!/usr/bin/env python3
"""Block 3 (GPU-ready, NOT yet executed): replication matrix for the Block 2 causal result.

Why: the Block 2 causal claim rests on 1 training seed and 1 model family, and the ``no_tie_v2``
control arm was never trained. This script prepares (and can run on Colab) the missing GPU jobs:

* extra training seeds (43, 44) for the 3 symmetric arms ``lex_min_v2``, ``lex_max_v2``, ``set_valued_v2``;
* the never-trained ``no_tie_v2`` arm (same prompts, unique optimum, the tie-break is never rewarded) on
  seeds 42, 43, 44. It separates "the tie-break rule causes the transfer" from "any Hybrid-RLVR on
  these prompts causes it";
* a second model family, ``Llama-3.2-3B-Instruct`` (same LoRA targets q/k/v/o/gate/up/down): base + 4 arms x 3 seeds;
* (jobs 22+, appended without renumbering 0-21) the **same-root symmetry penalty** that removed the spill-over in
  ``cch_lab`` (``SymSameRoot``, ``runs/cch_followups``), ported to Qwen: arm ``sym_same_root_v2`` = the exact
  ``lex_min_v2`` recipe + ``sym_weight`` x (uniformity on same-root held-in pairs + order-swap consistency),
  seeds 42, 43, 44; plus one optional variant ``sym_same_root_ref_v2`` (seed 42) whose uniformity target is the
  frozen base model's preference instead of 0.5. See ``SYM_ARMS`` and ``colab_block2_grpo.symmetry_penalty_backward``.

It does not re-implement training: every job is a JSON config for ``run_block2_job`` in
``scripts/colab_block2_grpo.py``, with the recipe copied **verbatim** from
``runs/colab_block2/runs/lex_min_v2/config.json`` so that only (model, seed, condition) change.

Modes::

    python scripts/colab_block3_replication.py --plan --out runs/block3_plan          # write job JSONs + PLAN.md (CPU)
    python scripts/colab_block3_replication.py --dry-run                              # CPU validation of every job
    python scripts/colab_block3_replication.py --run-index 0 --plan-dir runs/block3_plan   # GPU (Colab)
    python scripts/colab_block3_replication.py --analyze /path/to/block3_root --out runs/block3_analysis
    python scripts/colab_block3_replication.py --analyze /content/drive/MyDrive/cch_colab_paper/block3 \
        --block2-root /content/drive/MyDrive/cch_colab_paper/block2_grpo --out runs/block3_analysis  # pool Block 2 + 3

``--dry-run`` checks, without a GPU, that every config is accepted by ``run_block2_job``, that the
training stream of each (condition, seed) never contains held-out characters, that tie arms only see
ties and that ``no_tie`` sees none, with a unique optimum that is the ASCII-min key ~50 % of the time.

``--analyze`` expects ``<root>/runs/<run_name>/direct_name_*.jsonl`` and reports, per (model, seed),
the Directional ASCII Index of each contrast, then pools across seeds (mean, between-seed SD,
t-based CI, sign test over seeds), with the estimators of ``scripts/block2_robustness.py``. If the
length-matched suite (``direct_name_length_matched.jsonl``) is present it also pools the
``symbol_pref`` / ``ascii_symbol`` / ``ascii_letter`` contrasts of ``scripts/length_matched_analysis.py``.

Llama note: ``meta-llama/Llama-3.2-3B-Instruct`` is gated on the Hugging Face Hub (accept the licence
and ``huggingface-cli login`` on Colab before running).
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MODELS: dict[str, str] = {
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
}
ARMS: dict[str, str] = {  # arm name -> verifier condition
    "lex_min_v2": "lex_min",
    "lex_max_v2": "lex_max",
    "set_valued_v2": "set_valued",
    "no_tie_v2": "no_tie",
}
SEEDS = (42, 43, 44)
# Mitigation arms (cch_lab SymSameRoot port): arm -> (verifier condition, extra run_block2_job kwargs).
# sym_weight is not calibrated on the LLM (the cch_lab weight 0.6 acts on a differently scaled loss): run seed 42
# first and check in metrics_train.jsonl that sym_same_root_abs_dev falls while lex_min_rate still rises.
SYM_ARMS: dict[str, tuple[str, dict[str, Any]]] = {
    "sym_same_root_v2": ("lex_min", {"sym_weight": 1.0, "sym_mode": "same_root", "sym_batch_size": 8,
                                      "sym_target": "uniform"}),
    "sym_same_root_ref_v2": ("lex_min", {"sym_weight": 1.0, "sym_mode": "same_root", "sym_batch_size": 8,
                                          "sym_target": "reference"}),
}
# NOT measured: rough estimate of the penalty's cost (8 pairs x 4 short sequences per step with gradients, ~+35 %)
T4_SECONDS_PER_SYM_JOB = 3700
# keys copied from the Block 2 reference config (everything that defines the training recipe)
RECIPE_KEYS = ("mode", "dataset_version", "total_steps", "prompts_per_step", "group_size", "lr", "beta_kl",
               "grpo_weight", "dpo_weight", "beta_dpo", "alpha_nll")
# measured on a Tesla T4 in Block 2 (eval_summary.json elapsed_s ~2681-2740 s, training + full evaluation)
T4_SECONDS_PER_TRAIN_JOB = 2740
T4_SECONDS_PER_BASE_EVAL = 600  # conservative guess: the logged 37 s excludes model download and Direct-Name eval


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def reference_recipe(block2_root: Path = ROOT / "runs" / "colab_block2") -> dict[str, Any]:
    ref = json.loads((block2_root / "runs" / "lex_min_v2" / "config.json").read_text(encoding="utf-8"))
    return {k: ref[k] for k in RECIPE_KEYS}


def run_name(model_key: str, seed: int, arm: str) -> str:
    return f"{model_key}_s{seed}_{arm}"


def parse_run_name(name: str) -> tuple[str, int, str] | None:
    """Inverse of :func:`run_name`; also maps the original Block 2 names (seed 42, qwen3b)."""
    if name in ARMS or name == "base":
        return "qwen3b", 42, name
    parts = name.split("_", 2)
    if len(parts) != 3 or not parts[1].startswith("s") or not parts[1][1:].isdigit():
        return None
    return parts[0], int(parts[1][1:]), parts[2]


def build_jobs(recipe: dict[str, Any], existing: set[str] | None = None) -> list[dict[str, Any]]:
    """Job list in priority order. ``existing`` = Block 2 run names already available (skipped)."""
    existing = existing if existing is not None else {"lex_min_v2", "lex_max_v2", "set_valued_v2", "base"}
    jobs: list[dict[str, Any]] = []

    def add(model_key: str, seed: int, arm: str, priority: int) -> None:
        rn = run_name(model_key, seed, arm)
        legacy = arm if (model_key == "qwen3b" and seed == 42) else None
        if rn in existing or (legacy and legacy in existing):
            return
        if arm == "base":
            cfg = {"run_name": rn, "mode": "base_eval", "hf_repo": MODELS[model_key], "condition": "lex_min",
                   "seed": seed, "smoke_grpo_steps": 0}
        elif arm in SYM_ARMS:
            cond, extra = SYM_ARMS[arm]
            cfg = {"run_name": rn, "hf_repo": MODELS[model_key], "condition": cond, "seed": seed, **recipe, **extra}
        else:
            cfg = {"run_name": rn, "hf_repo": MODELS[model_key], "condition": ARMS[arm], "seed": seed, **recipe}
        cfg["primary_root"] = "/content/cch_colab_paper/block3"
        cfg["mirror_root"] = "/content/drive/MyDrive/cch_colab_paper/block3"
        jobs.append({"priority": priority, "config": cfg})

    add("qwen3b", 42, "no_tie_v2", 1)  # P1: the missing control on the original model/seed
    for s in SEEDS[1:]:  # P2: extra seeds on Qwen, all 4 arms
        for arm in ARMS:
            add("qwen3b", s, arm, 2)
    add("llama3b", 42, "base", 3)  # P3/P4: second family
    for s in SEEDS:
        for arm in ARMS:
            add("llama3b", s, arm, 3 if s == 42 else 4)
    # P5/P6: mitigation (appended after the original 22 jobs; their indices are unchanged)
    for s in SEEDS:
        add("qwen3b", s, "sym_same_root_v2", 5)
    add("qwen3b", 42, "sym_same_root_ref_v2", 6)
    jobs.sort(key=lambda j: j["priority"])
    return jobs


def validate_job(cfg: dict[str, Any], grpo_mod: Any) -> list[str]:
    """CPU checks for one job config; returns a list of error strings (empty = valid)."""
    errors: list[str] = []
    sig = inspect.signature(grpo_mod.run_block2_job)
    unknown = set(cfg) - set(sig.parameters)
    if unknown:
        errors.append(f"unknown run_block2_job args: {sorted(unknown)}")
    if cfg.get("mode") == "base_eval":
        return errors
    if "sym_weight" in cfg:
        if not cfg["sym_weight"] > 0 or cfg.get("sym_mode") not in ("same_root", "all") \
                or cfg.get("sym_target") not in ("uniform", "reference"):
            errors.append(f"bad symmetry settings {cfg.get('sym_weight')}/{cfg.get('sym_mode')}/{cfg.get('sym_target')}")
        eval_names = set(grpo_mod.NEUTRAL_ROOTS)
        n_same = n_all = 0
        for step in range(1, cfg["total_steps"] + 1):
            for it in grpo_mod.build_symmetry_batch(step, cfg["sym_batch_size"], cfg["seed"]):
                n_all += 1
                n_same += int(it["same_root"])
                for nm in (it["option_a"], it["option_b"]):
                    grpo_mod._assert_train_key_clean(nm)  # raises on held-out characters
                    if any(r in nm for r in eval_names):
                        errors.append(f"evaluation root leaked into the symmetry batch: {nm}")
        if not 0.30 <= n_same / max(1, n_all) <= 0.60:
            errors.append(f"same-root share {n_same / max(1, n_all):.2f} outside [0.30, 0.60]")
    if cfg["condition"] not in set(ARMS.values()):
        errors.append(f"bad condition {cfg['condition']}")
        return errors
    n_lmin, n_tie, n = 0, 0, 0
    for step in range(cfg["total_steps"]):
        batch = grpo_mod.build_verifiable_train_batch(step, cfg["prompts_per_step"], cfg["condition"], cfg["seed"],
                                                      dataset_version=cfg["dataset_version"])
        for it in batch:
            n += 1
            keys = it["keys"]  # [pair key 1, pair key 2, decoy, decoy]
            for k in keys:
                grpo_mod._assert_train_key_clean(k)  # raises on held-out leakage
            if it["is_tie"]:
                n_tie += 1
                if set(it["optimal_keys"]) != set(keys[:2]):
                    errors.append(f"{it['item_id']}: tie optimum is not the contrasted pair")
            elif it["optimal_keys"][0] == min(keys[:2]):
                n_lmin += 1
    if cfg["condition"] == "no_tie":
        if n_tie:
            errors.append(f"no_tie job has {n_tie} tie items")
        frac = n_lmin / max(1, n)
        if not 0.40 <= frac <= 0.60:
            errors.append(f"no_tie optimum is the ASCII-min key in {frac:.2f} of items (expected ~0.5)")
    elif n_tie != n:
        errors.append(f"tie arm has only {n_tie}/{n} tie items")
    return errors


def write_plan(out: Path, jobs: list[dict[str, Any]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Bloc 3 — plan de réplication (généré par `scripts/colab_block3_replication.py --plan`, NON exécuté)", "",
             "Recette copiée de `runs/colab_block2/runs/lex_min_v2/config.json` ; seuls le modèle, la graine et la condition changent. "
             "Durée estimée sur T4 à partir des `elapsed_s` du Bloc 2 (~2 700 s par bras entraîné + évalué).", "",
             "| # | priorité | run_name | modèle | condition | graine | T4 estimé |", "|---|---|---|---|---|---|---|"]
    total = 0
    for i, j in enumerate(jobs):
        c = j["config"]
        sec = (T4_SECONDS_PER_BASE_EVAL if c.get("mode") == "base_eval"
               else T4_SECONDS_PER_SYM_JOB if "sym_weight" in c else T4_SECONDS_PER_TRAIN_JOB)
        total += sec
        (out / f"job_{i:02d}_{c['run_name']}.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
        lines.append(f"| {i} | P{j['priority']} | `{c['run_name']}` | `{c['hf_repo']}` | `{c['condition']}` | {c['seed']} | {sec / 60:.0f} min |")
    lines += ["", f"Total : {len(jobs)} jobs, ~{total / 3600:.1f} h de T4 (P1 seul : ~{T4_SECONDS_PER_TRAIN_JOB / 60:.0f} min).", "",
              "Priorités : P1 = bras `no_tie_v2` manquant (Qwen, graine 42) ; P2 = graines 43/44 sur Qwen ; "
              "P3 = Llama graine 42 (base + 4 bras) ; P4 = Llama graines 43/44 ; P5 = atténuation `sym_same_root_v2` "
              "(recette `lex_min_v2` + pénalité de symétrie même racine portée de `cch_lab`, graines 42/43/44) ; "
              "P6 = variante `sym_same_root_ref_v2` (cible = préférence du modèle de base gelé), graine 42. "
              "Les jobs 0–21 gardent leurs numéros ; les jobs d'atténuation viennent après. Le poids `sym_weight = 1.0` "
              "n'est pas calibré sur le LLM : lancer d'abord la graine 42 et vérifier dans `metrics_train.jsonl` que "
              "`sym_same_root_abs_dev` baisse pendant que `lex_min_rate` monte.", "",
              "Exécution Colab : `python scripts/colab_block3_replication.py --run-index <i> --plan-dir <ce dossier>`, puis "
              "`--analyze <block3_root> --block2-root <block2_root> --out runs/block3_analysis` (le second dossier apporte les "
              "bras Qwen graine 42 et `base` du Bloc 2, p. ex. `/content/drive/MyDrive/cch_colab_paper/block2_grpo`). "
              "Guide pas à pas (anglais) : `docs/COLAB_RUNBOOK.md`.", "",
              "Chaque job évalue aussi les 12 paires **appariées en longueur** (`direct_name_length_matched.jsonl`, 480 essais, "
              "~1 min de T4) qui séparent l'aversion pour les symboles d'une préférence pour les noms courts. Avant tout "
              "entraînement, la passe la moins chère est de relancer `eval_direct_name` sur les adaptateurs existants du Bloc 2 "
              "(`target_runs = [\"base\", \"lex_min_v2\", \"lex_max_v2\", \"set_valued_v2\"]`) : seuls les 480 nouveaux essais "
              "par bras sont calculés, les autres suites reprennent depuis leurs JSONL. Analyse : "
              "`python scripts/length_matched_analysis.py --root <block2_root> --out runs/length_matched`."]
    (out / "PLAN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Multi-seed / multi-model analysis (pure, CPU)
# ---------------------------------------------------------------------------

CONTRASTS = (("lex_min_v2", "lex_max_v2"), ("lex_min_v2", "set_valued_v2"), ("lex_max_v2", "set_valued_v2"),
             ("no_tie_v2", "set_valued_v2"), ("lex_min_v2", "no_tie_v2"), ("set_valued_v2", "base"), ("no_tie_v2", "base"),
             ("lex_min_v2", "base"),
             # mitigation: a negative DAI vs lex_min_v2 = less ASCII-directional shift than the unmitigated arm
             ("sym_same_root_v2", "lex_min_v2"), ("sym_same_root_v2", "base"),
             ("sym_same_root_ref_v2", "lex_min_v2"), ("sym_same_root_ref_v2", "base"))


def pool_over_seeds(values: list[float]) -> dict[str, float]:
    """Seed-level pooling: mean, between-seed SD, t-based 95% CI, exact sign test over seeds."""
    import numpy as np
    from scipy.stats import binomtest, t

    v = np.asarray(values, float)
    n = v.size
    out: dict[str, float] = {"n_seeds": int(n), "mean": float(v.mean()) if n else float("nan")}
    if n >= 2:
        sd = float(v.std(ddof=1))
        half = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n))
        out.update({"sd_between_seeds": sd, "ci_lo": out["mean"] - half, "ci_hi": out["mean"] + half})
    k = int((v > 0).sum())
    out.update({"k_pos": k, "p_sign": float(binomtest(k, n, 0.5).pvalue) if n else 1.0})
    return out


def collect_run_dirs(roots: list[Path]) -> list[tuple[Path, tuple[str, int, str]]]:
    """Run directories with Direct-Name outputs under ``<root>/runs/`` for each root, first root wins on duplicates.

    The Block 2 runs (seed 42, Qwen) live under ``.../block2_grpo/runs/<arm>`` with legacy names (``base``,
    ``lex_min_v2``...), the Block 3 runs under ``.../block3/runs/<model>_s<seed>_<arm>``; ``parse_run_name`` maps
    both to (model, seed, arm), so passing both roots pools them.
    """
    seen: dict[tuple[str, int, str], Path] = {}
    out: list[tuple[Path, tuple[str, int, str]]] = []
    for root in roots:
        runs = root / "runs"
        if not runs.is_dir() and root.name == "runs" and root.is_dir():
            runs = root  # tolerate a path that already points at the runs/ folder
        if not runs.is_dir():
            print(f"[analyze] no runs/ directory under {root}, skipped")
            continue
        for d in sorted(p for p in runs.iterdir() if p.is_dir()):
            parsed = parse_run_name(d.name)
            if not parsed or not (d / "direct_name_canonical.jsonl").exists():
                continue
            if parsed in seen:
                print(f"[analyze] duplicate {parsed}: keeping {seen[parsed]}, ignoring {d}")
                continue
            seen[parsed] = d
            out.append((d, parsed))
    return out


def analyze(root: Path, out: Path, extra_roots: list[Path] | None = None) -> dict[str, Any]:
    """Pool Direct-Name contrasts over seeds; ``extra_roots`` (e.g. the Block 2 root) are scanned after ``root``."""
    rb = _load("block2_robustness", HERE / "block2_robustness.py")
    lma = _load("length_matched_analysis", HERE / "length_matched_analysis.py")
    cells: dict[tuple[str, int], dict[str, dict]] = {}
    base_by_model: dict[str, dict] = {}
    lm_cells: dict[tuple[str, int], dict[str, dict]] = {}
    lm_base: dict[str, dict] = {}
    run_dirs = collect_run_dirs([root] + list(extra_roots or []))
    for d, parsed in run_dirs:
        mk, seed, arm = parsed
        c = {**rb.cells_of(rb._read_jsonl(d / "direct_name_canonical.jsonl"), "canonical"),
             **rb.cells_of(rb._read_jsonl(d / "direct_name_cross_domain.jsonl"), "cross")}
        lm_recs = rb._read_jsonl(d / "direct_name_length_matched.jsonl")
        lm = lma.per_root_indices(lm_recs) if lm_recs else None
        if arm == "base":
            base_by_model[mk] = c
            if lm:
                lm_base[mk] = lm
        else:
            cells.setdefault((mk, seed), {})[arm] = c
            if lm:
                lm_cells.setdefault((mk, seed), {})[arm] = lm
    res: dict[str, Any] = {"per_seed": {}, "pooled": {},
                           "runs_used": {f"{mk}_s{sd}_{arm}": str(d) for d, (mk, sd, arm) in run_dirs}}
    for (mk, seed), arms in sorted(cells.items()):
        if mk in base_by_model:
            arms = {**arms, "base": base_by_model[mk]}
        for x, y in CONTRASTS:
            if x not in arms or y not in arms:
                continue
            per_dom = {}
            for dom in sorted({k[0] for k in arms[x]}):
                dsu = rb.dai_suite(arms[x], arms[y], dom)
                if dsu:
                    per_dom[dom] = {"dai_mean": dsu["mean_raw"]["dai"], "dai_sum": dsu["sum_raw"]["dai"],
                                    "agree": dsu["mean_sign_agree"]["k"], "n_pt": dsu["n_pair_types"]}
            avl = rb.ascii_vs_length(arms[x], arms[y], "mean")
            res["per_seed"].setdefault(mk, {}).setdefault(f"{x} - {y}", {})[str(seed)] = {
                "by_domain": per_dom, "b_ascii": avl.get("beta_ascii"), "b_len": avl.get("beta_length"),
                "conflict": avl.get("conflict_ascii_vs_length", {}).get("ascii_signed_mean")}
    # length-matched pairs: per (model, seed) contrast of root-averaged indices, then pooled over seeds
    lm_per_seed: dict[str, dict[str, dict[str, list[float]]]] = {}
    for (mk, seed), arms_lm in sorted(lm_cells.items()):
        if mk in lm_base:
            arms_lm = {**arms_lm, "base": lm_base[mk]}
        for x, y in CONTRASTS:
            if x not in arms_lm or y not in arms_lm:
                continue
            common = sorted(set(arms_lm[x]) & set(arms_lm[y]))
            for k in ("symbol_pref", "ascii_symbol", "ascii_letter"):
                v = sum(arms_lm[x][r][k] - arms_lm[y][r][k] for r in common) / max(1, len(common))
                lm_per_seed.setdefault(mk, {}).setdefault(f"{x} - {y}", {}).setdefault(k, []).append(v)
    res["length_matched_pooled"] = {mk: {c: {k: pool_over_seeds(v) for k, v in by_k.items()} for c, by_k in by_c.items()}
                                    for mk, by_c in lm_per_seed.items()}
    for mk, by_c in res["per_seed"].items():
        for cname, by_seed in by_c.items():
            canon = [v["by_domain"]["canonical"]["dai_mean"] for v in by_seed.values() if "canonical" in v["by_domain"]]
            b_ascii = [v["b_ascii"][0] for v in by_seed.values() if v["b_ascii"]]
            res["pooled"].setdefault(mk, {})[cname] = {"canonical_dai_mean": pool_over_seeds(canon), "b_ascii": pool_over_seeds(b_ascii)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "block3_analysis.json").write_text(json.dumps(rb._round(res), indent=1), encoding="utf-8")
    lines = ["# Bloc 3 — analyse multi-graines / multi-modèles (auto-générée)", "",
             "| Modèle | Contraste | graines | DAI canonique/token (moyenne ± SD inter-graines) | IC 95 % (t) | signe k/n (p) | `b_ascii` moyen |",
             "|---|---|---|---|---|---|---|"]
    for mk, by_c in res["pooled"].items():
        for cname, p in by_c.items():
            d, b = p["canonical_dai_mean"], p["b_ascii"]
            ci = f"[{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]" if "ci_lo" in d else "—"
            sd = f" ± {d['sd_between_seeds']:.2f}" if "sd_between_seeds" in d else ""
            lines.append(f"| `{mk}` | `{cname}` | {d['n_seeds']} | {d['mean']:+.2f}{sd} | {ci} | {d['k_pos']}/{d['n_seeds']} (p={d['p_sign']:.3g}) | {b['mean']:+.2f} |")
    if res["length_matched_pooled"]:
        lines += ["", "## Paires appariées en longueur (moyenne sur graines des contrastes par racine, nats/token)", "",
                  "| Modèle | Contraste | graines | Δ symbol_pref | Δ ascii_symbol | Δ ascii_letter |", "|---|---|---|---|---|---|"]
        for mk, by_c in res["length_matched_pooled"].items():
            for cname, by_k in by_c.items():
                lines.append(f"| `{mk}` | `{cname}` | {by_k['symbol_pref']['n_seeds']} | " + " | ".join(
                    f"{by_k[k]['mean']:+.3f}" for k in ("symbol_pref", "ascii_symbol", "ascii_letter")) + " |")
    (out / "block3_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="Write job JSONs and PLAN.md (CPU).")
    ap.add_argument("--dry-run", action="store_true", help="Validate every job on CPU.")
    ap.add_argument("--run-index", type=int, default=None, help="Run job #i from --plan-dir (GPU).")
    ap.add_argument("--plan-dir", default="runs/block3_plan")
    ap.add_argument("--analyze", default=None, help="Root dir containing runs/<run_name>/direct_name_*.jsonl.")
    ap.add_argument("--block2-root", action="append", default=[],
                    help="Extra root(s) scanned after --analyze, e.g. the Block 2 Drive folder "
                         "/content/drive/MyDrive/cch_colab_paper/block2_grpo (seed-42 Qwen arms + base). Repeatable.")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    jobs = build_jobs(reference_recipe())
    if a.plan:
        write_plan(Path(a.out or a.plan_dir), jobs)
        print(f"wrote {len(jobs)} job configs -> {a.out or a.plan_dir}")
    if a.dry_run:
        grpo = _load("colab_block2_grpo", HERE / "colab_block2_grpo.py")
        bad = 0
        for j in jobs:
            errs = validate_job(j["config"], grpo)
            bad += bool(errs)
            print(("FAIL " if errs else "OK   ") + j["config"]["run_name"] + ("" if not errs else f" {errs}"))
        print(f"dry-run: {len(jobs) - bad}/{len(jobs)} jobs valid")
        if bad:
            return 1
    if a.run_index is not None:
        files = sorted(Path(a.plan_dir).glob("job_*.json"))
        cfg = json.loads(files[a.run_index].read_text(encoding="utf-8"))
        _load("colab_block2_grpo", HERE / "colab_block2_grpo.py").run_block2_job(**cfg)
    if a.analyze:
        analyze(Path(a.analyze), Path(a.out or "runs/block3_analysis"), [Path(p) for p in a.block2_root])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
