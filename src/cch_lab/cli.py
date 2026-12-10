"""Command-line interface for cch_lab (Canonical Comparator Hijacking Lab)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cch_lab.experiments import (
    run_all_experiments,
    run_exp1_theory,
    run_exp2_mechanisms,
    run_exp3_phase_diagram,
    run_exp4_cot_depth,
    run_exp5_mech_interp,
    run_exp6_mitigations,
    run_exp7_tokenization,
)
from cch_lab.figures import generate_all_cch_figures
from cch_lab.paper import write_paper_results_and_draft


def _load_available_exps(out_dir: Path) -> dict[str, Any]:
    mapping = {
        "exp1": "exp1_theory.json",
        "exp2": "exp2_mechanisms.json",
        "exp3": "exp3_phase_diagram.json",
        "exp4": "exp4_cot_depth.json",
        "exp5": "exp5_mech_interp.json",
        "exp6": "exp6_mitigations.json",
        "exp7": "exp7_tokenization.json",
    }
    loaded: dict[str, Any] = {}
    for k, fname in mapping.items():
        p = out_dir / fname
        if p.exists():
            loaded[k] = json.loads(p.read_text(encoding="utf-8"))
    return loaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cch-lab",
        description="Canonical Comparator Hijacking Lab: CPU PyTorch mechanistic & training-dynamics research.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--out-dir", default="runs/cch_paper", help="Output directory for JSON, tables, and figures.")
        p.add_argument("--fast", action="store_true", help="Run reduced seed/step budget for smoke testing.")
        p.add_argument("--resume", action="store_true", help="Reuse already-finished exp*.json files.")
        p.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads.")
        p.add_argument("--seed", type=int, default=42, help="Base random seed.")

    for name, help_txt in [
        ("run-all", "Run all 7 experiments, generate 10 figures, LaTeX tables, and PAPER_DRAFT.md."),
        ("exp1", "Run Exp 1: Analytical theorems & Monte Carlo verification."),
        ("exp2", "Run Exp 2: Multi-seed RLVR mechanisms & 15-pair diagnostics."),
        ("exp3", "Run Exp 3: Semantic margin law & 2D phase diagram."),
        ("exp4", "Run Exp 4: CoT scratchpad depth & causal Unfaithful CoT test."),
        ("exp5", "Run Exp 5: White-box mech interp (PCA, probes, patching, logit lens, SVD)."),
        ("exp6", "Run Exp 6: Mitigations (SetValued, OrthRLVR, CircuitGate) & real brackets."),
        ("exp7", "Run Exp 7: Character vs offline Byte-Level BPE tokenization ablation."),
    ]:
        p = sub.add_parser(name, help=help_txt)
        _add_common(p)

    p_plt = sub.add_parser("plot", help="Regenerate figures from saved exp*.json files.")
    p_plt.add_argument("--out-dir", default="runs/cch_paper")

    p_pap = sub.add_parser("paper", help="Regenerate LaTeX tables, PAPER_RESULTS.md, and docs/PAPER_DRAFT.md.")
    p_pap.add_argument("--out-dir", default="runs/cch_paper")
    p_pap.add_argument("--draft-path", default="docs/PAPER_DRAFT.md")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.command == "run-all":
        results = run_all_experiments(
            out_dir,
            fast=args.fast,
            resume=args.resume,
            threads=args.threads,
            seed=args.seed,
        )
        figs = generate_all_cch_figures(results, out_dir)
        res_md, draft_md = write_paper_results_and_draft(
            results,
            out_dir,
            paper_draft_path=None if args.fast else "docs/PAPER_DRAFT.md",
        )
        print(f"cch_lab complete -> {out_dir} | {len(figs)} figure files | {res_md.name} | draft={draft_md}")
        return 0

    import torch

    if hasattr(args, "threads"):
        torch.set_num_threads(max(1, args.threads))

    if args.command == "exp1":
        run_exp1_theory(out_dir, seed=args.seed, resume=args.resume)
    elif args.command == "exp2":
        run_exp2_mechanisms(out_dir, fast=args.fast, resume=args.resume, seed_offset=args.seed)
    elif args.command == "exp3":
        run_exp3_phase_diagram(out_dir, fast=args.fast, resume=args.resume, seed_offset=args.seed)
    elif args.command == "exp4":
        run_exp4_cot_depth(out_dir, fast=args.fast, resume=args.resume, seed_offset=args.seed)
    elif args.command == "exp5":
        run_exp5_mech_interp(out_dir, fast=args.fast, resume=args.resume, seed_offset=args.seed)
    elif args.command == "exp6":
        run_exp6_mitigations(out_dir, fast=args.fast, resume=args.resume, seed_offset=args.seed)
    elif args.command == "exp7":
        run_exp7_tokenization(out_dir, fast=args.fast, resume=args.resume, seed_offset=args.seed)
    elif args.command == "plot":
        loaded = _load_available_exps(out_dir)
        figs = generate_all_cch_figures(loaded, out_dir)
        print(f"Generated {len(figs)} figure files -> {out_dir / 'figures'}")
    elif args.command == "paper":
        loaded = _load_available_exps(out_dir)
        res_md, draft_md = write_paper_results_and_draft(loaded, out_dir, paper_draft_path=args.draft_path)
        print(f"Generated {res_md} and {draft_md}")

    return 0
