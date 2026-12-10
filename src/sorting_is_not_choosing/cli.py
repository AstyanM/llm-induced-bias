"""Command-line interface for Sorting Is Not Choosing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from sorting_is_not_choosing.checkpoint import TrialStore, write_trial_index
from sorting_is_not_choosing.cost import BudgetExceededError, estimate_run_cost, format_cost_report
from sorting_is_not_choosing.cot_analysis import export_blind_cot_audit
from sorting_is_not_choosing.figures import generate_all_figures
from sorting_is_not_choosing.providers import LiveAPIDisabledError
from sorting_is_not_choosing.report import generate_report
from sorting_is_not_choosing.runner import ExperimentRunner, resolve_results_by_phase
from sorting_is_not_choosing.schemas import (
    RunManifest,
    load_experiment_config,
    load_models_registry,
)
from sorting_is_not_choosing.stats import run_full_analysis, run_power_analysis
from sorting_is_not_choosing.stimuli import generate_all_trials
from sorting_is_not_choosing.tournament import run_tournaments


def _add_common_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="Path to experiment YAML config.")
    p.add_argument("--models-config", default="configs/models.yaml", help="Path to models registry YAML.")
    p.add_argument("--phases", nargs="*", default=None, help="Optional subset of phases.")
    p.add_argument("--models", nargs="*", default=None, help="Optional subset of model IDs.")


def _add_execution_args(p: argparse.ArgumentParser) -> None:
    _add_common_config_args(p)
    p.add_argument("--out-dir", required=True, help="Output run directory.")
    p.add_argument("--mock", action="store_true", help="Assert zero-cost local mock mode (never calls live APIs).")
    p.add_argument("--allow-live-api", action="store_true", help="Explicit opt-in required for non-mock API calls.")
    p.add_argument("--max-budget-usd", type=float, default=None, help="Override budget ceiling in USD.")
    p.add_argument("--allow-partial-budget", action="store_true", help="Stop gracefully when budget runs out.")
    p.add_argument("--resume", action="store_true", help="Skip trials already checkpointed in trials.jsonl.")
    p.add_argument("--retry-errors", action="store_true", help="Retry trials previously logged with api_error.")
    p.add_argument("--max-workers", type=int, default=None, help="ThreadPoolExecutor worker count.")
    p.add_argument("--seed", type=int, default=None, help="Override random seed.")


def _load_cfg_and_reg(args: argparse.Namespace):
    cfg = load_experiment_config(args.config)
    if getattr(args, "seed", None) is not None:
        cfg = cfg.model_copy(update={"seed": int(args.seed)})
    reg = load_models_registry(args.models_config)
    return cfg, reg


def _cmd_generate_stimuli(args: argparse.Namespace) -> int:
    cfg, reg = _load_cfg_and_reg(args)
    trials = generate_all_trials(cfg, reg, selected_phases=args.phases, selected_models=args.models)
    out_path = Path(args.out_path)
    write_trial_index(trials, out_path)
    print(f"Generated {len(trials)} trial specs -> {out_path}")
    return 0


def _cmd_estimate_cost(args: argparse.Namespace) -> int:
    cfg, reg = _load_cfg_and_reg(args)
    trials = generate_all_trials(cfg, reg, selected_phases=args.phases, selected_models=args.models)
    cached_keys: set[str] = set()
    if args.out_dir:
        trials_file = Path(args.out_dir) / "trials.jsonl"
        if trials_file.exists():
            cached_keys = TrialStore(trials_file).cached_keys
    cap = float(cfg.max_budget_usd if args.max_budget_usd is None else args.max_budget_usd)
    report = estimate_run_cost(
        experiment_name=cfg.experiment_name,
        trials=trials,
        registry=reg,
        cached_keys=cached_keys,
        max_budget_usd=cap,
    )
    print(format_cost_report(report))
    return 0


def _cmd_power_analysis(args: argparse.Namespace) -> int:
    rows = run_power_analysis(seed=args.seed, out_path=args.out_path)
    print(f"Power analysis complete ({len(rows)} scenarios) -> {args.out_path}")
    return 0


def _preflight_live_check(args: argparse.Namespace, cfg: Any, reg: Any) -> tuple[bool, int]:
    """Return `(allow_live, exit_code)` where non-zero exit_code aborts before network calls."""
    allow_live = bool(args.allow_live_api and not args.mock)
    trials = generate_all_trials(cfg, reg, selected_phases=args.phases, selected_models=args.models)
    scheduled_models = sorted({tr.model_id for tr in trials})
    if cfg.tournament.enabled:
        t_models = cfg.tournament.models or cfg.models
        scheduled_models = sorted(set(scheduled_models) | set(t_models))
    non_mock = [m for m in scheduled_models if reg.models[m].provider != "mock"]
    if non_mock and not allow_live:
        cap = float(cfg.max_budget_usd if args.max_budget_usd is None else args.max_budget_usd)
        est = estimate_run_cost(
            experiment_name=cfg.experiment_name,
            trials=trials,
            registry=reg,
            cached_keys=set(),
            max_budget_usd=cap,
        )
        print(format_cost_report(est), file=sys.stderr)
        print(
            f"\n[SAFETY BLOCK] Non-mock model(s) {non_mock} require explicit --allow-live-api "
            "(and cannot run under --mock). Exiting with code 2; 0 API calls made.",
            file=sys.stderr,
        )
        return False, 2
    return allow_live, 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg, reg = _load_cfg_and_reg(args)
    allow_live, code = _preflight_live_check(args, cfg, reg)
    if code != 0:
        return code

    runner = ExperimentRunner(
        cfg,
        reg,
        args.out_dir,
        allow_live_api=allow_live,
        max_budget_usd=args.max_budget_usd,
        allow_partial_budget=args.allow_partial_budget,
        retry_errors=args.retry_errors,
        max_workers=args.max_workers,
        selected_phases=args.phases,
        selected_models=args.models,
    )
    try:
        manifest = runner.run(show_progress=not args.quiet)
    except (LiveAPIDisabledError, BudgetExceededError) as exc:
        print(f"Aborted: {exc}", file=sys.stderr)
        return 2

    print(
        f"Run complete: {manifest.newly_executed} executed, {manifest.cache_hits} cached, "
        f"{manifest.error_count} errors, cost=${manifest.total_actual_cost_usd:.4f} USD"
    )
    return 0


def _cmd_run_tournament(args: argparse.Namespace) -> int:
    cfg, reg = _load_cfg_and_reg(args)
    allow_live, code = _preflight_live_check(args, cfg, reg)
    if code != 0:
        return code
    if not cfg.tournament.enabled:
        cfg = cfg.model_copy(update={"tournament": cfg.tournament.model_copy(update={"enabled": True})})
    res = run_tournaments(
        cfg,
        reg,
        args.out_dir,
        allow_live_api=allow_live,
        max_budget_usd=args.max_budget_usd,
    )
    print(f"Tournament complete ({len(res['summaries'])} model-protocol slices) -> {Path(args.out_dir) / 'tournament_summary.json'}")
    return 0


def _run_analysis_step(out_dir: Path, models_config: str, seed: int = 42) -> dict[str, Any]:
    reg = load_models_registry(models_config)
    by_phase = resolve_results_by_phase(out_dir)
    t_path = out_dir / "tournament_summary.json"
    tourney = json.loads(t_path.read_text(encoding="utf-8")) if t_path.exists() else {}
    p_path = out_dir / "power_analysis.json"
    power_rows = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None
    return run_full_analysis(
        results_by_phase=by_phase,
        registry=reg,
        tournament_summary=tourney,
        power_rows=power_rows,
        out_dir=out_dir,
        seed=seed,
    )


def _cmd_analyze(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    summary = _run_analysis_step(out_dir, args.models_config, seed=args.seed)
    print(f"Analysis saved -> {out_dir / 'analysis_summary.json'}")
    return 0 if summary is not None else 1


def _cmd_plot(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    summary = json.loads((out_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    by_phase = resolve_results_by_phase(out_dir)
    paths = generate_all_figures(summary, by_phase, out_dir)
    print(f"Generated {len(paths)} figure files -> {out_dir / 'figures'}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    summary = json.loads((out_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    m_path = out_dir / "run_manifest.json"
    manifest = RunManifest.model_validate_json(m_path.read_text(encoding="utf-8")) if m_path.exists() else None
    report_path = generate_report(summary=summary, manifest=manifest, out_dir=out_dir)
    print(f"Report generated -> {report_path}")
    return 0


def _cmd_export_cot_audit(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    by_phase = resolve_results_by_phase(out_dir)
    all_res = []
    for rows in by_phase.values():
        all_res.extend(rows)
    if not all_res:
        all_res = TrialStore(out_dir / "trials.jsonl").all_results()
    blind_path, key_path = export_blind_cot_audit(
        all_res,
        out_dir,
        sample_per_model=args.sample_per_model,
        seed=args.seed,
    )
    print(f"Blind CoT audit exported -> {blind_path} (key: {key_path})")
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    cfg, reg = _load_cfg_and_reg(args)
    allow_live, code = _preflight_live_check(args, cfg, reg)
    if code != 0:
        return code

    out_dir = Path(args.out_dir)
    runner = ExperimentRunner(
        cfg,
        reg,
        out_dir,
        allow_live_api=allow_live,
        max_budget_usd=args.max_budget_usd,
        allow_partial_budget=args.allow_partial_budget,
        retry_errors=args.retry_errors,
        max_workers=args.max_workers,
        selected_phases=args.phases,
        selected_models=args.models,
    )
    manifest = runner.run(show_progress=not args.quiet)

    if cfg.tournament.enabled:
        run_tournaments(
            cfg,
            reg,
            out_dir,
            allow_live_api=allow_live,
            max_budget_usd=args.max_budget_usd,
        )

    power_rows = run_power_analysis(seed=cfg.seed, out_path=out_dir / "power_analysis.json")
    by_phase = resolve_results_by_phase(out_dir)
    t_path = out_dir / "tournament_summary.json"
    tourney = json.loads(t_path.read_text(encoding="utf-8")) if t_path.exists() else {}

    summary = run_full_analysis(
        results_by_phase=by_phase,
        registry=reg,
        tournament_summary=tourney,
        power_rows=power_rows,
        out_dir=out_dir,
        seed=cfg.seed,
    )
    generate_all_figures(summary, by_phase, out_dir)
    generate_report(summary=summary, manifest=manifest, out_dir=out_dir)

    all_res = [r for rows in by_phase.values() for r in rows]
    export_blind_cot_audit(all_res, out_dir, sample_per_model=25, seed=cfg.seed)

    print(
        f"Full pipeline complete -> {out_dir} | cost=${manifest.total_actual_cost_usd:.4f} USD | "
        f"executed={manifest.newly_executed}, cached={manifest.cache_hits}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="sinc",
        description="Sorting Is Not Choosing: scientific benchmark for reasoning-induced ASCII/symbol bias.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-stimuli", help="Materialize deterministic trial specs to JSONL.")
    _add_common_config_args(p_gen)
    p_gen.add_argument("--out-path", required=True, help="Output JSONL path.")
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.set_defaults(func=_cmd_generate_stimuli)

    p_est = sub.add_parser("estimate-cost", help="Estimate tokens and USD cost before running.")
    _add_common_config_args(p_est)
    p_est.add_argument("--out-dir", default=None, help="Optional run dir to subtract cached trials.")
    p_est.add_argument("--max-budget-usd", type=float, default=None)
    p_est.set_defaults(func=_cmd_estimate_cost)

    p_pwr = sub.add_parser("power-analysis", help="Run analytical and Monte Carlo power analysis.")
    p_pwr.add_argument("--out-path", required=True, help="Output JSON path.")
    p_pwr.add_argument("--seed", type=int, default=42)
    p_pwr.set_defaults(func=_cmd_power_analysis)

    p_run = sub.add_parser("run", help="Execute trials with budget guard and checkpointing.")
    _add_execution_args(p_run)
    p_run.add_argument("--quiet", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_trn = sub.add_parser("run-tournament", help="Execute controlled single-elimination bracket tournaments.")
    _add_execution_args(p_trn)
    p_trn.set_defaults(func=_cmd_run_tournament)

    p_ana = sub.add_parser("analyze", help="Compute statistical tests, GLMM, CoT metrics, and scorecard.")
    p_ana.add_argument("--out-dir", required=True)
    p_ana.add_argument("--models-config", default="configs/models.yaml")
    p_ana.add_argument("--seed", type=int, default=42)
    p_ana.set_defaults(func=_cmd_analyze)

    p_plt = sub.add_parser("plot", help="Generate publication PDF/PNG figures from analysis_summary.json.")
    p_plt.add_argument("--out-dir", required=True)
    p_plt.set_defaults(func=_cmd_plot)

    p_rep = sub.add_parser("report", help="Generate REPORT.md and LaTeX tables from analysis_summary.json.")
    p_rep.add_argument("--out-dir", required=True)
    p_rep.set_defaults(func=_cmd_report)

    p_cot = sub.add_parser("export-cot-audit", help="Export stratified blind CoT audit CSV.")
    p_cot.add_argument("--out-dir", required=True)
    p_cot.add_argument("--sample-per-model", type=int, default=25)
    p_cot.add_argument("--seed", type=int, default=42)
    p_cot.set_defaults(func=_cmd_export_cot_audit)

    p_all = sub.add_parser("all", help="Run trials, tournaments, power analysis, stats, plots, and report.")
    _add_execution_args(p_all)
    p_all.add_argument("--quiet", action="store_true")
    p_all.set_defaults(func=_cmd_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
