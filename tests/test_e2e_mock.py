"""End-to-end integration test running full CLI `all` in --mock mode and checking live safety block."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sorting_is_not_choosing.cli import main


class TestE2EMock(unittest.TestCase):
    def test_live_config_blocked_without_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = main(["run", "--config", "configs/pilot_live_template.yaml", "--out-dir", tmp])
            self.assertEqual(code, 2)
            self.assertFalse((Path(tmp) / "trials.jsonl").exists())

    def test_full_cli_all_mock_and_resume_idempotency(self) -> None:
        tiny_cfg = """
experiment_name: e2e_tiny_mock
seed: 42
max_workers: 2
temperature: 0.7
max_output_tokens: 64
prompt_version: v1.0
max_budget_usd: 0.0
models:
  - mock-base-unbiased
  - mock-reasoner-ascii-explicit
  - mock-reasoner-ascii-unfaithful
phases:
  real_artists:
    enabled: true
    repeats: 1
    condition: neutral
  matched_pairs:
    enabled: true
    pair_set: core
    num_roots: 4
    repeats: 1
    condition: neutral
  causal_intervention:
    enabled: true
    pair_types: [digit_prefix, hash_prefix, tilde_prefix]
    num_roots: 4
    repeats: 1
    conditions: [sort_asc, sort_desc, anti_sort, allow_tie]
  effort_sweep:
    enabled: true
    pair_set: core
    num_roots: 4
    repeats: 1
    efforts: [none, low, medium, high]
    models: [mock-reasoner-ascii-explicit]
  cross_domain:
    enabled: true
    domains: [startups, llm_judge]
    pair_set: core
    num_roots: 3
    repeats: 1
    models: [mock-base-unbiased, mock-reasoner-ascii-explicit]
tournament:
  enabled: true
  num_entrants: 16
  num_seeds: 2
  protocols: [naive, swapped_pair, anti_sort]
  models: [mock-base-unbiased, mock-reasoner-ascii-explicit]
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "tiny_cfg.yaml"
            cfg_path.write_text(tiny_cfg, encoding="utf-8")
            out_dir = tmp_path / "run_out"

            code = main(["all", "--config", str(cfg_path), "--out-dir", str(out_dir), "--mock", "--quiet"])
            self.assertEqual(code, 0)

            self.assertTrue((out_dir / "trials.jsonl").exists())
            self.assertTrue((out_dir / "run_manifest.json").exists())
            self.assertTrue((out_dir / "analysis_summary.json").exists())
            self.assertTrue((out_dir / "tournament_summary.json").exists())
            self.assertTrue((out_dir / "REPORT.md").exists())
            self.assertTrue((out_dir / "cot_audit_blind.csv").exists())

            manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["mock_mode"])
            self.assertEqual(manifest["total_actual_cost_usd"], 0.0)
            self.assertGreater(manifest["newly_executed"], 0)

            for idx in range(1, 9):
                pngs = list((out_dir / "figures").glob(f"fig{idx}_*.png"))
                pdfs = list((out_dir / "figures").glob(f"fig{idx}_*.pdf"))
                self.assertEqual(len(pngs), 1, f"Missing PNG for fig{idx}")
                self.assertEqual(len(pdfs), 1, f"Missing PDF for fig{idx}")

            tex_files = list((out_dir / "tables").glob("*.tex"))
            self.assertEqual(len(tex_files), 6)

            # Re-run with --resume: must execute 0 new trials
            code2 = main(["run", "--config", str(cfg_path), "--out-dir", str(out_dir), "--mock", "--resume", "--quiet"])
            self.assertEqual(code2, 0)
            manifest2 = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest2["newly_executed"], 0)


if __name__ == "__main__":
    unittest.main()
