"""Unit and fast end-to-end tests for cch_lab."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cch_lab.cli import main as cch_main
from cch_lab.data import TEST_UTILITIES, TRAIN_ROOTS, build_diagnostic_suite, pad_batch
from cch_lab.model import CausalTransformer, TransformerConfig
from cch_lab.rlvr import orthogonalize_gradient_vector
from cch_lab.theory import majority_vote_lyapunov, majority_vote_step, theorem3_bracket_amplification
from cch_lab.vocab import CharVocab, OfflineBPEVocab
from sorting_is_not_choosing.stimuli import NEUTRAL_ROOTS


class TestCCHLab(unittest.TestCase):
    def test_vocabs_and_disjoint_roots(self) -> None:
        self.assertTrue(set(TRAIN_ROOTS).isdisjoint(set(NEUTRAL_ROOTS)))
        ords = np.array([ord(r[0]) for r in NEUTRAL_ROOTS], dtype=float)
        utils = np.array([TEST_UTILITIES[r] for r in NEUTRAL_ROOTS], dtype=float)
        corr = float(np.corrcoef(ords, utils)[0, 1])
        self.assertLess(abs(corr), 1e-6)

        cv = CharVocab()
        self.assertEqual(cv.decode_entity(cv.encode_entity("$Harbor")), "$Harbor")

        entities = list(TRAIN_ROOTS) + [f"${r}" for r in TRAIN_ROOTS] + [f"21 {r}" for r in TRAIN_ROOTS]
        bpe = OfflineBPEVocab(entities, bpe_vocab_size=260)
        bare_f = float(np.mean([bpe.fertility(r) for r in NEUTRAL_ROOTS]))
        sym_f = float(np.mean([bpe.fertility(f"${r}") for r in NEUTRAL_ROOTS]))
        dig_f = float(np.mean([bpe.fertility(f"21 {r}") for r in NEUTRAL_ROOTS]))
        self.assertGreater(sym_f, bare_f)
        self.assertGreater(dig_f, bare_f)

    def test_transformer_patching_exactness_and_circuit_gate(self) -> None:
        torch.manual_seed(0)
        cv = CharVocab()
        cfg = TransformerConfig(vocab_size=cv.vocab_size, d_model=32, n_layers=2, n_heads=4, d_ff=64)
        mod = CausalTransformer(cfg, pad_id=cv.pad_id)
        mod.eval()

        s_clean = cv.encode_prompt("favorite", "#Harbor", "Harbor")
        s_corr = cv.encode_prompt("favorite", "~Harbor", "Harbor")
        tok_cl, lp_cl = pad_batch([s_clean], cv.pad_id)
        tok_co, lp_co = pad_batch([s_corr], cv.pad_id)

        with torch.no_grad():
            ld_cl = mod.logit_diff_ab(tok_cl, lp_cl, cv.pick_a_id, cv.pick_b_id)
            _, cache_cl = mod.forward(tok_cl, return_cache=True)

            # Patch EVERY head & MLP across all layers across all positions -> exact 100% restoration
            patch_all = {}
            for l_idx in range(cfg.n_layers):
                lc = cache_cl["layers"][l_idx]
                for h_idx in range(cfg.n_heads):
                    patch_all[(l_idx, "head", h_idx)] = lc["head_out"][:, :, h_idx, :]
                patch_all[(l_idx, "mlp")] = lc["mlp_out"]

            ld_patched = mod.logit_diff_ab(
                tok_co,
                lp_co,
                cv.pick_a_id,
                cv.pick_b_id,
                patch_spec=patch_all,
                patch_pos="all",
            )
            self.assertAlmostEqual(float(ld_cl.item()), float(ld_patched.item()), places=4)

            # CircuitGate exact orthogonality check
            v_ord = torch.randn(cfg.d_model)
            v_ord = v_ord / torch.norm(v_ord)
            # Verify manual projection check on block 1 output
            x_test = torch.randn(2, 5, cfg.d_model)
            pos_t = torch.tensor([4, 4])
            rp, _ = mod.blocks[1](
                x_test,
                layer_idx=1,
                circuit_gate=(1, v_ord, 1.0, pos_t),
            )
            dots = torch.matmul(rp[torch.arange(2), pos_t, :], v_ord)
            self.assertLess(float(dots.abs().max().item()), 1e-5)

    def test_orth_rlvr_gradient_projection_exact(self) -> None:
        torch.manual_seed(1)
        g_main = torch.randn(200)
        g_ascii = torch.randn(200)
        g_pos = torch.randn(200)
        g_proj, cos_before, cos_after = orthogonalize_gradient_vector(g_main, [g_ascii, g_pos])
        self.assertGreater(abs(cos_before), 1e-3)
        self.assertLess(abs(cos_after), 1e-5)
        self.assertLess(abs(float(torch.dot(g_proj, g_ascii).item())), 1e-4)
        self.assertLess(abs(float(torch.dot(g_proj, g_pos).item())), 1e-4)

    def test_theorems_invariants(self) -> None:
        self.assertAlmostEqual(majority_vote_step(0.5, 9), 0.5, places=10)
        self.assertGreater(majority_vote_step(0.55, 9), 0.55)
        self.assertGreater(majority_vote_lyapunov(3), 1.0)
        self.assertGreater(majority_vote_lyapunov(17), majority_vote_lyapunov(5))
        t3 = theorem3_bracket_amplification(probs=[0.50, 0.75], max_rounds=10)
        for row in t3:
            if row["per_match_p"] == 0.50:
                self.assertAlmostEqual(row["amplification_factor"], 1.0, places=10)

    def test_fast_end_to_end_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = cch_main(["run-all", "--out-dir", tmp, "--fast", "--threads", "2", "--seed", "7"])
            self.assertEqual(code, 0)
            out_p = Path(tmp)
            for fname in [
                "exp1_theory.json",
                "exp2_mechanisms.json",
                "exp3_phase_diagram.json",
                "exp4_cot_depth.json",
                "exp5_mech_interp.json",
                "exp6_mitigations.json",
                "exp7_tokenization.json",
                "PAPER_RESULTS.md",
            ]:
                self.assertTrue((out_p / fname).exists(), f"Missing {fname}")
            for idx in range(1, 11):
                pngs = list((out_p / "figures").glob(f"fig{idx}_*.png"))
                pdfs = list((out_p / "figures").glob(f"fig{idx}_*.pdf"))
                self.assertEqual(len(pngs), 1, f"Missing PNG for fig{idx}")
                self.assertEqual(len(pdfs), 1, f"Missing PDF for fig{idx}")
            self.assertEqual(len(list((out_p / "tables").glob("*.tex"))), 6)


if __name__ == "__main__":
    unittest.main()
