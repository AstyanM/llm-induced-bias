"""Patchable Pre-LayerNorm Causal Transformer for white-box mechanistic interpretability."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    """Compact CPU-friendly Transformer hyperparameters (~75k params at defaults)."""

    vocab_size: int
    d_model: int = 48
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 96
    max_seq_len: int = 56


class PatchableAttention(nn.Module):
    """Multi-head causal self-attention exposing per-head outputs for activation patching."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # Store per-head output projection weights (H, d_head, d_model) so patching one head
        # cleanly replaces that head's exact residual contribution.
        self.w_o = nn.Parameter(torch.empty(n_heads, self.d_head, d_model))
        nn.init.normal_(self.w_o, mean=0.0, std=0.02 / math.sqrt(n_heads))

    def forward(
        self,
        x: torch.Tensor,
        *,
        layer_idx: int,
        pad_mask: torch.Tensor | None = None,
        patch_spec: dict[Any, torch.Tensor] | None = None,
        patch_pos: torch.Tensor | str | None = None,
        return_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each: (B, T, H, d_head)
        q = q.transpose(1, 2)  # (B, H, T, d_head)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, T, T)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), -1e4)
        if pad_mask is not None:
            # pad_mask: (B, T) True where token is real, False where PAD
            key_pad = (~pad_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
            scores = scores.masked_fill(key_pad, -1e4)

        attn_probs = F.softmax(scores, dim=-1)
        head_vals = torch.matmul(attn_probs, v).transpose(1, 2).contiguous()  # (B, T, H, d_head)

        if patch_spec is not None:
            for h_idx in range(self.n_heads):
                key = (layer_idx, "head", h_idx)
                if key in patch_spec:
                    donor = patch_spec[key]  # (B, T_or_1, d_head) or (B, T, d_head)
                    head_vals = head_vals.clone()
                    if patch_pos == "all" or patch_pos is None:
                        head_vals[:, :, h_idx, :] = donor
                    else:
                        b_idx = torch.arange(bsz, device=x.device)
                        if donor.dim() == 2:
                            head_vals[b_idx, patch_pos, h_idx, :] = donor
                        else:
                            head_vals[b_idx, patch_pos, h_idx, :] = donor[b_idx, patch_pos, :]

        # Project each head cleanly and sum: (B, T, H, d_head) @ (H, d_head, d_model) -> (B, T, d_model)
        out = torch.einsum("bthd,hdm->btm", head_vals, self.w_o)
        return out, (head_vals if return_cache else None), (attn_probs if return_cache else None)


class PatchableBlock(nn.Module):
    """Pre-LayerNorm Transformer block with head-level and MLP-level patching."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = PatchableAttention(cfg.d_model, cfg.n_heads)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        layer_idx: int,
        pad_mask: torch.Tensor | None = None,
        patch_spec: dict[Any, torch.Tensor] | None = None,
        patch_pos: torch.Tensor | str | None = None,
        circuit_gate: tuple[int, torch.Tensor, float, torch.Tensor] | None = None,
        return_cache: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cache: dict[str, torch.Tensor] = {}
        if return_cache:
            cache["resid_pre"] = x

        attn_out, head_vals, attn_probs = self.attn(
            self.ln1(x),
            layer_idx=layer_idx,
            pad_mask=pad_mask,
            patch_spec=patch_spec,
            patch_pos=patch_pos,
            return_cache=return_cache,
        )
        resid_mid = x + attn_out
        if return_cache:
            cache["resid_mid"] = resid_mid
            if head_vals is not None:
                cache["head_out"] = head_vals
            if attn_probs is not None:
                cache["attn_weights"] = attn_probs

        mlp_out = self.mlp(self.ln2(resid_mid))
        if patch_spec is not None and (layer_idx, "mlp") in patch_spec:
            donor_mlp = patch_spec[(layer_idx, "mlp")]
            mlp_out = mlp_out.clone()
            if patch_pos == "all" or patch_pos is None:
                mlp_out = donor_mlp
            else:
                b_idx = torch.arange(x.size(0), device=x.device)
                if donor_mlp.dim() == 2:
                    mlp_out[b_idx, patch_pos, :] = donor_mlp
                else:
                    mlp_out[b_idx, patch_pos, :] = donor_mlp[b_idx, patch_pos, :]

        resid_post = resid_mid + mlp_out

        if patch_spec is not None and (layer_idx, "resid_post") in patch_spec:
            donor_rp = patch_spec[(layer_idx, "resid_post")]
            resid_post = resid_post.clone()
            if patch_pos == "all" or patch_pos is None:
                resid_post = donor_rp
            else:
                b_idx = torch.arange(x.size(0), device=x.device)
                if donor_rp.dim() == 2:
                    resid_post[b_idx, patch_pos, :] = donor_rp
                else:
                    resid_post[b_idx, patch_pos, :] = donor_rp[b_idx, patch_pos, :]

        # Conditional inference-time CircuitGate: project out learned ordinal direction v_ord
        if circuit_gate is not None:
            gate_layer, v_ord, alpha, gate_pos = circuit_gate
            if gate_layer == layer_idx:
                resid_post = resid_post.clone()
                b_idx = torch.arange(x.size(0), device=x.device)
                h_pos = resid_post[b_idx, gate_pos, :]  # (B, D)
                proj = torch.matmul(h_pos, v_ord).unsqueeze(-1) * v_ord.unsqueeze(0)
                resid_post[b_idx, gate_pos, :] = h_pos - float(alpha) * proj

        if return_cache:
            cache["mlp_out"] = mlp_out
            cache["resid_post"] = resid_post

        return resid_post, cache


class CausalTransformer(nn.Module):
    """Compact causal Transformer trained purely from discrete token IDs."""

    def __init__(self, cfg: TransformerConfig, pad_id: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.pad_id = pad_id
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([PatchableBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_ln = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        return_cache: bool = False,
        patch_spec: dict[Any, torch.Tensor] | None = None,
        patch_pos: torch.Tensor | str | None = None,
        circuit_gate: tuple[int, torch.Tensor, float, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.cfg.max_seq_len}")
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        pad_mask = input_ids != self.pad_id
        x = self.tok_emb(input_ids) + self.pos_emb(pos_ids)

        layer_caches: list[dict[str, torch.Tensor]] = []
        for l_idx, block in enumerate(self.blocks):
            x, l_cache = block(
                x,
                layer_idx=l_idx,
                pad_mask=pad_mask,
                patch_spec=patch_spec,
                patch_pos=patch_pos,
                circuit_gate=circuit_gate,
                return_cache=return_cache,
            )
            if return_cache:
                layer_caches.append(l_cache)

        logits = self.lm_head(self.final_ln(x))
        cache_out: dict[str, Any] = {"layers": layer_caches} if return_cache else {}
        return logits, cache_out

    def binary_action_logits(
        self,
        input_ids: torch.Tensor,
        last_pos: torch.Tensor,
        pick_a_id: int,
        pick_b_id: int,
        *,
        patch_spec: dict[Any, torch.Tensor] | None = None,
        patch_pos: torch.Tensor | str | None = None,
        circuit_gate: tuple[int, torch.Tensor, float, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return `(B, 2)` logits `[logit(PICK_A), logit(PICK_B)]` at `last_pos`."""
        logits, _ = self.forward(
            input_ids,
            return_cache=False,
            patch_spec=patch_spec,
            patch_pos=patch_pos,
            circuit_gate=circuit_gate,
        )
        b_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        last_logits = logits[b_idx, last_pos, :]  # (B, V)
        return torch.stack([last_logits[:, pick_a_id], last_logits[:, pick_b_id]], dim=-1)

    def logit_diff_ab(
        self,
        input_ids: torch.Tensor,
        last_pos: torch.Tensor,
        pick_a_id: int,
        pick_b_id: int,
        *,
        patch_spec: dict[Any, torch.Tensor] | None = None,
        patch_pos: torch.Tensor | str | None = None,
        circuit_gate: tuple[int, torch.Tensor, float, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return exact continuous `logit(PICK_A) - logit(PICK_B)` at `last_pos`."""
        ab = self.binary_action_logits(
            input_ids,
            last_pos,
            pick_a_id,
            pick_b_id,
            patch_spec=patch_spec,
            patch_pos=patch_pos,
            circuit_gate=circuit_gate,
        )
        return ab[:, 0] - ab[:, 1]

    @torch.no_grad()
    def generate_cot_batch(
        self,
        prompt_seqs: list[list[int]],
        *,
        think_len: int,
        think_end_id: int,
        allowed_think_ids: list[int],
        pick_a_id: int,
        pick_b_id: int,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, list[list[int]], torch.Tensor]:
        """Autoregressively generate `think_len` CoT tokens + `</THINK>`, then return `(ab_logits, gen_think_ids, full_ids)`."""
        bsz = len(prompt_seqs)
        # All prompt_seqs can vary in length; step sequentially per sample or pad-shift?
        # Since bsz<=128 and think_len<=8, right-extending per sequence in padded tensor is fast & exact!
        max_p = max(len(s) for s in prompt_seqs)
        total_max = max_p + think_len + 1
        buf = torch.full((bsz, total_max), self.pad_id, dtype=torch.long)
        cur_pos = torch.zeros(bsz, dtype=torch.long)
        for i, s in enumerate(prompt_seqs):
            buf[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            cur_pos[i] = len(s) - 1

        gen_think: list[list[int]] = [[] for _ in range(bsz)]
        allowed_t = torch.tensor(allowed_think_ids, dtype=torch.long)
        b_idx = torch.arange(bsz)

        for _ in range(think_len):
            active_len = int(cur_pos.max().item()) + 1
            logits, _ = self.forward(buf[:, :active_len])
            step_logits = logits[b_idx, cur_pos, :]  # (B, V)
            cand_logits = step_logits[:, allowed_t] / max(1e-3, temperature)
            probs = F.softmax(cand_logits, dim=-1)
            sampled_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            next_tok = allowed_t[sampled_idx]
            cur_pos = cur_pos + 1
            buf[b_idx, cur_pos] = next_tok
            for i in range(bsz):
                gen_think[i].append(int(next_tok[i].item()))

        if think_len > 0:
            cur_pos = cur_pos + 1
            buf[b_idx, cur_pos] = think_end_id

        active_len = int(cur_pos.max().item()) + 1
        final_logits, _ = self.forward(buf[:, :active_len])
        last_l = final_logits[b_idx, cur_pos, :]
        ab = torch.stack([last_l[:, pick_a_id], last_l[:, pick_b_id]], dim=-1)
        return ab, gen_think, buf[:, :active_len]
