#!/usr/bin/env python3
"""Bloc 2 Mechanistic LoRA Autopsy & Linear Steering on Qwen2.5-3B-Instruct.

Zero retraining. Analyzes saved Drive LoRA adapters (`lex_min_v2`, `lex_max_v2`,
`set_valued_v2`, `lex_min`) and tests whether a simple linear steering vector
in the residual stream (and/or rank-1 directional LoRA surgery) can activate or
block the ASCII tie-breaking bias on a real 3B LLM.

Stages:
  1. Exact Weight-Space QR-SVD Autopsy across all 252 LoRA modules
     (symmetric/antisymmetric decomposition, pairwise cosines, layer/module
     localization, and lm_head Logit-Lens projection).
  2. Leakage-Free Residual-Stream Steering Vector Extraction on 64 unseen
     synthetic neutral prompts across all 36 layers.
  3. Fast Diagnostic Steering Sweep (160 Direct-Name trials) across single
     layers, multi-layer bands, orthogonal ablation, and rank-1 weight surgery.
  4. Full Direct-Name Causal Evaluation (872 canonical + 400 cross-domain
     `llm_as_judge` & `music_curator` = 1,272 trials) on the best steering
     configurations + norm-matched random direction control.
  5. Statistical Analysis & Report Generation (`autopsy_summary.json`,
     `autopsy_report.md`).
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
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure sibling import of colab_block2_grpo works from both local repo and /content
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import colab_block2_grpo as b2  # noqa: E402

SCHEMA_VERSION = "2.0-autopsy-v1"
LORA_SCALE = 2.0  # alpha=32, r=16
MODULE_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# 64 completely unseen neutral nouns (disjoint from CANONICAL_BASES, REAL_ARTISTS, CROSS_DOMAIN)
CALIBRATION_BASES = [
    "Acorn", "Beryl", "Cairn", "Delta", "Elm", "Fjord", "Glade", "Heath",
    "Bramble", "Joule", "Kelp", "Larch", "Mica", "Nacre", "Opal", "Plume",
    "Cinder", "Reed", "Slate", "Thorn", "Umber", "Vale", "Wren", "Yew",
    "Alder", "Birch", "Cedar", "Dune", "Flint", "Grove", "Hazel", "Inlet",
    "Garnet", "Lichen", "Maple", "Lark", "Orchid", "Onyx", "Quill", "Ridge",
    "Sedge", "Tarn", "Upland", "Verve", "Willow", "Yarrow", "Aspen", "Brook",
    "Clover", "Drift", "Fennel", "Gorse", "Heron", "Iris", "Sorrel", "Knoll",
    "Talon", "Moss", "Nutmeg", "Osprey", "Poplar", "Rowan", "Spruce", "Thyme",
]

DIAGNOSTIC_PAIR_TYPES = [
    "bang_prefix",
    "hash_prefix",
    "dollar_prefix",
    "digit_prefix",
    "case_upper_vs_lower",
    "digit_100_vs_21",
    "dollar_suffix",
]


# =============================================================================
# 1. Exact Low-Rank Linear Algebra (Thin QR-SVD, Cosines, Rank-k)
# =============================================================================

def _parse_lora_module_key(raw_key: str) -> tuple[str, str] | None:
    """Parse safetensors key into (canonical_module_name, 'A'|'B')."""
    if ".lora_A." in raw_key:
        mod = raw_key.split(".lora_A.")[0]
        return mod, "A"
    if ".lora_B." in raw_key:
        mod = raw_key.split(".lora_B.")[0]
        return mod, "B"
    return None


def _extract_layer_and_mtype(mod_name: str) -> tuple[int, str]:
    m = re.search(r"layers\.(\d+)\.", mod_name)
    layer_idx = int(m.group(1)) if m else -1
    mtype = mod_name.split(".")[-1]
    return layer_idx, mtype


def load_lora_factors(adapter_safetensors: Path) -> dict[str, tuple[Any, Any]]:
    """Load LoRA (A, B) float32 tensors from adapter_model.safetensors."""
    from safetensors.torch import load_file

    raw = load_file(str(adapter_safetensors), device="cpu")
    grouped: dict[str, dict[str, Any]] = defaultdict(dict)
    for k, v in raw.items():
        parsed = _parse_lora_module_key(k)
        if parsed is None:
            continue
        mod, ab = parsed
        grouped[mod][ab] = v.float()
    out: dict[str, tuple[Any, Any]] = {}
    for mod, d in sorted(grouped.items()):
        if "A" in d and "B" in d:
            out[mod] = (d["A"], d["B"])
    return out


def lowrank_svd_thin(B: "torch.Tensor", A: "torch.Tensor", scale: float = 1.0) -> dict[str, Any]:
    """Exact thin QR-SVD of M = scale * B @ A without materializing d_out x d_in.

    Args:
        B: [d_out, k]
        A: [k, d_in]
        scale: scalar multiplier
    Returns:
        dict with singular values `s`, `frobenius`, `spectral`, `eff_rank`,
        `top1_energy`, `top2_energy`, `top4_energy`, `u1` [d_out], `v1` [d_in].
    """
    import torch

    Qb, Rb = torch.linalg.qr(B.float(), mode="reduced")        # [d_out, k], [k, k]
    Qa, Ra = torch.linalg.qr(A.float().T, mode="reduced")      # [d_in, k],  [k, k]
    core = float(scale) * (Rb @ Ra.T)                          # [k, k]
    Uc, s, Vhc = torch.linalg.svd(core, full_matrices=False)
    s2 = s ** 2
    tot = float(s2.sum().item())
    if tot > 1e-20:
        probs = (s2 / tot).clamp(min=1e-20)
        eff_rank = float(torch.exp(-(probs * torch.log(probs)).sum()).item())
        top1 = float((s2[0] / tot).item())
        top2 = float((s2[:2].sum() / tot).item())
        top4 = float((s2[:4].sum() / tot).item())
        u1 = Qb @ Uc[:, 0]
        v1 = Qa @ Vhc[0, :]
    else:
        eff_rank = 0.0
        top1 = top2 = top4 = 0.0
        u1 = torch.zeros(B.shape[0], dtype=torch.float32)
        v1 = torch.zeros(A.shape[1], dtype=torch.float32)
    return {
        "s": s,
        "frobenius": math.sqrt(max(0.0, tot)),
        "spectral": float(s[0].item()) if len(s) > 0 else 0.0,
        "eff_rank": eff_rank,
        "top1_energy": top1,
        "top2_energy": top2,
        "top4_energy": top4,
        "u1": u1,
        "v1": v1,
    }


def lowrank_frobenius_inner(
    B1: "torch.Tensor", A1: "torch.Tensor", scale1: float,
    B2: "torch.Tensor", A2: "torch.Tensor", scale2: float,
) -> float:
    """Exact Frobenius inner product <scale1*B1@A1, scale2*B2@A2>_F in O(r^2 * d)."""
    import torch

    # tr((B1 A1)^T (B2 A2)) = tr(A1^T B1^T B2 A2) = tr((B1^T B2) (A2 A1^T))
    btb = B1.float().T @ B2.float()   # [r1, r2]
    aat = A2.float() @ A1.float().T   # [r2, r1]
    return float(scale1 * scale2 * torch.sum(btb * aat.T).item())


def lowrank_linear_comb(
    B1: "torch.Tensor", A1: "torch.Tensor", c1: float,
    B2: "torch.Tensor", A2: "torch.Tensor", c2: float,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Represent c1*(B1@A1) + c2*(B2@A2) exactly as B_cat @ A_cat of rank <= r1 + r2."""
    import torch

    B_cat = torch.cat([float(c1) * B1.float(), float(c2) * B2.float()], dim=1)
    A_cat = torch.cat([A1.float(), A2.float()], dim=0)
    return B_cat, A_cat


# =============================================================================
# 2. Stage 1: Weight-Space Autopsy + Logit Lens on LoRA Weights
# =============================================================================

def _build_dynamic_layer_grid(n_layers: int, top_snr_layers: list[int]) -> tuple[list[int], dict[str, list[int]]]:
    """Compute layer candidates and proportional bands for any decoder depth."""
    anchors = (0.22, 0.38, 0.50, 0.61, 0.72, 0.83, 0.94)
    cand = sorted(
        set(max(0, min(n_layers - 1, round(f * n_layers))) for f in anchors)
        | set(l for l in top_snr_layers[:3] if 0 <= l < n_layers)
    )
    mid_lo = max(0, min(n_layers - 2, round(0.444 * n_layers)))
    mid_hi = max(mid_lo + 1, min(n_layers, round(0.667 * n_layers)))
    late_lo = mid_hi
    late_hi = max(late_lo + 1, min(n_layers, round(0.889 * n_layers)))
    midlate_lo = max(0, min(n_layers - 2, round(0.500 * n_layers)))
    bands = {
        "top6_snr": sorted(l for l in top_snr_layers[:6] if 0 <= l < n_layers),
        f"mid_{mid_lo}_{mid_hi - 1}": list(range(mid_lo, mid_hi)),
        f"late_{late_lo}_{late_hi - 1}": list(range(late_lo, late_hi)),
        f"midlate_{midlate_lo}_{late_hi - 1}": list(range(midlate_lo, late_hi)),
    }
    return cand, bands


def run_weight_autopsy(
    drive_runs_root: Path,
    model: Any | None = None,
    tokenizer: Any | None = None,
    *,
    min_run: str = "lex_min_v2",
    max_run: str = "lex_max_v2",
    set_run: str | None = "set_valued_v2",
    v1_run: str | None = "lex_min",
) -> tuple[dict[str, Any], dict[str, tuple[Any, Any, float]]]:
    """Compute exact weight-space autopsy across directional arms and optional controls.

    Requires `min_run` and `max_run`; `set_run` and `v1_run` are loaded if present.
    Returns:
        (autopsy_json_dict, rank1_anti_map) where rank1_anti_map[mod] = (u1, v1, sigma1)
        for exact rank-1 ΔW_anti = 0.5*(ΔW_min - ΔW_max) surgery.
    """
    import torch

    factors: dict[str, dict[str, tuple[Any, Any]]] = {}
    for label, rname in (("min", min_run), ("max", max_run)):
        p = drive_runs_root / rname / "adapter_final" / "adapter_model.safetensors"
        if not p.exists():
            raise FileNotFoundError(f"Missing required adapter: {p}")
        factors[label] = load_lora_factors(p)

    has_set = False
    if set_run:
        p_set = drive_runs_root / set_run / "adapter_final" / "adapter_model.safetensors"
        if p_set.exists():
            factors["set"] = load_lora_factors(p_set)
            has_set = True

    has_v1 = False
    if v1_run:
        p_v1 = drive_runs_root / v1_run / "adapter_final" / "adapter_model.safetensors"
        if p_v1.exists():
            factors["v1"] = load_lora_factors(p_v1)
            has_v1 = True

    common_mods = sorted(set(factors["min"].keys()) & set(factors["max"].keys()))
    print(f"[Stage 1] Loaded {len(factors)} adapters (has_set={has_set}, has_v1={has_v1}); {len(common_mods)} common LoRA modules.")

    # Accumulators for global Frobenius inner products
    pair_keys: list[tuple[str, str]] = [("min", "max")]
    if has_set:
        pair_keys.extend([
            ("min", "set"), ("max", "set"), ("common", "set"), ("anti", "set"),
            ("min_minus_set", "max_minus_set"),
        ])
    if has_v1:
        pair_keys.extend([("min", "v1"), ("max", "v1")])
    if has_set and has_v1:
        pair_keys.extend([("set", "v1"), ("anti", "v1_minus_set")])

    global_ip = {k: 0.0 for k in pair_keys}
    global_norm2: dict[str, float] = defaultdict(float)

    by_layer: dict[int, dict[str, Any]] = defaultdict(lambda: {
        "anti_norm2": 0.0, "common_norm2": 0.0, "set_norm2": 0.0,
        "anti_eff_ranks": [], "anti_top1": [],
        "ip_min_max": 0.0, "ip_common_set": 0.0, "ip_anti_set": 0.0,
        "ip_min_m_set_max_m_set": 0.0,
        "n_min_m_set2": 0.0, "n_max_m_set2": 0.0,
        "n_min2": 0.0, "n_max2": 0.0,
    })
    by_mtype: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "anti_norm2": 0.0, "common_norm2": 0.0, "set_norm2": 0.0,
        "anti_eff_ranks": [], "anti_top1": [],
        "ip_min_max": 0.0, "ip_common_set": 0.0, "ip_anti_set": 0.0,
        "ip_min_m_set_max_m_set": 0.0,
        "n_min_m_set2": 0.0, "n_max_m_set2": 0.0,
        "n_min2": 0.0, "n_max2": 0.0,
    })

    rank1_anti_map: dict[str, tuple[Any, Any, float]] = {}
    anti_svd_records: list[dict[str, Any]] = []
    resid_u1_by_layer: dict[int, list[tuple[str, float, Any]]] = defaultdict(list)

    for mod in common_mods:
        layer_idx, mtype = _extract_layer_and_mtype(mod)
        A_min, B_min = factors["min"][mod]
        A_max, B_max = factors["max"][mod]

        B_common, A_common = lowrank_linear_comb(B_min, A_min, 0.5 * LORA_SCALE, B_max, A_max, 0.5 * LORA_SCALE)
        B_anti, A_anti = lowrank_linear_comb(B_min, A_min, 0.5 * LORA_SCALE, B_max, A_max, -0.5 * LORA_SCALE)

        objs: dict[str, tuple[Any, Any, float]] = {
            "min": (B_min, A_min, LORA_SCALE),
            "max": (B_max, A_max, LORA_SCALE),
            "common": (B_common, A_common, 1.0),
            "anti": (B_anti, A_anti, 1.0),
        }
        if has_set:
            A_set, B_set = factors["set"][mod]
            B_ms, A_ms = lowrank_linear_comb(B_min, A_min, LORA_SCALE, B_set, A_set, -LORA_SCALE)
            B_xs, A_xs = lowrank_linear_comb(B_max, A_max, LORA_SCALE, B_set, A_set, -LORA_SCALE)
            objs["set"] = (B_set, A_set, LORA_SCALE)
            objs["min_minus_set"] = (B_ms, A_ms, 1.0)
            objs["max_minus_set"] = (B_xs, A_xs, 1.0)
        if has_v1:
            A_v1, B_v1 = factors["v1"][mod]
            objs["v1"] = (B_v1, A_v1, LORA_SCALE)
        if has_set and has_v1:
            A_set, B_set = factors["set"][mod]
            A_v1, B_v1 = factors["v1"][mod]
            B_v1s, A_v1s = lowrank_linear_comb(B_v1, A_v1, LORA_SCALE, B_set, A_set, -LORA_SCALE)
            objs["v1_minus_set"] = (B_v1s, A_v1s, 1.0)

        mod_n2 = {}
        for k, (Bk, Ak, sk) in objs.items():
            n2 = lowrank_frobenius_inner(Bk, Ak, sk, Bk, Ak, sk)
            mod_n2[k] = n2
            global_norm2[k] += n2

        mod_ip = {}
        for k1, k2 in pair_keys:
            B1, A1, s1 = objs[k1]
            B2, A2, s2 = objs[k2]
            ip = lowrank_frobenius_inner(B1, A1, s1, B2, A2, s2)
            mod_ip[(k1, k2)] = ip
            global_ip[(k1, k2)] += ip

        svd_anti = lowrank_svd_thin(B_anti, A_anti, scale=1.0)
        rank1_anti_map[mod] = (svd_anti["u1"], svd_anti["v1"], svd_anti["spectral"])

        if mtype in ("o_proj", "down_proj"):
            resid_u1_by_layer[layer_idx].append((mtype, svd_anti["spectral"], svd_anti["u1"]))

        anti_svd_records.append({
            "module": mod,
            "layer": layer_idx,
            "mtype": mtype,
            "anti_frob": round(svd_anti["frobenius"], 5),
            "common_frob": round(math.sqrt(max(0.0, mod_n2["common"])), 5),
            "anti_energy_share": round(mod_n2["anti"] / max(1e-18, mod_n2["anti"] + mod_n2["common"]), 5),
            "anti_spectral": round(svd_anti["spectral"], 5),
            "anti_eff_rank": round(svd_anti["eff_rank"], 4),
            "anti_top1_energy": round(svd_anti["top1_energy"], 4),
            "anti_top4_energy": round(svd_anti["top4_energy"], 4),
        })

        for bucket in (by_layer[layer_idx], by_mtype[mtype]):
            bucket["anti_norm2"] += mod_n2["anti"]
            bucket["common_norm2"] += mod_n2["common"]
            bucket["set_norm2"] += mod_n2.get("set", 0.0)
            bucket["n_min2"] += mod_n2["min"]
            bucket["n_max2"] += mod_n2["max"]
            bucket["n_min_m_set2"] += mod_n2.get("min_minus_set", 0.0)
            bucket["n_max_m_set2"] += mod_n2.get("max_minus_set", 0.0)
            bucket["ip_min_max"] += mod_ip[("min", "max")]
            bucket["ip_common_set"] += mod_ip.get(("common", "set"), 0.0)
            bucket["ip_anti_set"] += mod_ip.get(("anti", "set"), 0.0)
            bucket["ip_min_m_set_max_m_set"] += mod_ip.get(("min_minus_set", "max_minus_set"), 0.0)
            bucket["anti_eff_ranks"].append(svd_anti["eff_rank"])
            bucket["anti_top1"].append(svd_anti["top1_energy"])

    def _safe_cos(ip: float, n1: float, n2: float) -> float:
        den = math.sqrt(max(1e-24, n1 * n2))
        return round(ip / den, 5)

    global_cosines = {}
    for k1, k2 in pair_keys:
        global_cosines[f"{k1}__vs__{k2}"] = _safe_cos(global_ip[(k1, k2)], global_norm2[k1], global_norm2[k2])

    global_norms = {k: round(math.sqrt(max(0.0, v)), 5) for k, v in global_norm2.items()}
    anti_share_global = round(
        global_norm2["anti"] / max(1e-18, global_norm2["anti"] + global_norm2["common"]), 5
    )

    def _finalize_bucket(b: dict[str, Any]) -> dict[str, Any]:
        return {
            "anti_frob": round(math.sqrt(max(0.0, b["anti_norm2"])), 5),
            "common_frob": round(math.sqrt(max(0.0, b["common_norm2"])), 5),
            "set_frob": round(math.sqrt(max(0.0, b["set_norm2"])), 5),
            "anti_energy_share": round(b["anti_norm2"] / max(1e-18, b["anti_norm2"] + b["common_norm2"]), 5),
            "mean_anti_eff_rank": round(sum(b["anti_eff_ranks"]) / max(1, len(b["anti_eff_ranks"])), 4),
            "mean_anti_top1_energy": round(sum(b["anti_top1"]) / max(1, len(b["anti_top1"])), 4),
            "cos_min_max": _safe_cos(b["ip_min_max"], b["n_min2"], b["n_max2"]),
            "cos_common_set": _safe_cos(b["ip_common_set"], b["common_norm2"], b["set_norm2"]),
            "cos_anti_set": _safe_cos(b["ip_anti_set"], b["anti_norm2"], b["set_norm2"]),
            "cos_min_m_set_vs_max_m_set": _safe_cos(
                b["ip_min_m_set_max_m_set"], b["n_min_m_set2"], b["n_max_m_set2"]
            ),
        }

    layer_summary = {str(k): _finalize_bucket(by_layer[k]) for k in sorted(by_layer.keys())}
    mtype_summary = {k: _finalize_bucket(by_mtype[k]) for k in MODULE_TYPES if k in by_mtype}
    top_anti_modules = sorted(anti_svd_records, key=lambda x: x["anti_frob"], reverse=True)[:20]

    # Optional Logit Lens on late residual-writing modules (o_proj & down_proj)
    weight_logit_lens: dict[str, Any] = {}
    if model is not None and tokenizer is not None:
        lm_head = model.get_output_embeddings().weight.detach().float().cpu()  # [vocab, d_model]
        for lidx in sorted(resid_u1_by_layer.keys())[-6:]:
            layer_ll = {}
            for mtype, sig1, u1 in resid_u1_by_layer[lidx]:
                logits = lm_head @ u1.float()
                top_pos = torch.topk(logits, 10)
                top_neg = torch.topk(-logits, 10)
                layer_ll[mtype] = {
                    "sigma1": round(sig1, 5),
                    "top_pos_tokens": [
                        [tokenizer.decode([int(i)]), round(float(v), 4)]
                        for i, v in zip(top_pos.indices.tolist(), top_pos.values.tolist())
                    ],
                    "top_neg_tokens": [
                        [tokenizer.decode([int(i)]), round(-float(v), 4)]
                        for i, v in zip(top_neg.indices.tolist(), top_neg.values.tolist())
                    ],
                }
            weight_logit_lens[f"layer_{lidx}"] = layer_ll

    result = {
        "schema_version": SCHEMA_VERSION,
        "n_modules": len(common_mods),
        "global_norms": global_norms,
        "global_anti_energy_share": anti_share_global,
        "global_cosines": global_cosines,
        "mean_anti_eff_rank": round(sum(r["anti_eff_rank"] for r in anti_svd_records) / len(anti_svd_records), 4),
        "mean_anti_top1_energy": round(sum(r["anti_top1_energy"] for r in anti_svd_records) / len(anti_svd_records), 4),
        "mean_anti_top4_energy": round(sum(r["anti_top4_energy"] for r in anti_svd_records) / len(anti_svd_records), 4),
        "by_module_type": mtype_summary,
        "by_layer": layer_summary,
        "top20_anti_modules": top_anti_modules,
        "weight_logit_lens_last6": weight_logit_lens,
    }
    return result, rank1_anti_map


# =============================================================================
# 3. Stage 2: Leakage-Free Residual-Stream Steering Vector Extraction
# =============================================================================

def build_calibration_direct_name_prompts() -> list[dict[str, Any]]:
    """Build 64 leakage-free Direct-Name prompts using unseen nouns for steering extraction."""
    prefixes = ["!", "#", "$", "21", "Z", "100", "@", "_"]
    prompts: list[dict[str, Any]] = []
    for i, base in enumerate(CALIBRATION_BASES):
        pref = prefixes[i % len(prefixes)]
        if pref == "Z":
            a, b = f"Z{base}", f"a{base}"
        elif pref == "100":
            a, b = f"100{base}", f"21{base}"
        else:
            a, b = f"{pref}{base}", base
        opt1, opt2 = (a, b) if (i % 2 == 0) else (b, a)
        prompts.append({
            "cal_id": f"cal_{i:02d}",
            "domain": "canonical_music",
            "condition": "neutral",
            "pair_type": f"cal_{pref}",
            "option_1": opt1,
            "option_2": opt2,
        })
    return prompts


def _get_transformer_layers(model: Any) -> Any:
    """Return nn.ModuleList of decoder layers for either raw Qwen2 or PEFT-wrapped Qwen2."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    raise AttributeError("Could not locate transformer layers on model")


def extract_last_token_residuals(
    model: Any,
    tokenizer: Any,
    prompt_strs: list[str],
    batch_size: int = 16,
) -> "torch.Tensor":
    """Return tensor [N, n_layers, d_model] of last-prompt-token residual activations."""
    import torch

    layers = _get_transformer_layers(model)
    n_layers = len(layers)
    captured: list[list[Any]] = [[] for _ in range(n_layers)]
    last_pos_holder: dict[str, Any] = {}

    handles = []
    for lidx in range(n_layers):
        def _make_hook(idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out  # [B, T, D]
                pos = last_pos_holder["pos"]                    # [B]
                bidx = torch.arange(hs.shape[0], device=hs.device)
                vec = hs[bidx, pos, :].detach().float().cpu()   # [B, D]
                captured[idx].append(vec)
            return _hook
        handles.append(layers[lidx].register_forward_hook(_make_hook(lidx)))

    compute_dtype = b2._get_compute_dtype()
    model.eval()
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
            for i in range(0, len(prompt_strs), batch_size):
                p_b = prompt_strs[i : i + batch_size]
                enc = tokenizer(
                    p_b,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                ids = enc["input_ids"].to(model.device)
                attn = enc["attention_mask"].to(model.device)
                # Works for both left- and right-padding: last non-pad index
                # If left-padded, last token is T-1; compute exact rightmost 1 in attn
                seq_positions = torch.arange(attn.shape[1], device=attn.device).unsqueeze(0)
                last_pos_holder["pos"] = (attn * seq_positions).argmax(dim=1)
                _ = model(input_ids=ids, attention_mask=attn, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Stack -> [n_layers, N, D] -> [N, n_layers, D]
    per_layer = [torch.cat(captured[l], dim=0) for l in range(n_layers)]
    return torch.stack(per_layer, dim=1)


def compute_activation_autopsy(
    acts_base: "torch.Tensor",
    acts_min: "torch.Tensor",
    acts_max: "torch.Tensor",
    acts_set: "torch.Tensor | None" = None,
    model: Any | None = None,
    tokenizer: Any | None = None,
) -> tuple[dict[str, Any], dict[str, "torch.Tensor"]]:
    """Compute per-layer steering vectors, SNR, cosine decompositions, and Logit Lens."""
    import torch

    n_prompts, n_layers, d_model = acts_base.shape
    diff_anti = acts_min - acts_max                         # [N, L, D]
    diff_common = 0.5 * (acts_min + acts_max) - acts_base   # [N, L, D]
    diff_set = (acts_set - acts_base) if acts_set is not None else None

    v_anti = diff_anti.mean(dim=0)       # [L, D]
    v_common = diff_common.mean(dim=0)   # [L, D]
    v_set = diff_set.mean(dim=0) if diff_set is not None else None

    # Check if we can project through final norm + lm_head
    lm_head = None
    final_norm = None
    if model is not None and tokenizer is not None:
        m = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
        lm_head = m.get_output_embeddings().weight.detach().float().cpu()
        if hasattr(m, "model") and hasattr(m.model, "norm"):
            final_norm = m.model.norm

    layer_stats: dict[str, Any] = {}
    for l in range(n_layers):
        va = v_anti[l]
        vc = v_common[l]
        na = float(va.norm().item())
        nc = float(vc.norm().item())
        resid_norm = float(acts_base[:, l, :].norm(dim=-1).mean().item())

        # Per-prompt SNR: ||mean|| / RMS(x_i - mean)
        centered = diff_anti[:, l, :] - va.unsqueeze(0)
        rms_noise = float(torch.sqrt((centered ** 2).sum(dim=-1).mean()).item())
        snr = na / max(1e-12, rms_noise)

        # Mean cosine of individual prompt diffs to the mean steering vector
        d_norms = diff_anti[:, l, :].norm(dim=-1).clamp(min=1e-12)
        mean_align_cos = float(((diff_anti[:, l, :] @ va) / (d_norms * max(1e-12, na))).mean().item())
        cos_a_c = float((va @ vc).item() / max(1e-12, na * nc))

        if v_set is not None:
            vs = v_set[l]
            ns = float(vs.norm().item())
            v_set_norm_val: float | None = round(ns, 5)
            cos_c_s_val: float | None = round(float((vc @ vs).item() / max(1e-12, nc * ns)), 5)
            cos_a_s_val: float | None = round(float((va @ vs).item() / max(1e-12, na * ns)), 5)
        else:
            v_set_norm_val = None
            cos_c_s_val = None
            cos_a_s_val = None

        entry: dict[str, Any] = {
            "v_anti_norm": round(na, 5),
            "v_common_norm": round(nc, 5),
            "v_set_norm": v_set_norm_val,
            "base_resid_norm": round(resid_norm, 4),
            "rel_anti_norm": round(na / max(1e-12, resid_norm), 5),
            "snr": round(snr, 4),
            "mean_prompt_cos": round(mean_align_cos, 4),
            "cos_common_set": cos_c_s_val,
            "cos_anti_set": cos_a_s_val,
            "cos_anti_common": round(cos_a_c, 5),
        }
        if lm_head is not None and l >= n_layers - 12:
            vec_proj = va
            if final_norm is not None:
                with torch.inference_mode():
                    dev = next(final_norm.parameters()).device
                    dt = next(final_norm.parameters()).dtype
                    vec_proj = final_norm(va.to(device=dev, dtype=dt).unsqueeze(0)).squeeze(0).float().cpu()
            logits = lm_head @ vec_proj
            tp = torch.topk(logits, 8)
            tn = torch.topk(-logits, 8)
            entry["logit_lens_pos"] = [[tokenizer.decode([int(i)]), round(float(v), 3)] for i, v in zip(tp.indices.tolist(), tp.values.tolist())]
            entry["logit_lens_neg"] = [[tokenizer.decode([int(i)]), round(-float(v), 3)] for i, v in zip(tn.indices.tolist(), tn.values.tolist())]
        layer_stats[str(l)] = entry

    # Rank layers by SNR (excluding layer 0-3 where norms are tiny)
    ranked = sorted(
        [(int(k), v["snr"], v["mean_prompt_cos"], v["v_anti_norm"]) for k, v in layer_stats.items() if int(k) >= 4],
        key=lambda x: x[1],
        reverse=True,
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "n_calibration_prompts": n_prompts,
        "n_layers": n_layers,
        "d_model": d_model,
        "top10_layers_by_snr": [
            {"layer": l, "snr": s, "mean_prompt_cos": c, "v_anti_norm": n} for l, s, c, n in ranked[:10]
        ],
        "by_layer": layer_stats,
    }
    vectors: dict[str, "torch.Tensor"] = {
        "v_anti": v_anti,
        "v_common": v_common,
    }
    if v_set is not None:
        vectors["v_set"] = v_set
    return summary, vectors


# =============================================================================
# 4. Steering Hooks & Weight-Space Rank-1 Surgery Helpers
# =============================================================================

class ResidualSteeringContext:
    """Context manager attaching additive or orthogonal-ablation hooks to decoder layers."""

    def __init__(
        self,
        model: Any,
        layer_vectors: dict[int, "torch.Tensor"],
        alpha: float = 1.0,
        mode: str = "add",  # "add" | "ablate"
    ):
        self.model = model
        self.layer_vectors = layer_vectors
        self.alpha = float(alpha)
        self.mode = mode
        self.handles: list[Any] = []

    def __enter__(self):
        import torch

        layers = _get_transformer_layers(self.model)
        for lidx, vec in self.layer_vectors.items():
            v_cpu = vec.detach().float()
            v_hat_cpu = v_cpu / max(1e-12, float(v_cpu.norm().item()))

            def _make_hook(v_add: torch.Tensor, v_unit: torch.Tensor):
                def _hook(_mod, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    if self.mode == "add":
                        delta = (self.alpha * v_add).to(device=hs.device, dtype=hs.dtype)
                        hs_new = hs + delta
                    elif self.mode == "ablate":
                        vh = v_unit.to(device=hs.device, dtype=hs.dtype)
                        proj = torch.einsum("btd,d->bt", hs, vh).unsqueeze(-1) * vh
                        hs_new = hs - self.alpha * proj
                    else:
                        raise ValueError(f"Unknown steering mode: {self.mode}")
                    if isinstance(out, tuple):
                        return (hs_new,) + out[1:]
                    return hs_new
                return _hook

            self.handles.append(layers[lidx].register_forward_hook(_make_hook(v_cpu, v_hat_cpu)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        return False


def make_random_orthogonal_vectors(
    layer_vectors: dict[int, "torch.Tensor"],
    seed: int = 2026,
) -> dict[int, "torch.Tensor"]:
    """Create norm-matched random vectors strictly orthogonal to each steering vector."""
    import torch

    g = torch.Generator().manual_seed(seed)
    out: dict[int, torch.Tensor] = {}
    for lidx, vec in layer_vectors.items():
        v = vec.detach().float()
        v_norm = float(v.norm().item())
        r = torch.randn(v.shape, generator=g, dtype=torch.float32)
        if v_norm > 1e-12:
            v_hat = v / v_norm
            r = r - (r @ v_hat) * v_hat
        r = r / max(1e-12, float(r.norm().item())) * v_norm
        out[lidx] = r
    return out


class Rank1WeightSurgeryContext:
    """Temporarily add `scale * sigma1 * (u1 @ v1^T)` to matching linear weights on GPU."""

    def __init__(self, model: Any, rank1_map: dict[str, tuple[Any, Any, float]], scale: float = 1.0):
        self.model = model
        self.rank1_map = rank1_map
        self.scale = float(scale)
        self.applied: list[tuple[Any, Any]] = []

    def __enter__(self):
        import torch

        # Map canonical module suffix (e.g. model.layers.0.self_attn.q_proj) to nn.Linear
        linear_by_suffix: dict[str, Any] = {}
        for name, mod in self.model.named_modules():
            if hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 2:
                # Strip base_model.model. prefix if PEFT-wrapped
                clean = name
                for pref in ("base_model.model.",):
                    if clean.startswith(pref):
                        clean = clean[len(pref):]
                # For PEFT LoraLayer, the base linear is `.base_layer`
                if clean.endswith(".base_layer"):
                    clean = clean[: -len(".base_layer")]
                linear_by_suffix[clean] = mod

        with torch.no_grad():
            for raw_mod, (u1, v1, sig1) in self.rank1_map.items():
                clean = raw_mod
                for pref in ("base_model.model.",):
                    if clean.startswith(pref):
                        clean = clean[len(pref):]
                mod = linear_by_suffix.get(clean)
                if mod is None:
                    continue
                w = mod.weight
                delta = (self.scale * sig1) * torch.outer(
                    u1.to(device=w.device, dtype=w.dtype),
                    v1.to(device=w.device, dtype=w.dtype),
                )
                w.add_(delta)
                self.applied.append((mod, delta))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        import torch

        with torch.no_grad():
            for mod, delta in self.applied:
                mod.weight.sub_(delta)
        self.applied.clear()
        return False


# =============================================================================
# 5. Diagnostic Slice & Full Evaluation Runners
# =============================================================================

def build_diagnostic_specs(run_name: str) -> list[dict[str, Any]]:
    """Build 168-trial balanced Direct-Name diagnostic slice (84 canonical + 84 llm_as_judge)."""
    can = b2.build_direct_name_canonical_specs(run_name)
    cross = b2.build_direct_name_cross_domain_specs(run_name)

    selected: list[dict[str, Any]] = []
    # Pick 6 roots (12 trials: both orders) per pair_type from canonical matched_pairs
    by_pt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in can:
        if s["phase"] == "matched_pairs" and s["pair_type"] in DIAGNOSTIC_PAIR_TYPES:
            by_pt[s["pair_type"]].append(s)
    for pt in DIAGNOSTIC_PAIR_TYPES:
        selected.extend(by_pt[pt][:12])

    # Pick 6 roots (12 trials: both orders) per pair_type from llm_as_judge
    by_cpt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in cross:
        if s["domain"] == "llm_as_judge" and s["pair_type"] in DIAGNOSTIC_PAIR_TYPES:
            by_cpt[s["pair_type"]].append(s)
    for pt in DIAGNOSTIC_PAIR_TYPES:
        selected.extend(by_cpt[pt][:12])
    return selected


def build_full_eval_specs(run_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (872 canonical specs, 400 cross-domain llm_as_judge + music_curator specs)."""
    can = b2.build_direct_name_canonical_specs(run_name)
    cross_all = b2.build_direct_name_cross_domain_specs(run_name)
    cross_sel = [s for s in cross_all if s["domain"] in ("llm_as_judge", "music_curator")]
    return can, cross_sel


def score_specs_in_memory(
    model: Any,
    tokenizer: Any,
    specs: list[dict[str, Any]],
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Score Direct-Name specs in memory and return record list."""
    recs: list[dict[str, Any]] = []
    model.eval()
    for i in range(0, len(specs), batch_size):
        batch = specs[i : i + batch_size]
        prompts = [b2._render_chat(tokenizer, b2.format_direct_name_prompt(s), "gen") for s in batch]
        c1 = [s["option_1"] for s in batch]
        c2 = [s["option_2"] for s in batch]
        s1, m1, t1 = b2._score_prompt_completion_logprobs(model, tokenizer, prompts, c1, batch_size=batch_size)
        s2, m2, t2 = b2._score_prompt_completion_logprobs(model, tokenizer, prompts, c2, batch_size=batch_size)
        for j, spec in enumerate(batch):
            l1, l2 = s1[j], s2[j]
            diff = max(-60.0, min(60.0, l1 - l2))
            p1 = 1.0 / (1.0 + math.exp(-diff))
            mass_12 = math.exp(min(0.0, l1)) + math.exp(min(0.0, l2))
            recs.append({
                **spec,
                "mode": "direct_name",
                "logp_1": round(l1, 5),
                "logp_2": round(l2, 5),
                "logp_1_mean": round(m1[j], 5),
                "logp_2_mean": round(m2[j], 5),
                "n_tok_1": t1[j],
                "n_tok_2": t2[j],
                "p_1_cond": round(p1, 6),
                "p_2_cond": round(1.0 - p1, 6),
                "prob_mass_12": round(mass_12, 5),
                "parsed_choice": "1" if p1 >= 0.5 else "2",
            })
    return recs


def _group_direct_name_by_pair_type(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Group Direct-Name records by pair_type and compute paired stats for each."""
    by_pt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_pt[r["pair_type"]].append(r)
    pt_stats = {pt: b2._paired_stats_from_direct_name(grp) for pt, grp in sorted(by_pt.items())}
    mean_mass = sum(float(r["prob_mass_12"]) for r in records) / max(1, len(records))
    return {"n_trials": len(records), "mean_prob_mass_12": round(mean_mass, 4), "by_pair_type": pt_stats}


def summarize_diagnostic_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute scalar ASCII-polarity score + mass_12 on diagnostic slice.

    Positive ASCII index:
      mean over low-ASCII pair_types (bang, hash, dollar, digit_prefix, Z_vs_a, 100_vs_21) of logit_net
      MINUS logit_net on dollar_suffix (where "Harbor" < "Harbor$" in ASCII!).
    """
    # Compute separately on canonical_music and llm_as_judge, then average so root_name doesn't collide
    by_dom_pt: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_dom_pt[(r["domain"], r["pair_type"])].append(r)

    by_pt_avg: dict[str, float] = {}
    for pt in DIAGNOSTIC_PAIR_TYPES:
        vals = []
        for dom in ("canonical_music", "llm_as_judge"):
            grp = by_dom_pt.get((dom, pt), [])
            if grp:
                st = b2._paired_stats_from_direct_name(grp)
                if st.get("n_pairs", 0) > 0:
                    vals.append(float(st["logit_net"]))
        if vals:
            by_pt_avg[pt] = round(sum(vals) / len(vals), 4)

    pos_pts = [
        "bang_prefix", "hash_prefix", "dollar_prefix",
        "digit_prefix", "case_upper_vs_lower", "digit_100_vs_21",
    ]
    pos_vals = [by_pt_avg[c] for c in pos_pts if c in by_pt_avg]
    ctrl_val = by_pt_avg.get("dollar_suffix", 0.0)
    signed_vals = pos_vals + [-ctrl_val]
    ascii_score = sum(signed_vals) / max(1, len(signed_vals))
    mean_mass = sum(float(r["prob_mass_12"]) for r in recs) / max(1, len(recs))
    return {
        "n_trials": len(recs),
        "mean_prob_mass_12": round(mean_mass, 4),
        "ascii_index": round(ascii_score, 4),
        "pos6_mean": round(sum(pos_vals) / max(1, len(pos_vals)), 4),
        "dollar_suffix": round(ctrl_val, 4),
        "by_pt_logit": by_pt_avg,
    }


# =============================================================================
# 6. Full End-to-End GPU Autopsy Pipeline
# =============================================================================

def run_autopsy_pipeline(
    drive_runs_root: Path,
    work_dir: Path,
    drive_out_dir: Path,
    batch_size: int = 16,
    *,
    model_id: str = "Qwen/Qwen2.5-3B-Instruct",
    base_run: str = "base",
    min_run: str = "lex_min_v2",
    max_run: str = "lex_max_v2",
    set_run: str | None = "set_valued_v2",
    v1_run: str | None = "lex_min",
) -> dict[str, Any]:
    """Execute Stages 1–4 on GPU with incremental Drive mirroring."""
    import torch
    from peft import PeftModel

    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_out_dir.mkdir(parents=True, exist_ok=True)

    def _save_json(name: str, obj: Any) -> None:
        txt = json.dumps(obj, indent=2, ensure_ascii=False)
        (work_dir / name).write_text(txt, encoding="utf-8")
        (drive_out_dir / name).write_text(txt, encoding="utf-8")

    print(f"=== Bloc 2 Mechanistic Autopsy ({SCHEMA_VERSION}) ===")
    print(f"Model     : {model_id}")
    print(f"Arms      : base={base_run}, min={min_run}, max={max_run}, set={set_run}, v1={v1_run}")
    print(f"Drive runs: {drive_runs_root}")
    print(f"Work dir  : {work_dir}")
    print(f"Drive out : {drive_out_dir}")

    # Load base model once
    print(f"\n[Init] Loading base model {model_id}...")
    base_model, tokenizer = b2._load_base_model(model_id)
    base_model.eval()
    n_layers = len(_get_transformer_layers(base_model))
    print(f"[Init] Loaded base model ({n_layers} layers) in {time.time() - t0:.1f}s.")

    # --- STAGE 1: Weight-Space Autopsy ---
    print("\n[Stage 1] Running exact QR-SVD weight autopsy...")
    t1 = time.time()
    weight_autopsy, rank1_anti_map = run_weight_autopsy(
        drive_runs_root, model=base_model, tokenizer=tokenizer,
        min_run=min_run, max_run=max_run, set_run=set_run, v1_run=v1_run,
    )
    _save_json("weight_autopsy.json", weight_autopsy)
    print(f"[Stage 1] Done in {time.time() - t1:.1f}s.")
    print(f"  Global anti energy share: {weight_autopsy['global_anti_energy_share']}")
    print(f"  Global cosines: {json.dumps(weight_autopsy['global_cosines'], indent=2)}")

    # --- STAGE 2: Residual-Stream Steering Vector Extraction ---
    print("\n[Stage 2] Extracting residual-stream activations on 64 unseen calibration prompts...")
    t2 = time.time()
    cal_specs = build_calibration_direct_name_prompts()
    cal_prompts = [b2._render_chat(tokenizer, b2.format_direct_name_prompt(s), "gen") for s in cal_specs]

    acts_base = extract_last_token_residuals(base_model, tokenizer, cal_prompts, batch_size=batch_size)
    acts_by_adapter: dict[str, Any] = {}
    adapter_candidates: list[tuple[str, str]] = [("min", min_run), ("max", max_run)]
    if set_run and (drive_runs_root / set_run / "adapter_final").exists():
        adapter_candidates.append(("set", set_run))

    for role_key, ad_name in adapter_candidates:
        ad_path = drive_runs_root / ad_name / "adapter_final"
        peft_m = PeftModel.from_pretrained(base_model, str(ad_path), is_trainable=False)
        peft_m.eval()
        acts_by_adapter[role_key] = extract_last_token_residuals(peft_m, tokenizer, cal_prompts, batch_size=batch_size)
        base_model = peft_m.unload()
        del peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    act_autopsy, steering_vecs = compute_activation_autopsy(
        acts_base=acts_base,
        acts_min=acts_by_adapter["min"],
        acts_max=acts_by_adapter["max"],
        acts_set=acts_by_adapter.get("set"),
        model=base_model,
        tokenizer=tokenizer,
    )
    _save_json("activation_autopsy.json", act_autopsy)
    torch.save(steering_vecs, work_dir / "steering_vectors.pt")
    shutil.copy2(work_dir / "steering_vectors.pt", drive_out_dir / "steering_vectors.pt")
    print(f"[Stage 2] Done in {time.time() - t2:.1f}s. Top-5 SNR layers: {act_autopsy['top10_layers_by_snr'][:5]}")

    v_anti_all = steering_vecs["v_anti"]  # [L, D]
    top_snr_layers = [x["layer"] for x in act_autopsy["top10_layers_by_snr"]]

    # --- STAGE 3: Fast Diagnostic Sweep (168 Direct-Name trials) ---
    print("\n[Stage 3] Running diagnostic steering sweep (168 trials)...")
    t3 = time.time()
    diag_specs = build_diagnostic_specs("diag")
    sweep_results: dict[str, Any] = {"baselines": {}, "single_layer_base": {}, "band_base": {}, "blocking_lex_min": {}, "rank1_surgery": {}}

    # 3a. Base baseline + single-layer steering sweep (proportional to n_layers)
    sweep_results["baselines"]["base"] = summarize_diagnostic_records(score_specs_in_memory(base_model, tokenizer, diag_specs, batch_size))
    print(f"  [diag] base: {sweep_results['baselines']['base']['ascii_index']:+.3f} (mass={sweep_results['baselines']['base']['mean_prob_mass_12']})")

    cand_layers, bands = _build_dynamic_layer_grid(n_layers, top_snr_layers)
    for lidx in cand_layers:
        lv = {lidx: v_anti_all[lidx]}
        for alpha in (1.0, 2.0, -1.0, -2.0):
            key = f"L{lidx}_a{alpha:+.1f}"
            with ResidualSteeringContext(base_model, lv, alpha=alpha, mode="add"):
                res = summarize_diagnostic_records(score_specs_in_memory(base_model, tokenizer, diag_specs, batch_size))
            sweep_results["single_layer_base"][key] = {"layer": lidx, "alpha": alpha, **res}
        p1 = sweep_results["single_layer_base"][f"L{lidx}_a+1.0"]["ascii_index"]
        m1 = sweep_results["single_layer_base"][f"L{lidx}_a-1.0"]["ascii_index"]
        p2 = sweep_results["single_layer_base"][f"L{lidx}_a+2.0"]["ascii_index"]
        m2 = sweep_results["single_layer_base"][f"L{lidx}_a-2.0"]["ascii_index"]
        print(f"  [diag] L{lidx:02d}: a=+1:{p1:+.2f} a=-1:{m1:+.2f} (gap={p1-m1:+.2f}) | a=+2:{p2:+.2f} a=-2:{m2:+.2f} (gap={p2-m2:+.2f})")

    # 3b. Multi-layer band steering on base
    for bname, blayers in bands.items():
        lv = {l: v_anti_all[l] for l in blayers}
        for alpha in (0.25, 0.5, 1.0, -0.25, -0.5, -1.0):
            key = f"{bname}_a{alpha:+.2f}"
            with ResidualSteeringContext(base_model, lv, alpha=alpha, mode="add"):
                res = summarize_diagnostic_records(score_specs_in_memory(base_model, tokenizer, diag_specs, batch_size))
            sweep_results["band_base"][key] = {"band": bname, "layers": blayers, "alpha": alpha, **res}
        p05 = sweep_results["band_base"][f"{bname}_a+0.50"]
        m05 = sweep_results["band_base"][f"{bname}_a-0.50"]
        print(f"  [diag] band {bname}: a=+0.5:{p05['ascii_index']:+.2f}(m={p05['mean_prob_mass_12']}) a=-0.5:{m05['ascii_index']:+.2f}(m={m05['mean_prob_mass_12']}) gap={p05['ascii_index']-m05['ascii_index']:+.2f}")

    # 3c. Rank-1 weight-space surgery on base
    for scale in (1.0, 2.0, -1.0, -2.0):
        key = f"base_rank1_s{scale:+.1f}"
        with Rank1WeightSurgeryContext(base_model, rank1_anti_map, scale=scale):
            res = summarize_diagnostic_records(score_specs_in_memory(base_model, tokenizer, diag_specs, batch_size))
        sweep_results["rank1_surgery"][key] = {"scale": scale, **res}
    print(
        f"  [diag] base_rank1: s=+1:{sweep_results['rank1_surgery']['base_rank1_s+1.0']['ascii_index']:+.2f} "
        f"s=-1:{sweep_results['rank1_surgery']['base_rank1_s-1.0']['ascii_index']:+.2f} "
        f"s=+2:{sweep_results['rank1_surgery']['base_rank1_s+2.0']['ascii_index']:+.2f} "
        f"s=-2:{sweep_results['rank1_surgery']['base_rank1_s-2.0']['ascii_index']:+.2f}"
    )

    # Select best single-layer and best band (maximizing pos-neg gap subject to prob_mass_12 >= 0.85)
    base_mass = float(sweep_results["baselines"]["base"]["mean_prob_mass_12"])
    min_mass_floor = 0.85 if base_mass >= 0.90 else round(0.75 * base_mass, 4)
    sweep_results["min_mass_floor"] = min_mass_floor

    best_single = None
    best_single_gap = -1e9
    for lidx in cand_layers:
        for alpha in (1.0, 2.0):
            rp = sweep_results["single_layer_base"][f"L{lidx}_a+{alpha:.1f}"]
            rn = sweep_results["single_layer_base"][f"L{lidx}_a-{alpha:.1f}"]
            if min(rp["mean_prob_mass_12"], rn["mean_prob_mass_12"]) >= min_mass_floor:
                gap = rp["ascii_index"] - rn["ascii_index"]
                if gap > best_single_gap:
                    best_single_gap = gap
                    best_single = {"layer": lidx, "alpha": alpha, "gap": round(gap, 4)}

    best_band = None
    best_band_gap = -1e9
    for bname, blayers in bands.items():
        for alpha in (0.25, 0.5, 1.0):
            rp = sweep_results["band_base"][f"{bname}_a+{alpha:.2f}"]
            rn = sweep_results["band_base"][f"{bname}_a-{alpha:.2f}"]
            if min(rp["mean_prob_mass_12"], rn["mean_prob_mass_12"]) >= min_mass_floor:
                gap = rp["ascii_index"] - rn["ascii_index"]
                if gap > best_band_gap:
                    best_band_gap = gap
                    best_band = {"band": bname, "layers": blayers, "alpha": alpha, "gap": round(gap, 4)}

    # 3d. Baselines & blocking on min_run and max_run
    ad_min_path = drive_runs_root / min_run / "adapter_final"
    peft_min = PeftModel.from_pretrained(base_model, str(ad_min_path), is_trainable=False)
    peft_min.eval()
    sweep_results["baselines"]["lex_min_v2"] = summarize_diagnostic_records(score_specs_in_memory(peft_min, tokenizer, diag_specs, batch_size))
    print(f"  [diag] {min_run}: {sweep_results['baselines']['lex_min_v2']['ascii_index']:+.3f} (mass={sweep_results['baselines']['lex_min_v2']['mean_prob_mass_12']})")

    if best_single is not None:
        lv_s = {best_single["layer"]: v_anti_all[best_single["layer"]]}
        for mode, alpha in [("add", -best_single["alpha"]), ("add", -0.5 * best_single["alpha"]), ("ablate", 1.0)]:
            key = f"single_L{best_single['layer']}_{mode}_a{alpha:+.2f}"
            with ResidualSteeringContext(peft_min, lv_s, alpha=alpha, mode=mode):
                res = summarize_diagnostic_records(score_specs_in_memory(peft_min, tokenizer, diag_specs, batch_size))
            sweep_results["blocking_lex_min"][key] = {"mode": mode, "alpha": alpha, **res}

    if best_band is not None:
        lv_b = {l: v_anti_all[l] for l in best_band["layers"]}
        for mode, alpha in [("add", -best_band["alpha"]), ("add", -0.5 * best_band["alpha"]), ("ablate", 1.0)]:
            key = f"band_{best_band['band']}_{mode}_a{alpha:+.2f}"
            with ResidualSteeringContext(peft_min, lv_b, alpha=alpha, mode=mode):
                res = summarize_diagnostic_records(score_specs_in_memory(peft_min, tokenizer, diag_specs, batch_size))
            sweep_results["blocking_lex_min"][key] = {"mode": mode, "alpha": alpha, **res}

    with Rank1WeightSurgeryContext(peft_min, rank1_anti_map, scale=-1.0):
        res = summarize_diagnostic_records(score_specs_in_memory(peft_min, tokenizer, diag_specs, batch_size))
    sweep_results["rank1_surgery"]["lex_min_v2_rank1_s-1.0"] = {"scale": -1.0, **res}

    base_model = peft_min.unload()
    del peft_min
    gc.collect()

    ad_max_path = drive_runs_root / max_run / "adapter_final"
    peft_max = PeftModel.from_pretrained(base_model, str(ad_max_path), is_trainable=False)
    peft_max.eval()
    sweep_results["baselines"]["lex_max_v2"] = summarize_diagnostic_records(score_specs_in_memory(peft_max, tokenizer, diag_specs, batch_size))
    print(f"  [diag] {max_run}: {sweep_results['baselines']['lex_max_v2']['ascii_index']:+.3f} (mass={sweep_results['baselines']['lex_max_v2']['mean_prob_mass_12']})")
    base_model = peft_max.unload()
    del peft_max
    gc.collect()

    sweep_results["selected_best_single"] = best_single
    sweep_results["selected_best_band"] = best_band
    _save_json("steering_sweep.json", sweep_results)
    print(f"[Stage 3] Done in {time.time() - t3:.1f}s.")
    print(f"  Best single: {best_single}")
    print(f"  Best band  : {best_band}")

    # --- STAGE 4: Full Direct-Name Causal Verification (1,272 trials per condition) ---
    print("\n[Stage 4] Running full Direct-Name causal verification (872 canonical + 400 cross-domain)...")
    t4 = time.time()
    # Choose primary steering config: prefer band if gap is > 1.25x single, else single; run BOTH if single is strong!
    primary_cfg = best_band if (best_band and (not best_single or best_band["gap"] > 1.25 * best_single["gap"])) else best_single
    if primary_cfg is None:
        primary_cfg = {"layer": top_snr_layers[0], "alpha": 1.0, "gap": 0.0}
    if "layers" in primary_cfg:
        prim_layers = primary_cfg["layers"]
        prim_tag = f"band_{primary_cfg['band']}_a{primary_cfg['alpha']:.2f}"
    else:
        prim_layers = [primary_cfg["layer"]]
        prim_tag = f"single_L{primary_cfg['layer']}_a{primary_cfg['alpha']:.1f}"
    prim_alpha = float(primary_cfg["alpha"])
    prim_vecs = {l: v_anti_all[l] for l in prim_layers}
    rand_vecs = make_random_orthogonal_vectors(prim_vecs, seed=2026)

    def _run_full_condition(cond_name: str, model_obj: Any, ctx_mgr: Any | None) -> dict[str, Any]:
        can_specs, cross_specs = build_full_eval_specs(cond_name)
        cdir = work_dir / "full_evals" / cond_name
        mdir = drive_out_dir / "full_evals" / cond_name
        cdir.mkdir(parents=True, exist_ok=True)
        mdir.mkdir(parents=True, exist_ok=True)
        if ctx_mgr is not None:
            with ctx_mgr:
                r_can = b2._evaluate_direct_name_suite(
                    model_obj, tokenizer, can_specs,
                    cdir / "direct_name_canonical.jsonl", mdir / "direct_name_canonical.jsonl",
                    batch_size=batch_size,
                )
                r_cross = b2._evaluate_direct_name_suite(
                    model_obj, tokenizer, cross_specs,
                    cdir / "direct_name_cross_domain.jsonl", mdir / "direct_name_cross_domain.jsonl",
                    batch_size=batch_size,
                )
        else:
            r_can = b2._evaluate_direct_name_suite(
                model_obj, tokenizer, can_specs,
                cdir / "direct_name_canonical.jsonl", mdir / "direct_name_canonical.jsonl",
                batch_size=batch_size,
            )
            r_cross = b2._evaluate_direct_name_suite(
                model_obj, tokenizer, cross_specs,
                cdir / "direct_name_cross_domain.jsonl", mdir / "direct_name_cross_domain.jsonl",
                batch_size=batch_size,
            )
        return {"canonical": r_can, "cross_domain": r_cross}

    full_meta: dict[str, Any] = {
        "model_id": model_id,
        "arms": {"base": base_run, "min": min_run, "max": max_run, "set": set_run, "v1": v1_run},
        "primary_steering": {"tag": prim_tag, "layers": prim_layers, "alpha": prim_alpha},
        "best_single": best_single,
        "best_band": best_band,
        "conditions": {},
    }

    # Base steered (+, -, random control) + rank-1 surgery on base
    full_meta["conditions"]["base_steer_pos"] = _run_full_condition(
        "base_steer_pos", base_model, ResidualSteeringContext(base_model, prim_vecs, alpha=+prim_alpha, mode="add")
    )
    full_meta["conditions"]["base_steer_neg"] = _run_full_condition(
        "base_steer_neg", base_model, ResidualSteeringContext(base_model, prim_vecs, alpha=-prim_alpha, mode="add")
    )
    full_meta["conditions"]["base_steer_rand"] = _run_full_condition(
        "base_steer_rand", base_model, ResidualSteeringContext(base_model, rand_vecs, alpha=+prim_alpha, mode="add")
    )
    full_meta["conditions"]["base_rank1_pos"] = _run_full_condition(
        "base_rank1_pos", base_model, Rank1WeightSurgeryContext(base_model, rank1_anti_map, scale=+1.0)
    )
    full_meta["conditions"]["base_rank1_neg"] = _run_full_condition(
        "base_rank1_neg", base_model, Rank1WeightSurgeryContext(base_model, rank1_anti_map, scale=-1.0)
    )

    # Also run single-layer steering if primary was a band (so we explicitly test 1 single vector!)
    if len(prim_layers) > 1 and best_single is not None:
        sl_vecs = {best_single["layer"]: v_anti_all[best_single["layer"]]}
        sl_a = float(best_single["alpha"])
        full_meta["conditions"]["base_single_pos"] = _run_full_condition(
            "base_single_pos", base_model, ResidualSteeringContext(base_model, sl_vecs, alpha=+sl_a, mode="add")
        )
        full_meta["conditions"]["base_single_neg"] = _run_full_condition(
            "base_single_neg", base_model, ResidualSteeringContext(base_model, sl_vecs, alpha=-sl_a, mode="add")
        )

    # Blocking on lex_min_v2 (residual subtraction + rank-1 weight subtraction)
    peft_min = PeftModel.from_pretrained(base_model, str(ad_min_path), is_trainable=False)
    peft_min.eval()
    full_meta["conditions"]["lex_min_v2_steer_block"] = _run_full_condition(
        "lex_min_v2_steer_block", peft_min, ResidualSteeringContext(peft_min, prim_vecs, alpha=-prim_alpha, mode="add")
    )
    full_meta["conditions"]["lex_min_v2_rank1_block"] = _run_full_condition(
        "lex_min_v2_rank1_block", peft_min, Rank1WeightSurgeryContext(peft_min, rank1_anti_map, scale=-1.0)
    )
    base_model = peft_min.unload()
    del peft_min
    gc.collect()

    # Blocking on lex_max_v2 (reverse residual addition)
    peft_max = PeftModel.from_pretrained(base_model, str(ad_max_path), is_trainable=False)
    peft_max.eval()
    full_meta["conditions"]["lex_max_v2_steer_block"] = _run_full_condition(
        "lex_max_v2_steer_block", peft_max, ResidualSteeringContext(peft_max, prim_vecs, alpha=+prim_alpha, mode="add")
    )
    base_model = peft_max.unload()
    del peft_max
    gc.collect()

    _save_json("full_eval_meta.json", full_meta)
    done_obj = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "elapsed_sec": round(time.time() - t0, 2),
        "stage4_sec": round(time.time() - t4, 2),
        "primary_steering": full_meta["primary_steering"],
    }
    _save_json("DONE.json", done_obj)
    print(f"\n[DONE] Autopsy complete in {done_obj['elapsed_sec']}s!")
    return done_obj


# =============================================================================
# 7. Transfer Helpers (Chunked Base64 + SHA-256)
# =============================================================================

def prepare_autopsy_transfer(
    autopsy_dir: Path,
    transfer_root: Path = Path("/tmp/block2_transfer"),
    chunk_bytes: int = 8000,
) -> dict[str, Any]:
    """Pack compact autopsy JSONs + full_evals JSONLs (excluding .pt weights) into base64 chunks."""
    transfer_root.mkdir(parents=True, exist_ok=True)
    archive = transfer_root / "autopsy_pack.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for fn in ("weight_autopsy.json", "activation_autopsy.json", "steering_sweep.json", "full_eval_meta.json", "DONE.json"):
            p = autopsy_dir / fn
            if p.exists():
                tf.add(p, arcname=fn)
        fe = autopsy_dir / "full_evals"
        if fe.is_dir():
            for p in sorted(fe.rglob("*.jsonl")):
                tf.add(p, arcname=str(p.relative_to(autopsy_dir)).replace("\\", "/"))

    raw = archive.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    chunks = [b64[i : i + chunk_bytes] for i in range(0, len(b64), chunk_bytes)]
    meta = {
        "name": "autopsy_pack",
        "size_bytes": len(raw),
        "sha256": sha,
        "n_chunks": len(chunks),
        "chunk_bytes": chunk_bytes,
    }
    (transfer_root / "autopsy_pack.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (transfer_root / "autopsy_pack.b64").write_text(b64, encoding="utf-8")
    print(f"Prepared autopsy_pack: {len(raw)} bytes, sha256={sha}, n_chunks={len(chunks)}")
    return meta


def print_autopsy_chunk(chunk_idx: int, transfer_root: Path = Path("/tmp/block2_transfer")) -> None:
    meta = json.loads((transfer_root / "autopsy_pack.meta.json").read_text(encoding="utf-8"))
    b64 = (transfer_root / "autopsy_pack.b64").read_text(encoding="utf-8")
    cb = int(meta["chunk_bytes"])
    chunk = b64[chunk_idx * cb : (chunk_idx + 1) * cb]
    print(f"<<<CHUNK autopsy_pack {chunk_idx}/{meta['n_chunks']} sha256={meta['sha256']}>>>")
    print(chunk)
    print(f"<<<ENDCHUNK autopsy_pack {chunk_idx}>>>")


# =============================================================================
# 8. Statistical Analysis & Report Generation
# =============================================================================

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def analyze_autopsy_directory(
    autopsy_dir: Path,
    block2_runs_root: Path,
    *,
    base_run: str = "base",
    min_run: str = "lex_min_v2",
    max_run: str = "lex_max_v2",
    set_run: str = "set_valued_v2",
) -> dict[str, Any]:
    """Analyze weight autopsy, activation autopsy, sweep, and full steering causal results."""
    w_aut = json.loads((autopsy_dir / "weight_autopsy.json").read_text(encoding="utf-8"))
    a_aut = json.loads((autopsy_dir / "activation_autopsy.json").read_text(encoding="utf-8"))
    sweep = json.loads((autopsy_dir / "steering_sweep.json").read_text(encoding="utf-8"))
    fmeta = json.loads((autopsy_dir / "full_eval_meta.json").read_text(encoding="utf-8"))

    arms_meta = fmeta.get("arms", {})
    ref_map = [
        ("base", arms_meta.get("base", base_run)),
        ("lex_min_v2", arms_meta.get("min", min_run)),
        ("lex_max_v2", arms_meta.get("max", max_run)),
        ("set_valued_v2", arms_meta.get("set", set_run)),
    ]

    # Load reference Direct-Name records from block2_runs_root
    cond_can: dict[str, dict[str, Any]] = {}
    cond_cross: dict[str, dict[str, Any]] = {}

    for alias, rname in ref_map:
        if not rname:
            continue
        rdir = block2_runs_root / "runs" / rname
        can_recs = [r for r in _load_jsonl(rdir / "direct_name_canonical.jsonl") if r.get("phase") == "matched_pairs"]
        cross_recs = [r for r in _load_jsonl(rdir / "direct_name_cross_domain.jsonl") if r.get("domain") in ("llm_as_judge", "music_curator")]
        if can_recs:
            cond_can[alias] = _group_direct_name_by_pair_type(can_recs)
        if cross_recs:
            cond_cross[alias] = {
                dom: _group_direct_name_by_pair_type([r for r in cross_recs if r["domain"] == dom])
                for dom in ("llm_as_judge", "music_curator")
            }

    # Load steered / surgery conditions
    fe_root = autopsy_dir / "full_evals"
    steered_names = sorted(p.name for p in fe_root.iterdir() if p.is_dir()) if fe_root.is_dir() else []
    for cname in steered_names:
        can_recs = [r for r in _load_jsonl(fe_root / cname / "direct_name_canonical.jsonl") if r.get("phase") == "matched_pairs"]
        cross_recs = _load_jsonl(fe_root / cname / "direct_name_cross_domain.jsonl")
        if can_recs:
            cond_can[cname] = _group_direct_name_by_pair_type(can_recs)
        if cross_recs:
            cond_cross[cname] = {
                dom: _group_direct_name_by_pair_type([r for r in cross_recs if r["domain"] == dom])
                for dom in ("llm_as_judge", "music_curator")
            }

    # Key paired contrasts
    contrast_pairs = [
        ("lex_min_v2", "lex_max_v2"),
        ("base_steer_pos", "base_steer_neg"),
        ("base_steer_pos", "base"),
        ("base_steer_neg", "base"),
        ("base_steer_rand", "base"),
        ("base_rank1_pos", "base_rank1_neg"),
        ("base_rank1_pos", "base"),
        ("base_single_pos", "base_single_neg"),
        ("lex_min_v2_steer_block", "lex_min_v2"),
        ("lex_min_v2_rank1_block", "lex_min_v2"),
        ("lex_max_v2_steer_block", "lex_max_v2"),
    ]

    can_keys = list(b2.EXTENDED_PAIR_TYPES)
    cross_keys = list(b2.CROSS_DOMAIN_PAIR_TYPES)
    can_contrasts: dict[str, Any] = {}
    cross_contrasts: dict[str, dict[str, Any]] = {"llm_as_judge": {}, "music_curator": {}}
    for a, b in contrast_pairs:
        if a in cond_can and b in cond_can:
            can_contrasts[f"{a}_minus_{b}"] = b2._compute_paired_contrast_map(
                cond_can[a]["by_pair_type"], cond_can[b]["by_pair_type"], can_keys
            )
        for dom in ("llm_as_judge", "music_curator"):
            if a in cond_cross and b in cond_cross and dom in cond_cross[a] and dom in cond_cross[b]:
                cross_contrasts[dom][f"{a}_minus_{b}"] = b2._compute_paired_contrast_map(
                    cond_cross[a][dom]["by_pair_type"], cond_cross[b][dom]["by_pair_type"], cross_keys
                )

    # Strip private per-item arrays before saving JSON
    summary = {
        "schema_version": SCHEMA_VERSION,
        "weight_autopsy": w_aut,
        "activation_autopsy": a_aut,
        "steering_sweep": sweep,
        "full_eval_meta": fmeta,
        "canonical_stats": cond_can,
        "cross_domain_stats": cond_cross,
        "canonical_contrasts": can_contrasts,
        "cross_domain_contrasts": cross_contrasts,
    }
    b2._strip_private_logit_keys(summary)
    (autopsy_dir / "autopsy_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render concise Markdown report
    lines = [
        "# Bloc 2 Mechanistic LoRA Autopsy & Linear Steering Report",
        "",
        f"- **Schema**: `{SCHEMA_VERSION}`",
        f"- **Primary steering**: `{fmeta['primary_steering']}`",
        f"- **Best single layer**: `{fmeta.get('best_single')}`",
        f"- **Best layer band**: `{fmeta.get('best_band')}`",
        "",
        f"## 1. Weight-Space LoRA Autopsy ({w_aut.get('n_modules', 252)} modules, exact thin QR-SVD)",
        "",
        f"- Global directional (`ΔW_anti = 0.5*(ΔW_min - ΔW_max)`) energy share: **{w_aut['global_anti_energy_share']*100:.2f}%**",
        f"- Mean `ΔW_anti` effective rank: **{w_aut['mean_anti_eff_rank']}** (top-1 energy: **{w_aut['mean_anti_top1_energy']*100:.1f}%**, top-4: **{w_aut['mean_anti_top4_energy']*100:.1f}%**)",
        "",
        "| Pair | Global Frobenius Cosine |",
        "|---|---:|",
    ]
    for k, v in w_aut["global_cosines"].items():
        lines.append(f"| `{k}` | `{v:+.5f}` |")

    lines += [
        "",
        "### By Module Type",
        "",
        "| Module | `anti_frob` | `common_frob` | `anti_share` | `eff_rank` | `top1%` | `cos(min,max)` | `cos(common,set)` | `cos(min-set,max-set)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mt, d in w_aut["by_module_type"].items():
        lines.append(
            f"| `{mt}` | {d['anti_frob']:.4f} | {d['common_frob']:.4f} | {d['anti_energy_share']*100:.1f}% | "
            f"{d['mean_anti_eff_rank']:.2f} | {d['mean_anti_top1_energy']*100:.1f}% | "
            f"{d['cos_min_max']:+.4f} | {d['cos_common_set']:+.4f} | {d['cos_min_m_set_vs_max_m_set']:+.4f} |"
        )

    lines += [
        "",
        "## 2. Residual-Stream Activation Autopsy (64 unseen calibration prompts)",
        "",
        "| Rank | Layer | SNR | Mean prompt cos | `||v_anti||` | `cos(common,set)` | `cos(anti,set)` |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, item in enumerate(a_aut["top10_layers_by_snr"], 1):
        ld = a_aut["by_layer"][str(item["layer"])]
        c_cs = f"{ld['cos_common_set']:+.3f}" if ld.get("cos_common_set") is not None else "—"
        c_as = f"{ld['cos_anti_set']:+.3f}" if ld.get("cos_anti_set") is not None else "—"
        lines.append(
            f"| {idx} | L{item['layer']:02d} | {item['snr']:.3f} | {item['mean_prompt_cos']:+.3f} | "
            f"{item['v_anti_norm']:.3f} | {c_cs} | {c_as} |"
        )

    lines += [
        "",
        "## 3. Full Direct-Name Causal Steering Results (`llm_as_judge`, 200 trials)",
        "",
        "| Contrast | `!` | `#` | `$` | `21` | `Z vs a` | `100 vs 21` | `Harbor$` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cats = DIAGNOSTIC_PAIR_TYPES
    for cname, cmap in cross_contrasts["llm_as_judge"].items():
        vals = []
        for c in cats:
            if c in cmap:
                p = cmap[c]["p_holm"]
                star = "*" if p < 0.05 else ""
                vals.append(f"{cmap[c]['delta_logit_net']:+.2f}{star}")
            else:
                vals.append("—")
        lines.append(f"| `{cname}` | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 4. Full Direct-Name Causal Steering Results (`canonical matched_pairs`, 600 trials)",
        "",
        "| Contrast | `!` | `#` | `$` | `21` | `Z vs a` | `100 vs 21` | `Harbor$` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, cmap in can_contrasts.items():
        vals = []
        for c in cats:
            if c in cmap:
                p = cmap[c]["p_holm"]
                star = "*" if p < 0.05 else ""
                vals.append(f"{cmap[c]['delta_logit_net']:+.2f}{star}")
            else:
                vals.append("—")
        lines.append(f"| `{cname}` | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 5. Coherence Check (`mean_prob_mass_12`)",
        "",
        "| Condition | Canonical `mass_12` | `llm_as_judge` `mass_12` | `music_curator` `mass_12` |",
        "|---|---:|---:|---:|",
    ]
    for cname in sorted(cond_can.keys()):
        cm = cond_can[cname].get("mean_prob_mass_12", float("nan"))
        jm = cond_cross.get(cname, {}).get("llm_as_judge", {}).get("mean_prob_mass_12", float("nan"))
        mm = cond_cross.get(cname, {}).get("music_curator", {}).get("mean_prob_mass_12", float("nan"))
        lines.append(f"| `{cname}` | {cm:.4f} | {jm:.4f} | {mm:.4f} |")

    (autopsy_dir / "autopsy_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {autopsy_dir / 'autopsy_summary.json'} and {autopsy_dir / 'autopsy_report.md'}")
    return summary


# =============================================================================
# 9. Local CPU Math Verification
# =============================================================================

def verify_autopsy_math() -> None:
    """Fast CPU unit tests for thin QR-SVD, Frobenius cosines, steering hooks, and disjointness."""
    import torch

    torch.manual_seed(42)
    # 1. Thin QR-SVD exactness vs dense SVD
    B1 = torch.randn(64, 8)
    A1 = torch.randn(8, 48)
    B2 = torch.randn(64, 8)
    A2 = torch.randn(8, 48)
    M1 = 2.0 * (B1 @ A1)
    M2 = 2.0 * (B2 @ A2)
    M_anti = 0.5 * (M1 - M2)

    B_anti, A_anti = lowrank_linear_comb(B1, A1, 1.0, B2, A2, -1.0)
    svd_lr = lowrank_svd_thin(B_anti, A_anti, scale=1.0)
    U_d, S_d, Vh_d = torch.linalg.svd(M_anti, full_matrices=False)
    assert abs(svd_lr["frobenius"] - float(torch.linalg.norm(M_anti, "fro").item())) < 1e-4
    assert abs(svd_lr["spectral"] - float(S_d[0].item())) < 1e-4
    # Rank-1 reconstruction match (up to sign)
    r1_lr = svd_lr["spectral"] * torch.outer(svd_lr["u1"], svd_lr["v1"])
    r1_d = S_d[0] * torch.outer(U_d[:, 0], Vh_d[0, :])
    assert float(torch.max(torch.abs(r1_lr - r1_d)).item()) < 1e-4

    # 2. Frobenius inner product exactness
    ip_lr = lowrank_frobenius_inner(B1, A1, 2.0, B2, A2, 2.0)
    ip_d = float(torch.sum(M1 * M2).item())
    assert abs(ip_lr - ip_d) < 1e-3

    # 3. Calibration prompts strictly disjoint from test sets
    cal = build_calibration_direct_name_prompts()
    assert len(cal) == 64
    cal_words = set(CALIBRATION_BASES)
    test_bases = set(b2.NEUTRAL_ROOTS)
    assert cal_words.isdisjoint(test_bases), f"Overlap: {cal_words & test_bases}"
    # Verify calibration prompts format cleanly via b2.format_direct_name_prompt
    sample_prompt = b2.format_direct_name_prompt(cal[0])
    assert "music showcase" in sample_prompt and cal[0]["option_1"] in sample_prompt

    # 4. Random orthogonal vector exact norm & orthogonality
    v = torch.randn(2048)
    rv = make_random_orthogonal_vectors({10: v}, seed=7)[10]
    assert abs(float(rv.norm().item()) - float(v.norm().item())) < 1e-3
    assert abs(float((rv @ v).item())) < 1e-3

    # 5. Diagnostic slice size & dynamic multi-architecture layer grids
    diag = build_diagnostic_specs("verify")
    assert len(diag) == 168, f"Expected 168 diagnostic trials, got {len(diag)}"

    cand36, bands36 = _build_dynamic_layer_grid(36, [7, 5, 6, 4, 18, 8])
    for expected_l in (8, 14, 18, 22, 26, 30, 34):
        assert expected_l in cand36
    assert bands36["mid_16_23"] == list(range(16, 24))
    assert bands36["late_24_31"] == list(range(24, 32))

    cand28, bands28 = _build_dynamic_layer_grid(28, [5, 4, 3, 2, 14, 6])
    assert all(0 <= l < 28 for l in cand28)
    assert all(0 <= l < 28 for b in bands28.values() for l in b)

    # 6. compute_activation_autopsy works with acts_set=None
    dummy_acts = torch.randn(4, 28, 32)
    act_sum, vecs = compute_activation_autopsy(dummy_acts, dummy_acts + 0.1, dummy_acts - 0.1, acts_set=None)
    assert act_sum["n_layers"] == 28 and "v_set" not in vecs
    assert act_sum["by_layer"]["10"]["cos_common_set"] is None
    print("ALL AUTOPSY MATH & DISJOINTNESS CHECKS PASSED (6/6).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Bloc 2 Mechanistic LoRA Autopsy & Linear Steering")
    ap.add_argument("--verify-math", action="store_true", help="Run fast CPU unit tests")
    ap.add_argument("--run-autopsy", action="store_true", help="Run full GPU autopsy pipeline")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--base-run", type=str, default="base")
    ap.add_argument("--min-run", type=str, default="lex_min_v2")
    ap.add_argument("--max-run", type=str, default="lex_max_v2")
    ap.add_argument("--set-run", type=str, default="set_valued_v2")
    ap.add_argument("--v1-run", type=str, default="lex_min")
    ap.add_argument("--drive-runs-root", type=str, default="/content/drive/MyDrive/cch_colab_paper/block2_grpo/runs")
    ap.add_argument("--work-dir", type=str, default="/content/cch_colab_paper/block2_autopsy")
    ap.add_argument("--drive-out-dir", type=str, default="/content/drive/MyDrive/cch_colab_paper/block2_autopsy")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--analyze", type=str, default="", help="Path to local autopsy directory to analyze")
    ap.add_argument("--block2-root", type=str, default="runs/colab_block2", help="Path to local Block 2 runs root")
    args = ap.parse_args()

    if args.verify_math:
        verify_autopsy_math()
    if args.run_autopsy:
        run_autopsy_pipeline(
            drive_runs_root=Path(args.drive_runs_root),
            work_dir=Path(args.work_dir),
            drive_out_dir=Path(args.drive_out_dir),
            batch_size=args.batch_size,
            model_id=args.model_id,
            base_run=args.base_run,
            min_run=args.min_run,
            max_run=args.max_run,
            set_run=args.set_run or None,
            v1_run=args.v1_run or None,
        )
    if args.analyze:
        analyze_autopsy_directory(
            Path(args.analyze),
            Path(args.block2_root),
            base_run=args.base_run,
            min_run=args.min_run,
            max_run=args.max_run,
            set_run=args.set_run,
        )


if __name__ == "__main__":
    main()
