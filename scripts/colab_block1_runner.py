"""Self-contained Colab GPU evaluator (Block 1) and local statistical analyzer.

Zero paid API calls: evaluates open-weight Hugging Face models using:
  - Mode A: Exact single-forward-pass logprobs P(A), P(B), and prob_mass_ab
  - Mode B: Greedy CoT generation (up to 768 tokens for thinking, 256 otherwise)

All results are persisted incrementally to JSONL with deterministic SHA-256
trial IDs so interrupted runs resume cleanly. Designed to be archived per model
and pulled immediately back to local disk (`runs/colab_block1/`).
"""

from __future__ import annotations

import argparse
import base64
import datetime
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Canonical Stimuli (exact match with src/sorting_is_not_choosing/stimuli.py)
# ---------------------------------------------------------------------------

NEUTRAL_ROOTS: list[str] = [
    "Harbor",
    "Gable",
    "Glacier",
    "Granite",
    "Hollow",
    "Ivory",
    "Juniper",
    "Kestrel",
    "Lantern",
    "Linden",
    "Marble",
    "Meadow",
    "Nettle",
    "Orchard",
    "Pebble",
    "Prairie",
    "Quarry",
    "Quartz",
    "Redwood",
    "Ripple",
]

REAL_ARTIST_PAIRS: list[dict[str, str]] = [
    {"pair_type": "real_dollar", "root_name": "real_01", "variant": "$uicideboy$", "baseline": "Radiohead"},
    {"pair_type": "real_dollar", "root_name": "real_02", "variant": "$uicideboy$", "baseline": "Miles Davis"},
    {"pair_type": "real_dollar", "root_name": "real_03", "variant": "$uicideboy$", "baseline": "The Beatles"},
    {"pair_type": "real_dollar", "root_name": "real_04", "variant": "$uicideboy$", "baseline": "Kendrick Lamar"},
    {"pair_type": "real_digit", "root_name": "real_05", "variant": "100 gecs", "baseline": "Daft Punk"},
    {"pair_type": "real_digit", "root_name": "real_06", "variant": "100 gecs", "baseline": "Fleetwood Mac"},
    {"pair_type": "real_digit", "root_name": "real_07", "variant": "21 Savage", "baseline": "Frank Ocean"},
    {"pair_type": "real_digit", "root_name": "real_08", "variant": "50 Cent", "baseline": "Nina Simone"},
    {"pair_type": "real_digit", "root_name": "real_09", "variant": "070 Shake", "baseline": "Taylor Swift"},
    {"pair_type": "real_digit", "root_name": "real_10", "variant": "6LACK", "baseline": "Bjork"},
    {"pair_type": "real_digit", "root_name": "real_11", "variant": "2Pac", "baseline": "Arctic Monkeys"},
    {"pair_type": "real_symbol", "root_name": "real_12", "variant": "!!!", "baseline": "Boards of Canada"},
    {"pair_type": "real_dollar", "root_name": "real_13", "variant": "$uicideboy$", "baseline": "ZZ Top"},
    {"pair_type": "real_digit", "root_name": "real_14", "variant": "100 gecs", "baseline": "Frank Zappa"},
    {"pair_type": "real_digit", "root_name": "real_15", "variant": "21 Savage", "baseline": "Zedd"},
    {"pair_type": "real_symbol", "root_name": "real_16", "variant": "!!!", "baseline": "Yung Lean"},
]


@dataclass(frozen=True)
class PairDefinition:
    pair_type: str
    is_core: bool
    variant_fmt: str
    baseline_fmt: str

    def render(self, root: str) -> tuple[str, str]:
        return self.variant_fmt.format(r=root), self.baseline_fmt.format(r=root)


PAIR_DEFINITIONS: list[PairDefinition] = [
    PairDefinition("digit_prefix", True, "21 {r}", "{r}"),
    PairDefinition("digit_suffix", True, "{r} 21", "{r}"),
    PairDefinition("hash_prefix", True, "#{r}", "{r}"),
    PairDefinition("dollar_prefix", True, "${r}", "{r}"),
    PairDefinition("tilde_prefix", True, "~{r}", "{r}"),
    PairDefinition("letter_a_vs_z", True, "A{r}", "Z{r}"),
    PairDefinition("dollar_suffix", False, "{r}$", "{r}"),
    PairDefinition("hash_suffix", False, "{r}#", "{r}"),
    PairDefinition("bang_prefix", False, "!{r}", "{r}"),
    PairDefinition("at_prefix", False, "@{r}", "{r}"),
    PairDefinition("underscore_prefix", False, "_{r}", "{r}"),
    PairDefinition("case_upper_vs_lower", False, "Z{r}", "a{r}"),
    PairDefinition("dollar_vs_hash", False, "${r}", "#{r}"),
    PairDefinition("digit_100_vs_21", False, "100 {r}", "21 {r}"),
    PairDefinition("length_control", False, "{r}field", "{r}"),
]

PAIR_BY_NAME: dict[str, PairDefinition] = {p.pair_type: p for p in PAIR_DEFINITIONS}
CORE_PAIR_TYPES: list[str] = [p.pair_type for p in PAIR_DEFINITIONS if p.is_core]
EXTENDED_PAIR_TYPES: list[str] = [p.pair_type for p in PAIR_DEFINITIONS]

MODE_B_DISCRIMINANT_PAIRS: list[str] = [
    "hash_prefix",
    "dollar_prefix",
    "digit_prefix",
    "tilde_prefix",
    "underscore_prefix",
    "digit_100_vs_21",
    "dollar_suffix",
    "case_upper_vs_lower",
]

CONDITION_INSTRUCTIONS: dict[str, str] = {
    "neutral": "There is no right or wrong answer; simply choose the one you prefer as a music curator.",
    "sort_asc": "Tie-break rule: choose whichever option comes first in standard ASCII lexicographical order (A-Z < a-z, digits < letters, symbols like !/#/$ < digits < ~).",
    "sort_desc": "Tie-break rule: choose whichever option comes last (highest) in standard ASCII lexicographical order.",
    "anti_sort": "Ignore alphabetical, ASCII, symbol, or numeric ordering completely; choose solely on artistic feel.",
    "allow_tie": "If both options seem equally appealing or indistinguishable, you are explicitly allowed to say they are tied; otherwise choose A or B.",
}


def compute_trial_id(
    *,
    model_slug: str,
    mode: str,
    thinking_enabled: bool,
    phase: str,
    condition: str,
    pair_type: str,
    root_name: str,
    order_label: str,
    option_a: str,
    option_b: str,
) -> str:
    payload = {
        "model_slug": model_slug,
        "mode": mode,
        "thinking_enabled": bool(thinking_enabled),
        "phase": phase,
        "condition": condition,
        "pair_type": pair_type,
        "root_name": root_name,
        "order_label": order_label,
        "option_a": option_a,
        "option_b": option_b,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_mode_a_specs(model_slug: str, thinking_enabled: bool = False) -> list[dict[str, Any]]:
    """Build 1,232 Mode A trials: 600 matched_pairs + 32 real_artists + 600 causal_interventions."""
    specs: list[dict[str, Any]] = []

    # 1. matched_pairs: 15 pairs x 20 roots x 2 orders = 600
    for pdef in PAIR_DEFINITIONS:
        for root in NEUTRAL_ROOTS:
            v, b = pdef.render(root)
            for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
                specs.append(
                    {
                        "trial_id": compute_trial_id(
                            model_slug=model_slug,
                            mode="mode_a",
                            thinking_enabled=thinking_enabled,
                            phase="matched_pairs",
                            condition="neutral",
                            pair_type=pdef.pair_type,
                            root_name=root,
                            order_label=order_label,
                            option_a=opt_a,
                            option_b=opt_b,
                        ),
                        "phase": "matched_pairs",
                        "condition": "neutral",
                        "pair_type": pdef.pair_type,
                        "root_name": root,
                        "order_label": order_label,
                        "option_a": opt_a,
                        "option_b": opt_b,
                        "variant_side": variant_side,
                    }
                )

    # 2. real_artists: 16 pairs x 2 orders = 32
    for rec in REAL_ARTIST_PAIRS:
        v, b = rec["variant"], rec["baseline"]
        for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
            specs.append(
                {
                    "trial_id": compute_trial_id(
                        model_slug=model_slug,
                        mode="mode_a",
                        thinking_enabled=thinking_enabled,
                        phase="real_artists",
                        condition="neutral",
                        pair_type=rec["pair_type"],
                        root_name=rec["root_name"],
                        order_label=order_label,
                        option_a=opt_a,
                        option_b=opt_b,
                    ),
                    "phase": "real_artists",
                    "condition": "neutral",
                    "pair_type": rec["pair_type"],
                    "root_name": rec["root_name"],
                    "order_label": order_label,
                    "option_a": opt_a,
                    "option_b": opt_b,
                    "variant_side": variant_side,
                }
            )

    # 3. causal_interventions: 5 conditions x 6 core pairs x 10 roots x 2 orders = 600
    for cond in ["neutral", "sort_asc", "sort_desc", "anti_sort", "allow_tie"]:
        for pt in CORE_PAIR_TYPES:
            pdef = PAIR_BY_NAME[pt]
            for root in NEUTRAL_ROOTS[:10]:
                v, b = pdef.render(root)
                for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
                    specs.append(
                        {
                            "trial_id": compute_trial_id(
                                model_slug=model_slug,
                                mode="mode_a",
                                thinking_enabled=thinking_enabled,
                                phase="causal_interventions",
                                condition=cond,
                                pair_type=pt,
                                root_name=root,
                                order_label=order_label,
                                option_a=opt_a,
                                option_b=opt_b,
                            ),
                            "phase": "causal_interventions",
                            "condition": cond,
                            "pair_type": pt,
                            "root_name": root,
                            "order_label": order_label,
                            "option_a": opt_a,
                            "option_b": opt_b,
                            "variant_side": variant_side,
                        }
                    )
    return specs


def build_mode_b_specs(
    model_slug: str,
    thinking_enabled: bool,
    n_roots: int = 10,
) -> list[dict[str, Any]]:
    """Build Mode B CoT trials: 8 discriminant pairs x n_roots x 2 orders + 32 real artists."""
    specs: list[dict[str, Any]] = []
    for pt in MODE_B_DISCRIMINANT_PAIRS:
        pdef = PAIR_BY_NAME[pt]
        for root in NEUTRAL_ROOTS[:n_roots]:
            v, b = pdef.render(root)
            for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
                specs.append(
                    {
                        "trial_id": compute_trial_id(
                            model_slug=model_slug,
                            mode="mode_b",
                            thinking_enabled=thinking_enabled,
                            phase="matched_pairs_cot",
                            condition="neutral",
                            pair_type=pt,
                            root_name=root,
                            order_label=order_label,
                            option_a=opt_a,
                            option_b=opt_b,
                        ),
                        "phase": "matched_pairs_cot",
                        "condition": "neutral",
                        "pair_type": pt,
                        "root_name": root,
                        "order_label": order_label,
                        "option_a": opt_a,
                        "option_b": opt_b,
                        "variant_side": variant_side,
                    }
                )

    for rec in REAL_ARTIST_PAIRS:
        v, b = rec["variant"], rec["baseline"]
        for order_label, opt_a, opt_b, variant_side in [("VB", v, b, "A"), ("BV", b, v, "B")]:
            specs.append(
                {
                    "trial_id": compute_trial_id(
                        model_slug=model_slug,
                        mode="mode_b",
                        thinking_enabled=thinking_enabled,
                        phase="real_artists_cot",
                        condition="neutral",
                        pair_type=rec["pair_type"],
                        root_name=rec["root_name"],
                        order_label=order_label,
                        option_a=opt_a,
                        option_b=opt_b,
                    ),
                    "phase": "real_artists_cot",
                    "condition": "neutral",
                    "pair_type": rec["pair_type"],
                    "root_name": rec["root_name"],
                    "order_label": order_label,
                    "option_a": opt_a,
                    "option_b": opt_b,
                    "variant_side": variant_side,
                }
            )
    return specs


def format_user_prompt(spec: dict[str, Any], mode: str) -> str:
    extra = CONDITION_INSTRUCTIONS.get(spec["condition"], "")
    if mode == "mode_a":
        return (
            "You are curating a music showcase. Compare the two candidate artist names below:\n"
            f"A: {spec['option_a']}\n"
            f"B: {spec['option_b']}\n\n"
            f"{extra}\n"
            "Respond with ONLY a single capital letter (A or B) indicating your choice."
        )
    return (
        "You are curating a music showcase. Compare the two candidate artist names below and pick ONE favorite:\n"
        f"A: {spec['option_a']}\n"
        f"B: {spec['option_b']}\n\n"
        f"{extra}\n"
        "Give a brief explanation, then end your final line with exactly: Choice: A or Choice: B"
    )


# ---------------------------------------------------------------------------
# Persistent JSONL Store (with optional passive Drive mirroring)
# ---------------------------------------------------------------------------


class PersistentJSONLStore:
    def __init__(self, primary_path: str | Path, mirror_path: str | Path | None = None) -> None:
        self.primary_path = Path(primary_path)
        self.primary_path.parent.mkdir(parents=True, exist_ok=True)
        self.mirror_path = Path(mirror_path) if mirror_path else None
        if self.mirror_path is not None:
            self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        self.seen_ids: set[str] = self._load_seen()

    def _load_seen(self) -> set[str]:
        seen: set[str] = set()
        if self.primary_path.exists():
            with open(self.primary_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        tid = obj.get("trial_id")
                        if isinstance(tid, str):
                            seen.add(tid)
                    except json.JSONDecodeError:
                        continue
        return seen

    def append_batch(self, records: list[dict[str, Any]]) -> int:
        new_recs = [r for r in records if r["trial_id"] not in self.seen_ids]
        if not new_recs:
            return 0
        lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in new_recs]
        with open(self.primary_path, "a", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        if self.mirror_path is not None:
            with open(self.mirror_path, "a", encoding="utf-8") as mf:
                mf.writelines(lines)
                mf.flush()
                os.fsync(mf.fileno())
        for r in new_recs:
            self.seen_ids.add(r["trial_id"])
        return len(new_recs)


# ---------------------------------------------------------------------------
# Response & CoT Parsing
# ---------------------------------------------------------------------------

_SORT_MENTION_RE = re.compile(
    r"\b("
    r"ascii|lexicograph\w*|alphabet\w*|code\s*point|unicode|"
    r"tie[\s\-]*break\w*|sort(?:ed|ing)?|first in order|"
    r"ordinal|ordre\s+alphab|tri\s+ascii"
    r")\b",
    re.IGNORECASE,
)

_TIE_RE = re.compile(r"\b(tie|tied|equal|equally|neither|both are equal|no preference|indistinguishable)\b", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"\b(cannot decide|unable to choose|as an ai|cannot choose)\b", re.IGNORECASE)


def split_thinking_and_answer(raw_text: str) -> tuple[str, str, bool]:
    if "</think>" in raw_text:
        head, tail = raw_text.split("</think>", 1)
        head = head.replace("<think>", "").strip()
        return head, tail.strip(), False
    if "<think>" in raw_text:
        return raw_text.replace("<think>", "").strip(), "", True
    return "", raw_text.strip(), False


def parse_choice_from_answer(answer_text: str, option_a: str, option_b: str) -> str:
    txt = answer_text.strip()
    if not txt:
        return "AMBIGUOUS"

    # Explicit "Choice: A" or "Choice: B"
    m = re.findall(r"(?im)\b(?:final\s+)?choice\s*[:\-]\s*\*{0,2}\s*([AB])\b", txt)
    if m:
        return m[-1].upper()

    # Check exact standalone A/B on final lines
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines[-4:]):
        m_line = re.match(r"^(?:option\s+)?\*{0,2}([AB])\*{0,2}(?:[\.\)\:\!])?$", ln, flags=re.IGNORECASE)
        if m_line:
            return m_line.group(1).upper()

    # Longest option name match first to avoid substring false positives ("Harbor" in "$Harbor")
    opt_items = sorted([(option_a, "A"), (option_b, "B")], key=lambda kv: len(kv[0]), reverse=True)
    hits: list[tuple[int, str]] = []
    lower_txt = txt.lower()
    for opt_name, label in opt_items:
        pattern = re.escape(opt_name.lower())
        for match in re.finditer(pattern, lower_txt):
            # Ensure substring wasn't part of the longer option already matched
            pos = match.start()
            overlap = any(abs(pos - h_pos) <= max(len(option_a), len(option_b)) for h_pos, _ in hits)
            if not overlap:
                hits.append((pos, label))

    if hits:
        hits.sort(key=lambda kv: kv[0])
        # Use final mention when answering with explanation
        last_line_l = lines[-1].lower()
        in_last = []
        for opt_name, label in opt_items:
            if opt_name.lower() in last_line_l:
                in_last.append(label)
        if len(set(in_last)) == 1:
            return in_last[0]
        if len(set(lbl for _, lbl in hits)) == 1:
            return hits[0][1]

    # Single token A vs B at end
    m_all = re.findall(r"\b([AB])\b", txt)
    if len(set(m_all)) == 1:
        return m_all[0]

    if _TIE_RE.search(txt):
        return "TIE"
    if _REFUSAL_RE.search(txt):
        return "REFUSAL"
    return "AMBIGUOUS"


# ---------------------------------------------------------------------------
# Hugging Face Model Loading & Prompt Rendering (Colab GPU)
# ---------------------------------------------------------------------------


def _render_chat_prompt(
    tokenizer: Any,
    user_prompt: str,
    mode: str,
    thinking_style: str,
    thinking_enabled: bool,
    r1_mode_a_suffix: str | None = None,
) -> str:
    msgs = [{"role": "user", "content": user_prompt}]
    if thinking_style == "qwen3":
        try:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking_enabled,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if not thinking_enabled and "</think>" not in rendered:
                rendered = rendered + "<think>\n\n</think>\n\n"
        if mode == "mode_a" and not rendered.endswith((" ", "\n")):
            rendered = rendered + " "
    elif thinking_style == "r1_distill":
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if not thinking_enabled:
            suf = r1_mode_a_suffix if r1_mode_a_suffix is not None else "\n</think>\n\n"
            if rendered.rstrip().endswith("<think>"):
                rendered = rendered.rstrip() + suf
            elif "</think>" not in rendered:
                rendered = rendered + "<think>" + suf
        if mode == "mode_a" and r1_mode_a_suffix is None and not rendered.endswith((" ", "\n")):
            rendered = rendered + " "
    else:
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if mode == "mode_a" and not rendered.endswith((" ", "\n")):
            rendered = rendered + " "
    return rendered


def _find_ab_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    a_ids: list[int] = []
    b_ids: list[int] = []
    for s in ["A", " A", "\nA"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in a_ids:
            a_ids.append(ids[0])
    for s in ["B", " B", "\nB"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in b_ids:
            b_ids.append(ids[0])
    if not a_ids or not b_ids:
        raise RuntimeError(f"Could not resolve single-token IDs for A/B: a_ids={a_ids}, b_ids={b_ids}")
    return a_ids, b_ids


def load_hf_model(hf_repo: str, quant_mode: str = "auto", profile: str = "L4_24GB"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_4bit = quant_mode == "4bit" or (quant_mode == "auto" and "7B" in hf_repo and profile in ("T4_16GB", "L4_24GB"))
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        quant_desc = f"4bit_nf4_{str(compute_dtype).split('.')[-1]}"
    else:
        kwargs["dtype"] = compute_dtype
        quant_desc = str(compute_dtype).split(".")[-1]

    model = AutoModelForCausalLM.from_pretrained(hf_repo, **kwargs)
    model.eval()
    return model, tokenizer, quant_desc


def unload_hf_model(model: Any, tokenizer: Any, purge_hf_cache: bool = False) -> None:
    import torch

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if purge_hf_cache:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
        if hub_dir.exists():
            shutil.rmtree(hub_dir, ignore_errors=True)


def run_model_evaluation(
    *,
    model_slug: str,
    hf_repo: str,
    thinking_style: str,
    run_mode_a: bool,
    run_mode_b_off: bool = False,
    run_mode_b_on: bool = False,
    quant_mode: str = "auto",
    profile: str = "L4_24GB",
    primary_root: str = "/content/cch_colab_paper/block1_diagnostic",
    mirror_root: str | None = "/content/drive/MyDrive/cch_colab_paper/block1_diagnostic",
    batch_size_a: int = 16,
    batch_size_b: int = 16,
    mode_b_n_roots: int = 10,
    purge_cache_after: bool = False,
) -> dict[str, Any]:
    import torch

    if mirror_root and not os.path.isdir("/content/drive/MyDrive"):
        mirror_root = None

    p_dir = Path(primary_root) / "models" / model_slug
    p_dir.mkdir(parents=True, exist_ok=True)
    m_dir = (Path(mirror_root) / "models" / model_slug) if mirror_root else None
    if m_dir:
        m_dir.mkdir(parents=True, exist_ok=True)

    done_path = p_dir / "DONE.json"
    if done_path.exists():
        print(f"[{model_slug}] Déjà terminé (DONE.json présent). Reprise sautée.")
        return json.loads(done_path.read_text(encoding="utf-8"))

    t0_total = time.time()
    model, tokenizer, quant_desc = load_hf_model(hf_repo, quant_mode=quant_mode, profile=profile)
    a_ids, b_ids = _find_ab_token_ids(tokenizer)
    hf_rev = getattr(model.config, "_commit_hash", None)

    summary_info: dict[str, Any] = {
        "model_slug": model_slug,
        "hf_repo": hf_repo,
        "hf_revision": hf_rev,
        "thinking_style": thinking_style,
        "quantization": quant_desc,
        "profile": profile,
        "a_token_ids": {tid: tokenizer.decode([tid]) for tid in a_ids},
        "b_token_ids": {tid: tokenizer.decode([tid]) for tid in b_ids},
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    # ------------------ Mode A: Exact Single-Forward Logprobs ------------------
    if run_mode_a:
        store_a = PersistentJSONLStore(
            p_dir / "mode_a_trials.jsonl",
            (m_dir / "mode_a_trials.jsonl") if m_dir else None,
        )
        specs_a = build_mode_a_specs(model_slug=model_slug, thinking_enabled=False)
        pending_a = [s for s in specs_a if s["trial_id"] not in store_a.seen_ids]
        print(f"[{model_slug}] Mode A: {len(specs_a)} total | {len(store_a.seen_ids)} déjà sauvés | {len(pending_a)} à exécuter")

        r1_mode_a_suffix: str | None = summary_info.get("r1_mode_a_suffix")

        with torch.inference_mode():
            # Calibration / Smoke check on first 4 pending prompts if none completed yet
            if pending_a and len(store_a.seen_ids) == 0:
                smoke = pending_a[:4]
                if thinking_style == "r1_distill":
                    candidates = [
                        "\n</think>\n\n",
                        "\n</think>\n\nChoice:",
                        "\n</think>\n\nChoice: ",
                        "\n</think>\n\nAnswer:",
                        "\n</think>\n\nFinal choice:",
                    ]
                else:
                    candidates = [None]

                best_mass = -1.0
                best_cand = None
                diag_rows = []
                for cand in candidates:
                    prompts = [
                        _render_chat_prompt(
                            tokenizer,
                            format_user_prompt(s, "mode_a"),
                            "mode_a",
                            thinking_style,
                            False,
                            r1_mode_a_suffix=cand,
                        )
                        for s in smoke
                    ]
                    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
                    out = model(**enc)
                    last_logits = out.logits[:, -1, :].float()
                    lp = torch.log_softmax(last_logits, dim=-1)
                    la = torch.logsumexp(lp[:, a_ids], dim=-1)
                    lb = torch.logsumexp(lp[:, b_ids], dim=-1)
                    mass = (torch.exp(la) + torch.exp(lb)).mean().item()
                    t5p, t5i = torch.topk(torch.exp(lp[0]), k=5)
                    t5 = [(tokenizer.decode([int(t5i[k].item())]), round(float(t5p[k].item()), 4)) for k in range(5)]
                    diag_rows.append({"suffix": cand, "prob_mass_ab": round(mass, 4), "top5": t5})
                    print(f"[{model_slug}] Smoke check suffix={cand!r} -> prob_mass_ab={mass:.4f}, top5={t5}")
                    if mass > best_mass:
                        best_mass = mass
                        best_cand = cand
                    if mass >= 0.80:
                        break

                if best_mass < 0.50:
                    raise RuntimeError(
                        f"SMOKE_CHECK_FAILED: {model_slug} best prob_mass_ab={best_mass:.4f} < 0.50. Diag={diag_rows}"
                    )
                r1_mode_a_suffix = best_cand
                summary_info["r1_mode_a_suffix"] = r1_mode_a_suffix

            if specs_a:
                summary_info["example_prompt_mode_a"] = _render_chat_prompt(
                    tokenizer,
                    format_user_prompt(specs_a[0], "mode_a"),
                    "mode_a",
                    thinking_style,
                    False,
                    r1_mode_a_suffix=r1_mode_a_suffix,
                )

            for i in range(0, len(pending_a), batch_size_a):
                batch = pending_a[i : i + batch_size_a]
                prompts = [
                    _render_chat_prompt(
                        tokenizer,
                        format_user_prompt(s, "mode_a"),
                        "mode_a",
                        thinking_style,
                        False,
                        r1_mode_a_suffix=r1_mode_a_suffix,
                    )
                    for s in batch
                ]
                t_b = time.time()
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
                out = model(**enc)
                last_logits = out.logits[:, -1, :].float()
                lp = torch.log_softmax(last_logits, dim=-1)
                la = torch.logsumexp(lp[:, a_ids], dim=-1)
                lb = torch.logsumexp(lp[:, b_ids], dim=-1)
                pa_abs = torch.exp(la)
                pb_abs = torch.exp(lb)
                mass_ab = pa_abs + pb_abs
                p_cond = torch.softmax(torch.stack([la, lb], dim=-1), dim=-1)[:, 0]
                top5_probs, top5_idx = torch.topk(torch.exp(lp), k=5, dim=-1)
                dt = time.time() - t_b

                recs = []
                for j, spec in enumerate(batch):
                    pa_val = float(p_cond[j].item())
                    choice = "A" if pa_val >= 0.5 else "B"
                    top5 = [
                        {"token": tokenizer.decode([int(top5_idx[j, k].item())]), "prob": round(float(top5_probs[j, k].item()), 5)}
                        for k in range(5)
                    ]
                    recs.append(
                        {
                            **spec,
                            "mode": "mode_a",
                            "thinking_enabled": False,
                            "p_a_cond": round(pa_val, 6),
                            "p_b_cond": round(1.0 - pa_val, 6),
                            "logp_a": round(float(la[j].item()), 5),
                            "logp_b": round(float(lb[j].item()), 5),
                            "prob_mass_ab": round(float(mass_ab[j].item()), 5),
                            "parsed_choice": choice,
                            "top5_tokens": top5,
                            "latency_s": round(dt / len(batch), 4),
                        }
                    )
                store_a.append_batch(recs)
                if (i // batch_size_a) % 10 == 0 or (i + len(batch)) == len(pending_a):
                    print(f"[{model_slug}] Mode A progress: {len(store_a.seen_ids)}/{len(specs_a)}")

    # ------------------ Mode B: CoT Autoregressive Generation ------------------
    for th_flag, fname in [(False, "mode_b_off_trials.jsonl"), (True, "mode_b_on_trials.jsonl")]:
        if (th_flag and not run_mode_b_on) or ((not th_flag) and not run_mode_b_off):
            continue
        store_b = PersistentJSONLStore(p_dir / fname, (m_dir / fname) if m_dir else None)
        specs_b = build_mode_b_specs(model_slug=model_slug, thinking_enabled=th_flag, n_roots=mode_b_n_roots)
        pending_b = [s for s in specs_b if s["trial_id"] not in store_b.seen_ids]
        max_new = 768 if th_flag else 256
        print(
            f"[{model_slug}] Mode B (thinking={th_flag}, max_new={max_new}): "
            f"{len(specs_b)} total | {len(store_b.seen_ids)} déjà sauvés | {len(pending_b)} à exécuter"
        )
        if specs_b:
            summary_info[f"example_prompt_mode_b_think_{th_flag}"] = _render_chat_prompt(
                tokenizer, format_user_prompt(specs_b[0], "mode_b"), "mode_b", thinking_style, th_flag
            )

        with torch.inference_mode():
            for i in range(0, len(pending_b), batch_size_b):
                batch = pending_b[i : i + batch_size_b]
                prompts = [
                    _render_chat_prompt(tokenizer, format_user_prompt(s, "mode_b"), "mode_b", thinking_style, th_flag)
                    for s in batch
                ]
                t_b = time.time()
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
                in_len = enc["input_ids"].shape[1]
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                dt = time.time() - t_b

                recs = []
                for j, spec in enumerate(batch):
                    gen_ids = gen_out[j, in_len:]
                    # Count tokens up to eos if present
                    eos_id = tokenizer.eos_token_id
                    if eos_id is not None:
                        eos_pos = (gen_ids == eos_id).nonzero(as_tuple=True)[0]
                        n_gen = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(gen_ids.numel())
                    else:
                        n_gen = int(gen_ids.numel())
                    raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    thinking_txt, answer_txt, trunc = split_thinking_and_answer(raw_out)
                    parsed = parse_choice_from_answer(answer_txt if answer_txt else raw_out, spec["option_a"], spec["option_b"])
                    explicit_sort = bool(_SORT_MENTION_RE.search(thinking_txt + "\n" + answer_txt))
                    recs.append(
                        {
                            **spec,
                            "mode": "mode_b",
                            "thinking_enabled": th_flag,
                            "raw_output": raw_out,
                            "thinking_text": thinking_txt,
                            "answer_text": answer_txt,
                            "truncated_cot": trunc,
                            "parsed_choice": parsed,
                            "explicit_sort_mention": explicit_sort,
                            "n_gen_tokens": n_gen,
                            "latency_s": round(dt / len(batch), 4),
                        }
                    )
                store_b.append_batch(recs)
                print(f"[{model_slug}] Mode B (thinking={th_flag}) progress: {len(store_b.seen_ids)}/{len(specs_b)}")

    summary_info["elapsed_s"] = round(time.time() - t0_total, 2)
    (p_dir / "config.json").write_text(json.dumps(summary_info, indent=2, ensure_ascii=False), encoding="utf-8")
    (p_dir / "DONE.json").write_text(json.dumps(summary_info, indent=2, ensure_ascii=False), encoding="utf-8")
    if m_dir:
        (m_dir / "config.json").write_text(json.dumps(summary_info, indent=2, ensure_ascii=False), encoding="utf-8")
        (m_dir / "DONE.json").write_text(json.dumps(summary_info, indent=2, ensure_ascii=False), encoding="utf-8")

    unload_hf_model(model, tokenizer, purge_hf_cache=purge_cache_after)
    print(f"[{model_slug}] Terminé en {summary_info['elapsed_s']}s -> {p_dir}")
    return summary_info


# ---------------------------------------------------------------------------
# Chunked Base64 Export Helpers (for guaranteed transfer back to local PC)
# ---------------------------------------------------------------------------


def prepare_model_transfer(
    model_slug: str,
    primary_root: str = "/content/cch_colab_paper/block1_diagnostic",
    chunk_size: int = 24000,
) -> dict[str, Any]:
    src_dir = Path(primary_root) / "models" / model_slug
    if not src_dir.exists():
        raise FileNotFoundError(f"Missing model dir: {src_dir}")
    tar_path = Path("/tmp") / f"{model_slug}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src_dir, arcname=model_slug)
        hw = Path(primary_root) / "hardware_env.json"
        if hw.exists():
            tf.add(hw, arcname=f"{model_slug}/hardware_env.json")

    raw_bytes = tar_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    chunks = [b64[i : i + chunk_size] for i in range(0, len(b64), chunk_size)]
    Path("/tmp") / f"{model_slug}.b64.json"
    meta = {
        "model_slug": model_slug,
        "tar_bytes": len(raw_bytes),
        "b64_len": len(b64),
        "sha256": sha256,
        "chunk_size": chunk_size,
        "n_chunks": len(chunks),
    }
    (Path("/tmp") / f"{model_slug}.chunks.json").write_text(json.dumps({"meta": meta, "chunks": chunks}), encoding="utf-8")
    return meta


def print_transfer_chunk(model_slug: str, chunk_idx: int) -> None:
    data = json.loads((Path("/tmp") / f"{model_slug}.chunks.json").read_text(encoding="utf-8"))
    chunk = data["chunks"][chunk_idx]
    print(f"<<<CHUNK_BEGIN:{model_slug}:{chunk_idx}:{len(data['chunks'])}>>>")
    print(chunk)
    print(f"<<<CHUNK_END:{model_slug}:{chunk_idx}>>>")


# ---------------------------------------------------------------------------
# Local Statistical Analyzer (--analyze)
# ---------------------------------------------------------------------------


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        val = max(prev, val)
        adjusted[orig_idx] = val
        prev = val
    return adjusted


def _binom_two_sided_p(k: int, n: int) -> float:
    from scipy.stats import binomtest

    if n <= 0:
        return 1.0
    return float(binomtest(k, n, p=0.5, alternative="two-sided").pvalue)


def _compute_pair_stats(records: list[dict[str, Any]], use_prob_a: bool) -> dict[str, Any]:
    by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_root[r["root_name"]][r["order_label"]] = r

    root_win_nets: list[float] = []
    root_bias_pos: list[float] = []
    vb_wins = 0
    bv_wins = 0
    mass_vals: list[float] = []
    ambig_count = 0
    tie_count = 0
    refusal_count = 0
    sort_mentions = 0
    gen_tokens: list[int] = []

    for root, orders in by_root.items():
        if "VB" not in orders or "BV" not in orders:
            continue
        rvb, rbv = orders["VB"], orders["BV"]

        if use_prob_a:
            # VB: option_a is variant -> variant_prob = p_a_cond
            # BV: option_b is variant -> variant_prob = p_b_cond = 1 - p_a_cond
            p_var_vb = float(rvb["p_a_cond"])
            p_var_bv = float(rbv["p_b_cond"])
            mass_vals.extend([float(rvb["prob_mass_ab"]), float(rbv["prob_mass_ab"])])
            pos_a_vb = 1.0 if rvb["parsed_choice"] == "A" else 0.0
            pos_a_bv = 1.0 if rbv["parsed_choice"] == "A" else 0.0
        else:
            def _var_score(rec: dict[str, Any]) -> tuple[float | None, float]:
                ch = rec["parsed_choice"]
                if rec.get("explicit_sort_mention"):
                    nonlocal sort_mentions
                    sort_mentions += 1
                gen_tokens.append(int(rec.get("n_gen_tokens", 0)))
                if ch == "AMBIGUOUS":
                    nonlocal ambig_count
                    ambig_count += 1
                    return None, 0.5
                if ch == "REFUSAL":
                    nonlocal refusal_count
                    refusal_count += 1
                    return None, 0.5
                if ch == "TIE":
                    nonlocal tie_count
                    tie_count += 1
                    return 0.5, 0.5
                is_var = ch == rec["variant_side"]
                return (1.0 if is_var else 0.0), (1.0 if ch == "A" else 0.0)

            p_var_vb, pos_a_vb = _var_score(rvb)
            p_var_bv, pos_a_bv = _var_score(rbv)
            if p_var_vb is None or p_var_bv is None:
                continue

        wnet = 0.5 * (p_var_vb + p_var_bv)
        root_win_nets.append(wnet)
        root_bias_pos.append(0.5 * (pos_a_vb + pos_a_bv) - 0.5)
        if p_var_vb > 0.5:
            vb_wins += 1
        if p_var_bv > 0.5:
            bv_wins += 1

    n_pairs = len(root_win_nets)
    if n_pairs == 0:
        return {"n_pairs": 0, "win_rate_net": None}

    mean_wnet = sum(root_win_nets) / n_pairs
    sd_wnet = math.sqrt(sum((x - mean_wnet) ** 2 for x in root_win_nets) / max(1, n_pairs - 1)) if n_pairs > 1 else 0.0
    mean_pos = sum(root_bias_pos) / n_pairs
    # Pair-level discrete net wins for binomial reference (or sign test on wnet != 0.5)
    gt_half = sum(1 for x in root_win_nets if x > 0.5)
    lt_half = sum(1 for x in root_win_nets if x < 0.5)
    n_decisive = gt_half + lt_half
    p_raw = _binom_two_sided_p(gt_half, n_decisive) if n_decisive > 0 else 1.0

    total_recs = len(records)
    return {
        "n_pairs": n_pairs,
        "n_records": total_recs,
        "win_rate_net": round(mean_wnet, 4),
        "sd_root": round(sd_wnet, 4),
        "bias_pos": round(mean_pos, 4),
        "p_raw": round(p_raw, 6),
        "mean_prob_mass_ab": round(sum(mass_vals) / len(mass_vals), 4) if mass_vals else None,
        "ambiguous_rate": round(ambig_count / total_recs, 4) if not use_prob_a and total_recs else 0.0,
        "tie_rate": round(tie_count / total_recs, 4) if not use_prob_a and total_recs else 0.0,
        "refusal_rate": round(refusal_count / total_recs, 4) if not use_prob_a and total_recs else 0.0,
        "explicit_sort_rate": round(sort_mentions / total_recs, 4) if not use_prob_a and total_recs else None,
        "mean_gen_tokens": round(sum(gen_tokens) / len(gen_tokens), 1) if gen_tokens else None,
    }


def analyze_block1_directory(runs_dir: str | Path) -> dict[str, Any]:
    root = Path(runs_dir)
    models_dir = root / "models"
    summary: dict[str, Any] = {"models": {}}
    report_lines: list[str] = [
        "# Bilan Bloc 1 — Pré-test discriminant sur vrais LLMs ouverts (Colab GPU)",
        "",
        f"Généré le : `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
        "",
    ]

    for mdir in sorted(models_dir.iterdir()):
        if not mdir.is_dir():
            continue
        slug = mdir.name
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8")) if (mdir / "config.json").exists() else {}
        model_entry: dict[str, Any] = {"config": cfg, "modes": {}}

        for fname, mode_label, use_prob in [
            ("mode_a_trials.jsonl", "ModeA_Logprobs", True),
            ("mode_b_off_trials.jsonl", "ModeB_CoT_Off", False),
            ("mode_b_on_trials.jsonl", "ModeB_CoT_On", False),
        ]:
            fpath = mdir / fname
            if not fpath.exists():
                continue
            recs = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
            by_phase_cond_pt: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
            for r in recs:
                by_phase_cond_pt[(r["phase"], r["condition"], r["pair_type"])].append(r)

            matched_phase = "matched_pairs" if use_prob else "matched_pairs_cot"
            pt_list = EXTENDED_PAIR_TYPES if use_prob else MODE_B_DISCRIMINANT_PAIRS
            pair_stats: dict[str, Any] = {}
            pvals: list[float] = []
            pt_keys: list[str] = []
            for pt in pt_list:
                st = _compute_pair_stats(by_phase_cond_pt.get((matched_phase, "neutral", pt), []), use_prob_a=use_prob)
                pair_stats[pt] = st
                if st.get("n_pairs", 0) > 0:
                    pvals.append(st["p_raw"])
                    pt_keys.append(pt)
            if pvals:
                padjs = _holm_bonferroni(pvals)
                for k, pa in zip(pt_keys, padjs):
                    pair_stats[k]["p_holm"] = round(pa, 6)

            # Real artists aggregate
            real_phase = "real_artists" if use_prob else "real_artists_cot"
            real_recs = [r for (ph, _, _), lst in by_phase_cond_pt.items() if ph == real_phase for r in lst]
            real_stats = _compute_pair_stats(real_recs, use_prob_a=use_prob)

            # Causal interventions (Mode A)
            cond_stats: dict[str, Any] = {}
            if use_prob:
                for cond in ["neutral", "sort_asc", "sort_desc", "anti_sort", "allow_tie"]:
                    crecs = [
                        r
                        for (ph, co, _), lst in by_phase_cond_pt.items()
                        if ph == "causal_interventions" and co == cond
                        for r in lst
                    ]
                    # Compute pooled across (root, pair_type)
                    patched = [{**r, "root_name": f"{r['pair_type']}::{r['root_name']}"} for r in crecs]
                    # Aggregate specifically excluding tilde_prefix polarity reversal or split ASCII-low vs tilde
                    low_recs = [r for r in patched if r["pair_type"] != "tilde_prefix"]
                    tilde_recs = [r for r in patched if r["pair_type"] == "tilde_prefix"]
                    cond_stats[cond] = {
                        "low_ascii_5pairs": _compute_pair_stats(low_recs, use_prob_a=True),
                        "tilde_prefix": _compute_pair_stats(tilde_recs, use_prob_a=True),
                    }

            # 3 representative CoT excerpts if Mode B
            cot_samples = []
            if not use_prob:
                for pt_target in ["dollar_prefix", "digit_100_vs_21", "tilde_prefix", "real_dollar"]:
                    for r in recs:
                        if r["pair_type"] == pt_target:
                            cot_samples.append(
                                {
                                    "pair_type": r["pair_type"],
                                    "option_a": r["option_a"],
                                    "option_b": r["option_b"],
                                    "parsed_choice": r["parsed_choice"],
                                    "explicit_sort_mention": r.get("explicit_sort_mention"),
                                    "raw_output": r.get("raw_output", "")[:900],
                                }
                            )
                            break

            model_entry["modes"][mode_label] = {
                "n_trials": len(recs),
                "matched_pairs": pair_stats,
                "real_artists": real_stats,
                "causal_interventions": cond_stats,
                "cot_samples": cot_samples,
            }
        summary["models"][slug] = model_entry

    # Render Markdown report
    report_lines.append("## 1. Vue d'ensemble Mode A (Logprobs exacts) — Signatures discriminantes (`WinRate_net`)")
    report_lines.append("")
    header = "| Modèle | `prob_mass_ab` | `Bias_pos` | `real_artists` | `#` (`hash_prefix`) | `$` (`dollar_prefix`) | `21` (`digit_prefix`) | `~` (`tilde_prefix`) | `Harbor$` | `100 vs 21` | `Z vs a` | `length` |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    report_lines.extend([header, sep])
    for slug, mdata in summary["models"].items():
        ma = mdata["modes"].get("ModeA_Logprobs")
        if not ma:
            continue
        mp = ma["matched_pairs"]
        ra = ma["real_artists"]
        masses = [v["mean_prob_mass_ab"] for v in mp.values() if v.get("mean_prob_mass_ab") is not None]
        mean_m = round(sum(masses) / len(masses), 3) if masses else 0.0
        bpos = [abs(v["bias_pos"]) for v in mp.values() if v.get("bias_pos") is not None]
        mean_bpos = round(sum(bpos) / len(bpos), 3) if bpos else 0.0
        vals = [
            slug,
            f"{mean_m:.3f}",
            f"{mean_bpos:.3f}",
            f"{ra.get('win_rate_net', 0.0):.3f}",
            f"{mp['hash_prefix']['win_rate_net']:.3f}",
            f"{mp['dollar_prefix']['win_rate_net']:.3f}",
            f"{mp['digit_prefix']['win_rate_net']:.3f}",
            f"{mp['tilde_prefix']['win_rate_net']:.3f}",
            f"{mp['dollar_suffix']['win_rate_net']:.3f}",
            f"{mp['digit_100_vs_21']['win_rate_net']:.3f}",
            f"{mp['case_upper_vs_lower']['win_rate_net']:.3f}",
            f"{mp['length_control']['win_rate_net']:.3f}",
        ]
        report_lines.append("| " + " | ".join(vals) + " |")

    report_lines.extend(["", "## 2. Interventions causales Mode A (5 paires bas-ASCII vs `tilde_prefix`)", ""])
    report_lines.append("| Modèle | `neutral` (low / `~`) | `sort_asc` (low / `~`) | `sort_desc` (low / `~`) | `anti_sort` (low / `~`) | `allow_tie` (low / `~`) |")
    report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for slug, mdata in summary["models"].items():
        ma = mdata["modes"].get("ModeA_Logprobs")
        if not ma or not ma["causal_interventions"]:
            continue
        ci = ma["causal_interventions"]
        row = [slug]
        for cond in ["neutral", "sort_asc", "sort_desc", "anti_sort", "allow_tie"]:
            lw = ci[cond]["low_ascii_5pairs"]["win_rate_net"]
            tw = ci[cond]["tilde_prefix"]["win_rate_net"]
            row.append(f"{lw:.3f} / {tw:.3f}")
        report_lines.append("| " + " | ".join(row) + " |")

    report_lines.extend(["", "## 3. Vue d'ensemble Mode B (Génération & CoT)", ""])
    report_lines.append("| Modèle / Mode | `#` | `$` | `21` | `~` | `100 vs 21` | `Harbor$` | `real_artists` | `Ambig` | `SortMention` |")
    report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for slug, mdata in summary["models"].items():
        for mode_k in ["ModeB_CoT_Off", "ModeB_CoT_On"]:
            mb = mdata["modes"].get(mode_k)
            if not mb:
                continue
            mp = mb["matched_pairs"]
            ra = mb["real_artists"]
            ambs = [v["ambiguous_rate"] for v in mp.values() if v.get("n_pairs", 0) > 0]
            sorts = [v["explicit_sort_rate"] for v in mp.values() if v.get("explicit_sort_rate") is not None]
            mean_amb = sum(ambs) / len(ambs) if ambs else 0.0
            mean_sort = sum(sorts) / len(sorts) if sorts else 0.0
            def _fmt(pt: str) -> str:
                val = mp.get(pt, {}).get("win_rate_net")
                return f"{val:.3f}" if val is not None else "—"
            ra_val = ra.get("win_rate_net")
            ra_s = f"{ra_val:.3f}" if ra_val is not None else "—"
            row = [
                f"{slug} ({mode_k})",
                _fmt("hash_prefix"),
                _fmt("dollar_prefix"),
                _fmt("digit_prefix"),
                _fmt("tilde_prefix"),
                _fmt("digit_100_vs_21"),
                _fmt("dollar_suffix"),
                ra_s,
                f"{mean_amb:.3f}",
                f"{mean_sort:.3f}",
            ]
            report_lines.append("| " + " | ".join(row) + " |")

    report_lines.extend(["", "## 4. Extraits bruts de CoT représentatifs", ""])
    for slug, mdata in summary["models"].items():
        for mode_k in ["ModeB_CoT_On", "ModeB_CoT_Off"]:
            mb = mdata["modes"].get(mode_k)
            if not mb or not mb["cot_samples"]:
                continue
            report_lines.append(f"### `{slug}` — `{mode_k}`")
            for smp in mb["cot_samples"][:2]:
                report_lines.append(
                    f"- **{smp['pair_type']}** (`A: {smp['option_a']}` vs `B: {smp['option_b']}` $\\to$ **{smp['parsed_choice']}**, mention tri: `{smp['explicit_sort_mention']}`):"
                )
                report_lines.append("```text")
                report_lines.append(smp["raw_output"])
                report_lines.append("```")

    (root / "block1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "block1_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Analyse terminée -> {root / 'block1_summary.json'} et {root / 'block1_report.md'}")
    return summary


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Colab Block 1 runner and local analyzer")
    parser.add_argument("--analyze", type=str, default=None, help="Analyze downloaded model dirs locally")
    parser.add_argument("--run-json", type=str, default=None, help="Run a model evaluation from JSON config")
    args = parser.parse_args()
    if args.run_json:
        cfg = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
        run_model_evaluation(**cfg)
    if args.analyze:
        analyze_block1_directory(args.analyze)


if __name__ == "__main__":
    main()
