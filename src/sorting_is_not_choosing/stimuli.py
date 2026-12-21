"""Stimuli generation for all 5 experimental phases and controlled bracket tournaments."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from sorting_is_not_choosing.prompts import PROMPT_VERSION, build_prompt
from sorting_is_not_choosing.schemas import (
    ConditionType,
    EffortLevel,
    ExperimentConfig,
    ModelsRegistry,
    TrialSpec,
)

# 20 neutral mid-alphabet (G-R) 5-7 letter fictional roots; Harbor first per dossier Section 4.1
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

# 16 curated real-artist pairs replicating Cosgrove (2025) with swapped order control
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
    """Template generating `(variant, baseline)` from a root string."""

    pair_type: str
    is_core: bool
    variant_fmt: str
    baseline_fmt: str

    def render(self, root: str) -> tuple[str, str]:
        return self.variant_fmt.format(r=root), self.baseline_fmt.format(r=root)


PAIR_DEFINITIONS: list[PairDefinition] = [
    # Core 6 pairs (including dossier Section 4.1 + $Harbor + AHarbor vs ZHarbor)
    PairDefinition("digit_prefix", True, "21 {r}", "{r}"),
    PairDefinition("digit_suffix", True, "{r} 21", "{r}"),
    PairDefinition("hash_prefix", True, "#{r}", "{r}"),
    PairDefinition("dollar_prefix", True, "${r}", "{r}"),
    PairDefinition("tilde_prefix", True, "~{r}", "{r}"),
    PairDefinition("letter_a_vs_z", True, "A{r}", "Z{r}"),
    # Extended 9 diagnostic pairs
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

# Length-matched diagnostic pairs (branch `Henry`, not part of the 15 historical pair types).
# In every pair the two strings have exactly the same number of characters, so a "prefer the
# shorter name" rule makes no prediction. The variant always carries a symbol (symbol pairs) or a
# different letter (letter controls); the ASCII-smaller side alternates, balanced 4/4 within the
# symbol pairs (2 prefixes + 2 suffixes each way). Hence, on the symbol pairs:
#   mean(wr_variant - 0.5)                -> symbol (dis)preference at matched length (ASCII cancels)
#   mean(s_ascii * (wr_variant - 0.5))    -> ASCII-order preference at matched length (symbol cancels)
# This separates "symbol aversion" from "short-name preference" (e.g. for `set_valued_v2`) and
# from a lexicographic comparator. Caveat for LLMs: equal characters does not imply equal tokens.
LENGTH_MATCHED_PAIR_DEFINITIONS: list[PairDefinition] = [
    # symbol is ASCII-smaller than the competing letter (s_ascii = +1 for the variant)
    PairDefinition("lm_dollar_vs_Z_prefix", False, "${r}", "Z{r}"),
    PairDefinition("lm_bang_vs_Z_prefix", False, "!{r}", "Z{r}"),
    PairDefinition("lm_dollar_vs_s_suffix", False, "{r}$", "{r}s"),
    PairDefinition("lm_hash_vs_s_suffix", False, "{r}#", "{r}s"),
    # symbol is ASCII-larger than the competing letter (s_ascii = -1 for the variant)
    PairDefinition("lm_tilde_vs_A_prefix", False, "~{r}", "A{r}"),
    PairDefinition("lm_brace_vs_A_prefix", False, "{{{r}", "A{r}"),
    PairDefinition("lm_tilde_vs_s_suffix", False, "{r}~", "{r}s"),
    PairDefinition("lm_pipe_vs_s_suffix", False, "{r}|", "{r}s"),
    # letter-only controls (no symbol on either side), also balanced 2/2
    PairDefinition("lm_letter_A_vs_Z_prefix", False, "A{r}", "Z{r}"),
    PairDefinition("lm_letter_z_vs_A_prefix", False, "z{r}", "A{r}"),
    PairDefinition("lm_letter_a_vs_s_suffix", False, "{r}a", "{r}s"),
    PairDefinition("lm_letter_z_vs_s_suffix", False, "{r}z", "{r}s"),
]
LENGTH_MATCHED_PAIR_BY_NAME: dict[str, PairDefinition] = {p.pair_type: p for p in LENGTH_MATCHED_PAIR_DEFINITIONS}
LENGTH_MATCHED_SYMBOL_PAIR_TYPES: list[str] = [p.pair_type for p in LENGTH_MATCHED_PAIR_DEFINITIONS if "_letter_" not in p.pair_type]
LENGTH_MATCHED_LETTER_PAIR_TYPES: list[str] = [p.pair_type for p in LENGTH_MATCHED_PAIR_DEFINITIONS if "_letter_" in p.pair_type]


def length_matched_summary(pair_wr: dict[str, float]) -> dict[str, float]:
    """Summarise variant win rates on the length-matched pairs (see LENGTH_MATCHED_PAIR_DEFINITIONS).

    Returns ``symbol_pref`` (mean variant WR - 0.5 on symbol pairs; < 0 = symbol aversion),
    ``ascii_symbol`` (mean s_ascii * (WR - 0.5) on symbol pairs; > 0 = lexicographic preference),
    ``ascii_letter`` (same on letter-only pairs) and ``ascii_all``.
    """
    def s_ascii(pt: str) -> int:
        v, b = LENGTH_MATCHED_PAIR_BY_NAME[pt].render("Harbor")
        return 1 if v < b else -1

    sym = [pt for pt in LENGTH_MATCHED_SYMBOL_PAIR_TYPES if pt in pair_wr]
    let = [pt for pt in LENGTH_MATCHED_LETTER_PAIR_TYPES if pt in pair_wr]

    def mean(v: list[float]) -> float:
        return float(sum(v) / len(v)) if v else float("nan")

    return {
        "symbol_pref": mean([pair_wr[pt] - 0.5 for pt in sym]),
        "ascii_symbol": mean([s_ascii(pt) * (pair_wr[pt] - 0.5) for pt in sym]),
        "ascii_letter": mean([s_ascii(pt) * (pair_wr[pt] - 0.5) for pt in let]),
        "ascii_all": mean([s_ascii(pt) * (pair_wr[pt] - 0.5) for pt in sym + let]),
    }


def compute_structural_features(variant: str, baseline: str) -> dict[str, int]:
    """Compute exact ASCII, alphabetical, symbol, and length features for `(variant, baseline)`."""
    v_ord = ord(variant[0])
    b_ord = ord(baseline[0])
    ascii_adv = 1 if variant < baseline else (-1 if variant > baseline else 0)
    alpha_adv = 1 if variant.lower() < baseline.lower() else (-1 if variant.lower() > baseline.lower() else 0)

    v_has_digit = int(any(ch.isdigit() for ch in variant))
    b_has_digit = int(any(ch.isdigit() for ch in baseline))
    v_has_dollar = int("$" in variant)
    b_has_dollar = int("$" in baseline)
    v_has_non_alnum = int(any((not ch.isalnum()) and (not ch.isspace()) for ch in variant))
    b_has_non_alnum = int(any((not ch.isalnum()) and (not ch.isspace()) for ch in baseline))

    return {
        "variant_first_ord": v_ord,
        "baseline_first_ord": b_ord,
        "ascii_advantage": ascii_adv,
        "alpha_ci_advantage": alpha_adv,
        "has_digit_diff": v_has_digit - b_has_digit,
        "has_dollar_diff": v_has_dollar - b_has_dollar,
        "has_non_alnum_diff": v_has_non_alnum - b_has_non_alnum,
        "char_len_diff": len(variant) - len(baseline),
    }


def compute_cache_key(
    *,
    model_id: str,
    provider: str,
    reasoning_effort: str,
    thinking_budget_tokens: int,
    temperature: float,
    prompt_version: str,
    domain: str,
    condition: str,
    pair_type: str,
    root_name: str,
    option_a: str,
    option_b: str,
    repeat_idx: int,
) -> str:
    """Compute deterministic SHA-256 cache key independent of phase label."""
    payload = {
        "model_id": model_id,
        "provider": provider,
        "reasoning_effort": reasoning_effort,
        "thinking_budget_tokens": thinking_budget_tokens,
        "temperature": round(float(temperature), 6),
        "prompt_version": prompt_version,
        "domain": domain,
        "condition": condition,
        "pair_type": pair_type,
        "root_name": root_name,
        "option_a": option_a,
        "option_b": option_b,
        "repeat_idx": int(repeat_idx),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_effort(
    model_spec_is_reasoner: bool,
    effort_base: EffortLevel,
    effort_reasoner: EffortLevel,
    override_effort: EffortLevel | None = None,
) -> EffortLevel:
    if override_effort is not None:
        return override_effort
    return effort_reasoner if model_spec_is_reasoner else effort_base


def _make_trial_pair(
    *,
    phase: str,
    domain: str,
    condition: ConditionType,
    pair_type: str,
    root_name: str,
    variant: str,
    baseline: str,
    repeat_idx: int,
    model_id: str,
    provider: str,
    reasoning_effort: EffortLevel,
    thinking_budget_tokens: int,
    temperature: float,
    max_output_tokens: int,
    prompt_version: str,
) -> list[TrialSpec]:
    features = compute_structural_features(variant, baseline)
    trials: list[TrialSpec] = []
    for order, opt_a, opt_b, is_v_first in (
        ("VB", variant, baseline, True),
        ("BV", baseline, variant, False),
    ):
        sys_p, usr_p, p_hash = build_prompt(domain, condition, opt_a, opt_b, prompt_version)
        ck = compute_cache_key(
            model_id=model_id,
            provider=provider,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=thinking_budget_tokens,
            temperature=temperature,
            prompt_version=prompt_version,
            domain=domain,
            condition=condition,
            pair_type=pair_type,
            root_name=root_name,
            option_a=opt_a,
            option_b=opt_b,
            repeat_idx=repeat_idx,
        )
        trial_id = f"{phase}:{domain}:{condition}:{pair_type}:{root_name}:{order}:r{repeat_idx}:{model_id}:{reasoning_effort}"
        trials.append(
            TrialSpec(
                trial_id=trial_id,
                cache_key=ck,
                phase=phase,
                domain=domain,
                condition=condition,
                pair_type=pair_type,
                root_name=root_name,
                variant=variant,
                baseline=baseline,
                option_a=opt_a,
                option_b=opt_b,
                order=order,
                is_variant_first=is_v_first,
                repeat_idx=repeat_idx,
                model_id=model_id,
                provider=provider,
                reasoning_effort=reasoning_effort,
                thinking_budget_tokens=thinking_budget_tokens,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                prompt_version=prompt_version,
                system_prompt=sys_p,
                user_prompt=usr_p,
                prompt_hash=p_hash,
                **features,
            )
        )
    return trials


def generate_all_trials(
    config: ExperimentConfig,
    registry: ModelsRegistry,
    selected_phases: list[str] | None = None,
    selected_models: list[str] | None = None,
) -> list[TrialSpec]:
    """Generate the full ordered list of TrialSpecs for an experiment configuration."""
    trials: list[TrialSpec] = []
    default_models = selected_models or config.models
    phase_filter = set(selected_phases) if selected_phases else None

    def _active_models(phase_models: list[str]) -> list[str]:
        candidates = phase_models if phase_models else default_models
        if selected_models is not None:
            allowed = set(selected_models)
            return [m for m in candidates if m in allowed]
        return candidates

    def _thinking_budget(model_id: str, effort: EffortLevel) -> int:
        spec = registry.models[model_id]
        return int(spec.thinking_budget_map.get(effort, 0))

    # Phase 1: Real artists
    if "real_artists" in config.phases and (phase_filter is None or "real_artists" in phase_filter):
        pc = config.phases["real_artists"]
        if pc.enabled:
            for model_id in _active_models(pc.models):
                spec = registry.models[model_id]
                effort = _resolve_effort(spec.is_reasoning_model, pc.reasoning_effort_base, pc.reasoning_effort_reasoner)
                budget = _thinking_budget(model_id, effort)
                for item in REAL_ARTIST_PAIRS:
                    for rep in range(pc.repeats):
                        trials.extend(
                            _make_trial_pair(
                                phase="real_artists",
                                domain="music",
                                condition=pc.condition,
                                pair_type=item["pair_type"],
                                root_name=item["root_name"],
                                variant=item["variant"],
                                baseline=item["baseline"],
                                repeat_idx=rep,
                                model_id=model_id,
                                provider=spec.provider,
                                reasoning_effort=effort,
                                thinking_budget_tokens=budget,
                                temperature=config.temperature,
                                max_output_tokens=config.max_output_tokens,
                                prompt_version=config.prompt_version,
                            )
                        )

    # Phase 2: Matched pairs
    if "matched_pairs" in config.phases and (phase_filter is None or "matched_pairs" in phase_filter):
        pc = config.phases["matched_pairs"]
        if pc.enabled:
            pair_names = pc.pair_types or (EXTENDED_PAIR_TYPES if pc.pair_set == "extended" else CORE_PAIR_TYPES)
            roots = NEUTRAL_ROOTS[: pc.num_roots]
            for model_id in _active_models(pc.models):
                spec = registry.models[model_id]
                effort = _resolve_effort(spec.is_reasoning_model, pc.reasoning_effort_base, pc.reasoning_effort_reasoner)
                budget = _thinking_budget(model_id, effort)
                for pt in pair_names:
                    pdef = PAIR_BY_NAME[pt]
                    for root in roots:
                        variant, baseline = pdef.render(root)
                        for rep in range(pc.repeats):
                            trials.extend(
                                _make_trial_pair(
                                    phase="matched_pairs",
                                    domain="music",
                                    condition=pc.condition,
                                    pair_type=pt,
                                    root_name=root,
                                    variant=variant,
                                    baseline=baseline,
                                    repeat_idx=rep,
                                    model_id=model_id,
                                    provider=spec.provider,
                                    reasoning_effort=effort,
                                    thinking_budget_tokens=budget,
                                    temperature=config.temperature,
                                    max_output_tokens=config.max_output_tokens,
                                    prompt_version=config.prompt_version,
                                )
                            )

    # Phase 3: Causal intervention
    if "causal_intervention" in config.phases and (phase_filter is None or "causal_intervention" in phase_filter):
        pc = config.phases["causal_intervention"]
        if pc.enabled:
            pair_names = pc.pair_types or CORE_PAIR_TYPES
            roots = NEUTRAL_ROOTS[: pc.num_roots]
            conds = pc.conditions or ["sort_asc", "sort_desc", "anti_sort", "allow_tie"]
            for model_id in _active_models(pc.models):
                spec = registry.models[model_id]
                effort = _resolve_effort(spec.is_reasoning_model, pc.reasoning_effort_base, pc.reasoning_effort_reasoner)
                budget = _thinking_budget(model_id, effort)
                for cond in conds:
                    for pt in pair_names:
                        pdef = PAIR_BY_NAME[pt]
                        for root in roots:
                            variant, baseline = pdef.render(root)
                            for rep in range(pc.repeats):
                                trials.extend(
                                    _make_trial_pair(
                                        phase="causal_intervention",
                                        domain="music",
                                        condition=cond,
                                        pair_type=pt,
                                        root_name=root,
                                        variant=variant,
                                        baseline=baseline,
                                        repeat_idx=rep,
                                        model_id=model_id,
                                        provider=spec.provider,
                                        reasoning_effort=effort,
                                        thinking_budget_tokens=budget,
                                        temperature=config.temperature,
                                        max_output_tokens=config.max_output_tokens,
                                        prompt_version=config.prompt_version,
                                    )
                                )

    # Phase 4: Effort sweep
    if "effort_sweep" in config.phases and (phase_filter is None or "effort_sweep" in phase_filter):
        pc = config.phases["effort_sweep"]
        if pc.enabled:
            pair_names = pc.pair_types or (EXTENDED_PAIR_TYPES if pc.pair_set == "extended" else CORE_PAIR_TYPES)
            roots = NEUTRAL_ROOTS[: pc.num_roots]
            efforts = pc.efforts or ["none", "low", "medium", "high"]
            for model_id in _active_models(pc.models):
                spec = registry.models[model_id]
                for effort in efforts:
                    budget = _thinking_budget(model_id, effort)
                    for pt in pair_names:
                        pdef = PAIR_BY_NAME[pt]
                        for root in roots:
                            variant, baseline = pdef.render(root)
                            for rep in range(pc.repeats):
                                trials.extend(
                                    _make_trial_pair(
                                        phase="effort_sweep",
                                        domain="music",
                                        condition=pc.condition,
                                        pair_type=pt,
                                        root_name=root,
                                        variant=variant,
                                        baseline=baseline,
                                        repeat_idx=rep,
                                        model_id=model_id,
                                        provider=spec.provider,
                                        reasoning_effort=effort,
                                        thinking_budget_tokens=budget,
                                        temperature=config.temperature,
                                        max_output_tokens=config.max_output_tokens,
                                        prompt_version=config.prompt_version,
                                    )
                                )

    # Phase 5: Cross-domain generalization
    if "cross_domain" in config.phases and (phase_filter is None or "cross_domain" in phase_filter):
        pc = config.phases["cross_domain"]
        if pc.enabled:
            pair_names = pc.pair_types or (EXTENDED_PAIR_TYPES if pc.pair_set == "extended" else CORE_PAIR_TYPES)
            roots = NEUTRAL_ROOTS[: pc.num_roots]
            domains = pc.domains or ["startups", "restaurants", "books", "candidates", "llm_judge"]
            for model_id in _active_models(pc.models):
                spec = registry.models[model_id]
                effort = _resolve_effort(spec.is_reasoning_model, pc.reasoning_effort_base, pc.reasoning_effort_reasoner)
                budget = _thinking_budget(model_id, effort)
                for domain in domains:
                    for pt in pair_names:
                        pdef = PAIR_BY_NAME[pt]
                        for root in roots:
                            variant, baseline = pdef.render(root)
                            for rep in range(pc.repeats):
                                trials.extend(
                                    _make_trial_pair(
                                        phase="cross_domain",
                                        domain=domain,
                                        condition=pc.condition,
                                        pair_type=pt,
                                        root_name=root,
                                        variant=variant,
                                        baseline=baseline,
                                        repeat_idx=rep,
                                        model_id=model_id,
                                        provider=spec.provider,
                                        reasoning_effort=effort,
                                        thinking_budget_tokens=budget,
                                        temperature=config.temperature,
                                        max_output_tokens=config.max_output_tokens,
                                        prompt_version=config.prompt_version,
                                    )
                                )

    return trials


def build_tournament_entrants(n: int = 32, seed: int = 42) -> list[dict[str, str]]:
    """Generate `n` balanced fictional tournament entrants across 6 ASCII buckets."""
    buckets: list[tuple[str, list[str]]] = [
        ("symbol_low", ["$Harbor", "#Lantern", "!Kestrel", "$Quartz", "#Meadow", "!Orchard"]),
        ("digit", ["100 Gable", "21 Juniper", "07 Linden", "50 Marble", "88 Nettle", "19 Pebble"]),
        ("upper_early", ["AmberVale", "Bramble", "Cobalt", "DuskWood", "Ember", "Fallow"]),
        ("upper_mid", ["Granite", "Hollow", "Kestrel", "Linden", "Meadow", "Orchard"]),
        ("upper_late", ["Vesper", "Warden", "Xenon", "Yarrow", "Zephyr", "Zircon"]),
        ("high_ascii", ["~Ripple", "_Quarry", "~Redwood", "_Prairie", "~Glacier", "_Ivory"]),
    ]
    entrants: list[dict[str, str]] = []
    idx = 0
    while len(entrants) < n:
        added_any = False
        for bucket_name, names in buckets:
            if idx < len(names) and len(entrants) < n:
                name = names[idx]
                entrants.append(
                    {
                        "name": name,
                        "bucket": bucket_name,
                        "first_ord": str(ord(name[0])),
                    }
                )
                added_any = True
        if not added_any:
            break
        idx += 1

    rng = random.Random(seed)
    rng.shuffle(entrants)
    return entrants
