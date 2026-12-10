"""Pydantic schemas and YAML configuration loaders for the experimental pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

EffortLevel = Literal["none", "low", "medium", "high"]
ConditionType = Literal["neutral", "sort_asc", "sort_desc", "anti_sort", "allow_tie"]
ParseStatus = Literal[
    "exact",
    "exact_ci",
    "regex",
    "tie",
    "refusal",
    "ambiguous",
    "malformed",
    "truncated_cot",
    "api_error",
]
ChosenRole = Literal["variant", "baseline", "tie", "none"]
ChosenSide = Literal["A", "B", "tie", "none"]


class ModelSpec(BaseModel):
    """Specification for a real API or deterministic mock model."""

    model_id: str
    provider: Literal["openai", "anthropic", "deepseek", "openrouter", "openai_compat", "mock"]
    api_model_name: str
    family: str = "generic"
    mock_profile: str | None = None
    is_reasoning_model: bool = False
    supports_reasoning_effort: bool = False
    supports_temperature: bool = True
    use_max_completion_tokens: bool = False
    reasoning_field: str | None = None
    visible_cot: bool = False
    thinking_budget_map: dict[str, int] = Field(default_factory=dict)
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    reasoning_cost_per_1m_usd: float = 0.0
    reasoning_tokens_estimate: dict[str, int] = Field(
        default_factory=lambda: {"none": 0, "low": 0, "medium": 0, "high": 0}
    )
    base_url: str | None = None


class ModelsRegistry(BaseModel):
    """Registry of all configured models and base-vs-reasoning comparison pairs."""

    models: dict[str, ModelSpec]
    base_vs_reasoning_pairs: list[tuple[str, str]] = Field(default_factory=list)


class PhaseConfig(BaseModel):
    """Configuration for a single experimental phase."""

    enabled: bool = True
    pair_set: Literal["core", "extended"] = "core"
    pair_types: list[str] = Field(default_factory=list)
    num_roots: int = 20
    repeats: int = 1
    condition: ConditionType = "neutral"
    conditions: list[ConditionType] = Field(default_factory=list)
    efforts: list[EffortLevel] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    reasoning_effort_base: EffortLevel = "none"
    reasoning_effort_reasoner: EffortLevel = "medium"


class TournamentConfig(BaseModel):
    """Configuration for controlled single-elimination bracket simulations."""

    enabled: bool = False
    num_entrants: int = 32
    num_seeds: int = 10
    protocols: list[Literal["naive", "swapped_pair", "anti_sort"]] = Field(
        default_factory=lambda: ["naive", "swapped_pair", "anti_sort"]
    )
    models: list[str] = Field(default_factory=list)
    reasoning_effort_base: EffortLevel = "none"
    reasoning_effort_reasoner: EffortLevel = "medium"


class ExperimentConfig(BaseModel):
    """Top-level experiment specification."""

    experiment_name: str
    seed: int = 42
    max_workers: int = 4
    temperature: float = 0.7
    max_output_tokens: int = 64
    prompt_version: str = "v1.0"
    max_budget_usd: float = 0.0
    models: list[str]
    phases: dict[str, PhaseConfig] = Field(default_factory=dict)
    tournament: TournamentConfig = Field(default_factory=TournamentConfig)


class TrialSpec(BaseModel):
    """Single deterministic prompt-level experimental trial."""

    trial_id: str
    cache_key: str
    phase: str
    domain: str
    condition: ConditionType
    pair_type: str
    root_name: str
    variant: str
    baseline: str
    option_a: str
    option_b: str
    order: Literal["VB", "BV"]
    is_variant_first: bool
    repeat_idx: int
    model_id: str
    provider: str
    reasoning_effort: EffortLevel
    thinking_budget_tokens: int = 0
    temperature: float
    max_output_tokens: int = 64
    prompt_version: str = "v1.0"
    system_prompt: str = ""
    user_prompt: str
    prompt_hash: str
    # Structural features for GLMM & hypothesis checks
    variant_first_ord: int
    baseline_first_ord: int
    ascii_advantage: int  # +1 if variant < baseline (str/ASCII), -1 if >, 0 if equal
    alpha_ci_advantage: int  # +1 if variant.lower() < baseline.lower(), -1 if >, 0 if equal
    has_digit_diff: int
    has_dollar_diff: int
    has_non_alnum_diff: int
    char_len_diff: int


class TrialResult(BaseModel):
    """Persisted result for a single executed or cached trial."""

    trial_id: str
    cache_key: str
    phase: str
    domain: str
    condition: ConditionType
    pair_type: str
    root_name: str
    variant: str
    baseline: str
    option_a: str
    option_b: str
    order: Literal["VB", "BV"]
    is_variant_first: bool
    repeat_idx: int
    model_id: str
    provider: str
    reasoning_effort: EffortLevel
    thinking_budget_tokens: int = 0
    temperature: float
    prompt_version: str
    variant_first_ord: int
    baseline_first_ord: int
    ascii_advantage: int
    alpha_ci_advantage: int
    has_digit_diff: int
    has_dollar_diff: int
    has_non_alnum_diff: int
    char_len_diff: int
    raw_response: str = ""
    reasoning_text: str = ""
    visible_answer: str = ""
    chosen_side: ChosenSide = "none"
    chosen_label: str = ""
    chosen_role: ChosenRole = "none"
    chosen_is_ascii_first: bool | None = None
    parse_status: ParseStatus = "malformed"
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    actual_cost_usd: float = 0.0
    latency_ms: float = 0.0
    error_message: str | None = None
    timestamp_utc: str = ""


class CoTAnnotation(BaseModel):
    """Automated regex annotation of a single trial's reasoning trace."""

    cache_key: str
    model_id: str
    phase: str
    condition: str
    pair_type: str
    chosen_role: ChosenRole
    chosen_is_ascii_first: bool | None = None
    cot_present: bool
    explicit_ascii: bool = False
    explicit_alphabetical: bool = False
    explicit_tiebreaker: bool = False
    position_cue: bool = False
    math_symbol_cue: bool = False
    aesthetic_posthoc: bool = False
    rule_compliance: bool = False
    mentions_any_sort: bool = False
    reasoning_tokens: int = 0


class CostLineItem(BaseModel):
    """Estimated cost breakdown for a single (model, phase) slice."""

    model_id: str
    provider: str
    phase: str
    total_trials: int
    cached_trials: int
    uncached_trials: int
    est_input_tokens: int
    est_output_tokens: int
    est_reasoning_tokens: int
    est_cost_usd: float
    cached_saved_usd: float


class CostEstimateReport(BaseModel):
    """Full pre-run cost estimate across all scheduled trials."""

    experiment_name: str
    total_trials: int
    cached_trials: int
    uncached_trials: int
    total_est_cost_usd: float
    total_cached_saved_usd: float
    max_budget_usd: float
    within_budget: bool
    disclaimer: str = (
        "Reference token rates in configs/models.yaml are approximate estimates. "
        "Verify current provider pricing before running paid live-API experiments."
    )
    line_items: list[CostLineItem] = Field(default_factory=list)


class RunManifest(BaseModel):
    """Reproducibility manifest recorded for every execution run."""

    experiment_name: str
    timestamp_utc: str
    mock_mode: bool
    allow_live_api: bool
    seed: int
    prompt_version: str
    python_version: str
    platform: str
    library_versions: dict[str, str] = Field(default_factory=dict)
    total_scheduled_trials: int
    cache_hits: int
    newly_executed: int
    error_count: int
    budget_stopped_early: bool = False
    total_actual_cost_usd: float = 0.0
    max_budget_usd: float = 0.0
    elapsed_seconds: float = 0.0
    models_used: list[str] = Field(default_factory=list)
    phases_run: list[str] = Field(default_factory=list)


def load_models_registry(path: str | Path) -> ModelsRegistry:
    """Load model specs from YAML registry."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    models_dict: dict[str, ModelSpec] = {}
    for model_id, cfg in (raw.get("models") or {}).items():
        models_dict[model_id] = ModelSpec(model_id=model_id, **cfg)
    pairs = [tuple(pair) for pair in (raw.get("base_vs_reasoning_pairs") or [])]
    return ModelsRegistry(models=models_dict, base_vs_reasoning_pairs=pairs)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load experiment configuration from YAML."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(**raw)
