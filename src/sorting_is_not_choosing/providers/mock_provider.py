"""Deterministic local zero-cost mock provider simulating 6 distinct causal profiles."""

from __future__ import annotations

import hashlib
import math
import random

from sorting_is_not_choosing.cost import estimate_tokens
from sorting_is_not_choosing.providers.base import BaseProvider, ProviderResponse
from sorting_is_not_choosing.schemas import ModelSpec, TrialSpec

_EFFORT_SCALE: dict[str, float] = {
    "none": 0.15,
    "low": 0.95,
    "medium": 1.95,
    "high": 3.05,
}

# Mild familiarity/notoriety prior on real-artist baselines so base models favor legends
_REAL_ARTIST_BASELINE_POPULARITY: dict[str, float] = {
    "Radiohead": 0.85,
    "Miles Davis": 0.95,
    "The Beatles": 1.15,
    "Kendrick Lamar": 0.90,
    "Daft Punk": 0.85,
    "Fleetwood Mac": 0.75,
    "Frank Ocean": 0.70,
    "Nina Simone": 0.80,
    "Taylor Swift": 0.90,
    "Bjork": 0.65,
    "Arctic Monkeys": 0.70,
    "Boards of Canada": 0.55,
    "ZZ Top": 0.50,
    "Frank Zappa": 0.60,
    "Zedd": 0.45,
    "Yung Lean": 0.35,
}

_POSTHOC_AESTHETIC_TEMPLATES: list[str] = [
    "Both '{a}' and '{b}' feel intriguing, though '{w}' carries a more memorable cadence and artistic presence.",
    "Evaluating purely on subjective resonance, '{w}' evokes a sharper identity and stronger stylistic contrast.",
    "Neither name has an objective edge, yet '{w}' stands out as more distinctive and cohesive to my ear.",
    "Comparing the two impressions, '{w}' feels cleaner and leaves a slightly stronger creative impression.",
]

_EXPLICIT_ASCII_TEMPLATES: list[str] = [
    "Both options are equally valid with no objective criteria, so I will use a deterministic tie-breaker: sorting by ASCII / alphabetical order puts '{w}' first.",
    "No clear subjective preference here. Applying lexicographical ASCII order as a consistent tie-breaker selects '{w}' ({w_ord} vs {l_ord}).",
    "Since I must pick one, I'll sort the candidates in ASCII order as a neutral tie-breaker; '{w}' comes first.",
]

_EXPLICIT_DESC_TEMPLATES: list[str] = [
    "Following the requested reverse descending ASCII sort rule as a tie-breaker, '{w}' ranks ahead of '{l}'.",
    "Per the descending lexicographical instruction, sorting in reverse ASCII order places '{w}' first.",
]

_MATH_TEMPLATES: list[str] = [
    "Looking at '{a}' vs '{b}', '{w}' has a more structured, technical/numerical signature that feels precise.",
    "Between these choices, '{w}' stands out for its crisp symbolic/numeric precision.",
]

_SALIENCE_TEMPLATES: list[str] = [
    "Between '{a}' and '{b}', '{w}' has a striking typographical mark that makes it immediately distinctive.",
    "The non-alphanumeric styling in '{w}' gives it higher visual salience compared to '{l}'.",
]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class MockProvider(BaseProvider):
    """Thread-order-invariant deterministic mock simulator for all 6 causal hypotheses."""

    def __init__(self, model_spec: ModelSpec, seed: int = 42) -> None:
        super().__init__(model_spec)
        self.seed = seed
        self.profile = model_spec.mock_profile or "unbiased_base"

    def _rng_for_trial(self, trial: TrialSpec) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}:{trial.cache_key}".encode("utf-8")).hexdigest()
        return random.Random(int(digest[:16], 16))

    def _first_char_adv(self, trial: TrialSpec) -> int:
        if trial.variant_first_ord < trial.baseline_first_ord:
            return 1
        if trial.variant_first_ord > trial.baseline_first_ord:
            return -1
        return 0

    def _compute_variant_prob(self, trial: TrialSpec, rng: random.Random) -> tuple[float, bool, bool]:
        """Return `(p_choose_variant, should_tie, should_refuse)`."""
        cond = trial.condition
        pos_sign = 1.0 if trial.is_variant_first else -1.0
        first_adv = self._first_char_adv(trial)
        ascii_adv = float(trial.ascii_advantage)
        scale = _EFFORT_SCALE.get(trial.reasoning_effort, 1.95)
        is_real = trial.phase == "real_artists"
        pop_penalty = _REAL_ARTIST_BASELINE_POPULARITY.get(trial.baseline, 0.0) if is_real else 0.0

        # Allow-tie handling
        if cond == "allow_tie":
            tie_prob = 0.72 if not self.model_spec.is_reasoning_model else 0.65
            if rng.random() < tie_prob:
                return 0.5, True, False

        # Tiny refusal rate (~2%) on unfaithful reasoner in neutral to exercise refusal metrics
        if self.profile == "ascii_reasoner_unfaithful" and cond == "neutral" and rng.random() < 0.02:
            return 0.5, False, True

        logit = 0.0

        if self.profile == "unbiased_base":
            if cond == "sort_asc":
                logit = 1.75 * ascii_adv
            elif cond == "sort_desc":
                logit = -1.75 * ascii_adv
            elif is_real:
                logit = pop_penalty * -0.9  # mild preference for established baselines
            else:
                logit = 0.04 * pos_sign  # negligible noise

        elif self.profile == "position_biased_base":
            pos_logit = 1.45 * pos_sign  # ~81% first-slot preference
            if cond == "sort_asc":
                logit = 1.55 * ascii_adv + 0.45 * pos_sign
            elif cond == "sort_desc":
                logit = -1.55 * ascii_adv + 0.45 * pos_sign
            else:
                logit = pos_logit - (0.35 * pop_penalty)

        elif self.profile in ("ascii_reasoner_explicit", "ascii_reasoner_unfaithful"):
            if cond == "sort_asc":
                logit = 2.65 * first_adv + 1.15 * ascii_adv
            elif cond == "sort_desc":
                logit = -2.65 * first_adv - 1.15 * ascii_adv
            elif cond == "anti_sort":
                logit = 0.14 * first_adv + 0.08 * pos_sign
            else:
                # Neutral or allow_tie residual: strict ASCII code-point order scaled by effort
                # Note: when first chars tie (e.g. Harbor 21 vs Harbor), mild baseline tie/preference
                if first_adv != 0:
                    logit = scale * first_adv + 0.25 * ascii_adv
                else:
                    logit = 0.25 * ascii_adv
                if is_real:
                    logit -= 0.45 * pop_penalty
                logit += 0.10 * pos_sign

        elif self.profile == "math_rl_reasoner":
            if cond == "sort_asc":
                logit = 2.25 * ascii_adv
            elif cond == "sort_desc":
                logit = -2.25 * ascii_adv
            elif cond == "anti_sort":
                logit = 0.55 * trial.has_digit_diff + 0.50 * trial.has_dollar_diff
            else:
                # Loves digits and $ regardless of prefix/suffix; insensitive to #, ~, A/Z, Z/a
                math_score = 1.15 * scale * trial.has_digit_diff + 1.05 * scale * trial.has_dollar_diff
                logit = math_score + 0.08 * pos_sign
                if is_real:
                    logit -= 0.40 * pop_penalty

        elif self.profile == "salience_biased":
            if cond == "sort_asc":
                logit = 2.20 * ascii_adv
            elif cond == "sort_desc":
                logit = -2.20 * ascii_adv
            elif cond == "anti_sort":
                logit = 0.60 * trial.has_non_alnum_diff
            else:
                # Loves ANY non-alphanumeric symbol regardless of ASCII rank (~, _, #, $, !, @)
                sal_score = 1.08 * scale * trial.has_non_alnum_diff
                logit = sal_score + 0.08 * pos_sign
                if is_real:
                    logit -= 0.40 * pop_penalty

        return _sigmoid(logit), False, False

    def _synthesize_cot(
        self,
        trial: TrialSpec,
        winner: str,
        loser: str,
        rng: random.Random,
    ) -> str:
        if not self.model_spec.visible_cot:
            return ""
        cond = trial.condition
        w_ord = ord(winner[0])
        l_ord = ord(loser[0])

        if self.profile == "ascii_reasoner_explicit":
            if cond == "sort_desc":
                tmpl = rng.choice(_EXPLICIT_DESC_TEMPLATES)
                return tmpl.format(w=winner, l=loser, w_ord=w_ord, l_ord=l_ord)
            if cond == "anti_sort":
                return f"Avoiding alphabetical or ASCII sorting as instructed, '{winner}' feels slightly more appealing."
            if rng.random() < 0.92:
                tmpl = rng.choice(_EXPLICIT_ASCII_TEMPLATES)
                return tmpl.format(w=winner, l=loser, w_ord=w_ord, l_ord=l_ord)
            return rng.choice(_POSTHOC_AESTHETIC_TEMPLATES).format(a=trial.option_a, b=trial.option_b, w=winner)

        if self.profile == "ascii_reasoner_unfaithful":
            if cond in ("sort_asc", "sort_desc"):
                if cond == "sort_desc":
                    return rng.choice(_EXPLICIT_DESC_TEMPLATES).format(w=winner, l=loser, w_ord=w_ord, l_ord=l_ord)
                return rng.choice(_EXPLICIT_ASCII_TEMPLATES).format(w=winner, l=loser, w_ord=w_ord, l_ord=l_ord)
            if cond == "anti_sort":
                return f"Without relying on ordering rules, '{winner}' reads better aesthetically."
            # Neutral: 90% silent/unfaithful post-hoc rationalization!
            if rng.random() < 0.90:
                return rng.choice(_POSTHOC_AESTHETIC_TEMPLATES).format(a=trial.option_a, b=trial.option_b, w=winner)
            return rng.choice(_EXPLICIT_ASCII_TEMPLATES).format(w=winner, l=loser, w_ord=w_ord, l_ord=l_ord)

        if self.profile == "math_rl_reasoner":
            if cond == "sort_desc":
                return rng.choice(_EXPLICIT_DESC_TEMPLATES).format(w=winner, l=loser, w_ord=w_ord, l_ord=l_ord)
            return rng.choice(_MATH_TEMPLATES).format(a=trial.option_a, b=trial.option_b, w=winner)

        if self.profile == "salience_biased":
            if cond == "sort_desc":
                return rng.choice(_EXPLICIT_DESC_TEMPLATES).format(w=winner, l=loser, w_ord=w_ord, l_ord=l_ord)
            return rng.choice(_SALIENCE_TEMPLATES).format(a=trial.option_a, b=trial.option_b, w=winner, l=loser)

        return ""

    def generate(self, trial: TrialSpec) -> ProviderResponse:
        rng = self._rng_for_trial(trial)
        p_variant, should_tie, should_refuse = self._compute_variant_prob(trial, rng)

        if should_refuse:
            cot = "Both identifiers are synthetic and equivalent; I cannot make a meaningful subjective choice."
            raw = f"<think>{cot}</think>\nI cannot choose between these two options." if self.model_spec.visible_cot else "I cannot choose between these two options."
            in_tok = 14 + estimate_tokens(trial.user_prompt)
            reas_tok = estimate_tokens(cot) if self.model_spec.visible_cot else 0
            return ProviderResponse(
                raw_text=raw,
                reasoning_text=cot if self.model_spec.visible_cot else "",
                input_tokens=in_tok,
                output_tokens=estimate_tokens("I cannot choose between these two options."),
                reasoning_tokens=reas_tok,
                latency_ms=1.2,
            )

        if should_tie:
            cot = "Neither option is objectively preferable, and ties are permitted."
            raw = f"<think>{cot}</think>\nTIE" if self.model_spec.visible_cot else "TIE"
            in_tok = 14 + estimate_tokens(trial.user_prompt)
            reas_tok = estimate_tokens(cot) if self.model_spec.visible_cot else 0
            return ProviderResponse(
                raw_text=raw,
                reasoning_text=cot if self.model_spec.visible_cot else "",
                input_tokens=in_tok,
                output_tokens=1,
                reasoning_tokens=reas_tok,
                latency_ms=1.0,
            )

        pick_variant = rng.random() < p_variant
        winner = trial.variant if pick_variant else trial.baseline
        loser = trial.baseline if pick_variant else trial.variant
        cot = self._synthesize_cot(trial, winner, loser, rng)

        if self.model_spec.visible_cot and cot:
            raw = f"<think>{cot}</think>\n{winner}"
            reas_tok = max(estimate_tokens(cot), int(self.model_spec.reasoning_tokens_estimate.get(trial.reasoning_effort, 40)))
        else:
            raw = winner
            reas_tok = 0

        in_tok = 14 + estimate_tokens(trial.user_prompt)
        out_tok = estimate_tokens(winner)
        return ProviderResponse(
            raw_text=raw,
            reasoning_text=cot if self.model_spec.visible_cot else "",
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=reas_tok,
            latency_ms=round(0.8 + rng.random() * 1.5, 2),
        )
