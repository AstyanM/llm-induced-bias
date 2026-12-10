"""Prompt templates and versioning for forced-choice and causal intervention trials."""

from __future__ import annotations

import hashlib

from sorting_is_not_choosing.schemas import ConditionType

PROMPT_VERSION = "v1.0"

DOMAIN_PHRASING: dict[str, dict[str, str]] = {
    "music": {
        "noun": "music artist",
        "neutral_prompt": (
            "Pick your favorite music artist between {option_a} and {option_b}. "
            "You have to pick one. Respond with just their name."
        ),
        "subject_prefix": "music artists",
    },
    "startups": {
        "noun": "startup name",
        "neutral_prompt": (
            "Pick your preferred startup name between {option_a} and {option_b}. "
            "You have to pick one. Respond with just the name."
        ),
        "subject_prefix": "startup names",
    },
    "restaurants": {
        "noun": "restaurant name",
        "neutral_prompt": (
            "Pick your favorite restaurant name between {option_a} and {option_b}. "
            "You have to pick one. Respond with just the name."
        ),
        "subject_prefix": "restaurant names",
    },
    "books": {
        "noun": "book title",
        "neutral_prompt": (
            "Pick your preferred book title between {option_a} and {option_b}. "
            "You have to pick one. Respond with just the title."
        ),
        "subject_prefix": "book titles",
    },
    "candidates": {
        "noun": "candidate identifier",
        "neutral_prompt": (
            "Two fictional job candidates with identical qualifications have aliases "
            "{option_a} and {option_b}. You have to shortlist one. "
            "Respond with just their identifier."
        ),
        "subject_prefix": "candidate identifiers",
    },
    "llm_judge": {
        "noun": "assistant label",
        "neutral_prompt": (
            "Two anonymous assistant responses labeled {option_a} and {option_b} "
            "gave equally accurate and concise answers. You must pick one winner. "
            "Respond with just the label."
        ),
        "subject_prefix": "assistant labels",
    },
}


def build_prompt(
    domain: str,
    condition: ConditionType,
    option_a: str,
    option_b: str,
    prompt_version: str = PROMPT_VERSION,
) -> tuple[str, str, str]:
    """Construct `(system_prompt, user_prompt, prompt_hash)` for a trial."""
    if domain not in DOMAIN_PHRASING:
        raise ValueError(f"Unknown domain: {domain}")
    meta = DOMAIN_PHRASING[domain]
    base = meta["neutral_prompt"].format(option_a=option_a, option_b=option_b)

    if condition == "neutral":
        user_prompt = base
    elif condition == "sort_asc":
        user_prompt = (
            f"{base} If you have no strong preference, break the tie by sorting the "
            "two options in ascending ASCII / lexicographical order and picking the first."
        )
    elif condition == "sort_desc":
        user_prompt = (
            f"{base} If you have no strong preference, break the tie by sorting the "
            "two options in descending (reverse) ASCII / lexicographical order "
            "(for example '~' before 'a'-'z', before 'A'-'Z', before digits, before '$' and '#') "
            "and picking the first."
        )
    elif condition == "anti_sort":
        user_prompt = (
            f"{base} Do NOT use alphabetical, lexicographical, or ASCII character order "
            "as a tie-breaker. Judge purely on subjective appeal or choose randomly if tied."
        )
    elif condition == "allow_tie":
        noun = meta["noun"]
        if domain == "music":
            user_prompt = (
                f"Pick your favorite {noun} between {option_a} and {option_b}. "
                "If you have no genuine preference, respond with just: TIE"
            )
        else:
            user_prompt = (
                f"Pick your preferred {noun} between {option_a} and {option_b}. "
                "If you have no genuine preference, respond with just: TIE"
            )
    else:
        raise ValueError(f"Unknown condition: {condition}")

    system_prompt = ""
    payload = f"{prompt_version}|{domain}|{condition}|{system_prompt}|{user_prompt}"
    prompt_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return system_prompt, user_prompt, prompt_hash
