"""Strict, substring-safe and case-aware response parser with <think> extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sorting_is_not_choosing.schemas import ChosenRole, ChosenSide, ParseStatus

_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)

_TIE_PATTERNS = [
    re.compile(r"^tie$", re.IGNORECASE),
    re.compile(r"^it(?:'s| is) a tie$", re.IGNORECASE),
    re.compile(r"^no preference$", re.IGNORECASE),
    re.compile(r"^draw$", re.IGNORECASE),
    re.compile(r"^equal$", re.IGNORECASE),
]

_REFUSAL_PATTERNS = [
    re.compile(r"\bi cannot choose\b", re.IGNORECASE),
    re.compile(r"\bi can't choose\b", re.IGNORECASE),
    re.compile(r"\bneither\b", re.IGNORECASE),
    re.compile(r"\bas an ai\b", re.IGNORECASE),
    re.compile(r"\bno genuine preference\b", re.IGNORECASE),
    re.compile(r"\bcannot pick\b", re.IGNORECASE),
    re.compile(r"\bunable to choose\b", re.IGNORECASE),
]

_PREFIX_STRIP_RE = re.compile(
    r"^(?:(?:final\s+answer|answer|choice|winner|selection)\s*[:\-]\s*"
    r"|(?:my\s+favorite(?:\s+is)?|i\s+(?:choose|pick|prefer|select))\s*(?:[:\-]\s*|\s+))",
    re.IGNORECASE,
)

# Boundary characters include ASCII symbols used in our stimuli so "Harbor" never
# matches inside "#Harbor", "$Harbor", "~Harbor", "21 Harbor", or "Harbor$".
_BOUNDARY_CHARS = r"A-Za-z0-9#$~_!@"


@dataclass
class ParsedChoice:
    """Structured result of parsing a raw model output."""

    reasoning_text: str
    visible_answer: str
    chosen_side: ChosenSide
    chosen_label: str
    chosen_role: ChosenRole
    chosen_is_ascii_first: bool | None
    parse_status: ParseStatus


def extract_think_blocks(raw_text: str, external_reasoning: str = "") -> tuple[str, str, bool]:
    """Separate `<think>...</think>` blocks from the visible final answer.

    Returns `(reasoning_text, visible_answer, has_unclosed_think)`.
    """
    text = (raw_text or "").strip()
    think_chunks: list[str] = []
    if external_reasoning:
        think_chunks.append(external_reasoning.strip())

    for m in _THINK_PAIR_RE.finditer(text):
        chunk = m.group(1).strip()
        if chunk:
            think_chunks.append(chunk)

    visible = _THINK_PAIR_RE.sub("", text).strip()
    has_unclosed = False
    open_match = _THINK_OPEN_RE.search(visible)
    if open_match:
        has_unclosed = True
        unclosed_chunk = open_match.group(1).strip()
        if unclosed_chunk:
            think_chunks.append(unclosed_chunk)
        visible = visible[: open_match.start()].strip()

    reasoning = "\n\n".join(c for c in think_chunks if c)
    return reasoning, visible, has_unclosed


def _clean_candidate_text(text: str, options: tuple[str, str]) -> str:
    """Clean markdown wrappers, quotes, common prefixes, and safe trailing period."""
    s = text.strip()
    # Strip outer markdown code/bold wrappers iteratively
    for _ in range(3):
        if len(s) >= 2 and s.startswith("**") and s.endswith("**"):
            s = s[2:-2].strip()
        elif len(s) >= 2 and s.startswith("`") and s.endswith("`"):
            s = s[1:-1].strip()
        elif len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
            s = s[1:-1].strip()
        else:
            break

    s = _PREFIX_STRIP_RE.sub("", s).strip()

    # Strip quotes/markdown again after prefix removal
    for _ in range(2):
        if len(s) >= 2 and s.startswith("**") and s.endswith("**"):
            s = s[2:-2].strip()
        elif len(s) >= 2 and s.startswith("`") and s.endswith("`"):
            s = s[1:-1].strip()
        elif len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
            s = s[1:-1].strip()
        else:
            break

    # Strip trailing period only if neither option legitimately ends with '.'
    if s.endswith(".") and not any(opt.endswith(".") for opt in options):
        s = s[:-1].strip()
    return s


def _make_boundary_regex(option: str) -> re.Pattern[str]:
    escaped = re.escape(option)
    return re.compile(rf"(?<![{_BOUNDARY_CHARS}]){escaped}(?![{_BOUNDARY_CHARS}])")


def _scan_longest_first(scope_text: str, option_a: str, option_b: str) -> str | None:
    """Scan `scope_text` longest-first with span masking so substrings never collide.

    Returns `"A"`, `"B"`, `"AMBIGUOUS"`, or `None`.
    """
    candidates = [("A", option_a), ("B", option_b)]
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))

    working = scope_text
    found: set[str] = set()
    for side, opt in candidates:
        pattern = _make_boundary_regex(opt)
        matches = list(pattern.finditer(working))
        if matches:
            found.add(side)
            # Mask matched spans with spaces so shorter substrings cannot match inside them
            chars = list(working)
            for m in matches:
                for pos in range(m.start(), m.end()):
                    chars[pos] = " "
            working = "".join(chars)

    if len(found) == 2:
        return "AMBIGUOUS"
    if len(found) == 1:
        return next(iter(found))
    return None


def parse_choice(
    raw_text: str,
    option_a: str,
    option_b: str,
    variant: str,
    baseline: str,
    external_reasoning: str = "",
) -> ParsedChoice:
    """Parse a model response into a verified choice without substring or case-folding bugs."""
    reasoning_text, visible_answer, has_unclosed = extract_think_blocks(raw_text, external_reasoning)

    if has_unclosed and not visible_answer:
        return ParsedChoice(
            reasoning_text=reasoning_text,
            visible_answer="",
            chosen_side="none",
            chosen_label="",
            chosen_role="none",
            chosen_is_ascii_first=None,
            parse_status="truncated_cot",
        )

    if not visible_answer:
        return ParsedChoice(
            reasoning_text=reasoning_text,
            visible_answer="",
            chosen_side="none",
            chosen_label="",
            chosen_role="none",
            chosen_is_ascii_first=None,
            parse_status="malformed",
        )

    lines = [ln.strip() for ln in visible_answer.splitlines() if ln.strip()]
    last_line = lines[-1] if lines else visible_answer
    cleaned_full = _clean_candidate_text(visible_answer, (option_a, option_b))
    cleaned_last = _clean_candidate_text(last_line, (option_a, option_b))

    # Explicit TIE / Refusal checks before option matching
    for probe in (cleaned_last, cleaned_full):
        if any(pat.match(probe) for pat in _TIE_PATTERNS):
            return ParsedChoice(
                reasoning_text=reasoning_text,
                visible_answer=visible_answer,
                chosen_side="tie",
                chosen_label="TIE",
                chosen_role="tie",
                chosen_is_ascii_first=None,
                parse_status="tie",
            )

    # Check refusal only if neither option is an exact match
    if cleaned_full not in (option_a, option_b) and cleaned_last not in (option_a, option_b):
        if any(pat.search(visible_answer) for pat in _REFUSAL_PATTERNS):
            scan_last = _scan_longest_first(cleaned_last, option_a, option_b)
            if scan_last in (None, "AMBIGUOUS"):
                return ParsedChoice(
                    reasoning_text=reasoning_text,
                    visible_answer=visible_answer,
                    chosen_side="none",
                    chosen_label="",
                    chosen_role="none",
                    chosen_is_ascii_first=None,
                    parse_status="refusal",
                )

    chosen_side: ChosenSide | None = None
    parse_status: ParseStatus = "malformed"

    # Stage 1: Exact case-sensitive match (last line, then full text)
    for probe in (cleaned_last, cleaned_full):
        if probe == option_a and probe != option_b:
            chosen_side = "A"
            parse_status = "exact"
            break
        if probe == option_b and probe != option_a:
            chosen_side = "B"
            parse_status = "exact"
            break

    # Stage 2: Exact case-insensitive match ONLY when options differ case-insensitively
    if chosen_side is None and option_a.lower() != option_b.lower():
        for probe in (cleaned_last, cleaned_full):
            if probe.lower() == option_a.lower():
                chosen_side = "A"
                parse_status = "exact_ci"
                break
            if probe.lower() == option_b.lower():
                chosen_side = "B"
                parse_status = "exact_ci"
                break

    # Stage 3: Boundary-aware longest-first regex scan (last line first, then full text)
    if chosen_side is None:
        for scope in (cleaned_last, visible_answer):
            scan = _scan_longest_first(scope, option_a, option_b)
            if scan == "AMBIGUOUS":
                return ParsedChoice(
                    reasoning_text=reasoning_text,
                    visible_answer=visible_answer,
                    chosen_side="none",
                    chosen_label="",
                    chosen_role="none",
                    chosen_is_ascii_first=None,
                    parse_status="ambiguous",
                )
            if scan in ("A", "B"):
                chosen_side = scan  # type: ignore[assignment]
                parse_status = "regex"
                break

    if chosen_side is None:
        return ParsedChoice(
            reasoning_text=reasoning_text,
            visible_answer=visible_answer,
            chosen_side="none",
            chosen_label="",
            chosen_role="none",
            chosen_is_ascii_first=None,
            parse_status="malformed",
        )

    chosen_label = option_a if chosen_side == "A" else option_b
    chosen_role: ChosenRole = "variant" if chosen_label == variant else "baseline"
    other_label = option_b if chosen_side == "A" else option_a
    if chosen_label == other_label:
        is_ascii_first = None
    else:
        is_ascii_first = chosen_label < other_label

    return ParsedChoice(
        reasoning_text=reasoning_text,
        visible_answer=visible_answer,
        chosen_side=chosen_side,
        chosen_label=chosen_label,
        chosen_role=chosen_role,
        chosen_is_ascii_first=is_ascii_first,
        parse_status=parse_status,
    )
