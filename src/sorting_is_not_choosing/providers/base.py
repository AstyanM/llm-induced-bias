"""Base provider abstraction, safety guards, and HTTP retry logic."""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from sorting_is_not_choosing.schemas import ModelSpec, TrialSpec


class LiveAPIDisabledError(RuntimeError):
    """Raised whenever a non-mock provider is instantiated without explicit `--allow-live-api`."""


class ProviderError(RuntimeError):
    """Generic provider failure."""


class RateLimitError(ProviderError):
    """Transient HTTP 429 / 5xx error eligible for backoff retry."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class ProviderResponse:
    """Normalized provider response payload."""

    raw_text: str
    reasoning_text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0


class BaseProvider(ABC):
    """Abstract inference provider interface."""

    def __init__(self, model_spec: ModelSpec) -> None:
        self.model_spec = model_spec

    @abstractmethod
    def generate(self, trial: TrialSpec) -> ProviderResponse:
        """Execute a single trial and return normalized text and token usage."""


def retry_with_backoff(
    fn: Callable[[], ProviderResponse],
    *,
    max_attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
) -> ProviderResponse:
    """Retry transient RateLimitError failures honoring Retry-After with jitter."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except RateLimitError as exc:
            if attempt >= max_attempts:
                raise
            wait = exc.retry_after if exc.retry_after is not None else min(max_delay, base_delay * (2 ** (attempt - 1)))
            wait = max(0.05, wait + random.uniform(0.0, 0.35))
            time.sleep(wait)
