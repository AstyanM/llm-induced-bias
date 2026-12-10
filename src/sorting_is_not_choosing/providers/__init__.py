"""Provider factory enforcing strict live-API opt-in safety."""

from __future__ import annotations

import httpx

from sorting_is_not_choosing.providers.anthropic_provider import AnthropicProvider
from sorting_is_not_choosing.providers.base import BaseProvider, LiveAPIDisabledError
from sorting_is_not_choosing.providers.mock_provider import MockProvider
from sorting_is_not_choosing.providers.openai_compat import OpenAICompatProvider
from sorting_is_not_choosing.schemas import ModelSpec

__all__ = [
    "AnthropicProvider",
    "BaseProvider",
    "LiveAPIDisabledError",
    "MockProvider",
    "OpenAICompatProvider",
    "build_provider",
]


def build_provider(
    model_spec: ModelSpec,
    *,
    allow_live_api: bool = False,
    seed: int = 42,
    transport: httpx.BaseTransport | None = None,
) -> BaseProvider:
    """Instantiate a provider, raising `LiveAPIDisabledError` if live calls are disabled."""
    if model_spec.provider == "mock":
        return MockProvider(model_spec, seed=seed)

    if not allow_live_api:
        raise LiveAPIDisabledError(
            f"Refusing to instantiate live provider '{model_spec.provider}' for '{model_spec.model_id}' "
            "without --allow-live-api."
        )

    if model_spec.provider == "anthropic":
        return AnthropicProvider(model_spec, transport=transport)
    if model_spec.provider in {"openai", "deepseek", "openrouter", "openai_compat"}:
        return OpenAICompatProvider(model_spec, transport=transport)

    raise ValueError(f"Unsupported provider: {model_spec.provider}")
