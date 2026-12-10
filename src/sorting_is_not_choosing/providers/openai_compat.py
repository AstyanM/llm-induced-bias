"""OpenAI, DeepSeek, OpenRouter, and OpenAI-compatible HTTP provider over httpx."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from sorting_is_not_choosing.providers.base import (
    BaseProvider,
    ProviderError,
    ProviderResponse,
    RateLimitError,
    retry_with_backoff,
)
from sorting_is_not_choosing.schemas import ModelSpec, TrialSpec

_DEFAULT_ENDPOINTS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai_compat": ("", "CUSTOM_OPENAI_API_KEY"),
}


class OpenAICompatProvider(BaseProvider):
    """HTTP client supporting OpenAI, DeepSeek R1, OpenRouter, and OpenAI-compatible APIs."""

    def __init__(
        self,
        model_spec: ModelSpec,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(model_spec)
        default_url, env_key = _DEFAULT_ENDPOINTS.get(model_spec.provider, ("", "OPENAI_API_KEY"))
        resolved_url = base_url or model_spec.base_url or (
            os.getenv("CUSTOM_OPENAI_BASE_URL", "") if model_spec.provider == "openai_compat" else default_url
        )
        if not resolved_url:
            raise ProviderError(f"Missing base_url for provider={model_spec.provider}")
        self.base_url = resolved_url.rstrip("/")

        resolved_key = api_key if api_key is not None else os.getenv(env_key, "")
        if not resolved_key and transport is None:
            raise ProviderError(f"Missing API key environment variable {env_key} for model {model_spec.model_id}")
        self.api_key = resolved_key or "test-key"
        self.client = httpx.Client(timeout=timeout_seconds, transport=transport)

    def _build_payload(self, trial: TrialSpec) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if trial.system_prompt:
            messages.append({"role": "system", "content": trial.system_prompt})
        messages.append({"role": "user", "content": trial.user_prompt})

        payload: dict[str, Any] = {
            "model": self.model_spec.api_model_name,
            "messages": messages,
        }

        if self.model_spec.use_max_completion_tokens:
            # Reasoning models consume reasoning tokens out of max_completion_tokens
            reas_budget = int(self.model_spec.reasoning_tokens_estimate.get(trial.reasoning_effort, 0))
            payload["max_completion_tokens"] = max(trial.max_output_tokens, trial.max_output_tokens + reas_budget + 128)
        else:
            payload["max_tokens"] = trial.max_output_tokens

        if self.model_spec.supports_temperature:
            payload["temperature"] = trial.temperature

        if self.model_spec.supports_reasoning_effort and trial.reasoning_effort != "none":
            if self.model_spec.provider == "openrouter":
                payload["reasoning"] = {"effort": trial.reasoning_effort}
            else:
                payload["reasoning_effort"] = trial.reasoning_effort

        return payload

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.model_spec.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/sorting-is-not-choosing"
            headers["X-Title"] = "Sorting Is Not Choosing Research Pipeline"
        return headers

    def _extract_reasoning(self, message: dict[str, Any]) -> str:
        if self.model_spec.reasoning_field and message.get(self.model_spec.reasoning_field):
            return str(message[self.model_spec.reasoning_field])
        if message.get("reasoning_content"):
            return str(message["reasoning_content"])
        if message.get("reasoning"):
            return str(message["reasoning"])
        details = message.get("reasoning_details")
        if isinstance(details, list):
            parts = [str(item.get("text", "")) for item in details if isinstance(item, dict) and item.get("text")]
            return "\n".join(parts)
        return ""

    def generate(self, trial: TrialSpec) -> ProviderResponse:
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(trial)
        headers = self._headers()

        def _call() -> ProviderResponse:
            t0 = time.perf_counter()
            resp = self.client.post(url, json=payload, headers=headers)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after_raw = resp.headers.get("Retry-After")
                retry_after: float | None = None
                if retry_after_raw is not None:
                    try:
                        retry_after = float(retry_after_raw)
                    except ValueError:
                        retry_after = None
                raise RateLimitError(f"HTTP {resp.status_code}: {resp.text[:300]}", retry_after=retry_after)
            if resp.status_code >= 400:
                raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:500]}")

            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ProviderError(f"Empty choices in response: {data}")
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
            reasoning = self._extract_reasoning(message)

            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
            details = usage.get("completion_tokens_details") or {}
            reas_tok = int(details.get("reasoning_tokens") or 0)

            return ProviderResponse(
                raw_text=content,
                reasoning_text=reasoning,
                input_tokens=in_tok,
                output_tokens=out_tok,
                reasoning_tokens=reas_tok,
                latency_ms=latency_ms,
            )

        return retry_with_backoff(_call)
