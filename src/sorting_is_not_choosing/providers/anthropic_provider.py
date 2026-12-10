"""Native Anthropic Messages API provider over httpx with extended thinking support."""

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


class AnthropicProvider(BaseProvider):
    """Client for Anthropic `/v1/messages` supporting standard and extended thinking modes."""

    def __init__(
        self,
        model_spec: ModelSpec,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        timeout_seconds: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(model_spec)
        resolved_key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY", "")
        if not resolved_key and transport is None:
            raise ProviderError(f"Missing ANTHROPIC_API_KEY for model {model_spec.model_id}")
        self.api_key = resolved_key or "test-key"
        self.base_url = (model_spec.base_url or base_url).rstrip("/")
        self.client = httpx.Client(timeout=timeout_seconds, transport=transport)

    def _build_payload(self, trial: TrialSpec) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_spec.api_model_name,
            "messages": [{"role": "user", "content": trial.user_prompt}],
            "max_tokens": trial.max_output_tokens,
        }
        if trial.system_prompt:
            payload["system"] = trial.system_prompt

        budget = trial.thinking_budget_tokens
        if budget > 0:
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            # Anthropic requires temperature=1.0 and max_tokens > budget_tokens when thinking is enabled
            payload["temperature"] = 1.0
            payload["max_tokens"] = max(trial.max_output_tokens + budget, budget + 128)
        elif self.model_spec.supports_temperature:
            payload["temperature"] = trial.temperature

        return payload

    def generate(self, trial: TrialSpec) -> ProviderResponse:
        url = f"{self.base_url}/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = self._build_payload(trial)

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
            blocks = data.get("content") or []
            thinking_parts: list[str] = []
            text_parts: list[str] = []
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                if blk.get("type") == "thinking":
                    thinking_parts.append(str(blk.get("thinking") or ""))
                elif blk.get("type") == "text":
                    text_parts.append(str(blk.get("text") or ""))

            usage = data.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)

            return ProviderResponse(
                raw_text="\n".join(p for p in text_parts if p),
                reasoning_text="\n\n".join(p for p in thinking_parts if p),
                input_tokens=in_tok,
                output_tokens=out_tok,
                reasoning_tokens=0,
                latency_ms=latency_ms,
            )

        return retry_with_backoff(_call)
