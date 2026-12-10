"""Tests for HTTP providers via httpx.MockTransport, retry logic, and live-API safety guard."""

from __future__ import annotations

import json
import unittest

import httpx

from sorting_is_not_choosing.providers import (
    AnthropicProvider,
    LiveAPIDisabledError,
    OpenAICompatProvider,
    build_provider,
)
from sorting_is_not_choosing.schemas import load_models_registry
from sorting_is_not_choosing.stimuli import compute_cache_key, compute_structural_features
from sorting_is_not_choosing.schemas import TrialSpec


def _sample_trial(model_id: str, provider: str, effort: str = "medium", budget: int = 0) -> TrialSpec:
    feats = compute_structural_features("#Harbor", "Harbor")
    return TrialSpec(
        trial_id="t_prov",
        cache_key=compute_cache_key(
            model_id=model_id,
            provider=provider,
            reasoning_effort=effort,
            thinking_budget_tokens=budget,
            temperature=0.7,
            prompt_version="v1.0",
            domain="music",
            condition="neutral",
            pair_type="hash_prefix",
            root_name="Harbor",
            option_a="#Harbor",
            option_b="Harbor",
            repeat_idx=0,
        ),
        phase="matched_pairs",
        domain="music",
        condition="neutral",
        pair_type="hash_prefix",
        root_name="Harbor",
        variant="#Harbor",
        baseline="Harbor",
        option_a="#Harbor",
        option_b="Harbor",
        order="VB",
        is_variant_first=True,
        repeat_idx=0,
        model_id=model_id,
        provider=provider,
        reasoning_effort=effort,  # type: ignore[arg-type]
        thinking_budget_tokens=budget,
        temperature=0.7,
        max_output_tokens=64,
        prompt_version="v1.0",
        system_prompt="",
        user_prompt="Pick between #Harbor and Harbor.",
        prompt_hash="abcd1234",
        **feats,
    )


class TestProviders(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = load_models_registry("configs/models.yaml")

    def test_live_api_disabled_by_default(self) -> None:
        with self.assertRaises(LiveAPIDisabledError):
            build_provider(self.reg.models["o3"], allow_live_api=False)
        with self.assertRaises(LiveAPIDisabledError):
            build_provider(self.reg.models["claude-sonnet-4-thinking"], allow_live_api=False)

    def test_openai_o3_payload_and_reasoning_tokens(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "#Harbor"}}],
                    "usage": {
                        "prompt_tokens": 25,
                        "completion_tokens": 120,
                        "completion_tokens_details": {"reasoning_tokens": 110},
                    },
                },
            )

        prov = OpenAICompatProvider(
            self.reg.models["o3"],
            api_key="dummy",
            transport=httpx.MockTransport(handler),
        )
        resp = prov.generate(_sample_trial("o3", "openai", effort="high"))
        self.assertEqual(resp.raw_text, "#Harbor")
        self.assertEqual(resp.reasoning_tokens, 110)
        self.assertEqual(captured["body"]["reasoning_effort"], "high")
        self.assertIn("max_completion_tokens", captured["body"])
        self.assertNotIn("temperature", captured["body"])

    def test_deepseek_r1_reasoning_content(self) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "#Harbor",
                                "reasoning_content": "Sorting ASCII puts # before H.",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 18},
                },
            )

        prov = OpenAICompatProvider(
            self.reg.models["deepseek-reasoner"],
            api_key="dummy",
            transport=httpx.MockTransport(handler),
        )
        resp = prov.generate(_sample_trial("deepseek-reasoner", "deepseek", effort="medium"))
        self.assertEqual(resp.raw_text, "#Harbor")
        self.assertIn("ASCII", resp.reasoning_text)

    def test_openrouter_reasoning_payload(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "#Harbor", "reasoning": "OpenRouter trace"}}],
                    "usage": {"prompt_tokens": 22, "completion_tokens": 12},
                },
            )

        prov = OpenAICompatProvider(
            self.reg.models["x-ai/grok-4"],
            api_key="dummy",
            transport=httpx.MockTransport(handler),
        )
        resp = prov.generate(_sample_trial("x-ai/grok-4", "openrouter", effort="low"))
        self.assertEqual(captured["body"]["reasoning"], {"effort": "low"})
        self.assertEqual(resp.reasoning_text, "OpenRouter trace")

    def test_anthropic_extended_thinking_and_retry(self) -> None:
        calls = {"n": 0}
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            captured["body"] = json.loads(request.content.decode("utf-8"))
            captured["headers"] = dict(request.headers)
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "Alphabetical tie-breaker."},
                        {"type": "text", "text": "#Harbor"},
                    ],
                    "usage": {"input_tokens": 30, "output_tokens": 45},
                },
            )

        prov = AnthropicProvider(
            self.reg.models["claude-sonnet-4-thinking"],
            api_key="dummy",
            transport=httpx.MockTransport(handler),
        )
        resp = prov.generate(_sample_trial("claude-sonnet-4-thinking", "anthropic", effort="medium", budget=4096))
        self.assertEqual(calls["n"], 2)
        self.assertEqual(resp.raw_text, "#Harbor")
        self.assertEqual(resp.reasoning_text, "Alphabetical tie-breaker.")
        self.assertEqual(captured["body"]["thinking"], {"type": "enabled", "budget_tokens": 4096})
        self.assertEqual(captured["body"]["temperature"], 1.0)
        self.assertGreater(captured["body"]["max_tokens"], 4096)


if __name__ == "__main__":
    unittest.main()
