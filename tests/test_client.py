"""Tests for client, concurrency, streaming TTFT, endpoint resolution, and pricing."""

from __future__ import annotations

import time
import unittest

from llmdiff.client import EndpointConfig, LLMRequestError, call_completion, resolve_endpoint, run_pair
from llmdiff.pricing import estimate_cost, format_cost, lookup_pricing
from tests.mock_server import MockOpenAIServer


class TestPricing(unittest.TestCase):
    def test_exact_and_prefixed_lookup(self) -> None:
        self.assertEqual(lookup_pricing("gpt-4o-mini"), (0.15, 0.60))
        self.assertEqual(lookup_pricing("openai/gpt-4o-mini"), (0.15, 0.60))
        self.assertEqual(lookup_pricing("gpt-4o-mini-2024-07-18"), (0.15, 0.60))
        self.assertEqual(lookup_pricing("grok-3-mini"), (0.30, 0.50))
        self.assertIsNone(lookup_pricing("my-local-model"))

    def test_estimate_and_format_cost(self) -> None:
        cost = estimate_cost("gpt-4o-mini", 1000, 2000)
        self.assertIsNotNone(cost)
        assert cost is not None
        # (1000 * 0.15 + 2000 * 0.60) / 1_000_000 = 0.00135
        self.assertAlmostEqual(cost, 0.00135, places=8)
        self.assertEqual(format_cost(cost), "$0.0014")
        self.assertEqual(format_cost(None), "n/a")
        self.assertEqual(format_cost(0.000012), "$0.000012")


class TestEndpointResolution(unittest.TestCase):
    def test_auto_detect_providers(self) -> None:
        model, url, key = resolve_endpoint("grok-3-mini", env={"XAI_API_KEY": "xai-test"})
        self.assertEqual(model, "grok-3-mini")
        self.assertEqual(url, "https://api.x.ai/v1")
        self.assertEqual(key, "xai-test")

        model, url, key = resolve_endpoint("ollama/llama3.2", env={})
        self.assertEqual(model, "llama3.2")
        self.assertEqual(url, "http://localhost:11434/v1")
        self.assertIsNone(key)

        model, url, key = resolve_endpoint(
            "gpt-4o-mini",
            env={"OPENAI_API_KEY": "sk-test", "OPENAI_BASE_URL": "https://proxy.example/v1/"},
        )
        self.assertEqual(url, "https://proxy.example/v1")
        self.assertEqual(key, "sk-test")

        model, url, key = resolve_endpoint(
            "openai/gpt-4o-mini",
            base_url="https://openrouter.ai/api/v1",
            env={"OPENROUTER_API_KEY": "or-key"},
        )
        self.assertEqual(key, "or-key")


class TestClientExecution(unittest.TestCase):
    def test_concurrent_streaming_run_and_metrics(self) -> None:
        responses = {
            "gpt-4o-mini": {
                "content": "Raft elects a leader.\nFollowers replicate log entries.",
                "prompt_tokens": 100,
                "completion_tokens": 200,
                "delay": 0.20,
                "chunk_delay": 0.05,
            },
            "grok-3-mini": {
                "content": "Raft elects a single leader.\nNodes replicate logs via heartbeats.",
                "prompt_tokens": 100,
                "completion_tokens": 250,
                "delay": 0.20,
                "chunk_delay": 0.05,
            },
        }
        with MockOpenAIServer(responses) as srv:
            cfg_a = EndpointConfig(
                label="gpt-4o-mini",
                model="gpt-4o-mini",
                prompt="Explain Raft",
                system="Be concise.",
                base_url=srv.base_url,
                api_key="test-a",
                temperature=0.0,
            )
            cfg_b = EndpointConfig(
                label="grok-3-mini",
                model="grok-3-mini",
                prompt="Explain Raft",
                system="Be concise.",
                base_url=srv.base_url,
                api_key="test-b",
                temperature=0.0,
            )

            res_a, res_b = run_pair(cfg_a, cfg_b)

            # Verify both requests arrived concurrently before the 0.20s handler delay elapsed
            self.assertEqual(len(srv.requests), 2)
            start_gap = abs(srv.requests[1]["started_at"] - srv.requests[0]["started_at"])
            self.assertLess(start_gap, 0.15)
            self.assertTrue(res_a.streamed)
            self.assertTrue(res_b.streamed)
            self.assertLess(res_a.ttft_ms, res_a.latency_ms)
            self.assertEqual(res_a.total_tokens, 300)
            self.assertEqual(res_b.total_tokens, 350)
            self.assertIsNotNone(res_a.cost_usd)
            self.assertIsNotNone(res_b.cost_usd)
            self.assertEqual(res_a.finish_reason, "stop")

            # Verify system message was sent
            sent_roles = [m["role"] for m in srv.requests[0]["payload"]["messages"]]
            self.assertEqual(sent_roles, ["system", "user"])

    def test_non_streaming_and_stream_options_fallback(self) -> None:
        responses = {
            "gpt-4o-mini": {
                "content": "Hello from non-stream",
                "prompt_tokens": 10,
                "completion_tokens": 4,
            }
        }
        with MockOpenAIServer(responses, reject_stream_options=True) as srv:
            # Streaming request should automatically retry without stream_options
            res_stream = call_completion(
                EndpointConfig(
                    label="stream-fallback",
                    model="gpt-4o-mini",
                    prompt="Hi",
                    base_url=srv.base_url,
                    stream=True,
                )
            )
            self.assertEqual(res_stream.text, "Hello from non-stream")
            self.assertTrue(res_stream.streamed)
            self.assertEqual(len(srv.requests), 2)

            # Explicit non-streaming request
            res_plain = call_completion(
                EndpointConfig(
                    label="plain",
                    model="gpt-4o-mini",
                    prompt="Hi",
                    base_url=srv.base_url,
                    stream=False,
                )
            )
            self.assertEqual(res_plain.text, "Hello from non-stream")
            self.assertFalse(res_plain.streamed)

    def test_http_error_handling(self) -> None:
        responses = {"bad-model": {"status": 429, "error": "Rate limit exceeded"}}
        with MockOpenAIServer(responses) as srv:
            with self.assertRaises(LLMRequestError) as ctx:
                call_completion(
                    EndpointConfig(
                        label="bad-model",
                        model="bad-model",
                        prompt="Hi",
                        base_url=srv.base_url,
                    )
                )
            self.assertEqual(ctx.exception.status_code, 429)
            self.assertIn("Rate limit exceeded", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
