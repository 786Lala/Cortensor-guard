"""Unit tests for src/tools/probes.py against MockFlakyNodeServer."""

from __future__ import annotations

import unittest

from openminion import Agent

from src.schemas import EndpointMetrics, ProbeFact
from src.server.mock_flaky_node import FlakyNodeConfig, MockFlakyNodeServer
from src.tools.probes import (
    DEFAULT_MAX_TOKENS_PER_PROBE,
    MAX_STEPS_LIMIT,
    MAX_TOKENS_PER_PROBE_LIMIT,
    MAX_TOTAL_TOKENS_BUDGET,
    _validate_chat_completion_payload,
    probe_chat_completion,
    run_probe_suite,
)


class TestProbeTools(unittest.TestCase):
    def test_openminion_tool_metadata_is_read_only(self) -> None:
        for fn in (probe_chat_completion, run_probe_suite):
            decl = getattr(fn, "tool_decl", None)
            self.assertIsNotNone(decl)
            self.assertEqual(decl.min_scope, "READ_ONLY")
            self.assertTrue(decl.idempotent)

        agent = Agent(tools=[probe_chat_completion, run_probe_suite])
        self.assertEqual(agent.tools, ["probe_chat_completion", "run_probe_suite"])

    def test_probe_suite_captures_ok_429_and_malformed(self) -> None:
        config = FlakyNodeConfig(
            base_latency_ms=10.0,
            retry_after_seconds=4,
            scripted_sequence=["ok", "429", "malformed", "ok"],
        )
        with MockFlakyNodeServer(config) as server:
            suite = run_probe_suite(
                endpoint_url=server.base_url,
                model="cortensor-audit",
                num_probes=4,
                max_tokens_per_probe=32,
                max_total_tokens=256,
                expect_json_content=True,
            )

        self.assertEqual(suite["steps_executed"], 4)
        self.assertFalse(suite["budget_exhausted"])
        facts = [ProbeFact.model_validate(item) for item in suite["facts"]]
        metrics = EndpointMetrics.model_validate(suite["metrics"])

        # Probe 1: ok
        self.assertEqual(facts[0].http_status, 200)
        self.assertTrue(facts[0].schema_valid)
        self.assertTrue(facts[0].response_format_ok)
        self.assertGreater(facts[0].latency_ms, 0.0)
        self.assertEqual(facts[0].total_tokens, 26)

        # Probe 2: 429 rate-limited
        self.assertEqual(facts[1].http_status, 429)
        self.assertTrue(facts[1].rate_limited)
        self.assertFalse(facts[1].schema_valid)
        self.assertEqual(facts[1].rate_limit_headers.retry_after_seconds, 4.0)
        self.assertEqual(facts[1].rate_limit_headers.remaining_requests, "0")

        # Probe 3: malformed JSON on HTTP 200
        self.assertEqual(facts[2].http_status, 200)
        self.assertFalse(facts[2].response_format_ok)
        self.assertFalse(facts[2].schema_valid)
        self.assertEqual(facts[2].error_type, "MalformedJSONError")

        # Probe 4: ok
        self.assertEqual(facts[3].http_status, 200)
        self.assertTrue(facts[3].schema_valid)

        # Metrics summary
        self.assertEqual(metrics.total_probes, 4)
        self.assertEqual(metrics.success_count, 2)
        self.assertEqual(metrics.rate_limit_count, 1)
        self.assertEqual(metrics.malformed_count, 1)
        self.assertEqual(metrics.schema_pass_rate, 0.5)
        self.assertEqual(metrics.total_tokens_used, 52)

    def test_strict_token_budget_stops_suite_early(self) -> None:
        config = FlakyNodeConfig(base_latency_ms=0.0, scripted_sequence=["ok"])
        with MockFlakyNodeServer(config) as server:
            # Each OK response consumes 14 prompt + 12 completion = 26 tokens.
            # With max_total_tokens=40, step 1 uses 26 (14 left), step 2 uses 26 -> budget exhausted before step 3.
            suite = run_probe_suite(
                endpoint_url=server.base_url,
                num_probes=5,
                max_tokens_per_probe=32,
                max_total_tokens=40,
            )
            self.assertEqual(suite["steps_executed"], 2)
            self.assertTrue(suite["budget_exhausted"])
            self.assertEqual(server.request_count, 2)

    def test_budget_hard_limits_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            probe_chat_completion(
                endpoint_url="http://127.0.0.1:9999",
                max_tokens=MAX_TOKENS_PER_PROBE_LIMIT + 1,
            )
        with self.assertRaises(ValueError):
            run_probe_suite(
                endpoint_url="http://127.0.0.1:9999",
                num_probes=MAX_STEPS_LIMIT + 1,
            )
        with self.assertRaises(ValueError):
            run_probe_suite(
                endpoint_url="http://127.0.0.1:9999",
                max_total_tokens=MAX_TOTAL_TOKENS_BUDGET + 1,
            )

    def test_reasoning_model_payload_parsing_and_usage_capture(self) -> None:
        self.assertGreaterEqual(DEFAULT_MAX_TOKENS_PER_PROBE, 256)

        # 1. Reasoning model with separate `reasoning` + fenced JSON `content`
        reasoning_ok = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning": "The user wants valid JSON status ok.",
                        "content": '```json\n{"status": "ok"}\n```',
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 90, "total_tokens": 110},
        }
        valid, pt, ct, tt, err = _validate_chat_completion_payload(
            reasoning_ok, expect_json_content=True
        )
        self.assertTrue(valid)
        self.assertEqual((pt, ct, tt), (20, 90, 110))
        self.assertIsNone(err)

        # 2. Inline <think>...</think> tag followed by JSON
        think_ok = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<think>checking json</think>\n{"status": "ok"}',
                    },
                }
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 30, "total_tokens": 45},
        }
        valid2, _, _, tt2, err2 = _validate_chat_completion_payload(
            think_ok, expect_json_content=True
        )
        self.assertTrue(valid2)
        self.assertEqual(tt2, 45)
        self.assertIsNone(err2)

        # 3. Reasoning exhausted max_tokens (finish_reason=length, content="")
        #    Must still capture usage tokens and emit clear diagnostic error.
        reasoning_exhausted = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning": "Still thinking about the JSON...",
                    },
                }
            ],
            "usage": {"prompt_tokens": 22, "completion_tokens": 64, "total_tokens": 86},
        }
        valid3, pt3, ct3, tt3, err3 = _validate_chat_completion_payload(
            reasoning_exhausted, expect_json_content=True
        )
        self.assertFalse(valid3)
        self.assertEqual((pt3, ct3, tt3), (22, 64, 86))
        self.assertIn("exhausted max_tokens", err3 or "")

        # 4. Non-JSON mode accepts reasoning_content even when content is None
        reasoning_only = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "Internal reasoning summary.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
        }
        valid4, _, _, tt4, err4 = _validate_chat_completion_payload(
            reasoning_only, expect_json_content=False
        )
        self.assertTrue(valid4)
        self.assertEqual(tt4, 22)
        self.assertIsNone(err4)


if __name__ == "__main__":
    unittest.main()
