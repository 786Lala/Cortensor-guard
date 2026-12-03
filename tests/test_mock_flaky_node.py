"""Unit tests for src/server/mock_flaky_node.py."""

from __future__ import annotations

import time
import unittest

import httpx

from src.server.mock_flaky_node import FlakyNodeConfig, MockFlakyNodeServer


class TestMockFlakyNodeServer(unittest.TestCase):
    def test_health_and_scripted_flaky_sequence(self) -> None:
        config = FlakyNodeConfig(
            base_latency_ms=30.0,
            jitter_ms=0.0,
            retry_after_seconds=3,
            scripted_sequence=["ok", "429", "malformed", "500"],
        )
        with MockFlakyNodeServer(config) as server:
            with httpx.Client(timeout=5.0) as client:
                health = client.get(f"{server.base_url}/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["status"], "ok")

                url = f"{server.base_url}/v1/chat/completions"
                payload = {
                    "model": "cortensor-test",
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 20,
                }

                # 1. OK + artificial latency check
                t0 = time.perf_counter()
                r1 = client.post(url, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(r1.status_code, 200)
                self.assertGreaterEqual(elapsed_ms, 20.0)
                body1 = r1.json()
                self.assertEqual(body1["model"], "cortensor-test")
                self.assertIn("choices", body1)
                self.assertEqual(r1.headers.get("x-ratelimit-limit-requests"), "60")

                # 2. 429 rate limit with headers
                r2 = client.post(url, json=payload)
                self.assertEqual(r2.status_code, 429)
                self.assertEqual(r2.headers.get("retry-after"), "3")
                self.assertEqual(r2.headers.get("x-ratelimit-remaining-requests"), "0")

                # 3. Malformed non-JSON response on HTTP 200
                r3 = client.post(url, json=payload)
                self.assertEqual(r3.status_code, 200)
                with self.assertRaises(ValueError):
                    r3.json()

                # 4. Simulated 500 error
                r4 = client.post(url, json=payload)
                self.assertEqual(r4.status_code, 500)
                self.assertEqual(server.request_count, 4)

    def test_every_n_deterministic_modes(self) -> None:
        config = FlakyNodeConfig(
            base_latency_ms=0.0,
            rate_limit_every_n=2,
            malformed_every_n=3,
        )
        with MockFlakyNodeServer(config) as server:
            url = f"{server.base_url}/v1/chat/completions"
            payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
            with httpx.Client(timeout=5.0) as client:
                statuses = []
                json_ok = []
                for _ in range(4):
                    resp = client.post(url, json=payload)
                    statuses.append(resp.status_code)
                    try:
                        resp.json()
                        json_ok.append(True)
                    except ValueError:
                        json_ok.append(False)
                # Req 1: ok, Req 2: 429, Req 3: malformed (200 invalid JSON), Req 4: 429
                self.assertEqual(statuses, [200, 429, 200, 429])
                self.assertEqual(json_ok, [True, True, False, True])


if __name__ == "__main__":
    unittest.main()
