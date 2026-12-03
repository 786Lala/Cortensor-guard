"""Lightweight local HTTP server simulating a flaky decentralized inference node."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import random
import threading
import time
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

FlakyBehavior = Literal["ok", "429", "malformed", "500"]


class FlakyNodeConfig(BaseModel):
    """Configuration for the local flaky OpenAI-compatible mock server."""

    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=0, ge=0, le=65535)
    base_latency_ms: float = Field(default=15.0, ge=0.0)
    jitter_ms: float = Field(default=0.0, ge=0.0)
    rate_limit_every_n: int = Field(default=0, ge=0)
    malformed_every_n: int = Field(default=0, ge=0)
    error_500_every_n: int = Field(default=0, ge=0)
    rate_limit_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    malformed_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int | None = None
    retry_after_seconds: int = Field(default=2, ge=1)
    scripted_sequence: list[FlakyBehavior] | None = None


class _MockNodeState:
    def __init__(self, config: FlakyNodeConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._rng = random.Random(config.seed)
        self.request_count = 0

    def reset(self) -> None:
        with self._lock:
            self.request_count = 0
            self._rng = random.Random(self.config.seed)

    def next_behavior_and_delay(self) -> tuple[int, FlakyBehavior, float]:
        with self._lock:
            self.request_count += 1
            req_num = self.request_count

            jitter = (
                self._rng.uniform(0.0, self.config.jitter_ms)
                if self.config.jitter_ms > 0
                else 0.0
            )
            delay_s = (self.config.base_latency_ms + jitter) / 1000.0

            if self.config.scripted_sequence:
                seq = self.config.scripted_sequence
                behavior = seq[(req_num - 1) % len(seq)]
                return req_num, behavior, delay_s

            if (
                self.config.rate_limit_every_n > 0
                and req_num % self.config.rate_limit_every_n == 0
            ):
                return req_num, "429", delay_s

            if (
                self.config.malformed_every_n > 0
                and req_num % self.config.malformed_every_n == 0
            ):
                return req_num, "malformed", delay_s

            if (
                self.config.error_500_every_n > 0
                and req_num % self.config.error_500_every_n == 0
            ):
                return req_num, "500", delay_s

            roll = self._rng.random()
            if roll < self.config.rate_limit_prob:
                return req_num, "429", delay_s
            if roll < self.config.rate_limit_prob + self.config.malformed_prob:
                return req_num, "malformed", delay_s
            return req_num, "ok", delay_s


def _make_handler(state: _MockNodeState) -> type[BaseHTTPRequestHandler]:
    class FlakyNodeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence default stderr access logs during automated tests.
            return

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            *,
            content_type: str = "application/json",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                payload = json.dumps(
                    {
                        "status": "ok",
                        "node": "mock-flaky-node",
                        "requests_served": state.request_count,
                    }
                ).encode("utf-8")
                self._send_bytes(200, payload)
                return
            self._send_bytes(404, b'{"error":{"message":"Not found"}}')

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_bytes(404, b'{"error":{"message":"Not found"}}')
                return

            content_length = int(self.headers.get("Content-Length", "0") or "0")
            raw_request = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                request_json = json.loads(raw_request.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_bytes(400, b'{"error":{"message":"Invalid JSON body"}}')
                return

            model = str(request_json.get("model") or "cortensor-mock")
            max_tokens_raw = request_json.get("max_tokens", 32)
            max_tokens = (
                int(max_tokens_raw)
                if isinstance(max_tokens_raw, int) and max_tokens_raw > 0
                else 32
            )

            req_num, behavior, delay_s = state.next_behavior_and_delay()
            if delay_s > 0:
                time.sleep(delay_s)

            if behavior == "429":
                retry_after = str(state.config.retry_after_seconds)
                body = json.dumps(
                    {
                        "error": {
                            "message": "Rate limit exceeded on decentralized node",
                            "type": "rate_limit_error",
                            "code": "rate_limit_exceeded",
                        }
                    }
                ).encode("utf-8")
                self._send_bytes(
                    429,
                    body,
                    extra_headers={
                        "Retry-After": retry_after,
                        "x-ratelimit-limit-requests": "10",
                        "x-ratelimit-remaining-requests": "0",
                        "x-ratelimit-reset-requests": f"{retry_after}s",
                        "x-ratelimit-limit-tokens": "1000",
                        "x-ratelimit-remaining-tokens": "0",
                        "x-ratelimit-reset-tokens": f"{retry_after}s",
                    },
                )
                return

            if behavior == "malformed":
                # Simulated truncated/corrupted non-JSON payload with HTTP 200.
                corrupt_body = (
                    b'{"id":"chatcmpl-corrupt","choices":[{"message":{"content":"{\\"status\\":'
                )
                self._send_bytes(200, corrupt_body)
                return

            if behavior == "500":
                body = json.dumps(
                    {
                        "error": {
                            "message": "Simulated upstream inference worker crash",
                            "type": "server_error",
                        }
                    }
                ).encode("utf-8")
                self._send_bytes(500, body)
                return

            prompt_tokens = 14
            completion_tokens = min(12, max_tokens)
            total_tokens = prompt_tokens + completion_tokens
            response_payload = {
                "id": f"chatcmpl-{uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "status": "ok",
                                    "node": "mock-flaky-node",
                                    "request_number": req_num,
                                }
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                },
            }
            self._send_bytes(
                200,
                json.dumps(response_payload).encode("utf-8"),
                extra_headers={
                    "x-ratelimit-limit-requests": "60",
                    "x-ratelimit-remaining-requests": str(max(0, 60 - req_num)),
                    "x-ratelimit-reset-requests": "60s",
                    "x-ratelimit-limit-tokens": "10000",
                    "x-ratelimit-remaining-tokens": str(
                        max(0, 10000 - req_num * total_tokens)
                    ),
                    "x-ratelimit-reset-tokens": "60s",
                },
            )

    return FlakyNodeHandler


class MockFlakyNodeServer:
    """Thread-backed local HTTP server simulating a flaky OpenAI-compatible node."""

    def __init__(self, config: FlakyNodeConfig | None = None) -> None:
        self.config = config or FlakyNodeConfig()
        self._state = _MockNodeState(self.config)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("MockFlakyNodeServer is not running")
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.port}"

    @property
    def request_count(self) -> int:
        return self._state.request_count

    def reset(self) -> None:
        self._state.reset()

    def start(self) -> MockFlakyNodeServer:
        if self._server is not None:
            return self
        handler_cls = _make_handler(self._state)
        self._server = ThreadingHTTPServer(
            (self.config.host, self.config.port),
            handler_cls,
        )
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="mock-flaky-node",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._server = None
        self._thread = None

    def __enter__(self) -> MockFlakyNodeServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Cortensor-Guard local flaky OpenAI-compatible mock node."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--base-latency-ms", type=float, default=40.0)
    parser.add_argument("--jitter-ms", type=float, default=15.0)
    parser.add_argument("--rate-limit-every-n", type=int, default=4)
    parser.add_argument("--malformed-every-n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = FlakyNodeConfig(
        host=args.host,
        port=args.port,
        base_latency_ms=args.base_latency_ms,
        jitter_ms=args.jitter_ms,
        rate_limit_every_n=args.rate_limit_every_n,
        malformed_every_n=args.malformed_every_n,
        seed=args.seed,
    )
    with MockFlakyNodeServer(cfg) as server:
        print(
            f"MockFlakyNodeServer listening on {server.base_url} "
            f"(Ctrl+C to stop)"
        )
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
