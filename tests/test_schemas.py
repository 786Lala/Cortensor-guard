"""Unit tests for src/schemas.py."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.schemas import (
    AuditVerdict,
    EndpointMetrics,
    ProbeFact,
    RateLimitHeaders,
    RunReceipt,
    sha256_bytes,
)


def _sample_fact(endpoint: str = "http://127.0.0.1:8099/v1/chat/completions") -> ProbeFact:
    return ProbeFact(
        endpoint_url=endpoint,
        model="cortensor-default",
        http_status=200,
        latency_ms=42.5,
        schema_valid=True,
        response_format_ok=True,
        rate_limited=False,
        rate_limit_headers=RateLimitHeaders(
            limit_requests="60",
            remaining_requests="59",
        ),
        prompt_tokens=14,
        completion_tokens=12,
        total_tokens=26,
        max_tokens_budget=64,
        raw_body_excerpt='{"choices":[]}',
        content_sha256=sha256_bytes(b'{"choices":[]}'),
    )


def _sample_verdict(endpoint: str = "http://127.0.0.1:8099/v1/chat/completions") -> AuditVerdict:
    metrics = EndpointMetrics(
        endpoint_url=endpoint,
        total_probes=1,
        success_count=1,
        rate_limit_count=0,
        malformed_count=0,
        error_count=0,
        schema_pass_rate=1.0,
        latency_p50_ms=42.5,
        latency_p95_ms=42.5,
        latency_mean_ms=42.5,
        latency_max_ms=42.5,
        total_tokens_used=26,
    )
    return AuditVerdict(
        endpoint_url=endpoint,
        status="PASS",
        reasons=["All probes passed"],
        regression_detected=False,
        regression_details=[],
        metrics=metrics,
    )


class TestSchemas(unittest.TestCase):
    def test_extra_fields_forbidden(self) -> None:
        with self.assertRaises(ValidationError):
            ProbeFact(
                endpoint_url="http://127.0.0.1:8099/v1/chat/completions",
                model="cortensor-default",
                http_status=200,
                latency_ms=10.0,
                schema_valid=True,
                response_format_ok=True,
                max_tokens_budget=64,
                content_sha256=sha256_bytes(b"ok"),
                unexpected_field="boom",  # type: ignore[call-arg]
            )

    def test_invalid_sha256_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ProbeFact(
                endpoint_url="http://127.0.0.1:8099/v1/chat/completions",
                model="cortensor-default",
                http_status=200,
                latency_ms=10.0,
                schema_valid=True,
                response_format_ok=True,
                max_tokens_budget=64,
                content_sha256="not-a-sha256",
            )

    def test_receipt_sha256_creation_and_verification(self) -> None:
        endpoint = "http://127.0.0.1:8099/v1/chat/completions"
        receipt = RunReceipt.create(
            endpoint_url=endpoint,
            model="cortensor-default",
            probe_facts=[_sample_fact(endpoint)],
            verdict=_sample_verdict(endpoint),
            run_id="run-001",
            created_at_utc="2026-12-03T00:00:00+00:00",
        )
        self.assertTrue(receipt.verify_integrity())
        self.assertEqual(len(receipt.payload_sha256), 64)

        # Round-trip JSON serialization must preserve SHA-256 integrity.
        restored = RunReceipt.model_validate_json(receipt.model_dump_json())
        self.assertTrue(restored.verify_integrity())
        self.assertEqual(restored.payload_sha256, receipt.payload_sha256)

    def test_receipt_detects_tampering(self) -> None:
        endpoint = "http://127.0.0.1:8099/v1/chat/completions"
        receipt = RunReceipt.create(
            endpoint_url=endpoint,
            model="cortensor-default",
            probe_facts=[_sample_fact(endpoint)],
            verdict=_sample_verdict(endpoint),
            run_id="run-002",
        )
        self.assertTrue(receipt.verify_integrity())

        tampered_verdict = receipt.verdict.model_copy(update={"status": "FAIL"})
        tampered = receipt.model_copy(update={"verdict": tampered_verdict})
        self.assertFalse(tampered.verify_integrity())


if __name__ == "__main__":
    unittest.main()
