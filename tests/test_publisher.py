"""Unit tests for src/tools/publisher.py."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from openminion import Agent
from openminion.modules.policy.runtime.action_policy import derive_tool_risk_spec

from src.schemas import (
    AuditVerdict,
    EndpointMetrics,
    ProbeFact,
    RateLimitHeaders,
    RunReceipt,
    sha256_bytes,
)
from src.tools.publisher import publish_audit_bundle


def _build_signed_receipt() -> RunReceipt:
    endpoint = "http://127.0.0.1:8099/v1/chat/completions"
    facts = [
        ProbeFact(
            endpoint_url=endpoint,
            model="cortensor-default",
            http_status=200,
            latency_ms=30.0,
            schema_valid=True,
            response_format_ok=True,
            rate_limited=False,
            prompt_tokens=14,
            completion_tokens=12,
            total_tokens=26,
            max_tokens_budget=64,
            content_sha256=sha256_bytes(b"ok"),
        ),
        ProbeFact(
            endpoint_url=endpoint,
            model="cortensor-default",
            http_status=429,
            latency_ms=15.0,
            schema_valid=False,
            response_format_ok=True,
            rate_limited=True,
            rate_limit_headers=RateLimitHeaders(
                remaining_requests="0",
                retry_after_seconds=2.0,
            ),
            max_tokens_budget=64,
            error_type="RateLimitError",
            error_message="Endpoint returned HTTP 429",
            content_sha256=sha256_bytes(b"429"),
        ),
    ]
    metrics = EndpointMetrics(
        endpoint_url=endpoint,
        total_probes=2,
        success_count=1,
        rate_limit_count=1,
        malformed_count=0,
        error_count=0,
        schema_pass_rate=0.5,
        latency_p50_ms=22.5,
        latency_p95_ms=29.25,
        latency_mean_ms=22.5,
        latency_max_ms=30.0,
        total_tokens_used=26,
    )
    verdict = AuditVerdict(
        endpoint_url=endpoint,
        status="DEGRADED",
        reasons=["Encountered 1 HTTP 429 rate-limit response(s)."],
        regression_detected=False,
        regression_details=[],
        metrics=metrics,
    )
    return RunReceipt.create(
        endpoint_url=endpoint,
        model="cortensor-default",
        probe_facts=facts,
        verdict=verdict,
        run_id="pub-test-001",
    )


class TestPublisherTool(unittest.TestCase):
    def test_openminion_tool_risk_requires_confirmation(self) -> None:
        decl = publish_audit_bundle.tool_decl
        self.assertEqual(decl.min_scope, "WRITE_SAFE")
        self.assertTrue(decl.dangerous)
        self.assertFalse(decl.idempotent)

        risk = derive_tool_risk_spec(tool_name=decl.name, tool=decl)
        self.assertEqual(risk.risk_class, "destructive")
        self.assertTrue(risk.default_confirm)

        agent = Agent(tools=[publish_audit_bundle])
        self.assertEqual(agent.tools, ["publish_audit_bundle"])

    def test_publish_writes_all_three_verified_artifacts(self) -> None:
        receipt = _build_signed_receipt()
        with tempfile.TemporaryDirectory() as tmpdir:
            res = publish_audit_bundle(
                receipt_json=receipt.model_dump_json(),
                output_dir=tmpdir,
            )
            self.assertTrue(res["published"])
            self.assertTrue(res["verified"])
            self.assertEqual(res["payload_sha256"], receipt.payload_sha256)

            out = Path(tmpdir)
            report_text = (out / "audit_report.md").read_text(encoding="utf-8")
            self.assertIn("DEGRADED", report_text)
            self.assertIn(receipt.payload_sha256, report_text)

            raw_receipt = RunReceipt.model_validate_json(
                (out / "raw_facts.json").read_text(encoding="utf-8")
            )
            self.assertTrue(raw_receipt.verify_integrity())
            self.assertEqual(raw_receipt.run_id, "pub-test-001")

            with (out / "telemetry.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["http_status"], "200")
            self.assertEqual(rows[1]["http_status"], "429")
            self.assertEqual(rows[1]["retry_after_seconds"], "2.0")

    def test_publish_rejects_tampered_receipt(self) -> None:
        receipt = _build_signed_receipt()
        tampered = receipt.model_copy(
            update={"verdict": receipt.verdict.model_copy(update={"status": "PASS"})}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                publish_audit_bundle(
                    receipt_json=tampered.model_dump_json(),
                    output_dir=tmpdir,
                )


if __name__ == "__main__":
    unittest.main()
