"""Unit tests for src/tools/memory_store.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from openminion import Agent

from src.schemas import (
    AuditVerdict,
    EndpointMetrics,
    ProbeFact,
    RunReceipt,
    sha256_bytes,
)
from src.tools.memory_store import (
    RunHistoryStore,
    check_endpoint_regression,
    get_endpoint_history_summary,
)


def _make_receipt(
    *,
    run_id: str,
    created_at_utc: str,
    endpoint_url: str,
    latency_p95_ms: float,
    latency_mean_ms: float,
    schema_pass_rate: float,
    status: str = "PASS",
) -> RunReceipt:
    fact = ProbeFact(
        endpoint_url=endpoint_url,
        model="cortensor-default",
        timestamp_utc=created_at_utc,
        http_status=200,
        latency_ms=latency_mean_ms,
        schema_valid=schema_pass_rate >= 0.5,
        response_format_ok=True,
        max_tokens_budget=64,
        total_tokens=26,
        content_sha256=sha256_bytes(run_id.encode("utf-8")),
    )
    metrics = EndpointMetrics(
        endpoint_url=endpoint_url,
        total_probes=4,
        success_count=int(round(4 * schema_pass_rate)),
        rate_limit_count=0,
        malformed_count=4 - int(round(4 * schema_pass_rate)),
        error_count=0,
        schema_pass_rate=schema_pass_rate,
        latency_p50_ms=latency_mean_ms,
        latency_p95_ms=latency_p95_ms,
        latency_mean_ms=latency_mean_ms,
        latency_max_ms=latency_p95_ms,
        total_tokens_used=104,
    )
    verdict = AuditVerdict(
        endpoint_url=endpoint_url,
        status=status,  # type: ignore[arg-type]
        reasons=[],
        regression_detected=False,
        regression_details=[],
        metrics=metrics,
    )
    return RunReceipt.create(
        run_id=run_id,
        created_at_utc=created_at_utc,
        endpoint_url=endpoint_url,
        model="cortensor-default",
        probe_facts=[fact],
        verdict=verdict,
    )


class TestMemoryStore(unittest.TestCase):
    def test_openminion_tool_metadata_is_read_only(self) -> None:
        for fn in (get_endpoint_history_summary, check_endpoint_regression):
            decl = getattr(fn, "tool_decl", None)
            self.assertIsNotNone(decl)
            self.assertEqual(decl.min_scope, "READ_ONLY")
            self.assertTrue(decl.idempotent)

        agent = Agent(tools=[get_endpoint_history_summary, check_endpoint_regression])
        self.assertEqual(
            agent.tools,
            ["get_endpoint_history_summary", "check_endpoint_regression"],
        )

    def test_record_verify_baseline_regression_and_export(self) -> None:
        endpoint = "http://127.0.0.1:8099/v1/chat/completions"
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "history.db"
            export_path = Path(tmpdir) / "history_export.json"
            store = RunHistoryStore(db_path=db_path)

            # Empty history baseline
            empty_reg = store.detect_regression(
                endpoint,
                EndpointMetrics(
                    endpoint_url=endpoint,
                    total_probes=1,
                    success_count=1,
                    rate_limit_count=0,
                    malformed_count=0,
                    error_count=0,
                    schema_pass_rate=1.0,
                    latency_p50_ms=50.0,
                    latency_p95_ms=60.0,
                    latency_mean_ms=50.0,
                    latency_max_ms=60.0,
                    total_tokens_used=26,
                ),
            )
            self.assertFalse(empty_reg["regression_detected"])
            self.assertTrue(empty_reg["insufficient_history"])

            # Record 3 healthy baseline runs (~50ms p95, 100% pass rate)
            for idx in range(1, 4):
                receipt = _make_receipt(
                    run_id=f"baseline-{idx}",
                    created_at_utc=f"2026-12-03T00:0{idx}:00+00:00",
                    endpoint_url=endpoint,
                    latency_p95_ms=50.0,
                    latency_mean_ms=40.0,
                    schema_pass_rate=1.0,
                )
                store.record_receipt(receipt)

            # Round-trip fetch verifies SHA-256
            fetched = store.get_receipt("baseline-2")
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertTrue(fetched.verify_integrity())

            # Tampered receipt is rejected before insertion
            tampered = fetched.model_copy(
                update={
                    "run_id": "tampered-1",
                    "verdict": fetched.verdict.model_copy(update={"status": "FAIL"}),
                }
            )
            with self.assertRaises(ValueError):
                store.record_receipt(tampered)

            # Check @tool history summary
            summary = get_endpoint_history_summary(
                endpoint_url=endpoint,
                db_path=str(db_path),
                window=10,
            )
            self.assertEqual(summary["baseline"]["sample_count"], 3)
            self.assertEqual(summary["baseline"]["mean_p95_latency_ms"], 50.0)
            self.assertEqual(summary["baseline"]["mean_schema_pass_rate"], 1.0)

            # Healthy current run -> no regression
            healthy_check = check_endpoint_regression(
                endpoint_url=endpoint,
                current_p95_ms=60.0,
                current_schema_pass_rate=1.0,
                db_path=str(db_path),
            )
            self.assertFalse(healthy_check["regression_detected"])

            # Latency spike (50ms -> 220ms) + pass rate drop (1.0 -> 0.5) -> regression detected
            regressed_check = check_endpoint_regression(
                endpoint_url=endpoint,
                current_p95_ms=220.0,
                current_schema_pass_rate=0.5,
                db_path=str(db_path),
            )
            self.assertTrue(regressed_check["regression_detected"])
            self.assertEqual(len(regressed_check["reasons"]), 2)

            # Export JSON snapshot
            exported_file = store.export_json(export_path, endpoint_url=endpoint)
            exported_data = json.loads(exported_file.read_text(encoding="utf-8"))
            self.assertEqual(exported_data["count"], 3)
            self.assertEqual(exported_data["endpoint_filter"], endpoint)


if __name__ == "__main__":
    unittest.main()
