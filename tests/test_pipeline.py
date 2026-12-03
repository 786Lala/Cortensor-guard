"""Unit and integration tests for src/agents/pipeline.py and src/main.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.agents.pipeline import (
    CortensorGuardPipeline,
    PipelineConfig,
    build_local_api_runtime,
)
from src.main import main as cli_main
from src.schemas import RunReceipt
from src.server.mock_flaky_node import FlakyNodeConfig, MockFlakyNodeServer


class TestMultiAgentPipeline(unittest.TestCase):
    def test_role_isolation_self_healing_judge_and_approval_gate(self) -> None:
        mock_cfg = FlakyNodeConfig(
            base_latency_ms=5.0,
            retry_after_seconds=2,
            scripted_sequence=["ok", "429", "malformed", "ok"],
        )
        with (
            MockFlakyNodeServer(mock_cfg) as server,
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            root = Path(tmpdir)
            runtime = build_local_api_runtime(root / "om_runtime")
            try:
                # 1) Denied approval gate + self-healing Semantic Judge validation retry
                denied_calls: list[tuple[str, str]] = []

                def deny_callback(
                    tool_name: str, args: dict[str, object], approval_id: str
                ) -> bool:
                    denied_calls.append((tool_name, approval_id))
                    return False

                out_denied = root / "out_denied"
                cfg_denied = PipelineConfig(
                    endpoint_url=server.base_url,
                    model="cortensor-test",
                    num_probes=4,
                    token_budget=256,
                    output_dir=str(out_denied),
                    db_path=str(root / "history.db"),
                    auto_approve=False,
                    simulate_initial_validation_error=True,
                )
                pipeline_denied = CortensorGuardPipeline(
                    cfg_denied,
                    runtime=runtime,
                    approval_callback=deny_callback,
                )
                res_denied = pipeline_denied.run()

                # Verify strict role isolation across all 4 agents
                self.assertEqual(
                    res_denied.agent_roles["probe_agent"],
                    ["probe_chat_completion", "run_probe_suite"],
                )
                self.assertEqual(
                    res_denied.agent_roles["memory_analyst"],
                    ["get_endpoint_history_summary", "check_endpoint_regression"],
                )
                self.assertEqual(res_denied.agent_roles["semantic_judge"], [])
                self.assertEqual(
                    res_denied.agent_roles["publisher_agent"],
                    ["publish_audit_bundle"],
                )

                # Verify Semantic Judge self-healing retry loop recovered on attempt 2
                self.assertEqual(res_denied.judge_attempts, 2)
                self.assertEqual(len(res_denied.judge_validation_errors), 1)
                self.assertEqual(res_denied.verdict.status, "DEGRADED")
                self.assertTrue(res_denied.receipt.verify_integrity())

                # Verify approval gate blocked publishing when denied
                self.assertTrue(res_denied.approval_required)
                self.assertEqual(res_denied.approval_decision, "denied")
                self.assertFalse(res_denied.published)
                self.assertEqual(len(denied_calls), 1)
                self.assertEqual(denied_calls[0][0], "publish_audit_bundle")
                self.assertFalse((out_denied / "audit_report.md").exists())

                # 2) Approved callback publishes signed bundle
                approved_calls: list[str] = []

                def approve_callback(
                    tool_name: str, args: dict[str, object], approval_id: str
                ) -> bool:
                    approved_calls.append(tool_name)
                    return True

                out_approved = root / "out_approved"
                cfg_approved = PipelineConfig(
                    endpoint_url=server.base_url,
                    model="cortensor-test",
                    num_probes=4,
                    token_budget=256,
                    output_dir=str(out_approved),
                    db_path=str(root / "history.db"),
                    auto_approve=False,
                )
                pipeline_approved = CortensorGuardPipeline(
                    cfg_approved,
                    runtime=runtime,
                    approval_callback=approve_callback,
                )
                res_approved = pipeline_approved.run()

                self.assertEqual(res_approved.approval_decision, "approved")
                self.assertTrue(res_approved.published)
                self.assertEqual(approved_calls, ["publish_audit_bundle"])
                self.assertTrue((out_approved / "audit_report.md").exists())
                self.assertTrue((out_approved / "raw_facts.json").exists())
                self.assertTrue((out_approved / "telemetry.csv").exists())

                saved_receipt = RunReceipt.model_validate_json(
                    (out_approved / "raw_facts.json").read_text(encoding="utf-8")
                )
                self.assertTrue(saved_receipt.verify_integrity())
            finally:
                runtime.close()

    def test_cli_mock_auto_approve_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "cli_bundle"
            db_path = root / "cli_history.db"
            exit_code = cli_main(
                [
                    "--mock",
                    "--auto-approve",
                    "--budget",
                    "256",
                    "--probes",
                    "4",
                    "--output-dir",
                    str(out_dir),
                    "--db-path",
                    str(db_path),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue((out_dir / "audit_report.md").exists())
            self.assertTrue((out_dir / "raw_facts.json").exists())
            self.assertTrue((out_dir / "telemetry.csv").exists())

            receipt = RunReceipt.model_validate_json(
                (out_dir / "raw_facts.json").read_text(encoding="utf-8")
            )
            self.assertTrue(receipt.verify_integrity())
            self.assertEqual(receipt.verdict.status, "DEGRADED")


if __name__ == "__main__":
    unittest.main()
