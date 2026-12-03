"""High-risk write tool for publishing signed Cortensor-Guard audit bundles."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from openminion import tool

from src.schemas import RunReceipt

_TELEMETRY_CSV_COLUMNS = (
    "probe_id",
    "timestamp_utc",
    "endpoint_url",
    "model",
    "http_status",
    "latency_ms",
    "schema_valid",
    "response_format_ok",
    "rate_limited",
    "retry_after_seconds",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "max_tokens_budget",
    "error_type",
    "content_sha256",
)


def render_audit_report_markdown(receipt: RunReceipt) -> str:
    """Render a deterministic Markdown audit report from a verified RunReceipt."""
    verdict = receipt.verdict
    metrics = verdict.metrics

    lines: list[str] = [
        "# Cortensor-Guard Audit Report",
        "",
        f"- **Verdict**: `{verdict.status}`",
        f"- **Run ID**: `{receipt.run_id}`",
        f"- **Timestamp (UTC)**: `{receipt.created_at_utc}`",
        f"- **Endpoint**: `{receipt.endpoint_url}`",
        f"- **Model**: `{receipt.model}`",
        f"- **Receipt SHA-256**: `{receipt.payload_sha256}`",
        f"- **Integrity Verified**: `{receipt.verify_integrity()}`",
        "",
        "## Endpoint Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Probes | {metrics.total_probes} |",
        f"| Successful Probes | {metrics.success_count} |",
        f"| Schema Pass Rate | {metrics.schema_pass_rate:.2%} |",
        f"| Rate Limits (429) | {metrics.rate_limit_count} |",
        f"| Malformed Responses | {metrics.malformed_count} |",
        f"| Other Errors | {metrics.error_count} |",
        f"| Latency p50 (ms) | {metrics.latency_p50_ms:.3f} |",
        f"| Latency p95 (ms) | {metrics.latency_p95_ms:.3f} |",
        f"| Latency Mean (ms) | {metrics.latency_mean_ms:.3f} |",
        f"| Latency Max (ms) | {metrics.latency_max_ms:.3f} |",
        f"| Total Tokens Used | {metrics.total_tokens_used} |",
        "",
        "## Verdict Reasons",
        "",
    ]

    if verdict.reasons:
        for reason in verdict.reasons:
            lines.append(f"- {reason}")
    else:
        lines.append("- All deterministic health checks passed.")

    lines.extend(["", "## Historical Regression Analysis", ""])
    lines.append(f"- **Regression Detected**: `{verdict.regression_detected}`")
    if verdict.regression_details:
        for detail in verdict.regression_details:
            lines.append(f"- {detail}")
    else:
        lines.append("- No latency or schema pass-rate regressions detected.")

    lines.extend(
        [
            "",
            "## Probe Summary",
            "",
            "| # | HTTP Status | Latency (ms) | Schema Valid | Rate Limited | Error | Content SHA-256 (prefix) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for idx, fact in enumerate(receipt.probe_facts, start=1):
        status_str = str(fact.http_status) if fact.http_status is not None else "ERR"
        error_str = fact.error_type or "-"
        lines.append(
            f"| {idx} | {status_str} | {fact.latency_ms:.3f} | "
            f"{fact.schema_valid} | {fact.rate_limited} | {error_str} | "
            f"`{fact.content_sha256[:12]}` |"
        )

    lines.append("")
    return "\n".join(lines)


@tool(min_scope="WRITE_SAFE", dangerous=True, idempotent=False)
def publish_audit_bundle(
    receipt_json: str,
    output_dir: str = "artifacts/latest",
) -> dict[str, Any]:
    """Verify SHA-256 receipt integrity and publish audit_report.md, raw_facts.json, and telemetry.csv."""
    receipt = RunReceipt.model_validate_json(receipt_json)
    if not receipt.verify_integrity():
        raise ValueError(
            f"Refusing to publish RunReceipt {receipt.run_id!r}: "
            "SHA-256 integrity verification failed"
        )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    report_path = target_dir / "audit_report.md"
    raw_facts_path = target_dir / "raw_facts.json"
    telemetry_path = target_dir / "telemetry.csv"

    # 1. audit_report.md
    report_path.write_text(
        render_audit_report_markdown(receipt),
        encoding="utf-8",
    )

    # 2. raw_facts.json (signed RunReceipt including SHA-256 hash)
    raw_facts_path.write_text(
        json.dumps(receipt.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    # 3. telemetry.csv
    with telemetry_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_TELEMETRY_CSV_COLUMNS)
        writer.writeheader()
        for fact in receipt.probe_facts:
            writer.writerow(
                {
                    "probe_id": fact.probe_id,
                    "timestamp_utc": fact.timestamp_utc,
                    "endpoint_url": fact.endpoint_url,
                    "model": fact.model,
                    "http_status": "" if fact.http_status is None else fact.http_status,
                    "latency_ms": fact.latency_ms,
                    "schema_valid": fact.schema_valid,
                    "response_format_ok": fact.response_format_ok,
                    "rate_limited": fact.rate_limited,
                    "retry_after_seconds": (
                        ""
                        if fact.rate_limit_headers.retry_after_seconds is None
                        else fact.rate_limit_headers.retry_after_seconds
                    ),
                    "prompt_tokens": (
                        "" if fact.prompt_tokens is None else fact.prompt_tokens
                    ),
                    "completion_tokens": (
                        "" if fact.completion_tokens is None else fact.completion_tokens
                    ),
                    "total_tokens": (
                        "" if fact.total_tokens is None else fact.total_tokens
                    ),
                    "max_tokens_budget": fact.max_tokens_budget,
                    "error_type": fact.error_type or "",
                    "content_sha256": fact.content_sha256,
                }
            )

    return {
        "published": True,
        "run_id": receipt.run_id,
        "payload_sha256": receipt.payload_sha256,
        "verified": True,
        "output_dir": str(target_dir.resolve()),
        "files": {
            "audit_report_md": str(report_path.resolve()),
            "raw_facts_json": str(raw_facts_path.resolve()),
            "telemetry_csv": str(telemetry_path.resolve()),
        },
    }
