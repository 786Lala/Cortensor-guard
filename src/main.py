"""Rich CLI entrypoint for Cortensor-Guard."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import logging
import os
import sys
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from src.agents.pipeline import CortensorGuardPipeline, PipelineConfig, PipelineResult
from src.server.mock_flaky_node import FlakyNodeConfig, MockFlakyNodeServer
from src.tools.memory_store import DEFAULT_DB_PATH
from src.tools.probes import (
    DEFAULT_MAX_TOKENS_PER_PROBE,
    DEFAULT_TOTAL_TOKENS_BUDGET,
    MAX_STEPS_LIMIT,
    MAX_TOKENS_PER_PROBE_LIMIT,
    MAX_TOTAL_TOKENS_BUDGET,
)


def _configure_logging(*, verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level)
    for noisy_logger in ("openminion", "alembic", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(level)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cortensor-guard",
        description=(
            "Cortensor-Guard: deterministic multi-agent OpenMinion 0.1.25 auditor "
            "for OpenAI-compatible decentralized inference nodes."
        ),
    )
    parser.add_argument(
        "--endpoint",
        default="",
        help="Target OpenAI-compatible endpoint URL (optional when --mock is set).",
    )
    parser.add_argument(
        "--model",
        default="cortensor-default",
        help="Model identifier sent to the target inference endpoint.",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="API key for the target endpoint (falls back to CORTENSOR_API_KEY / OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Automatically start local mock_flaky_node.py for an instant offline demo.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_TOTAL_TOKENS_BUDGET,
        help=f"Strict maximum total token budget (1..{MAX_TOTAL_TOKENS_BUDGET}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_PROBE,
        help=(
            f"Max completion tokens per probe (1..{MAX_TOKENS_PER_PROBE_LIMIT}; "
            "default 256 gives reasoning models room to emit final content)."
        ),
    )
    parser.add_argument(
        "--probes",
        type=int,
        default=4,
        help=f"Number of deterministic probes to run (1..{MAX_STEPS_LIMIT}).",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/latest",
        help="Directory where audit_report.md, raw_facts.json, and telemetry.csv are saved.",
    )
    parser.add_argument(
        "--db-path",
        default=DEFAULT_DB_PATH,
        help="SQLite history store path for regression tracking.",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve the Publisher Agent write gate without prompting.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show verbose OpenMinion runtime logs.",
    )
    return parser


def _make_interactive_approval_callback(
    console: Console,
) -> Any:
    def _prompt_human(
        tool_name: str,
        args: dict[str, Any],
        approval_id: str,
    ) -> bool:
        body = (
            f"[bold yellow]Human Approval Required[/bold yellow]\n"
            f"Approval ID : [cyan]{approval_id}[/cyan]\n"
            f"Tool        : [bold]{tool_name}[/bold] (min_scope=WRITE_SAFE, dangerous=True)\n"
            f"Output Dir  : {args.get('output_dir')}\n"
            f"Run ID      : {args.get('run_id')}\n"
            f"Verdict     : {args.get('verdict_status')}\n"
            f"SHA-256     : {args.get('payload_sha256')}"
        )
        console.print(Panel(body, title="OpenMinion Approval Gate", border_style="yellow"))
        return Confirm.ask("Approve publishing signed audit bundle?", default=False)

    return _prompt_human


def _render_result(console: Console, result: PipelineResult) -> None:
    status_style = {
        "PASS": "bold green",
        "DEGRADED": "bold yellow",
        "FAIL": "bold red",
    }[result.verdict.status]

    metrics = result.metrics
    table = Table(title="Endpoint Audit Metrics", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Endpoint", metrics.endpoint_url)
    table.add_row("Verdict", f"[{status_style}]{result.verdict.status}[/{status_style}]")
    table.add_row("Probes (Success / Total)", f"{metrics.success_count} / {metrics.total_probes}")
    table.add_row("Schema Pass Rate", f"{metrics.schema_pass_rate:.2%}")
    table.add_row("Rate Limits (429)", str(metrics.rate_limit_count))
    table.add_row("Malformed Responses", str(metrics.malformed_count))
    table.add_row("Latency p50 / p95 / max (ms)", f"{metrics.latency_p50_ms:.2f} / {metrics.latency_p95_ms:.2f} / {metrics.latency_max_ms:.2f}")
    table.add_row("Total Tokens Used", str(metrics.total_tokens_used))
    table.add_row("Regression Detected", str(result.verdict.regression_detected))
    table.add_row("Judge Attempts", str(result.judge_attempts))
    console.print(table)

    roles_table = Table(title="OpenMinion Multi-Agent Role Isolation", show_header=True, header_style="bold magenta")
    roles_table.add_column("Agent", style="bold")
    roles_table.add_column("Assigned Tools")
    for agent_name, tool_names in result.agent_roles.items():
        roles_table.add_row(agent_name, ", ".join(tool_names) if tool_names else "(none — zero tool access)")
    console.print(roles_table)

    summary_lines = [
        f"[bold]Run ID[/bold]          : {result.receipt.run_id}",
        f"[bold]Receipt SHA-256[/bold] : {result.receipt.payload_sha256}",
        f"[bold]Integrity Check[/bold] : {result.receipt.verify_integrity()}",
        f"[bold]Approval Gate[/bold]   : {result.approval_decision}",
        f"[bold]Published[/bold]       : {result.published}",
    ]
    if result.publish_result and result.publish_result.get("files"):
        files = result.publish_result["files"]
        summary_lines.extend(
            [
                f"[bold]audit_report.md[/bold] : {files['audit_report_md']}",
                f"[bold]raw_facts.json[/bold]  : {files['raw_facts_json']}",
                f"[bold]telemetry.csv[/bold]   : {files['telemetry_csv']}",
            ]
        )
    console.print(
        Panel(
            "\n".join(summary_lines),
            title="Signed Run Receipt & Bundle",
            border_style="green" if result.published else "yellow",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    console = Console()
    if not args.mock and not args.endpoint.strip():
        parser.error("Provide --endpoint <URL> or pass --mock for an offline demo.")

    api_key = (
        args.api_key
        or os.environ.get("CORTENSOR_API_KEY", "")
        or os.environ.get("OPENAI_API_KEY", "")
    )

    mock_ctx = (
        MockFlakyNodeServer(
            FlakyNodeConfig(
                base_latency_ms=25.0,
                jitter_ms=10.0,
                retry_after_seconds=2,
                scripted_sequence=["ok", "429", "malformed", "ok"],
                seed=42,
            )
        )
        if args.mock
        else nullcontext(None)
    )

    with mock_ctx as mock_server:
        target_endpoint = (
            mock_server.base_url if mock_server is not None else args.endpoint.strip()
        )
        mode_label = "OFFLINE MOCK NODE" if args.mock else "LIVE ENDPOINT"
        console.print(
            Panel(
                f"[bold cyan]Cortensor-Guard[/bold cyan] ({mode_label})\n"
                f"Target : {target_endpoint}\n"
                f"Model  : {args.model}\n"
                f"Budget : {args.budget} tokens / {args.probes} probes",
                border_style="cyan",
            )
        )

        config = PipelineConfig(
            endpoint_url=target_endpoint,
            model=args.model,
            api_key=api_key,
            num_probes=args.probes,
            max_tokens_per_probe=args.max_tokens,
            token_budget=args.budget,
            output_dir=args.output_dir,
            db_path=args.db_path,
            auto_approve=args.auto_approve,
        )
        approval_cb = (
            None if args.auto_approve else _make_interactive_approval_callback(console)
        )

        with CortensorGuardPipeline(config, approval_callback=approval_cb) as pipeline:
            result = pipeline.run()

        _render_result(console, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
