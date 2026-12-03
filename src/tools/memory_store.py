"""Persistent SQLite + JSON run history store and regression detector."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any

from openminion import tool

from src.schemas import EndpointMetrics, RunReceipt

DEFAULT_DB_PATH = ".cortensor_guard/history.db"

_CREATE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    endpoint_url TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    schema_pass_rate REAL NOT NULL,
    latency_p50_ms REAL NOT NULL,
    latency_p95_ms REAL NOT NULL,
    latency_mean_ms REAL NOT NULL,
    latency_max_ms REAL NOT NULL,
    rate_limit_count INTEGER NOT NULL,
    malformed_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    total_probes INTEGER NOT NULL,
    total_tokens_used INTEGER NOT NULL,
    payload_sha256 TEXT NOT NULL,
    receipt_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_endpoint_time
    ON runs (endpoint_url, created_at_utc DESC);
"""


class RunHistoryStore:
    """SQLite-backed audit run store with SHA-256 verification and regression detection."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_CREATE_SCHEMA_SQL)

    def record_receipt(self, receipt: RunReceipt) -> None:
        """Verify receipt SHA-256 integrity and persist it to SQLite."""
        if not receipt.verify_integrity():
            raise ValueError(
                f"RunReceipt {receipt.run_id!r} failed SHA-256 integrity verification"
            )

        metrics = receipt.verdict.metrics
        receipt_json = receipt.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id,
                    created_at_utc,
                    endpoint_url,
                    model,
                    status,
                    schema_pass_rate,
                    latency_p50_ms,
                    latency_p95_ms,
                    latency_mean_ms,
                    latency_max_ms,
                    rate_limit_count,
                    malformed_count,
                    error_count,
                    total_probes,
                    total_tokens_used,
                    payload_sha256,
                    receipt_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.run_id,
                    receipt.created_at_utc,
                    receipt.endpoint_url,
                    receipt.model,
                    receipt.verdict.status,
                    metrics.schema_pass_rate,
                    metrics.latency_p50_ms,
                    metrics.latency_p95_ms,
                    metrics.latency_mean_ms,
                    metrics.latency_max_ms,
                    metrics.rate_limit_count,
                    metrics.malformed_count,
                    metrics.error_count,
                    metrics.total_probes,
                    metrics.total_tokens_used,
                    receipt.payload_sha256,
                    receipt_json,
                ),
            )

    def get_receipt(self, run_id: str) -> RunReceipt | None:
        """Load a persisted RunReceipt by run_id and verify its SHA-256 hash."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT receipt_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        receipt = RunReceipt.model_validate_json(row["receipt_json"])
        if not receipt.verify_integrity():
            raise ValueError(
                f"Stored RunReceipt {run_id!r} failed SHA-256 integrity verification"
            )
        return receipt

    def get_recent_runs(
        self,
        endpoint_url: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return recent run summaries for an endpoint, ordered newest-first."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    run_id,
                    created_at_utc,
                    endpoint_url,
                    model,
                    status,
                    schema_pass_rate,
                    latency_p50_ms,
                    latency_p95_ms,
                    latency_mean_ms,
                    latency_max_ms,
                    rate_limit_count,
                    malformed_count,
                    error_count,
                    total_probes,
                    total_tokens_used,
                    payload_sha256
                FROM runs
                WHERE endpoint_url = ?
                ORDER BY created_at_utc DESC, rowid DESC
                LIMIT ?
                """,
                (endpoint_url, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_endpoint_baseline(
        self,
        endpoint_url: str,
        window: int = 10,
    ) -> dict[str, Any]:
        """Compute historical latency and schema pass-rate baselines for an endpoint."""
        runs = self.get_recent_runs(endpoint_url, limit=window)
        count = len(runs)
        if count == 0:
            return {
                "endpoint_url": endpoint_url,
                "sample_count": 0,
                "mean_latency_ms": None,
                "mean_p95_latency_ms": None,
                "mean_schema_pass_rate": None,
                "total_rate_limits": 0,
                "total_malformed": 0,
            }

        mean_latency = round(sum(r["latency_mean_ms"] for r in runs) / count, 3)
        mean_p95 = round(sum(r["latency_p95_ms"] for r in runs) / count, 3)
        mean_pass_rate = round(sum(r["schema_pass_rate"] for r in runs) / count, 4)
        total_rl = sum(int(r["rate_limit_count"]) for r in runs)
        total_malformed = sum(int(r["malformed_count"]) for r in runs)

        return {
            "endpoint_url": endpoint_url,
            "sample_count": count,
            "mean_latency_ms": mean_latency,
            "mean_p95_latency_ms": mean_p95,
            "mean_schema_pass_rate": mean_pass_rate,
            "total_rate_limits": total_rl,
            "total_malformed": total_malformed,
        }

    def detect_regression(
        self,
        endpoint_url: str,
        current_metrics: EndpointMetrics,
        *,
        latency_regression_ratio: float = 1.5,
        min_latency_delta_ms: float = 50.0,
        pass_rate_drop_threshold: float = 0.10,
        window: int = 10,
    ) -> dict[str, Any]:
        """Compare current metrics against historical baseline to flag regressions."""
        baseline = self.get_endpoint_baseline(endpoint_url, window=window)
        if baseline["sample_count"] == 0:
            return {
                "endpoint_url": endpoint_url,
                "regression_detected": False,
                "insufficient_history": True,
                "reasons": [],
                "baseline": baseline,
                "current": {
                    "latency_p95_ms": current_metrics.latency_p95_ms,
                    "schema_pass_rate": current_metrics.schema_pass_rate,
                },
            }

        reasons: list[str] = []
        base_p95 = float(baseline["mean_p95_latency_ms"])
        base_pass_rate = float(baseline["mean_schema_pass_rate"])

        latency_delta = current_metrics.latency_p95_ms - base_p95
        if latency_delta >= min_latency_delta_ms and (
            base_p95 == 0.0
            or current_metrics.latency_p95_ms > base_p95 * latency_regression_ratio
        ):
            reasons.append(
                f"p95 latency regressed from {base_p95:.2f}ms to "
                f"{current_metrics.latency_p95_ms:.2f}ms (+{latency_delta:.2f}ms)"
            )

        pass_rate_drop = base_pass_rate - current_metrics.schema_pass_rate
        if pass_rate_drop >= pass_rate_drop_threshold:
            reasons.append(
                f"schema pass rate dropped from {base_pass_rate:.2%} to "
                f"{current_metrics.schema_pass_rate:.2%} (-{pass_rate_drop:.2%})"
            )

        return {
            "endpoint_url": endpoint_url,
            "regression_detected": bool(reasons),
            "insufficient_history": False,
            "reasons": reasons,
            "baseline": baseline,
            "current": {
                "latency_p95_ms": current_metrics.latency_p95_ms,
                "schema_pass_rate": current_metrics.schema_pass_rate,
            },
        }

    def export_json(
        self,
        output_path: str | Path,
        endpoint_url: str | None = None,
    ) -> Path:
        """Export persisted run history (including full receipts) to a JSON file."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            if endpoint_url is not None:
                rows = conn.execute(
                    """
                    SELECT receipt_json FROM runs
                    WHERE endpoint_url = ?
                    ORDER BY created_at_utc DESC, rowid DESC
                    """,
                    (endpoint_url,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT receipt_json FROM runs
                    ORDER BY created_at_utc DESC, rowid DESC
                    """
                ).fetchall()

        receipts = [json.loads(row["receipt_json"]) for row in rows]
        payload = {
            "export_version": "1.0",
            "endpoint_filter": endpoint_url,
            "count": len(receipts),
            "runs": receipts,
        }
        target.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return target


@tool(min_scope="READ_ONLY", idempotent=True)
def get_endpoint_history_summary(
    endpoint_url: str,
    db_path: str = DEFAULT_DB_PATH,
    window: int = 10,
) -> dict[str, Any]:
    """Read historical latency and schema pass-rate baselines for an endpoint."""
    store = RunHistoryStore(db_path=db_path)
    return {
        "baseline": store.get_endpoint_baseline(endpoint_url, window=window),
        "recent_runs": store.get_recent_runs(endpoint_url, limit=window),
    }


@tool(min_scope="READ_ONLY", idempotent=True)
def check_endpoint_regression(
    endpoint_url: str,
    current_p95_ms: float,
    current_schema_pass_rate: float,
    db_path: str = DEFAULT_DB_PATH,
    window: int = 10,
    latency_regression_ratio: float = 1.5,
    min_latency_delta_ms: float = 50.0,
    pass_rate_drop_threshold: float = 0.10,
) -> dict[str, Any]:
    """Check whether current endpoint latency or schema pass rate regressed vs history."""
    store = RunHistoryStore(db_path=db_path)
    synthetic_metrics = EndpointMetrics(
        endpoint_url=endpoint_url,
        total_probes=1,
        success_count=1 if current_schema_pass_rate > 0 else 0,
        rate_limit_count=0,
        malformed_count=0,
        error_count=0,
        schema_pass_rate=current_schema_pass_rate,
        latency_p50_ms=current_p95_ms,
        latency_p95_ms=current_p95_ms,
        latency_mean_ms=current_p95_ms,
        latency_max_ms=current_p95_ms,
        total_tokens_used=0,
    )
    return store.detect_regression(
        endpoint_url,
        synthetic_metrics,
        latency_regression_ratio=latency_regression_ratio,
        min_latency_delta_ms=min_latency_delta_ms,
        pass_rate_drop_threshold=pass_rate_drop_threshold,
        window=window,
    )
