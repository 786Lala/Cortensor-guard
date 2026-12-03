"""Strict Pydantic v2 schemas and SHA-256 receipt verification for Cortensor-Guard."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a JSON-compatible dict deterministically for hashing."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


class StrictModel(BaseModel):
    """Base model forbidding unknown fields and enforcing clean contracts."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RateLimitHeaders(StrictModel):
    """Normalized HTTP rate-limit headers captured from an inference endpoint."""

    limit_requests: str | None = None
    remaining_requests: str | None = None
    reset_requests: str | None = None
    limit_tokens: str | None = None
    remaining_tokens: str | None = None
    reset_tokens: str | None = None
    retry_after_seconds: float | None = Field(default=None, ge=0.0)


class ProbeFact(StrictModel):
    """Single deterministic probe observation against an OpenAI-compatible endpoint."""

    probe_id: str = Field(default_factory=lambda: uuid4().hex)
    endpoint_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    timestamp_utc: str = Field(default_factory=utc_now_iso)
    http_status: int | None = Field(default=None, ge=100, le=599)
    latency_ms: float = Field(ge=0.0)
    schema_valid: bool
    response_format_ok: bool
    rate_limited: bool = False
    rate_limit_headers: RateLimitHeaders = Field(default_factory=RateLimitHeaders)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    max_tokens_budget: int = Field(ge=1)
    error_type: str | None = None
    error_message: str | None = None
    raw_body_excerpt: str = Field(default="", max_length=500)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class EndpointMetrics(StrictModel):
    """Aggregated deterministic metrics across a suite of endpoint probes."""

    endpoint_url: str = Field(min_length=1)
    total_probes: int = Field(ge=0)
    success_count: int = Field(ge=0)
    rate_limit_count: int = Field(ge=0)
    malformed_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    schema_pass_rate: float = Field(ge=0.0, le=1.0)
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)
    latency_mean_ms: float = Field(ge=0.0)
    latency_max_ms: float = Field(ge=0.0)
    total_tokens_used: int = Field(ge=0)


class AuditVerdict(StrictModel):
    """Structured audit judgment derived from endpoint metrics and regression checks."""

    endpoint_url: str = Field(min_length=1)
    status: Literal["PASS", "DEGRADED", "FAIL"]
    reasons: list[str] = Field(default_factory=list)
    regression_detected: bool = False
    regression_details: list[str] = Field(default_factory=list)
    metrics: EndpointMetrics


class RunReceipt(StrictModel):
    """Tamper-evident audit receipt sealed with a canonical SHA-256 digest."""

    receipt_version: Literal["1.0"] = "1.0"
    run_id: str = Field(default_factory=lambda: uuid4().hex)
    created_at_utc: str = Field(default_factory=utc_now_iso)
    endpoint_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    probe_facts: list[ProbeFact]
    verdict: AuditVerdict
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("payload_sha256")
    @classmethod
    def _lowercase_hex(cls, value: str) -> str:
        return value.lower()

    def _canonical_payload_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"payload_sha256"})

    def compute_payload_sha256(self) -> str:
        """Compute the expected SHA-256 digest over the canonical receipt payload."""
        return sha256_bytes(canonical_json_bytes(self._canonical_payload_dict()))

    def verify_integrity(self) -> bool:
        """Return True iff the stored payload_sha256 matches the recomputed digest."""
        return hmac.compare_digest(self.payload_sha256, self.compute_payload_sha256())

    @classmethod
    def create(
        cls,
        *,
        endpoint_url: str,
        model: str,
        probe_facts: list[ProbeFact],
        verdict: AuditVerdict,
        run_id: str | None = None,
        created_at_utc: str | None = None,
    ) -> RunReceipt:
        """Construct a RunReceipt with its canonical SHA-256 digest computed."""
        resolved_run_id = run_id or uuid4().hex
        resolved_created_at = created_at_utc or utc_now_iso()
        placeholder = "0" * 64
        draft = cls(
            run_id=resolved_run_id,
            created_at_utc=resolved_created_at,
            endpoint_url=endpoint_url,
            model=model,
            probe_facts=probe_facts,
            verdict=verdict,
            payload_sha256=placeholder,
        )
        digest = draft.compute_payload_sha256()
        return draft.model_copy(update={"payload_sha256": digest})
