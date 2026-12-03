"""Read-only OpenMinion @tool probes for OpenAI-compatible inference endpoints."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any

import httpx
from openminion import tool

from src.schemas import (
    EndpointMetrics,
    ProbeFact,
    RateLimitHeaders,
    sha256_bytes,
    utc_now_iso,
)

MAX_STEPS_LIMIT = 20
DEFAULT_MAX_TOKENS_PER_PROBE = 256
DEFAULT_TOTAL_TOKENS_BUDGET = 2048
MAX_TOKENS_PER_PROBE_LIMIT = 1024
MAX_TOTAL_TOKENS_BUDGET = 8192
_RAW_EXCERPT_MAX_CHARS = 500
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _resolve_completions_url(endpoint_url: str) -> str:
    cleaned = endpoint_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("endpoint_url must be a non-empty URL")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _parse_retry_after(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        value = float(stripped)
        return value if value >= 0.0 else None
    except ValueError:
        return None


def _extract_rate_limit_headers(headers: httpx.Headers) -> RateLimitHeaders:
    return RateLimitHeaders(
        limit_requests=headers.get("x-ratelimit-limit-requests"),
        remaining_requests=headers.get("x-ratelimit-remaining-requests"),
        reset_requests=headers.get("x-ratelimit-reset-requests"),
        limit_tokens=headers.get("x-ratelimit-limit-tokens"),
        remaining_tokens=headers.get("x-ratelimit-remaining-tokens"),
        reset_tokens=headers.get("x-ratelimit-reset-tokens"),
        retry_after_seconds=_parse_retry_after(headers.get("retry-after")),
    )


def _as_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _extract_usage(
    payload: Any,
) -> tuple[int | None, int | None, int | None]:
    if not isinstance(payload, dict):
        return None, None, None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None, None, None
    prompt_tokens = _as_non_negative_int(usage.get("prompt_tokens"))
    completion_tokens = _as_non_negative_int(usage.get("completion_tokens"))
    total_tokens = _as_non_negative_int(usage.get("total_tokens"))
    if (
        total_tokens is None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        total_tokens = prompt_tokens + completion_tokens
    return prompt_tokens, completion_tokens, total_tokens


def _normalize_json_candidate(text: str) -> str:
    """Strip optional <think> blocks and Markdown code fences before JSON parsing."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _validate_chat_completion_payload(
    payload: Any,
    *,
    expect_json_content: bool,
) -> tuple[bool, int | None, int | None, int | None, str | None]:
    prompt_tokens, completion_tokens, total_tokens = _extract_usage(payload)

    if not isinstance(payload, dict):
        return (
            False,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            "Response JSON root is not an object",
        )

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return (
            False,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            "Missing or empty 'choices' array",
        )

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return (
            False,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            "First choice entry is not an object",
        )

    message = first_choice.get("message")
    if not isinstance(message, dict):
        return (
            False,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            "Missing 'choices[0].message' object",
        )

    raw_content = message.get("content")
    raw_reasoning = (
        message.get("reasoning")
        if isinstance(message.get("reasoning"), str)
        else message.get("reasoning_content")
    )
    has_content_str = isinstance(raw_content, str)
    has_reasoning_str = isinstance(raw_reasoning, str) and bool(raw_reasoning.strip())

    if not has_content_str and not has_reasoning_str:
        return (
            False,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            "Missing string 'choices[0].message.content' (and no reasoning output)",
        )

    content_text = raw_content if isinstance(raw_content, str) else ""
    finish_reason = str(first_choice.get("finish_reason") or "").strip().lower()

    if expect_json_content:
        candidate = _normalize_json_candidate(content_text)
        if not candidate:
            if has_reasoning_str and finish_reason == "length":
                return (
                    False,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    "Reasoning output exhausted max_tokens before emitting final JSON "
                    "content (finish_reason='length'); increase max_tokens_per_probe",
                )
            if has_reasoning_str:
                return (
                    False,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    "Assistant content is empty (only reasoning/reasoning_content was "
                    "returned; increase max_tokens_per_probe or inspect model output)",
                )
            return (
                False,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                "Assistant content is empty and not valid JSON",
            )
        try:
            json.loads(candidate)
        except json.JSONDecodeError as exc:
            return (
                False,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                f"Assistant content is not valid JSON: {exc.msg}",
            )

    return True, prompt_tokens, completion_tokens, total_tokens, None


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(sorted_values[lower], 3)
    weight = rank - lower
    interpolated = sorted_values[lower] + weight * (
        sorted_values[upper] - sorted_values[lower]
    )
    return round(interpolated, 3)


def compute_endpoint_metrics(
    endpoint_url: str,
    facts: list[ProbeFact],
) -> EndpointMetrics:
    """Compute deterministic aggregate metrics from a list of ProbeFacts."""
    total_probes = len(facts)
    if total_probes == 0:
        return EndpointMetrics(
            endpoint_url=endpoint_url,
            total_probes=0,
            success_count=0,
            rate_limit_count=0,
            malformed_count=0,
            error_count=0,
            schema_pass_rate=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            latency_mean_ms=0.0,
            latency_max_ms=0.0,
            total_tokens_used=0,
        )

    success_count = sum(
        1 for f in facts if f.http_status == 200 and f.schema_valid and f.response_format_ok
    )
    rate_limit_count = sum(1 for f in facts if f.rate_limited or f.http_status == 429)
    malformed_count = sum(
        1 for f in facts if f.http_status == 200 and (not f.response_format_ok or not f.schema_valid)
    )
    error_count = sum(
        1
        for f in facts
        if f.http_status is None or (f.http_status >= 400 and f.http_status != 429)
    )
    latencies = sorted(f.latency_ms for f in facts)
    total_tokens_used = sum(f.total_tokens or 0 for f in facts)

    return EndpointMetrics(
        endpoint_url=endpoint_url,
        total_probes=total_probes,
        success_count=success_count,
        rate_limit_count=rate_limit_count,
        malformed_count=malformed_count,
        error_count=error_count,
        schema_pass_rate=round(success_count / total_probes, 4),
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        latency_mean_ms=round(sum(latencies) / total_probes, 3),
        latency_max_ms=round(latencies[-1], 3),
        total_tokens_used=total_tokens_used,
    )


def _execute_single_probe(
    *,
    endpoint_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_seconds: float,
    api_key: str,
    expect_json_content: bool,
) -> ProbeFact:
    if max_tokens < 1 or max_tokens > MAX_TOKENS_PER_PROBE_LIMIT:
        raise ValueError(
            f"max_tokens must be between 1 and {MAX_TOKENS_PER_PROBE_LIMIT}, got {max_tokens}"
        )
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")

    target_url = _resolve_completions_url(endpoint_url)
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }

    started = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(target_url, headers=headers, json=body)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    except httpx.HTTPError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return ProbeFact(
            endpoint_url=target_url,
            model=model,
            timestamp_utc=utc_now_iso(),
            http_status=None,
            latency_ms=latency_ms,
            schema_valid=False,
            response_format_ok=False,
            rate_limited=False,
            max_tokens_budget=max_tokens,
            error_type=type(exc).__name__,
            error_message=str(exc),
            raw_body_excerpt="",
            content_sha256=sha256_bytes(b""),
        )

    raw_bytes = response.content
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    excerpt = raw_text[:_RAW_EXCERPT_MAX_CHARS]
    content_hash = sha256_bytes(raw_bytes)
    rl_headers = _extract_rate_limit_headers(response.headers)
    status_code = response.status_code
    rate_limited = status_code == 429

    try:
        parsed_json = response.json()
        response_format_ok = True
    except (ValueError, json.JSONDecodeError) as exc:
        return ProbeFact(
            endpoint_url=target_url,
            model=model,
            timestamp_utc=utc_now_iso(),
            http_status=status_code,
            latency_ms=latency_ms,
            schema_valid=False,
            response_format_ok=False,
            rate_limited=rate_limited,
            rate_limit_headers=rl_headers,
            max_tokens_budget=max_tokens,
            error_type="MalformedJSONError",
            error_message=str(exc),
            raw_body_excerpt=excerpt,
            content_sha256=content_hash,
        )

    if status_code != 200:
        return ProbeFact(
            endpoint_url=target_url,
            model=model,
            timestamp_utc=utc_now_iso(),
            http_status=status_code,
            latency_ms=latency_ms,
            schema_valid=False,
            response_format_ok=response_format_ok,
            rate_limited=rate_limited,
            rate_limit_headers=rl_headers,
            max_tokens_budget=max_tokens,
            error_type="RateLimitError" if rate_limited else f"HTTPStatus{status_code}",
            error_message=f"Endpoint returned HTTP {status_code}",
            raw_body_excerpt=excerpt,
            content_sha256=content_hash,
        )

    (
        schema_valid,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        schema_error,
    ) = _validate_chat_completion_payload(
        parsed_json,
        expect_json_content=expect_json_content,
    )

    return ProbeFact(
        endpoint_url=target_url,
        model=model,
        timestamp_utc=utc_now_iso(),
        http_status=status_code,
        latency_ms=latency_ms,
        schema_valid=schema_valid,
        response_format_ok=response_format_ok,
        rate_limited=rate_limited,
        rate_limit_headers=rl_headers,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        max_tokens_budget=max_tokens,
        error_type="SchemaValidationError" if not schema_valid else None,
        error_message=schema_error,
        raw_body_excerpt=excerpt,
        content_sha256=content_hash,
    )


@tool(min_scope="READ_ONLY", idempotent=True)
def probe_chat_completion(
    endpoint_url: str,
    model: str = "cortensor-default",
    prompt: str = 'Respond with valid JSON: {"status": "ok"}',
    max_tokens: int = DEFAULT_MAX_TOKENS_PER_PROBE,
    timeout_seconds: float = 10.0,
    api_key: str = "",
    expect_json_content: bool = False,
) -> dict[str, Any]:
    """Deterministically probe an OpenAI-compatible chat/completions endpoint once."""
    fact = _execute_single_probe(
        endpoint_url=endpoint_url,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        api_key=api_key,
        expect_json_content=expect_json_content,
    )
    return fact.model_dump(mode="json")


@tool(min_scope="READ_ONLY", idempotent=True)
def run_probe_suite(
    endpoint_url: str,
    model: str = "cortensor-default",
    prompt: str = 'Respond with valid JSON: {"status": "ok"}',
    num_probes: int = 3,
    max_tokens_per_probe: int = DEFAULT_MAX_TOKENS_PER_PROBE,
    max_total_tokens: int = DEFAULT_TOTAL_TOKENS_BUDGET,
    timeout_seconds: float = 10.0,
    api_key: str = "",
    expect_json_content: bool = False,
) -> dict[str, Any]:
    """Run a bounded suite of deterministic probes and aggregate endpoint metrics."""
    if num_probes < 1 or num_probes > MAX_STEPS_LIMIT:
        raise ValueError(
            f"num_probes must be between 1 and {MAX_STEPS_LIMIT}, got {num_probes}"
        )
    if max_tokens_per_probe < 1 or max_tokens_per_probe > MAX_TOKENS_PER_PROBE_LIMIT:
        raise ValueError(
            f"max_tokens_per_probe must be between 1 and {MAX_TOKENS_PER_PROBE_LIMIT}, "
            f"got {max_tokens_per_probe}"
        )
    if max_total_tokens < 1 or max_total_tokens > MAX_TOTAL_TOKENS_BUDGET:
        raise ValueError(
            f"max_total_tokens must be between 1 and {MAX_TOTAL_TOKENS_BUDGET}, "
            f"got {max_total_tokens}"
        )

    target_url = _resolve_completions_url(endpoint_url)
    facts: list[ProbeFact] = []
    cumulative_tokens = 0
    budget_exhausted = False

    for _ in range(num_probes):
        remaining_tokens = max_total_tokens - cumulative_tokens
        if remaining_tokens <= 0:
            budget_exhausted = True
            break

        step_max_tokens = min(max_tokens_per_probe, remaining_tokens)
        fact = _execute_single_probe(
            endpoint_url=target_url,
            model=model,
            prompt=prompt,
            max_tokens=step_max_tokens,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
            expect_json_content=expect_json_content,
        )
        facts.append(fact)

        if fact.total_tokens is not None:
            cumulative_tokens += fact.total_tokens
        elif fact.http_status == 200 and fact.response_format_ok:
            # Conservative fallback when a valid JSON completion omits usage metadata.
            cumulative_tokens += step_max_tokens

    metrics = compute_endpoint_metrics(target_url, facts)
    return {
        "endpoint_url": target_url,
        "steps_requested": num_probes,
        "steps_executed": len(facts),
        "budget_exhausted": budget_exhausted,
        "max_total_tokens": max_total_tokens,
        "cumulative_tokens_charged": cumulative_tokens,
        "token_budget_remaining": max(0, max_total_tokens - cumulative_tokens),
        "facts": [fact.model_dump(mode="json") for fact in facts],
        "metrics": metrics.model_dump(mode="json"),
    }
