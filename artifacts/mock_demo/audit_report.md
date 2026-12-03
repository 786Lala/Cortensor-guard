# Cortensor-Guard Audit Report

- **Verdict**: `DEGRADED`
- **Run ID**: `ee575c5eea644eb7b5b0f217f01013b7`
- **Timestamp (UTC)**: `2026-12-03T12:48:49.854257+00:00`
- **Endpoint**: `http://127.0.0.1:61227/v1/chat/completions`
- **Model**: `cortensor-default`
- **Receipt SHA-256**: `90f21a008d992998a1865041a8ab55e1884b28494e3494b519adb7ea612d9f17`
- **Integrity Verified**: `True`

## Endpoint Metrics

| Metric | Value |
| --- | --- |
| Total Probes | 4 |
| Successful Probes | 2 |
| Schema Pass Rate | 50.00% |
| Rate Limits (429) | 1 |
| Malformed Responses | 1 |
| Other Errors | 0 |
| Latency p50 (ms) | 177.634 |
| Latency p95 (ms) | 209.355 |
| Latency Mean (ms) | 184.704 |
| Latency Max (ms) | 214.019 |
| Total Tokens Used | 52 |

## Verdict Reasons

- Encountered 1 HTTP 429 rate-limit response(s).
- Encountered 1 malformed/non-JSON response(s).

## Historical Regression Analysis

- **Regression Detected**: `False`
- No latency or schema pass-rate regressions detected.

## Probe Summary

| # | HTTP Status | Latency (ms) | Schema Valid | Rate Limited | Error | Content SHA-256 (prefix) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 200 | 214.019 | True | False | - | `a6a515b57374` |
| 2 | 429 | 182.925 | False | True | RateLimitError | `7bdfa6820b85` |
| 3 | 200 | 169.530 | False | False | MalformedJSONError | `e8748159f7c7` |
| 4 | 200 | 172.343 | True | False | - | `955cfd19f029` |
