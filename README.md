# Cortensor-Guard

**Cortensor-Guard** is a deterministic, local-first multi-agent auditing harness built on **OpenMinion `0.1.25`**, **Pydantic v2**, and **Rich**. It probes OpenAI-compatible decentralized inference nodes (such as Cortensor or Groq), measures latency and schema compliance under strict token/step budgets, detects historical regressions in SQLite, validates structured verdicts with a zero-tool Semantic Judge, and gates artifact publishing behind OpenMinion's human approval workflow with SHA-256 tamper-evident receipts.

---

## Quick Start

### 1. Setup (Python 3.11+)

#### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

#### macOS / Linux (Bash)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run Offline Demo (`--mock` Mode)

Starts `src/server/mock_flaky_node.py` automatically on an ephemeral localhost port (simulating artificial latency, HTTP `429` rate limits with `Retry-After` headers, and truncated non-JSON responses) and runs the full 4-agent OpenMinion pipeline completely offline:

```powershell
# Auto-approve the Publisher Agent write gate
python -m src.main --mock --auto-approve --budget 512 --output-dir artifacts/mock_demo
```

To experience the interactive **OpenMinion Human Approval Gate** (Rich confirmation prompt before writing `audit_report.md`, `raw_facts.json`, and `telemetry.csv`), omit `--auto-approve`:

```powershell
python -m src.main --mock --budget 512 --output-dir artifacts/interactive_demo
```

### 3. Run Against a Live OpenAI-Compatible Endpoint (Groq Example)

Cortensor-Guard works with any OpenAI-compatible `/v1/chat/completions` endpoint. For example, auditing Groq's `openai/gpt-oss-20b`:

#### Windows (PowerShell)
```powershell
$env:OPENAI_API_KEY = "gsk_your_groq_api_key_here"
python -m src.main `
  --endpoint https://api.groq.com/openai/v1 `
  --model openai/gpt-oss-20b `
  --budget 2048 `
  --max-tokens 256 `
  --probes 4 `
  --output-dir artifacts/groq_audit
```

#### macOS / Linux (Bash)
```bash
export OPENAI_API_KEY="gsk_your_groq_api_key_here"
python -m src.main \
  --endpoint https://api.groq.com/openai/v1 \
  --model openai/gpt-oss-20b \
  --budget 2048 \
  --max-tokens 256 \
  --probes 4 \
  --output-dir artifacts/groq_audit
```

*(You can also pass `--api-key gsk_...` directly on the CLI, or set `CORTENSOR_API_KEY`, and add `--auto-approve` for CI/headless runs.)*

### 4. Run All Unit & Integration Tests

```powershell
python -m unittest discover -s tests -v
```

---

## Multi-Agent Architecture (`openminion` 0.1.25)

All 4 agents share a single isolated `openminion.APIRuntime` (`action_policy: {"mode": "enforce"}`) while enforcing strict per-role tool isolation:

```text
+------------------------------------------------------------------------------+
|                         src/main.py  (Rich CLI)                              |
|   --endpoint | --model | --api-key | --mock | --budget | --auto-approve      |
+-------------------------------------+----------------------------------------+
                                      |
             (--mock starts local)    v
       +-----------------------+  +--------------------------------------------+
       | MockFlakyNodeServer   |  |   CortensorGuardPipeline (APIRuntime)      |
       | 127.0.0.1:<ephemeral> |  |   action_policy = {"mode": "enforce"}      |
       | - latency + jitter    |  +---------------------+----------------------+
       | - HTTP 429 + headers  |                        |
       | - malformed non-JSON  |                        v
       +-----------^-----------+  +--------------------------------------------+
                   |              | 1. PROBE AGENT                             |
                   +--------------+    openminion.Agent(tools=[                |
             POST /v1/chat/       |      probe_chat_completion,                |
             completions          |      run_probe_suite])                     |
             (temperature=0.0,    |    Scope: min_scope="READ_ONLY",           |
              strict token cap)   |           idempotent=True                  |
                                  +---------------------+----------------------+
                                                        | ProbeFact[] +
                                                        | EndpointMetrics
                                                        v
                                  +--------------------------------------------+
                                  | 2. MEMORY ANALYST AGENT                    |
                                  |    openminion.Agent(tools=[                |
                                  |      get_endpoint_history_summary,         |
                                  |      check_endpoint_regression])           |
                                  |    Scope: min_scope="READ_ONLY",           |
                                  |           idempotent=True                  |
                                  |    Backend: SQLite WAL (RunHistoryStore)   |
                                  +---------------------+----------------------+
                                                        | Baseline +
                                                        | Regression Report
                                                        v
                                  +--------------------------------------------+
                                  | 3. SEMANTIC JUDGE AGENT                    |
                                  |    openminion.Agent(tools=[],              |
                                  |      output_type=AuditVerdict)             |
                                  |    Scope: ZERO TOOL ACCESS                 |
                                  |    Loop: Catches AgentOutputValidationError|
                                  |          and feeds Pydantic errors back    |
                                  |          within max_judge_retries budget   |
                                  +---------------------+----------------------+
                                                        | AuditVerdict
                                                        v
                                  +--------------------------------------------+
                                  | RunReceipt.create() -> Canonical SHA-256   |
                                  | + RunHistoryStore.record_receipt()         |
                                  +---------------------+----------------------+
                                                        |
                                                        v
                                  +--------------------------------------------+
                                  |       HUMAN APPROVAL GATE                  |
                                  |  derive_tool_risk_spec -> default_confirm  |
                                  |  approval_callback(tool, args, id) -> bool |
                                  |  (Rich Confirm prompt or --auto-approve)   |
                                  +----------+------------------------+--------+
                                             | Approved               | Denied
                                             v                        v
                                  +-----------------------+  +-----------------+
                                  | 4. PUBLISHER AGENT    |  | Publish Skipped |
                                  | tools=[publish_audit_ |  | (No files       |
                                  |   bundle]             |  |  written)       |
                                  | min_scope="WRITE_SAFE"|  +-----------------+
                                  | dangerous=True        |
                                  +----------+------------+
                                             |
                                             v
                                  +--------------------------------------------+
                                  | Signed Output Bundle (artifacts/<dir>/)    |
                                  |  - audit_report.md                         |
                                  |  - raw_facts.json  (with payload_sha256)   |
                                  |  - telemetry.csv                           |
                                  +--------------------------------------------+
```

---

## Project Layout

```text
.
├── .gitignore
├── requirements.txt
├── README.md
├── artifacts/
│   └── mock_demo/                # Sample verified bundle from --mock --auto-approve
│       ├── audit_report.md
│       ├── raw_facts.json
│       └── telemetry.csv
├── src/
│   ├── main.py                   # Rich CLI entrypoint
│   ├── schemas.py                # Strict Pydantic v2 models + SHA-256 RunReceipt
│   ├── agents/
│   │   └── pipeline.py           # 4-agent role-isolated OpenMinion pipeline
│   ├── server/
│   │   └── mock_flaky_node.py    # Local flaky OpenAI-compatible mock server
│   └── tools/
│       ├── probes.py             # READ_ONLY @tool endpoint probes + budgets
│       ├── memory_store.py       # SQLite/JSON history store + regression detector
│       └── publisher.py          # Approval-gated dangerous=True bundle publisher
└── tests/
    ├── test_schemas.py
    ├── test_mock_flaky_node.py
    ├── test_probes.py
    ├── test_memory_store.py
    ├── test_publisher.py
    └── test_pipeline.py
```

---

## Building Blocks Tested (`openminion==0.1.25`)

Every OpenMinion `0.1.25` primitive used in Cortensor-Guard was verified directly against the installed package source and automated test suite (17/17 tests passing):

| OpenMinion 0.1.25 Feature | Where Used | What Worked Smoothly | What Did Not / Friction Observed |
| --- | --- | --- | --- |
| **`APIRuntime.from_config_path(...)`** | `src/agents/pipeline.py` (`build_local_api_runtime`) | Cleanly bootstraps an isolated runtime with custom `home_root`, `data_root`, `action_policy: {"mode": "enforce"}`, SQLite session storage, and graceful `runtime.close()` (no Windows file-lock issues on teardown). | Requires an on-disk `agents.json` file (`ConfigManager.load` raises `ConfigManagerError` if missing); no pure in-memory builder. Also runs full Alembic migrations and registers ~30 built-in tool families (~3–4s startup) even for a minimal embedded agent, emitting verbose `INFO` logs even in `logging_mode="interactive"`. |
| **`@tool` Registration (`openminion.tool`)** | `src/tools/probes.py`, `memory_store.py`, `publisher.py` | Automatically derives a strict Pydantic `ConfigDict(extra="forbid")` args model from type annotations, attaches `tool_decl` / `tool_family_spec` / `tool_args_model`, and registers/unregisters cleanly per run when passed to `Agent(tools=[...])`. | With `from __future__ import annotations` (PEP 563), `_resolve_postponed_annotations` resolves exposed parameter types in module globals—putting parameter types under `if TYPE_CHECKING:` raises `TypeError` at decoration time. |
| **`min_scope="READ_ONLY"` & Risk Policy** | `probes.py`, `memory_store.py` (`READ_ONLY`, `idempotent=True`) vs `publisher.py` (`WRITE_SAFE`, `dangerous=True`, `idempotent=False`) | `derive_tool_risk_spec` cleanly maps `READ_ONLY` to `risk_class="read"`, `default_confirm=False` and `dangerous=True` to `risk_class="destructive"`, `default_confirm=True`. Easy to assert strict role isolation programmatically. | `Scope` (`Literal["READ_ONLY", "WRITE_SAFE", "POWER_USER", "UI_AUTOMATION"]`) is buried inside `openminion.modules.tool.registry` rather than re-exported at top-level `openminion`, so callers must hardcode string literals or import internal modules. |
| **Human Approval Gates (`approval_callback` & `submit_turn`)** | `src/agents/pipeline.py`, `src/main.py` | Clean 3-arg callback contract `(tool_name, args, approval_id) -> bool` on `Agent.run(...)`, plus typed streamed `TurnChunk(kind="approval")` + `handle.resolve_approval(approval_id=..., decision="allow_once" \| "deny")` on `APIRuntime.submit_turn()`. | Arity mismatch between `Agent.run(..., approval_callback)` (3 args) and `APIRuntime.run_turn(..., approval_callback)` (4 args, adding `policy_facts`). Also, `EchoProvider` never emits `tool_calls`, so offline approval-gate tests cannot drive native tool-call pauses through `EchoProvider` alone without explicitly evaluating `derive_tool_risk_spec` and invoking `approval_callback`. |
| **Pydantic Structured Output Validation (`Agent(..., output_type=AuditVerdict)`)** | `src/agents/pipeline.py` (`semantic_judge` + `tests/test_pipeline.py`) | `Agent._coerce_output` validates replies directly into `AuditVerdict`, recovers JSON wrapped in prose via `_extract_json_object` (which even handles `EchoProvider`'s `default: {...}` prefix), and raises `AgentOutputValidationError` with `raw_text` and `validation_error`—making a bounded self-healing retry loop straightforward to build. | Retry-with-validation-feedback is not built into `Agent.run()` yet; callers must implement the `try/except AgentOutputValidationError` retry loop and token/step budget guard themselves. |

---

## What We Learned (Actionable Feedback for the OpenMinion Team)

Building Cortensor-Guard from scratch on `openminion==0.1.25` highlighted a strong core architecture (durable sessions, declarative `@tool` contracts, policy-driven risk classification, and typed `Agent` coercion), along with six concrete opportunities to improve developer ergonomics:

1. **Provide a Lightweight In-Memory Embedded Runtime (`APIRuntime.in_memory(...)` + `load_builtin_tools=False`)**:
   Right now, embedding `APIRuntime` in a Python library or unit test requires writing a temporary `agents.json` file, running Alembic migrations across multiple SQLite databases, and loading ~30 built-in tool registrars (browser, k8s, weather, github, etc.) on every cold start. Adding an in-memory/programmatic `OpenMinionConfig` entrypoint with `load_builtin_tools=False` would drop embedded startup time from ~4s to milliseconds and make `pytest`/`unittest` suites dramatically faster.
2. **Ship a `ScriptedMockProvider` Alongside `EchoProvider` for Offline Tool & Approval Testing**:
   `EchoProvider` is useful for smoke-testing session wiring and `output_type` coercion, but because it always returns `tool_calls=[]` and prefixes replies with `<agent_id>: `, developers cannot test multi-step tool calling or `approval_callback` pauses offline without mocking internals. A built-in `scripted` provider (accepting deterministic sequences of tool calls and final text) would make testing policy-gated agents in CI trivial.
3. **Unify Approval Gate Contracts Across `Agent`, `APIRuntime.run_turn`, and `APIRuntime.submit_turn`**:
   Standardizing on a single exported `ApprovalRequest` dataclass (carrying `approval_id`, `tool_name`, `args`, `consent_preview`, and `policy_facts`) across `Agent.run`, `APIRuntime.run_turn`, and `TurnChunk(kind="approval")` would eliminate the 3-arg vs 4-arg callback mismatch and make human-in-the-loop UIs portable across CLI, TUI, and HTTP surfaces.
4. **Re-export `Scope` (and Optional Built-in Validation Retries) in the Top-Level Facade**:
   Exporting `ToolScope` / `Scope` from `openminion` (rather than `openminion.modules.tool.registry`) gives IDE autocomplete and static type safety on `@tool(min_scope=...)`. Similarly, an optional `max_output_retries: int = 0` parameter on `Agent(..., output_type=...)` would turn the self-healing Pydantic validation loop into a first-class SDK primitive.
5. **Quiet Embedded Library Logging by Default**:
   When an application embeds `APIRuntime(..., logging_mode="interactive")` inside its own Rich/Typer CLI, `alembic.*` and `openminion.modules.tool.bootstrap` still emit dozens of `INFO` lines to stderr unless the caller manually overrides their logger levels. Embedded library mode should default to `WARNING` unless explicitly enabled.
6. **Bundle Minimal Runnable Examples Inside the Wheel (or Match `METADATA` Links)**:
   `openminion-0.1.25.dist-info/METADATA` references `examples/starter/quickstart.py` and `examples/sdk/`, which are not packaged in the PyPI wheel. Either linking directly to tagged GitHub URLs or including a small `openminion.examples` reference module would help developers inspecting the installed package offline.
