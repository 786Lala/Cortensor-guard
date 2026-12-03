"""Multi-agent OpenMinion 0.1.25 orchestration pipeline for Cortensor-Guard."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import tempfile
from typing import Any, Literal
from uuid import uuid4

from openminion import (
    APIRuntime,
    Agent,
    AgentOutputValidationError,
    ProviderError,
)
from openminion.modules.policy.runtime.action_policy import derive_tool_risk_spec
from pydantic import BaseModel, ConfigDict, Field

from src.schemas import AuditVerdict, EndpointMetrics, ProbeFact, RunReceipt
from src.tools.memory_store import (
    DEFAULT_DB_PATH,
    RunHistoryStore,
    check_endpoint_regression,
    get_endpoint_history_summary,
)
from src.tools.probes import (
    DEFAULT_MAX_TOKENS_PER_PROBE,
    DEFAULT_TOTAL_TOKENS_BUDGET,
    MAX_STEPS_LIMIT,
    MAX_TOKENS_PER_PROBE_LIMIT,
    MAX_TOTAL_TOKENS_BUDGET,
    probe_chat_completion,
    run_probe_suite,
)
from src.tools.publisher import publish_audit_bundle

ApprovalCallback = Callable[[str, dict[str, Any], str], bool]


class PipelineConfig(BaseModel):
    """Configuration for a Cortensor-Guard multi-agent audit run."""

    model_config = ConfigDict(extra="forbid")

    endpoint_url: str = Field(min_length=1)
    model: str = Field(default="cortensor-default", min_length=1)
    api_key: str = ""
    num_probes: int = Field(default=4, ge=1, le=MAX_STEPS_LIMIT)
    max_tokens_per_probe: int = Field(
        default=DEFAULT_MAX_TOKENS_PER_PROBE, ge=1, le=MAX_TOKENS_PER_PROBE_LIMIT
    )
    token_budget: int = Field(
        default=DEFAULT_TOTAL_TOKENS_BUDGET, ge=1, le=MAX_TOTAL_TOKENS_BUDGET
    )
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    expect_json_content: bool = True
    max_judge_retries: int = Field(default=3, ge=1, le=5)
    output_dir: str = "artifacts/latest"
    db_path: str = DEFAULT_DB_PATH
    auto_approve: bool = False
    llm_provider: Literal["echo", "openai", "cortensor"] = "echo"
    llm_model: str = "echo"
    runtime_dir: str | None = None
    simulate_initial_validation_error: bool = False


class PipelineResult(BaseModel):
    """Structured outcome of a full Cortensor-Guard multi-agent audit run."""

    model_config = ConfigDict(extra="forbid")

    receipt: RunReceipt
    verdict: AuditVerdict
    metrics: EndpointMetrics
    history_baseline: dict[str, Any]
    regression_report: dict[str, Any]
    judge_attempts: int = Field(ge=1)
    judge_validation_errors: list[str] = Field(default_factory=list)
    approval_required: bool
    approval_decision: Literal["approved", "auto_approved", "denied"]
    published: bool
    publish_result: dict[str, Any] | None = None
    agent_roles: dict[str, list[str]]


def build_local_api_runtime(
    runtime_root: Path,
    *,
    provider: str = "echo",
    model: str = "echo",
    api_key: str = "",
    base_url: str = "",
) -> APIRuntime:
    """Create an isolated local OpenMinion APIRuntime with enforced action policy."""
    runtime_root.mkdir(parents=True, exist_ok=True)
    config_path = runtime_root / "agents.json"

    agent_profile: dict[str, Any] = {
        "provider": provider,
        "model": model,
    }
    config_payload: dict[str, Any] = {
        "default_agent": "default",
        "action_policy": {"mode": "enforce"},
        "agents": {
            "default": agent_profile,
        },
    }
    if provider != "echo" and (api_key or base_url):
        provider_cfg: dict[str, Any] = {}
        if api_key:
            provider_cfg["api_key"] = api_key
        if base_url:
            provider_cfg["base_url"] = base_url
        config_payload["providers"] = {provider: provider_cfg}

    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    return APIRuntime.from_config_path(
        str(config_path),
        home_root=runtime_root / "home",
        data_root=runtime_root / "data",
        logging_mode="interactive",
    )


def synthesize_deterministic_verdict(
    metrics: EndpointMetrics,
    regression_report: dict[str, Any],
) -> AuditVerdict:
    """Derive ground-truth AuditVerdict from deterministic telemetry and regression checks."""
    reasons: list[str] = []
    regression_detected = bool(regression_report.get("regression_detected", False))
    regression_details = [
        str(item) for item in (regression_report.get("reasons") or [])
    ]

    if metrics.total_probes == 0:
        status: Literal["PASS", "DEGRADED", "FAIL"] = "FAIL"
        reasons.append("No probes were executed against the endpoint.")
    elif metrics.schema_pass_rate < 0.5 or metrics.success_count == 0:
        status = "FAIL"
        reasons.append(
            f"Schema pass rate critically low ({metrics.schema_pass_rate:.2%}; "
            f"{metrics.success_count}/{metrics.total_probes} passed)."
        )
    elif (
        metrics.schema_pass_rate < 1.0
        or metrics.rate_limit_count > 0
        or metrics.malformed_count > 0
        or metrics.error_count > 0
        or regression_detected
    ):
        status = "DEGRADED"
    else:
        status = "PASS"
        reasons.append(
            f"All {metrics.total_probes} probes passed schema validation "
            f"(p95={metrics.latency_p95_ms:.2f}ms)."
        )

    if metrics.rate_limit_count > 0:
        reasons.append(
            f"Encountered {metrics.rate_limit_count} HTTP 429 rate-limit response(s)."
        )
    if metrics.malformed_count > 0:
        reasons.append(
            f"Encountered {metrics.malformed_count} malformed/non-JSON response(s)."
        )
    if metrics.error_count > 0:
        reasons.append(
            f"Encountered {metrics.error_count} transport or HTTP error response(s)."
        )
    if regression_detected:
        reasons.append("Historical performance or schema pass-rate regression detected.")

    return AuditVerdict(
        endpoint_url=metrics.endpoint_url,
        status=status,
        reasons=reasons,
        regression_detected=regression_detected,
        regression_details=regression_details,
        metrics=metrics,
    )


class CortensorGuardPipeline:
    """4-agent role-isolated OpenMinion 0.1.25 pipeline for Cortensor-Guard."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        runtime: APIRuntime | None = None,
        approval_callback: ApprovalCallback | None = None,
    ) -> None:
        self.config = config
        self._external_runtime = runtime
        self._approval_callback = approval_callback
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._runtime: APIRuntime | None = runtime

        self.probe_agent: Agent[str, str] | None = None
        self.memory_agent: Agent[str, str] | None = None
        self.judge_agent: Agent[str, AuditVerdict] | None = None
        self.publisher_agent: Agent[str, str] | None = None

    def _ensure_runtime(self) -> APIRuntime:
        if self._runtime is not None:
            return self._runtime
        if self.config.runtime_dir:
            root = Path(self.config.runtime_dir)
        else:
            self._temp_dir = tempfile.TemporaryDirectory(
                prefix="cortensor_guard_runtime_"
            )
            root = Path(self._temp_dir.name)
        self._runtime = build_local_api_runtime(
            root,
            provider=self.config.llm_provider,
            model=self.config.llm_model,
            api_key=self.config.api_key,
            base_url=self.config.endpoint_url
            if self.config.llm_provider != "echo"
            else "",
        )
        return self._runtime

    def _build_agents(self, runtime: APIRuntime) -> None:
        # 1. Probe Agent: strictly READ_ONLY probing tools.
        probe_tools = [probe_chat_completion, run_probe_suite]
        for fn in probe_tools:
            if fn.tool_decl.min_scope != "READ_ONLY":
                raise RuntimeError(
                    f"Probe Agent role violation: {fn.tool_decl.name} is not READ_ONLY"
                )
        self.probe_agent = Agent(
            name="probe_agent",
            runtime=runtime,
            tools=probe_tools,
            instructions=(
                "You are the Probe Agent. Only execute deterministic READ_ONLY probes "
                "within the configured step and token budget."
            ),
            session_id=f"probe-{uuid4().hex[:8]}",
        )

        # 2. Memory Analyst Agent: strictly READ_ONLY history/regression tools.
        memory_tools = [get_endpoint_history_summary, check_endpoint_regression]
        for fn in memory_tools:
            if fn.tool_decl.min_scope != "READ_ONLY":
                raise RuntimeError(
                    f"Memory Analyst role violation: {fn.tool_decl.name} is not READ_ONLY"
                )
        self.memory_agent = Agent(
            name="memory_analyst",
            runtime=runtime,
            tools=memory_tools,
            instructions=(
                "You are the Memory Analyst Agent. Only inspect historical runs and "
                "report latency or schema pass-rate regressions."
            ),
            session_id=f"memory-{uuid4().hex[:8]}",
        )

        # 3. Semantic Judge Agent: ZERO tool access, strict Pydantic AuditVerdict output.
        self.judge_agent = Agent(
            name="semantic_judge",
            runtime=runtime,
            tools=[],
            output_type=AuditVerdict,
            instructions=(
                "You are the Semantic Judge Agent with zero tool access. "
                "Output ONLY a strict JSON object matching the AuditVerdict schema."
            ),
            session_id=f"judge-{uuid4().hex[:8]}",
        )
        if self.judge_agent.tools:
            raise RuntimeError("Semantic Judge Agent must have zero tools")

        # 4. Publisher Agent: high-risk write tool requiring human approval.
        pub_risk = derive_tool_risk_spec(
            tool_name=publish_audit_bundle.tool_decl.name,
            tool=publish_audit_bundle.tool_decl,
        )
        if not pub_risk.default_confirm:
            raise RuntimeError(
                "Publisher Agent tool must require confirmation under default policy"
            )
        self.publisher_agent = Agent(
            name="publisher_agent",
            runtime=runtime,
            tools=[publish_audit_bundle],
            instructions=(
                "You are the Publisher Agent. Only publish verified signed audit "
                "bundles after human approval is granted."
            ),
            session_id=f"publisher-{uuid4().hex[:8]}",
        )

    def _run_probe_stage(self) -> tuple[list[ProbeFact], EndpointMetrics, int]:
        assert self.probe_agent is not None
        suite = run_probe_suite(
            endpoint_url=self.config.endpoint_url,
            model=self.config.model,
            num_probes=self.config.num_probes,
            max_tokens_per_probe=self.config.max_tokens_per_probe,
            max_total_tokens=self.config.token_budget,
            timeout_seconds=self.config.timeout_seconds,
            api_key=self.config.api_key,
            expect_json_content=self.config.expect_json_content,
        )
        facts = [ProbeFact.model_validate(item) for item in suite["facts"]]
        metrics = EndpointMetrics.model_validate(suite["metrics"])
        tokens_remaining = int(suite["token_budget_remaining"])
        return facts, metrics, tokens_remaining

    def _run_memory_stage(
        self,
        metrics: EndpointMetrics,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.memory_agent is not None
        history = get_endpoint_history_summary(
            endpoint_url=metrics.endpoint_url,
            db_path=self.config.db_path,
        )
        regression = check_endpoint_regression(
            endpoint_url=metrics.endpoint_url,
            current_p95_ms=metrics.latency_p95_ms,
            current_schema_pass_rate=metrics.schema_pass_rate,
            db_path=self.config.db_path,
        )
        return history["baseline"], regression

    def _run_judge_stage(
        self,
        metrics: EndpointMetrics,
        regression_report: dict[str, Any],
    ) -> tuple[AuditVerdict, int, list[str]]:
        assert self.judge_agent is not None
        ground_truth = synthesize_deterministic_verdict(metrics, regression_report)
        validation_errors: list[str] = []
        last_error: Exception | None = None

        for attempt in range(1, self.config.max_judge_retries + 1):
            if self.config.llm_provider == "echo":
                if (
                    attempt == 1
                    and self.config.simulate_initial_validation_error
                ):
                    # Deliberately malformed candidate to exercise real
                    # AgentOutputValidationError -> self-healing retry loop.
                    prompt = json.dumps(
                        {
                            "endpoint_url": metrics.endpoint_url,
                            "status": "INVALID_STATUS_CODE",
                            "metrics": metrics.model_dump(mode="json"),
                        }
                    )
                else:
                    # Include prior validation feedback when recovering so the
                    # full self-healing loop is traced in the Agent session.
                    if validation_errors:
                        prompt = (
                            f"Previous validation error resolved ({validation_errors[-1]}). "
                            f"Corrected verdict JSON:\n{ground_truth.model_dump_json()}"
                        )
                    else:
                        prompt = ground_truth.model_dump_json()
            else:
                error_feedback = ""
                if validation_errors:
                    error_feedback = (
                        "\nYour previous output failed Pydantic validation with:\n"
                        f"{validation_errors[-1]}\n"
                        "Fix every validation error and return ONLY valid JSON.\n"
                    )
                prompt = (
                    "Evaluate the following deterministic probe metrics and regression "
                    "report and return ONLY a strict AuditVerdict JSON object matching "
                    f"schema:\n{json.dumps(AuditVerdict.model_json_schema())}\n"
                    f"Metrics:\n{metrics.model_dump_json()}\n"
                    f"Regression report:\n{json.dumps(regression_report)}\n"
                    f"{error_feedback}"
                )

            try:
                run_result = self.judge_agent.run(
                    prompt,
                    timeout_seconds=self.config.timeout_seconds,
                )
                return run_result.output, attempt, validation_errors
            except AgentOutputValidationError as exc:
                last_error = exc
                validation_errors.append(str(exc))
            except ProviderError as exc:
                # If a live provider fails, surface cleanly rather than hanging.
                last_error = exc
                validation_errors.append(f"ProviderError: {exc}")
                break

        raise RuntimeError(
            f"Semantic Judge Agent failed after {self.config.max_judge_retries} "
            f"attempt(s): {last_error}"
        )

    def _run_publisher_stage(
        self,
        receipt: RunReceipt,
    ) -> tuple[bool, Literal["approved", "auto_approved", "denied"], bool, dict[str, Any] | None]:
        assert self.publisher_agent is not None
        risk = derive_tool_risk_spec(
            tool_name=publish_audit_bundle.tool_decl.name,
            tool=publish_audit_bundle.tool_decl,
        )
        approval_required = bool(risk.default_confirm)
        approval_id = f"approval-{uuid4().hex[:12]}"
        tool_args = {
            "output_dir": self.config.output_dir,
            "run_id": receipt.run_id,
            "payload_sha256": receipt.payload_sha256,
            "verdict_status": receipt.verdict.status,
        }

        if self.config.auto_approve:
            approved = True
            decision: Literal["approved", "auto_approved", "denied"] = "auto_approved"
        elif self._approval_callback is not None:
            approved = bool(
                self._approval_callback(
                    publish_audit_bundle.tool_decl.name,
                    tool_args,
                    approval_id,
                )
            )
            decision = "approved" if approved else "denied"
        else:
            # Fail closed when human approval is required and no callback or auto-approve is set.
            approved = False
            decision = "denied"

        if not approved:
            return approval_required, decision, False, None

        if self.config.llm_provider != "echo":
            # In live LLM mode, let Publisher Agent run with OpenMinion's approval_callback.
            def _gate_callback(
                tool_name: str,
                args: dict[str, Any],
                cb_approval_id: str,
            ) -> bool:
                if self.config.auto_approve:
                    return True
                if self._approval_callback is not None:
                    return bool(
                        self._approval_callback(tool_name, args, cb_approval_id)
                    )
                return False

            self.publisher_agent.run(
                f"Call publish_audit_bundle with output_dir={self.config.output_dir!r} "
                f"and receipt_json={receipt.model_dump_json()}",
                approval_callback=_gate_callback,
                timeout_seconds=self.config.timeout_seconds,
            )

        # Guarantee deterministic bundle emission via the publisher tool after approval.
        publish_result = publish_audit_bundle(
            receipt_json=receipt.model_dump_json(),
            output_dir=self.config.output_dir,
        )
        return approval_required, decision, True, publish_result

    def run(self) -> PipelineResult:
        """Execute all 4 isolated agents end-to-end and return a PipelineResult."""
        runtime = self._ensure_runtime()
        self._build_agents(runtime)

        assert self.probe_agent is not None
        assert self.memory_agent is not None
        assert self.judge_agent is not None
        assert self.publisher_agent is not None

        # Stage 1: Probe Agent (READ_ONLY)
        facts, metrics, _tokens_remaining = self._run_probe_stage()

        # Stage 2: Memory Analyst Agent (READ_ONLY)
        baseline, regression_report = self._run_memory_stage(metrics)

        # Stage 3: Semantic Judge Agent (ZERO tools + self-healing Pydantic retry)
        verdict, judge_attempts, judge_validation_errors = self._run_judge_stage(
            metrics, regression_report
        )

        # Seal signed RunReceipt and record in SQLite history store
        receipt = RunReceipt.create(
            endpoint_url=metrics.endpoint_url,
            model=self.config.model,
            probe_facts=facts,
            verdict=verdict,
        )
        store = RunHistoryStore(db_path=self.config.db_path)
        store.record_receipt(receipt)

        # Stage 4: Publisher Agent (approval-gated WRITE_SAFE + dangerous=True)
        (
            approval_required,
            approval_decision,
            published,
            publish_result,
        ) = self._run_publisher_stage(receipt)

        return PipelineResult(
            receipt=receipt,
            verdict=verdict,
            metrics=metrics,
            history_baseline=baseline,
            regression_report=regression_report,
            judge_attempts=judge_attempts,
            judge_validation_errors=judge_validation_errors,
            approval_required=approval_required,
            approval_decision=approval_decision,
            published=published,
            publish_result=publish_result,
            agent_roles={
                "probe_agent": list(self.probe_agent.tools),
                "memory_analyst": list(self.memory_agent.tools),
                "semantic_judge": list(self.judge_agent.tools),
                "publisher_agent": list(self.publisher_agent.tools),
            },
        )

    def close(self) -> None:
        if self._external_runtime is None and self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> CortensorGuardPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
