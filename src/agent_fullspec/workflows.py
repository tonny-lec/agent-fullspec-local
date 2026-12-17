from __future__ import annotations

import asyncio
from datetime import timedelta

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    from agent_fullspec.config import get_settings
    from agent_fullspec.llm import LLMAdapter, LLMClientError
    from agent_fullspec.memory import MemoryLedger
    from agent_fullspec.models import (
        ActionRequestInput,
        LLMProposal,
        OntologyCheckResult,
        PolicyDecision,
        RagChunk,
        ResourceRef,
        WorkflowResult,
    )
    from agent_fullspec.ontology import OxigraphClient, validate_action_request_shacl
    from agent_fullspec.policy import OpaClient
    from agent_fullspec.rag import RagStore
    from agent_fullspec.telemetry import get_tracer, log_event


@activity.defn
def check_ontology_and_deps(req: ActionRequestInput) -> OntologyCheckResult:
    settings = get_settings()
    tracer = get_tracer()
    with tracer.start_as_current_span("activity.check_ontology_and_deps") as span:
        span.set_attribute("agent.resource_id", req.target_resource_id)
        oxigraph = OxigraphClient(settings)
        resource = oxigraph.get_resource(req.target_resource_id)
        if resource is None:
            raise ApplicationError(
                f"Resource not found in ontology: {req.target_resource_id}",
                type="RESOURCE_NOT_FOUND",
                non_retryable=True,
            )

        shapes_path = settings.project_root / "ontology" / "shapes.shacl.ttl"
        conforms, report = validate_action_request_shacl(req, shapes_path, resource=resource)
        if not conforms:
            raise ApplicationError(
                f"SHACL validation failed: {report}",
                type="SHACL_INVALID",
                non_retryable=True,
            )

        deps = oxigraph.get_dependencies(req.target_resource_id)
        log_event(
            "ontology_checked",
            idempotency_key=req.idempotency_key,
            resource_id=req.target_resource_id,
            dependencies=deps,
        )
        return OntologyCheckResult(
            shacl_valid=True,
            shacl_report=report,
            resource=resource,
            dependencies=deps,
        )


@activity.defn
def retrieve_rag_context(
    req: ActionRequestInput,
) -> list[RagChunk]:
    settings = get_settings()
    tracer = get_tracer()
    with tracer.start_as_current_span("activity.retrieve_rag_context") as span:
        span.set_attribute("agent.tenant_id", req.actor.tenant_id)
        rag = RagStore(settings)
        chunks = rag.search(
            query=f"{req.target_resource_id} {req.goal}",
            tenant_id=req.actor.tenant_id,
            actor_role=req.actor.role,
            limit=5,
        )
        log_event(
            "rag_retrieved",
            idempotency_key=req.idempotency_key,
            tenant_id=req.actor.tenant_id,
            hits=len(chunks),
        )
        return chunks


@activity.defn
def draft_llm_proposal(
    req: ActionRequestInput,
    dependencies: list[str],
    chunks: list[RagChunk],
) -> LLMProposal:
    settings = get_settings()
    tracer = get_tracer()
    with tracer.start_as_current_span("activity.draft_llm_proposal") as span:
        span.set_attribute("llm.provider", settings.llm_provider)
        adapter = LLMAdapter(settings)
        try:
            proposal = adapter.propose(req, dependencies, chunks)
        except LLMClientError as exc:
            msg = str(exc)
            if "non-retryable HTTP" in msg or "is not configured" in msg:
                raise ApplicationError(
                    msg,
                    type="LLM_CLIENT_ERROR",
                    non_retryable=True,
                ) from exc
            raise
        log_event(
            "llm_proposed",
            idempotency_key=req.idempotency_key,
            provider=proposal.provider,
        )
        return proposal


@activity.defn
def check_opa_policy(
    req: ActionRequestInput,
    resource: ResourceRef,
    human_approved: bool,
) -> PolicyDecision:
    settings = get_settings()
    tracer = get_tracer()
    with tracer.start_as_current_span("activity.check_opa_policy") as span:
        opa = OpaClient(settings)
        decision = opa.evaluate(
            actor=req.actor,
            resource=resource,
            action_type=req.action_type,
            risk_level=req.risk_level,
            human_approved=human_approved,
        )
        span.set_attribute("opa.allow", decision.allow)
        log_event(
            "opa_evaluated",
            idempotency_key=req.idempotency_key,
            allow=decision.allow,
            reasons=decision.reasons,
        )
        if not decision.allow and decision.reasons != ["human_approval_required"]:
            raise ApplicationError(
                f"Policy denied: {decision.reasons}",
                type="POLICY_DENIED",
                non_retryable=True,
            )
        return decision


@activity.defn
def commit_idempotent_action(
    req: ActionRequestInput,
    decision_label: str,
    summary: str,
) -> bool:
    settings = get_settings()
    tracer = get_tracer()
    with tracer.start_as_current_span("activity.commit_idempotent_action") as span:
        trace_id = format(span.get_span_context().trace_id, "032x")
        ledger = MemoryLedger(settings)
        inserted = ledger.record_audit_idempotent(
            idempotency_key=req.idempotency_key,
            trace_id=trace_id,
            actor_id=req.actor.actor_id,
            tenant_id=req.actor.tenant_id,
            resource_id=req.target_resource_id,
            action_type=req.action_type,
            decision=decision_label,
            summary=summary,
        )
        if inserted and decision_label == "executed":
            ledger.append_memory(
                tenant_id=req.actor.tenant_id,
                session_id=req.session_id,
                role="assistant",
                content=summary,
            )
        log_event(
            "ledger_committed",
            idempotency_key=req.idempotency_key,
            trace_id=trace_id,
            inserted=inserted,
            decision=decision_label,
        )
        return inserted


_DEFAULT_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=1),
    maximum_interval=timedelta(seconds=10),
    backoff_coefficient=2.0,
)


@workflow.defn
class AgentActionWorkflow:
    """Durable workflow combining Ontology/SHACL -> RAG -> LLM -> OPA -> HITL -> Postgres."""

    def __init__(self) -> None:
        self._approval_received = False
        self._approved = False

    @workflow.signal
    def approve_action(self, approved: bool) -> None:
        self._approval_received = True
        self._approved = approved

    @workflow.run
    async def run(self, req: ActionRequestInput) -> WorkflowResult:
        onto = await workflow.execute_activity(
            check_ontology_and_deps,
            req,
            start_to_close_timeout=timedelta(seconds=15),
            retry_policy=_DEFAULT_RETRY,
        )

        chunks = await workflow.execute_activity(
            retrieve_rag_context,
            req,
            start_to_close_timeout=timedelta(seconds=15),
            retry_policy=_DEFAULT_RETRY,
        )

        proposal = await workflow.execute_activity(
            draft_llm_proposal,
            args=[req, onto.dependencies, chunks],
            start_to_close_timeout=timedelta(seconds=45),
            retry_policy=_DEFAULT_RETRY,
        )

        decision = await workflow.execute_activity(
            check_opa_policy,
            args=[req, onto.resource, False],
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=_DEFAULT_RETRY,
        )

        if not decision.allow and decision.reasons == ["human_approval_required"]:
            try:
                await workflow.wait_condition(
                    lambda: self._approval_received,
                    timeout=timedelta(seconds=req.approval_timeout_sec),
                )
            except asyncio.TimeoutError:
                await workflow.execute_activity(
                    commit_idempotent_action,
                    args=[req, "timed_out", proposal.summary],
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=_DEFAULT_RETRY,
                )
                return WorkflowResult(
                    status="timed_out",
                    idempotency_key=req.idempotency_key,
                    committed_to_ledger=False,
                    dependencies=onto.dependencies,
                    policy_reasons=["human_approval_timed_out"],
                    proposal_summary=proposal.summary,
                )

            if not self._approved:
                await workflow.execute_activity(
                    commit_idempotent_action,
                    args=[req, "rejected", proposal.summary],
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=_DEFAULT_RETRY,
                )
                return WorkflowResult(
                    status="rejected",
                    idempotency_key=req.idempotency_key,
                    committed_to_ledger=False,
                    dependencies=onto.dependencies,
                    policy_reasons=["human_rejected"],
                    proposal_summary=proposal.summary,
                )

            decision = await workflow.execute_activity(
                check_opa_policy,
                args=[req, onto.resource, True],
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=_DEFAULT_RETRY,
            )

        if not decision.allow:
            return WorkflowResult(
                status="denied",
                idempotency_key=req.idempotency_key,
                committed_to_ledger=False,
                dependencies=onto.dependencies,
                policy_reasons=decision.reasons,
                proposal_summary=proposal.summary,
            )

        inserted = await workflow.execute_activity(
            commit_idempotent_action,
            args=[req, "executed", proposal.summary],
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=_DEFAULT_RETRY,
        )
        return WorkflowResult(
            status="executed",
            idempotency_key=req.idempotency_key,
            committed_to_ledger=inserted,
            dependencies=onto.dependencies,
            policy_reasons=[],
            proposal_summary=proposal.summary,
        )
