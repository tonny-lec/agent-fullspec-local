from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from temporalio.client import WorkflowFailureError

from agent_fullspec.config import Settings, get_settings
from agent_fullspec.memory import MemoryLedger
from agent_fullspec.models import ActionRequestInput, Actor, validate_safe_id
from agent_fullspec.ontology import OxigraphClient, validate_action_request_shacl
from agent_fullspec.policy import OpaClient
from agent_fullspec.rag import RagStore
from agent_fullspec.telemetry import flush_telemetry, get_tracer, init_telemetry, redact_value
from agent_fullspec.worker import connect_temporal, create_worker
from agent_fullspec.workflows import AgentActionWorkflow

RoleType = Literal["viewer", "operator", "admin"]
RdfTypeFilter = Literal[
    "any",
    "Resource",
    "CodeModule",
    "DatabaseTable",
    "Document",
    "TabularRecord",
    "ApiItem",
]


def build_mcp_server(settings: Settings | None = None) -> MCPServer:
    """Create an MCPServer exposing all layers of the full-spec local agent stack."""
    cfg = settings or get_settings()
    mcp = MCPServer("agent-fullspec")

    @mcp.tool()
    def rag_search(
        query: str,
        tenant_id: str = "tenant-a",
        role: RoleType = "operator",
        limit: int = 5,
    ) -> dict[str, Any]:
        """Search Qdrant knowledge chunks with mandatory tenant_id and role ACL filtering."""
        tracer = get_tracer("agent_fullspec.mcp")
        with tracer.start_as_current_span("mcp.rag_search") as span:
            safe_tenant = validate_safe_id(tenant_id)
            bounded_limit = max(1, min(limit, 20))
            span.set_attribute("agent.tenant_id", safe_tenant)
            span.set_attribute("agent.role", role)
            hits = RagStore(cfg).search(
                query=query[:500],
                tenant_id=safe_tenant,
                actor_role=role,
                limit=bounded_limit,
            )
            return {
                "count": len(hits),
                "hits": [h.model_dump() for h in hits],
            }

    @mcp.tool()
    def ontology_search_entities(
        keyword: str = "",
        tenant_id: str = "tenant-a",
        rdf_type: RdfTypeFilter = "any",
        limit: int = 20,
    ) -> dict[str, Any]:
        """Search entities in Oxigraph by tenant, allowlisted RDF class, and optional keyword."""
        tracer = get_tracer("agent_fullspec.mcp")
        with tracer.start_as_current_span("mcp.ontology_search_entities") as span:
            span.set_attribute("agent.tenant_id", tenant_id)
            span.set_attribute("ontology.rdf_type", rdf_type)
            entities = OxigraphClient(cfg).search_entities(
                keyword=keyword[:200],
                tenant_id=tenant_id,
                rdf_type=rdf_type,
                limit=limit,
            )
            return {"count": len(entities), "entities": entities}

    @mcp.tool()
    def ontology_get_dependencies(
        resource_id: str,
        direction: Literal["downstream", "upstream", "both"] = "both",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Inspect downstream dependencies and upstream blast radius for a resource in Oxigraph."""
        tracer = get_tracer("agent_fullspec.mcp")
        with tracer.start_as_current_span("mcp.ontology_get_dependencies") as span:
            safe_id = validate_safe_id(resource_id)
            span.set_attribute("agent.resource_id", safe_id)
            ox = OxigraphClient(cfg)
            resource = ox.get_resource(safe_id)
            downstream = (
                ox.get_dependencies(safe_id, limit=limit)
                if direction in ("downstream", "both")
                else []
            )
            upstream = (
                ox.get_dependents(safe_id, limit=limit)
                if direction in ("upstream", "both")
                else []
            )
            return {
                "resource": resource.model_dump() if resource else None,
                "downstream": downstream,
                "upstream": upstream,
            }

    @mcp.tool()
    def policy_check_action(
        actor_id: str,
        tenant_id: str,
        role: RoleType,
        resource_id: str,
        action_type: Literal["read", "propose", "execute"],
        risk_level: Literal["low", "high"],
        human_approved: bool = False,
    ) -> dict[str, Any]:
        """Fail-closed SHACL + OPA authorization check with upstream blast radius context."""
        tracer = get_tracer("agent_fullspec.mcp")
        with tracer.start_as_current_span("mcp.policy_check_action") as span:
            actor = Actor(actor_id=actor_id, tenant_id=tenant_id, role=role)
            safe_res_id = validate_safe_id(resource_id)
            span.set_attribute("agent.resource_id", safe_res_id)

            ox = OxigraphClient(cfg)
            try:
                resource = ox.get_resource(safe_res_id)
            except (httpx.HTTPError, ValueError):
                resource = None

            if resource is None:
                return {
                    "allow": False,
                    "reasons": ["resource_not_found_or_ontology_error"],
                    "shacl_valid": False,
                    "upstream_blast_radius": [],
                }

            req = ActionRequestInput(
                idempotency_key=f"chk-{safe_res_id}"[:128],
                actor=actor,
                target_resource_id=safe_res_id,
                action_type=action_type,
                risk_level=risk_level,
                goal="Pre-flight policy check",
            )
            shapes_path = cfg.project_root / "ontology" / "shapes.shacl.ttl"
            conforms, report = validate_action_request_shacl(req, shapes_path, resource=resource)
            if not conforms:
                return {
                    "allow": False,
                    "reasons": ["shacl_invalid"],
                    "shacl_valid": False,
                    "shacl_report": report,
                    "upstream_blast_radius": [],
                }

            decision = OpaClient(cfg).evaluate(
                actor=actor,
                resource=resource,
                action_type=action_type,
                risk_level=risk_level,
                human_approved=human_approved,
            )
            try:
                blast = ox.get_dependents(safe_res_id)
            except httpx.HTTPError:
                blast = []

            return {
                "allow": decision.allow,
                "reasons": decision.reasons,
                "shacl_valid": True,
                "resource": resource.model_dump(),
                "upstream_blast_radius": blast,
            }

    @mcp.tool()
    def memory_get_recent(
        tenant_id: str = "tenant-a",
        session_id: str = "default-session",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Read recent conversation/working memory entries from PostgreSQL."""
        tracer = get_tracer("agent_fullspec.mcp")
        with tracer.start_as_current_span("mcp.memory_get_recent"):
            safe_tenant = validate_safe_id(tenant_id)
            safe_session = validate_safe_id(session_id)
            items = MemoryLedger(cfg).get_recent_memory(
                tenant_id=safe_tenant,
                session_id=safe_session,
                limit=limit,
            )
            return {"count": len(items), "items": items}

    @mcp.tool()
    def memory_append(
        tenant_id: str,
        session_id: str,
        role: Literal["user", "assistant", "note"],
        content: str,
    ) -> dict[str, Any]:
        """Append a redacted memory note to PostgreSQL for the given tenant and session."""
        tracer = get_tracer("agent_fullspec.mcp")
        with tracer.start_as_current_span("mcp.memory_append"):
            safe_tenant = validate_safe_id(tenant_id)
            safe_session = validate_safe_id(session_id)
            redacted = str(redact_value(content))[:4000]
            MemoryLedger(cfg).append_memory(
                tenant_id=safe_tenant,
                session_id=safe_session,
                role=role,
                content=redacted,
            )
            return {"saved": True}

    @mcp.tool()
    async def workflow_execute_action(
        idempotency_key: str,
        actor_id: str,
        tenant_id: str,
        role: RoleType,
        target_resource_id: str,
        action_type: Literal["read", "propose", "execute"],
        risk_level: Literal["low", "high"],
        goal: str,
        session_id: str = "default-session",
    ) -> dict[str, Any]:
        """Run AgentActionWorkflow via Temporal. High-risk actions return immediately awaiting HITL signal."""
        tracer = get_tracer("agent_fullspec.mcp")
        with tracer.start_as_current_span("mcp.workflow_execute_action") as span:
            req = ActionRequestInput(
                idempotency_key=idempotency_key,
                actor=Actor(actor_id=actor_id, tenant_id=tenant_id, role=role),
                target_resource_id=target_resource_id,
                action_type=action_type,
                risk_level=risk_level,
                goal=goal,
                session_id=session_id,
            )
            span.set_attribute("agent.idempotency_key", req.idempotency_key)
            client = await connect_temporal(cfg)
            workflow_id = f"mcp-{req.idempotency_key}"

            if req.risk_level == "high":
                await client.start_workflow(
                    AgentActionWorkflow.run,
                    req,
                    id=workflow_id,
                    task_queue=cfg.temporal_task_queue,
                )
                return {
                    "status": "awaiting_human_approval",
                    "workflow_id": workflow_id,
                    "temporal_ui_url": cfg.temporal_ui_url,
                }

            with ThreadPoolExecutor(max_workers=2) as executor:
                worker = create_worker(client, cfg, executor)
                async with worker:
                    try:
                        res = await client.execute_workflow(
                            AgentActionWorkflow.run,
                            req,
                            id=workflow_id,
                            task_queue=cfg.temporal_task_queue,
                        )
                        flush_telemetry(timeout_millis=3000)
                        return res.model_dump()
                    except WorkflowFailureError as exc:
                        flush_telemetry(timeout_millis=3000)
                        return {
                            "status": "denied",
                            "idempotency_key": req.idempotency_key,
                            "error": str(exc.cause or exc),
                        }

    return mcp


def run_stdio_server(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    init_telemetry(cfg)
    server = build_mcp_server(cfg)
    server.run(transport="stdio")
