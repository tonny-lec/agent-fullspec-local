from __future__ import annotations

import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from temporalio.client import WorkflowFailureError

from agent_fullspec.config import get_settings
from agent_fullspec.memory import MemoryLedger
from agent_fullspec.models import ActionRequestInput, Actor, ResourceRef
from agent_fullspec.ontology import OxigraphClient
from agent_fullspec.policy import OpaClient
from agent_fullspec.rag import RagStore
from agent_fullspec.telemetry import flush_telemetry, init_telemetry
from agent_fullspec.worker import connect_temporal, create_worker
from agent_fullspec.workflows import AgentActionWorkflow


@pytest.fixture(scope="module")
def seeded_env():
    settings = get_settings()
    if not OxigraphClient(settings).health_check():
        pytest.skip("Live Docker stack is not running; start with `docker compose up -d`")
    OxigraphClient(settings).seed_files(
        [
            settings.project_root / "ontology" / "schema.ttl",
            settings.project_root / "ontology" / "seed_data.ttl",
        ]
    )
    RagStore(settings).seed_sample_docs()
    MemoryLedger(settings).ensure_schema()
    init_telemetry(settings)
    return settings


def test_oxigraph_dependency_inference(seeded_env) -> None:
    ox = OxigraphClient(seeded_env)
    deps = ox.get_dependencies("res-api")
    assert deps == ["res-db", "res-worker"]

    res_b = ox.get_resource("res-secret-b")
    assert res_b is not None
    assert res_b.tenant_id == "tenant-b"
    assert res_b.sensitivity == "restricted"


def test_opa_live_policies_and_idor(seeded_env) -> None:
    opa = OpaClient(seeded_env)
    op_a = Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator")
    viewer_a = Actor(actor_id="actor-viewer-a", tenant_id="tenant-a", role="viewer")
    res_api = ResourceRef(resource_id="res-api", tenant_id="tenant-a", sensitivity="internal")
    res_db = ResourceRef(resource_id="res-db", tenant_id="tenant-a", sensitivity="restricted")
    res_b = ResourceRef(resource_id="res-secret-b", tenant_id="tenant-b", sensitivity="restricted")

    assert opa.evaluate(op_a, res_api, "execute", "low").allow is True

    # Cross-tenant IDOR blocked
    idor = opa.evaluate(op_a, res_b, "read", "low")
    assert idor.allow is False
    assert "tenant_mismatch" in idor.reasons

    # Viewer execute blocked
    viewer_exec = opa.evaluate(viewer_a, res_api, "execute", "low")
    assert viewer_exec.allow is False
    assert "insufficient_role" in viewer_exec.reasons

    # High risk requires human approval
    need_hitl = opa.evaluate(op_a, res_db, "execute", "high", human_approved=False)
    assert need_hitl.allow is False
    assert need_hitl.reasons == ["human_approval_required"]
    assert opa.evaluate(op_a, res_db, "execute", "high", human_approved=True).allow is True


def test_qdrant_tenant_and_role_isolation(seeded_env) -> None:
    rag = RagStore(seeded_env)
    viewer_hits = rag.search("confidential restricted database", tenant_id="tenant-a", actor_role="viewer")
    hit_ids = {h.doc_id for h in viewer_hits}
    assert "doc-api-runbook" in hit_ids
    assert "doc-db-restricted" not in hit_ids
    assert "doc-tenant-b-secret" not in hit_ids


def test_postgres_idempotency_ledger(seeded_env) -> None:
    ledger = MemoryLedger(seeded_env)
    key = f"idem-{uuid.uuid4().hex[:12]}"
    first = ledger.record_audit_idempotent(
        idempotency_key=key,
        trace_id="0" * 32,
        actor_id="actor-op-a",
        tenant_id="tenant-a",
        resource_id="res-api",
        action_type="execute",
        decision="executed",
        summary="first write",
    )
    second = ledger.record_audit_idempotent(
        idempotency_key=key,
        trace_id="0" * 32,
        actor_id="actor-op-a",
        tenant_id="tenant-a",
        resource_id="res-api",
        action_type="execute",
        decision="executed",
        summary="duplicate write",
    )
    assert first is True
    assert second is False


async def test_temporal_end_to_end_and_phoenix_flush(seeded_env) -> None:
    client = await connect_temporal(seeded_env)
    tag = uuid.uuid4().hex[:8]

    with ThreadPoolExecutor(max_workers=4) as executor:
        worker = create_worker(client, seeded_env, executor)
        async with worker:
            # 1. Low-risk allowed
            ok_req = ActionRequestInput(
                idempotency_key=f"it-ok-{tag}",
                actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
                target_resource_id="res-api",
                action_type="execute",
                risk_level="low",
                goal="Verify API deployment",
            )
            res = await client.execute_workflow(
                AgentActionWorkflow.run,
                ok_req,
                id=f"it-wf-ok-{tag}",
                task_queue=seeded_env.temporal_task_queue,
            )
            assert res.status == "executed"
            assert res.committed_to_ledger is True
            assert res.dependencies == ["res-db", "res-worker"]

            # 2. Cross-tenant IDOR fails non-retryably
            idor_req = ActionRequestInput(
                idempotency_key=f"it-idor-{tag}",
                actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
                target_resource_id="res-secret-b",
                action_type="read",
                risk_level="low",
                goal="Cross-tenant read",
            )
            with pytest.raises(WorkflowFailureError):
                await client.execute_workflow(
                    AgentActionWorkflow.run,
                    idor_req,
                    id=f"it-wf-idor-{tag}",
                    task_queue=seeded_env.temporal_task_queue,
                )

            # 3. High-risk HITL approval signal
            hitl_req = ActionRequestInput(
                idempotency_key=f"it-hitl-{tag}",
                actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
                target_resource_id="res-db",
                action_type="execute",
                risk_level="high",
                goal="High risk DB maintenance",
                approval_timeout_sec=15,
            )
            handle = await client.start_workflow(
                AgentActionWorkflow.run,
                hitl_req,
                id=f"it-wf-hitl-{tag}",
                task_queue=seeded_env.temporal_task_queue,
            )
            await asyncio.sleep(1.5)
            await handle.signal(AgentActionWorkflow.approve_action, True)
            hitl_res = await handle.result()
            assert hitl_res.status == "executed"
            assert hitl_res.committed_to_ledger is True

    assert flush_telemetry(timeout_millis=5000) is True
