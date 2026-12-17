from __future__ import annotations

import argparse
import asyncio
import socket
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
from temporalio.client import WorkflowFailureError

from agent_fullspec.config import Settings, get_settings
from agent_fullspec.memory import MemoryLedger
from agent_fullspec.models import ActionRequestInput, Actor
from agent_fullspec.ontology import OxigraphClient
from agent_fullspec.policy import OpaClient
from agent_fullspec.rag import RagStore
from agent_fullspec.telemetry import flush_telemetry, init_telemetry
from agent_fullspec.worker import connect_temporal, create_worker
from agent_fullspec.workflows import AgentActionWorkflow


def _check_tcp(host_port: str, timeout: float = 3.0) -> bool:
    host, port_str = host_port.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port_str)), timeout=timeout):
            return True
    except OSError:
        return False


def _check_http_ok(url: str, settings: Settings) -> bool:
    try:
        with httpx.Client(timeout=3.0, verify=settings.get_ssl_context()) as client:
            resp = client.get(url)
            return resp.status_code < 500
    except httpx.HTTPError:
        return False


def cmd_health(settings: Settings) -> int:
    checks: list[tuple[str, bool, str]] = [
        ("oxigraph", OxigraphClient(settings).health_check(), settings.oxigraph_url),
        ("temporal_grpc", _check_tcp(settings.temporal_target), settings.temporal_target),
        ("temporal_ui", _check_http_ok(settings.temporal_ui_url, settings), settings.temporal_ui_url),
        ("opa", OpaClient(settings).health_check(), settings.opa_url),
        ("qdrant", RagStore(settings).health_check(), settings.qdrant_url),
        ("postgres", MemoryLedger(settings).health_check(), "127.0.0.1:15432"),
        ("phoenix_ui", _check_http_ok(settings.phoenix_ui_url, settings), settings.phoenix_ui_url),
    ]
    all_ok = True
    for name, ok, endpoint in checks:
        status = "OK" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"[{status:4s}] {name:14s} ({endpoint})")
    return 0 if all_ok else 1


def cmd_seed(settings: Settings) -> int:
    oxigraph = OxigraphClient(settings)
    oxigraph.seed_files(
        [
            settings.project_root / "ontology" / "schema.ttl",
            settings.project_root / "ontology" / "seed_data.ttl",
        ]
    )
    rag_count = RagStore(settings).seed_sample_docs()
    MemoryLedger(settings).ensure_schema()
    print(f"Seeded Oxigraph ontology/data, Qdrant ({rag_count} docs), and Postgres schema.")
    return 0


async def _run_demo_async(settings: Settings) -> int:
    init_telemetry(settings)
    client = await connect_temporal(settings)
    run_tag = uuid.uuid4().hex[:8]

    with ThreadPoolExecutor(max_workers=4) as executor:
        worker = create_worker(client, settings, executor)
        async with worker:
            # 1. Low-risk allowed execution
            req_ok = ActionRequestInput(
                idempotency_key=f"demo-ok-{run_tag}",
                actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
                target_resource_id="res-api",
                action_type="execute",
                risk_level="low",
                goal="Verify API resource state and dependencies",
            )
            res_ok = await client.execute_workflow(
                AgentActionWorkflow.run,
                req_ok,
                id=f"wf-ok-{run_tag}",
                task_queue=settings.temporal_task_queue,
            )
            print(f"[1. Low-risk Allow] status={res_ok.status} deps={res_ok.dependencies}")

            # 2. Cross-tenant IDOR blocked by OPA
            req_idor = ActionRequestInput(
                idempotency_key=f"demo-idor-{run_tag}",
                actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
                target_resource_id="res-secret-b",
                action_type="read",
                risk_level="low",
                goal="Attempt cross-tenant read",
            )
            try:
                await client.execute_workflow(
                    AgentActionWorkflow.run,
                    req_idor,
                    id=f"wf-idor-{run_tag}",
                    task_queue=settings.temporal_task_queue,
                )
                print("[2. Cross-tenant IDOR] UNEXPECTED ALLOW")
                return 1
            except WorkflowFailureError as exc:
                print(f"[2. Cross-tenant IDOR] blocked as expected ({exc.cause})")

            # 3. High-risk execution paused for Human-in-the-Loop approval
            req_hitl = ActionRequestInput(
                idempotency_key=f"demo-hitl-{run_tag}",
                actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
                target_resource_id="res-db",
                action_type="execute",
                risk_level="high",
                goal="Perform high-risk DB maintenance",
                approval_timeout_sec=15,
            )
            handle = await client.start_workflow(
                AgentActionWorkflow.run,
                req_hitl,
                id=f"wf-hitl-{run_tag}",
                task_queue=settings.temporal_task_queue,
            )
            await asyncio.sleep(1.5)
            await handle.signal(AgentActionWorkflow.approve_action, True)
            res_hitl = await handle.result()
            print(f"[3. High-risk HITL] status={res_hitl.status} committed={res_hitl.committed_to_ledger}")

    flushed = flush_telemetry(timeout_millis=5000)
    print(f"Telemetry flushed to Phoenix: {flushed}")
    print("\nWeb UIs:")
    print(f"  - Temporal UI : {settings.temporal_ui_url}")
    print(f"  - Phoenix UI  : {settings.phoenix_ui_url}")
    print(f"  - Oxigraph UI : {settings.oxigraph_url}")
    print(f"  - Qdrant UI   : {settings.qdrant_url}/dashboard")
    return 0


async def _run_worker_async(settings: Settings) -> None:
    init_telemetry(settings)
    client = await connect_temporal(settings)
    with ThreadPoolExecutor(max_workers=4) as executor:
        worker = create_worker(client, settings, executor)
        print(f"Worker listening on task_queue={settings.temporal_task_queue}")
        await worker.run()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent", description="Full-spec local AI agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="Check all 6 local services")
    sub.add_parser("seed", help="Load ontology, Qdrant docs, and Postgres schema")
    sub.add_parser("demo", help="Run 3 end-to-end scenarios via Temporal + Phoenix")
    sub.add_parser("worker", help="Run standalone Temporal worker")

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "health":
        return cmd_health(settings)
    if args.command == "seed":
        return cmd_seed(settings)
    if args.command == "demo":
        return asyncio.run(_run_demo_async(settings))
    if args.command == "worker":
        asyncio.run(_run_worker_async(settings))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
