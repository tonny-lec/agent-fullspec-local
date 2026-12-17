from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import socket
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


def cmd_init_local(settings: Settings) -> int:
    from agent_fullspec.ingest.pipeline import scaffold_local_workspace

    manifest_path = scaffold_local_workspace(settings)
    print(f"Created/verified local workspace manifest: {manifest_path}")
    print("Edit local_workspace/sources.yaml to point to your nested repo / docs / CSV / DB / API, then run:")
    print("  uv run agent ingest")
    return 0


def cmd_ingest(settings: Settings, manifest_arg: str, clean_qdrant: bool = True) -> int:
    from agent_fullspec.ingest.pipeline import ingest_all, load_manifest

    manifest_path = settings.resolve_path(manifest_arg)
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}. Run `uv run agent init-local` first.")
        return 1
    manifest = load_manifest(manifest_path)
    summary = ingest_all(manifest, settings, push_to_stores=True, clean_qdrant=clean_qdrant)
    print(
        f"Ingested {summary.total_chunks} chunk(s) and {summary.total_triples} RDF triple(s) "
        f"-> {summary.output_ttl_path}"
    )
    for src in summary.sources:
        print(f"  - {src.name} ({src.type}): chunks={src.chunks}, triples={src.triples_added}")
    return 0


def cmd_ask(
    settings: Settings,
    query: str,
    tenant_id: str,
    role: str,
    resource_id: str | None,
) -> int:
    if resource_id:
        deps = OxigraphClient(settings).get_dependencies(resource_id)
        print(f"[Ontology dependencies for {resource_id}]: {deps}")

    hits = RagStore(settings).search(query=query, tenant_id=tenant_id, actor_role=role, limit=5)
    print(f"[RAG hits for tenant={tenant_id}, role={role}]: {len(hits)}")
    for hit in hits:
        snippet = hit.content[:160].replace("\n", " ")
        print(f"  - ({hit.score:.3f}) [{hit.doc_id}] {hit.title}: {snippet}")
    return 0


def cmd_guard(settings: Settings) -> int:
    root = settings.project_root
    if not (root / ".git").exists():
        print("Not a git repository; cannot verify git ignore/staging hygiene.")
        return 1

    ignore_targets = ["local_workspace", "policies/local/test.rego", ".env"]
    ok = True
    for target in ignore_targets:
        proc = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-q", target],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            shell=False,
        )
        if proc.returncode != 0:
            print(f"[FAIL] Not ignored by git: {target}")
            ok = False
        else:
            print(f"[OK  ] Ignored by git: {target}")

    staged_proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--cached", "--name-only"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
        shell=False,
    )
    for line in staged_proc.stdout.splitlines():
        path_str = line.strip()
        if (
            path_str == ".env"
            or path_str.startswith("local_workspace/")
            or (path_str.startswith("policies/local/") and path_str.endswith(".rego"))
        ):
            print(f"[FAIL] Sensitive/local file is staged for commit: {path_str}")
            ok = False

    if ok:
        print("[OK  ] Git hygiene guard passed.")
        return 0
    return 1


def cmd_mcp(settings: Settings) -> int:
    from agent_fullspec.mcp_server import run_stdio_server

    run_stdio_server(settings)
    return 0


def cmd_mcp_config(settings: Settings) -> int:
    uv_bin = shutil.which("uv") or "uv"
    root = str(settings.project_root)

    generic_json = {
        "mcpServers": {
            "agent-fullspec": {
                "command": uv_bin,
                "args": ["run", "--directory", root, "agent", "mcp"],
            }
        }
    }
    print("=== 1. Generic MCP JSON (VS Code / Cursor / Claude Desktop / Antigravity) ===")
    print(json.dumps(generic_json, indent=2))
    print("\n=== 2. Claude Code CLI ===")
    print(f"claude mcp add agent-fullspec -- {uv_bin} run --directory {root} agent mcp")
    print("\n=== 3. Codex CLI (~/.codex/config.toml) ===")
    print("[mcp_servers.agent_fullspec]")
    print(f'command = "{uv_bin}"')
    print(f'args = ["run", "--directory", "{root}", "agent", "mcp"]')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent", description="Full-spec local AI agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="Check all 6 local services")
    sub.add_parser("seed", help="Load ontology, Qdrant docs, and Postgres schema")
    sub.add_parser("demo", help="Run 3 end-to-end scenarios via Temporal + Phoenix")
    sub.add_parser("worker", help="Run standalone Temporal worker")
    sub.add_parser("init-local", help="Create gitignored local_workspace/ skeleton")

    ingest_p = sub.add_parser("ingest", help="Ingest read-only sources into Oxigraph and Qdrant")
    ingest_p.add_argument("--manifest", default="local_workspace/sources.yaml")
    ingest_p.add_argument("--no-clean", action="store_true", help="Keep existing Qdrant chunks instead of rebuilding")

    ask_p = sub.add_parser("ask", help="Query ACL-filtered RAG and optional ontology dependencies")
    ask_p.add_argument("query")
    ask_p.add_argument("--tenant", default="tenant-a")
    ask_p.add_argument("--role", default="operator", choices=["viewer", "operator", "admin"])
    ask_p.add_argument("--resource", default=None)

    sub.add_parser("guard", help="Verify gitignore & staging hygiene for local_workspace and .env")
    sub.add_parser("mcp", help="Run stdio MCP server for coding agents")
    sub.add_parser("mcp-config", help="Print ready-to-copy MCP client configs")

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
    if args.command == "init-local":
        return cmd_init_local(settings)
    if args.command == "ingest":
        return cmd_ingest(settings, args.manifest, clean_qdrant=not args.no_clean)
    if args.command == "ask":
        return cmd_ask(settings, args.query, args.tenant, args.role, args.resource)
    if args.command == "guard":
        return cmd_guard(settings)
    if args.command == "mcp":
        return cmd_mcp(settings)
    if args.command == "mcp-config":
        return cmd_mcp_config(settings)
    return 1


if __name__ == "__main__":
    sys.exit(main())
