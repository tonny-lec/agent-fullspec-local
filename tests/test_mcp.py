from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from agent_fullspec.config import Settings, get_settings
from agent_fullspec.mcp_server import build_mcp_server
from agent_fullspec.memory import MemoryLedger
from agent_fullspec.ontology import OxigraphClient
from agent_fullspec.rag import RagStore

EXPECTED_TOOLS = {
    "rag_search",
    "ontology_search_entities",
    "ontology_get_dependencies",
    "policy_check_action",
    "memory_get_recent",
    "memory_append",
    "workflow_execute_action",
}


async def _call_tool_json(mcp, name: str, arguments: dict[str, object]) -> dict[str, object]:
    res = await mcp.call_tool(name, arguments)
    if getattr(res, "structured_content", None) is not None:
        return res.structured_content
    content_list = getattr(res, "content", None)
    if isinstance(content_list, list) and content_list and hasattr(content_list[0], "text"):
        return json.loads(content_list[0].text)
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
        return res[1]
    raise AssertionError(f"Unexpected tool response shape: {res!r}")


async def test_mcp_registers_all_expected_tools() -> None:
    mcp = build_mcp_server(get_settings())
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    assert EXPECTED_TOOLS.issubset(names)


async def test_mcp_policy_check_fail_closed_and_injection_blocked() -> None:
    bad_settings = Settings(
        oxigraph_url="http://127.0.0.1:1",
        opa_url="http://127.0.0.1:1",
        http_timeout_sec=0.5,
    )
    mcp = build_mcp_server(bad_settings)
    decision = await _call_tool_json(
        mcp,
        "policy_check_action",
        {
            "actor_id": "actor-op-a",
            "tenant_id": "tenant-a",
            "role": "operator",
            "resource_id": "res-api",
            "action_type": "read",
            "risk_level": "low",
        },
    )
    assert decision["allow"] is False
    assert decision["reasons"] == ["resource_not_found_or_ontology_error"]

    with pytest.raises(Exception) as exc_info:
        await _call_tool_json(
            mcp,
            "ontology_get_dependencies",
            {"resource_id": "res-a; DROP ALL"},
        )
    cause = exc_info.value.__cause__ or exc_info.value
    assert "Identifier" in str(cause) or "Error executing tool ontology_get_dependencies" in str(cause)


def test_mcp_stdio_jsonrpc_initialize_and_list_tools() -> None:
    project_root = Path(__file__).resolve().parents[1]
    messages = "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1.0"},
                    },
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]
    ) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "agent_fullspec.cli", "mcp"],
        cwd=str(project_root),
        input=messages,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) >= 2
    parsed = [json.loads(line) for line in lines]
    tools_resp = next((msg for msg in parsed if msg.get("id") == 2), None)
    assert tools_resp is not None
    returned_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert EXPECTED_TOOLS.issubset(returned_names)


async def test_mcp_live_tools_end_to_end() -> None:
    settings = get_settings()
    if not OxigraphClient(settings).health_check() or not RagStore(settings).health_check():
        pytest.skip("Live Docker stack is not running; start with `docker compose up -d`")

    OxigraphClient(settings).seed_files(
        [
            settings.project_root / "ontology" / "schema.ttl",
            settings.project_root / "ontology" / "seed_data.ttl",
        ]
    )
    RagStore(settings).seed_sample_docs()
    MemoryLedger(settings).ensure_schema()

    mcp = build_mcp_server(settings)

    # 1. Ontology entity search + upstream blast radius
    found = await _call_tool_json(
        mcp,
        "ontology_search_entities",
        {"keyword": "res-", "tenant_id": "tenant-a", "rdf_type": "Resource"},
    )
    assert found["count"] >= 3

    deps = await _call_tool_json(
        mcp,
        "ontology_get_dependencies",
        {"resource_id": "res-db", "direction": "upstream"},
    )
    assert "res-api" in deps["upstream"]
    assert "res-worker" in deps["upstream"]

    # 2. ACL-filtered RAG search
    rag_res = await _call_tool_json(
        mcp,
        "rag_search",
        {"query": "res-db restricted", "tenant_id": "tenant-a", "role": "viewer"},
    )
    assert all(h["doc_id"] != "doc-db-restricted" for h in rag_res["hits"])

    # 3. Policy check (allow vs IDOR deny)
    allow_res = await _call_tool_json(
        mcp,
        "policy_check_action",
        {
            "actor_id": "actor-op-a",
            "tenant_id": "tenant-a",
            "role": "operator",
            "resource_id": "res-api",
            "action_type": "execute",
            "risk_level": "low",
        },
    )
    assert allow_res["allow"] is True

    idor_res = await _call_tool_json(
        mcp,
        "policy_check_action",
        {
            "actor_id": "actor-op-a",
            "tenant_id": "tenant-a",
            "role": "operator",
            "resource_id": "res-secret-b",
            "action_type": "read",
            "risk_level": "low",
        },
    )
    assert idor_res["allow"] is False
    assert "tenant_mismatch" in idor_res["reasons"]

    # 4. Memory append (Bearer redaction) + read
    sess = f"mcp-sess-{uuid.uuid4().hex[:8]}"
    await _call_tool_json(
        mcp,
        "memory_append",
        {
            "tenant_id": "tenant-a",
            "session_id": sess,
            "role": "note",
            "content": "Checked API with Authorization: Bearer topsecret123",
        },
    )
    mem = await _call_tool_json(
        mcp,
        "memory_get_recent",
        {"tenant_id": "tenant-a", "session_id": sess},
    )
    assert mem["count"] == 1
    assert "topsecret123" not in mem["items"][0]["content"]
    assert "[REDACTED]" in mem["items"][0]["content"]

    # 5. Temporal workflow tool (low-risk execute + IDOR deny)
    tag = uuid.uuid4().hex[:8]
    wf_ok = await _call_tool_json(
        mcp,
        "workflow_execute_action",
        {
            "idempotency_key": f"mcp-ok-{tag}",
            "actor_id": "actor-op-a",
            "tenant_id": "tenant-a",
            "role": "operator",
            "target_resource_id": "res-api",
            "action_type": "execute",
            "risk_level": "low",
            "goal": "Execute low-risk check from MCP",
            "session_id": sess,
        },
    )
    assert wf_ok["status"] == "executed"
    assert wf_ok["committed_to_ledger"] is True

    wf_deny = await _call_tool_json(
        mcp,
        "workflow_execute_action",
        {
            "idempotency_key": f"mcp-idor-{tag}",
            "actor_id": "actor-op-a",
            "tenant_id": "tenant-a",
            "role": "operator",
            "target_resource_id": "res-secret-b",
            "action_type": "read",
            "risk_level": "low",
            "goal": "Cross-tenant read from MCP",
            "session_id": sess,
        },
    )
    assert wf_deny["status"] == "denied"
