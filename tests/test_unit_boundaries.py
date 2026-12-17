from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from agent_fullspec.config import Settings
from agent_fullspec.llm import LLMAdapter, LLMClientError
from agent_fullspec.models import ActionRequestInput, Actor, RagChunk, ResourceRef
from agent_fullspec.ontology import validate_action_request_shacl
from agent_fullspec.policy import OpaClient
from agent_fullspec.rag import LocalHashEmbedder
from agent_fullspec.telemetry import log_event


def test_strict_model_rejects_injection_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ActionRequestInput(
            idempotency_key="valid-key-1",
            actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
            target_resource_id="res-api; DROP ALL",
            action_type="execute",
            risk_level="low",
            goal="Inject SPARQL",
        )

    with pytest.raises(ValidationError):
        Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator", unexpected="x")  # type: ignore[call-arg]


def test_shacl_validation_accepts_valid_and_rejects_short_key(tmp_path: Path) -> None:
    shapes_path = Path(__file__).resolve().parents[1] / "ontology" / "shapes.shacl.ttl"
    req = ActionRequestInput(
        idempotency_key="unit-shacl-001",
        actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
        target_resource_id="res-api",
        action_type="execute",
        risk_level="low",
        goal="Check SHACL",
    )
    res = ResourceRef(resource_id="res-api", tenant_id="tenant-a", sensitivity="internal")
    conforms, _ = validate_action_request_shacl(req, shapes_path, resource=res)
    assert conforms is True

    # Write a tampered SHACL data test by passing a shape requiring minLength 3 and bypassing pydantic via model_construct
    bad_req = ActionRequestInput.model_construct(
        idempotency_key="ab",
        actor=req.actor,
        target_resource_id="res-api",
        action_type="invalid_action",
        risk_level="low",
        goal="Bad",
        session_id="default-session",
        approval_timeout_sec=30,
    )
    conforms_bad, report_bad = validate_action_request_shacl(bad_req, shapes_path, resource=res)
    assert conforms_bad is False
    assert "Constraint Violation" in report_bad
    assert "MinLengthConstraintComponent" in report_bad


def test_opa_client_is_strictly_fail_closed_on_unreachable_port() -> None:
    settings = Settings(opa_url="http://127.0.0.1:1", http_timeout_sec=0.5)
    opa = OpaClient(settings)
    decision = opa.evaluate(
        actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
        resource=ResourceRef(resource_id="res-api", tenant_id="tenant-a", sensitivity="internal"),
        action_type="read",
        risk_level="low",
    )
    assert decision.allow is False
    assert decision.reasons == ["fail_closed_policy_error"]


def test_llm_adapter_mock_replay_and_no_retry_on_400(monkeypatch: pytest.MonkeyPatch) -> None:
    req = ActionRequestInput(
        idempotency_key="unit-llm-001",
        actor=Actor(actor_id="actor-op-a", tenant_id="tenant-a", role="operator"),
        target_resource_id="res-api",
        action_type="propose",
        risk_level="low",
        goal="Propose safe check",
    )

    mock_proposal = LLMAdapter(Settings(llm_provider="mock")).propose(req, ["res-worker"], [])
    assert mock_proposal.provider == "mock"
    assert "res-api" in mock_proposal.summary

    replay_proposal = LLMAdapter(Settings(llm_provider="replay")).propose(req, ["res-worker"], [])
    assert replay_proposal.provider == "replay"

    calls = 0

    def _fail_400(self: LLMAdapter, target: str, prompt: str) -> str:
        nonlocal calls
        calls += 1
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        response = httpx.Response(400, request=request)
        raise httpx.HTTPStatusError("Bad request", request=request, response=response)

    monkeypatch.setattr(LLMAdapter, "_dispatch_http", _fail_400)
    adapter = LLMAdapter(Settings(llm_provider="openai", openai_api_key="dummy"))
    with pytest.raises(LLMClientError, match="non-retryable HTTP 400"):
        adapter.propose(req, [], [])
    assert calls == 1


def test_log_event_redacts_secrets() -> None:
    line = log_event(
        "test_redaction",
        api_key="sk-secret-123",
        authorization="Bearer my-secret-token",
        nested={"password": "pw", "safe": "ok"},
    )
    parsed = json.loads(line)
    assert parsed["api_key"] == "[REDACTED]"
    assert parsed["authorization"] == "[REDACTED]"
    assert parsed["nested"]["password"] == "[REDACTED]"
    assert parsed["nested"]["safe"] == "ok"


def test_rag_chunk_accepts_long_ingested_doc_id() -> None:
    long_id = "mod-" + ("a" * 80) + "-c21"
    chunk = RagChunk(
        doc_id=long_id,
        title="Sample module",
        content="SQL module content",
        tenant_id="tenant-a",
        resource_id="res-1",
        score=0.9,
    )
    assert len(chunk.doc_id) == len(long_id)


def test_local_embedder_supports_japanese_ngrams() -> None:
    embedder = LocalHashEmbedder()
    q_vec = embedder.embed("品質評価報告書")
    match_vec = embedder.embed("品質評価報告書の作成手順を確認する")
    other_jp_vec = embedder.embed("サーバー再起動の手順書")
    code_vec = embedder.embed("def worker_main(): pass")

    def _cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    sim_match = _cosine(q_vec, match_vec)
    sim_other = _cosine(q_vec, other_jp_vec)
    sim_code = _cosine(q_vec, code_vec)
    assert sim_match > 0.4
    assert sim_match > sim_other
    assert sim_match > sim_code
