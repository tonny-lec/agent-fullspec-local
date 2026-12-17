from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_safe_id(value: str) -> str:
    if not SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"Identifier must match {SAFE_ID_RE.pattern}: {value!r}")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Actor(StrictModel):
    actor_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    role: Literal["viewer", "operator", "admin"]

    @field_validator("actor_id", "tenant_id")
    @classmethod
    def _check_ids(cls, v: str) -> str:
        return validate_safe_id(v)


class ResourceRef(StrictModel):
    resource_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    sensitivity: Literal["public", "internal", "restricted"]

    @field_validator("resource_id", "tenant_id")
    @classmethod
    def _check_ids(cls, v: str) -> str:
        return validate_safe_id(v)


class ActionRequestInput(StrictModel):
    idempotency_key: str = Field(..., min_length=3, max_length=128)
    actor: Actor
    target_resource_id: str = Field(..., min_length=1, max_length=64)
    action_type: Literal["read", "propose", "execute"]
    risk_level: Literal["low", "high"]
    goal: str = Field(..., min_length=1, max_length=500)
    session_id: str = Field(default="default-session", min_length=1, max_length=64)
    approval_timeout_sec: int = Field(default=30, ge=1, le=3600)

    @field_validator("target_resource_id", "session_id", "idempotency_key")
    @classmethod
    def _check_safe_tokens(cls, v: str) -> str:
        return validate_safe_id(v)


class OntologyCheckResult(StrictModel):
    shacl_valid: bool
    shacl_report: str = Field(..., max_length=4000)
    resource: ResourceRef
    dependencies: list[str] = Field(default_factory=list, max_length=50)


class RagChunk(StrictModel):
    doc_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=4000)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    resource_id: str = Field(..., min_length=1, max_length=64)
    score: float


class LLMProposal(StrictModel):
    provider: str = Field(..., min_length=1, max_length=32)
    summary: str = Field(..., min_length=1, max_length=2000)
    recommended_steps: list[str] = Field(default_factory=list, max_length=10)


class PolicyDecision(StrictModel):
    allow: bool
    reasons: list[str] = Field(default_factory=list, max_length=20)


class WorkflowResult(StrictModel):
    status: Literal["executed", "denied", "rejected", "timed_out"]
    idempotency_key: str
    committed_to_ledger: bool
    dependencies: list[str] = Field(default_factory=list)
    policy_reasons: list[str] = Field(default_factory=list)
    proposal_summary: str = ""
