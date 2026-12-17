from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Callable

import httpx

from agent_fullspec.config import Settings
from agent_fullspec.models import ActionRequestInput, LLMProposal, RagChunk
from agent_fullspec.telemetry import redact_value


class LLMClientError(RuntimeError):
    """Raised when the LLM call fails non-recoverably or exhausts retries."""


def _signature_for(req: ActionRequestInput, dependencies: list[str]) -> str:
    raw = json.dumps(
        {
            "action_type": req.action_type,
            "risk_level": req.risk_level,
            "target_resource_id": req.target_resource_id,
            "dependencies": sorted(dependencies),
            "goal": req.goal,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class LLMAdapter:
    """Multi-provider LLM adapter with mock/replay/record modes and bounded transient retries."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def propose(
        self,
        req: ActionRequestInput,
        dependencies: list[str],
        chunks: list[RagChunk],
    ) -> LLMProposal:
        provider = self._settings.llm_provider
        if provider == "mock":
            return self._mock_propose(req, dependencies, chunks)
        if provider == "replay":
            return self._replay_propose(req, dependencies)
        if provider == "record":
            proposal = self._call_live_with_retry(
                self._settings.llm_record_target,
                req,
                dependencies,
                chunks,
            )
            self._save_cassette(req, dependencies, proposal)
            return proposal
        return self._call_live_with_retry(provider, req, dependencies, chunks)

    def _mock_propose(
        self,
        req: ActionRequestInput,
        dependencies: list[str],
        chunks: list[RagChunk],
    ) -> LLMProposal:
        dep_note = ", ".join(dependencies) if dependencies else "none"
        rag_note = f"{len(chunks)} context doc(s)"
        return LLMProposal(
            provider="mock",
            summary=(
                f"Prepared {req.action_type} plan for {req.target_resource_id} "
                f"(risk={req.risk_level}, deps={dep_note}, rag={rag_note})."
            ),
            recommended_steps=[
                f"Validate ontology constraints and blast radius ({dep_note})",
                f"Apply {req.action_type} for goal: {req.goal[:80]}",
                "Record idempotent audit entry",
            ],
        )

    def _replay_propose(self, req: ActionRequestInput, dependencies: list[str]) -> LLMProposal:
        path = self._settings.resolve_path(self._settings.llm_cassette_path)
        if not path.exists():
            raise LLMClientError(f"Cassette file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        sig = _signature_for(req, dependencies)
        entry = data.get(sig) or data.get("default")
        if not isinstance(entry, dict):
            raise LLMClientError(f"No cassette entry for signature {sig}")
        return LLMProposal.model_validate(entry)

    def _save_cassette(
        self,
        req: ActionRequestInput,
        dependencies: list[str],
        proposal: LLMProposal,
    ) -> None:
        path: Path = self._settings.resolve_path(self._settings.llm_cassette_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, object] = {}
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
        sig = _signature_for(req, dependencies)
        existing[sig] = proposal.model_dump()
        path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

    def _build_prompt(
        self,
        req: ActionRequestInput,
        dependencies: list[str],
        chunks: list[RagChunk],
    ) -> str:
        context_lines = [f"- [{c.doc_id}] {c.title}: {c.content}" for c in chunks]
        context_block = "\n".join(context_lines) if context_lines else "- (no context documents)"
        deps_block = ", ".join(dependencies) if dependencies else "none"
        return (
            f"Goal: {req.goal}\n"
            f"Action: {req.action_type} on {req.target_resource_id} (risk={req.risk_level})\n"
            f"Downstream dependencies: {deps_block}\n"
            f"Authorized context:\n{context_block}\n"
            "Respond concisely with a 1-sentence plan summary."
        )

    def _call_live_with_retry(
        self,
        target: str,
        req: ActionRequestInput,
        dependencies: list[str],
        chunks: list[RagChunk],
        max_attempts: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> LLMProposal:
        prompt = self._build_prompt(req, dependencies, chunks)
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                text = self._dispatch_http(target, prompt)
                return LLMProposal(
                    provider=target,
                    summary=text.strip()[:2000] or f"{target} proposal generated",
                    recommended_steps=[f"Execute {req.action_type} on {req.target_resource_id}"],
                )
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in (400, 401, 403, 404, 422):
                    detail = str(redact_value((exc.response.text or "")[:300]))
                    raise LLMClientError(f"{target} non-retryable HTTP {status}: {detail}") from exc
                last_error = exc
            except httpx.HTTPError as exc:
                last_error = exc

            if attempt < max_attempts:
                backoff = min(4.0, (0.5 * (2 ** (attempt - 1)))) + random.uniform(0.0, 0.25)
                sleep_fn(backoff)

        raise LLMClientError(f"{target} failed after {max_attempts} attempts: {last_error}")

    def _dispatch_http(self, target: str, prompt: str) -> str:
        timeout = self._settings.llm_timeout_sec
        ssl_ctx = self._settings.get_ssl_context()
        with httpx.Client(timeout=timeout, verify=ssl_ctx) as client:
            if target == "openai":
                if not self._settings.openai_api_key:
                    raise LLMClientError("OPENAI_API_KEY is not configured")
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self._settings.openai_api_key}"},
                    json={
                        "model": self._settings.openai_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_completion_tokens": 1024,
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]

            if target == "gemini":
                if not self._settings.gemini_api_key:
                    raise LLMClientError("GEMINI_API_KEY is not configured")
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self._settings.gemini_model}:generateContent"
                )
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": self._settings.gemini_api_key},
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

            if target == "anthropic":
                if not self._settings.anthropic_api_key:
                    raise LLMClientError("ANTHROPIC_API_KEY is not configured")
                resp = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self._settings.anthropic_api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": self._settings.anthropic_model,
                        "max_tokens": 256,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                return resp.json()["content"][0]["text"]

        raise LLMClientError(f"Unsupported LLM provider: {target}")
