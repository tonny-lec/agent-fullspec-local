from __future__ import annotations

import httpx

from agent_fullspec.config import Settings
from agent_fullspec.models import Actor, PolicyDecision, ResourceRef


class OpaClient:
    """Strict Fail-Closed client for Open Policy Agent (Rego)."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.opa_url.rstrip("/")
        self._timeout = settings.http_timeout_sec
        self._ssl_context = settings.get_ssl_context()

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=self._timeout, verify=self._ssl_context) as client:
                resp = client.get(f"{self._base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def evaluate(
        self,
        actor: Actor,
        resource: ResourceRef,
        action_type: str,
        risk_level: str,
        human_approved: bool = False,
    ) -> PolicyDecision:
        """Evaluate authorization decision. Any error/timeout/malformed response denies access."""
        payload = {
            "input": {
                "actor": actor.model_dump(),
                "resource": resource.model_dump(),
                "action_type": action_type,
                "risk_level": risk_level,
                "human_approved": bool(human_approved),
            }
        }
        try:
            with httpx.Client(timeout=self._timeout, verify=self._ssl_context) as client:
                resp = client.post(
                    f"{self._base_url}/v1/data/agent/authz/decision",
                    json=payload,
                )
            if resp.status_code != 200:
                return PolicyDecision(allow=False, reasons=[f"fail_closed_http_{resp.status_code}"])

            body = resp.json()
            result = body.get("result")
            if not isinstance(result, dict) or not isinstance(result.get("allow"), bool):
                return PolicyDecision(allow=False, reasons=["fail_closed_malformed_decision"])

            reasons_raw = result.get("reasons", [])
            reasons = [str(r) for r in reasons_raw] if isinstance(reasons_raw, list) else []
            return PolicyDecision(allow=result["allow"], reasons=reasons)
        except (httpx.HTTPError, ValueError, TypeError):
            return PolicyDecision(allow=False, reasons=["fail_closed_policy_error"])
