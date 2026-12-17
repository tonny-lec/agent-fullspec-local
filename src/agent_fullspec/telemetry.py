from __future__ import annotations

import json
import logging
import re
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from agent_fullspec.config import Settings

_SENSITIVE_KEY_RE = re.compile(r"(api_?key|token|secret|password|authorization)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)

_TRACER_PROVIDER: TracerProvider | None = None
_LOGGER = logging.getLogger("agent_fullspec")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _LOGGER.addHandler(_handler)
_LOGGER.setLevel(logging.INFO)
_LOGGER.propagate = False


def redact_value(value: Any) -> Any:
    """Recursively redact sensitive keys and Bearer tokens before logging."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if _SENSITIVE_KEY_RE.search(str(k)):
                cleaned[str(k)] = "[REDACTED]"
            else:
                cleaned[str(k)] = redact_value(v)
        return cleaned
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return _BEARER_RE.sub(r"\1[REDACTED]", value)
    return value


def log_event(event: str, **fields: Any) -> str:
    """Emit a structured JSON log line with automatic secret/PII redaction."""
    payload = redact_value({"event": event, **fields})
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    _LOGGER.info(line)
    return line


def init_telemetry(settings: Settings) -> TracerProvider:
    """Initialize OpenTelemetry TracerProvider exporting OTLP/HTTP spans to Phoenix."""
    global _TRACER_PROVIDER
    if _TRACER_PROVIDER is not None:
        return _TRACER_PROVIDER

    resource = Resource.create({"service.name": "agent-fullspec-local"})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(
        endpoint=settings.phoenix_otlp_endpoint,
        timeout=5.0,
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _TRACER_PROVIDER = provider
    return provider


def get_tracer(name: str = "agent_fullspec") -> trace.Tracer:
    return trace.get_tracer(name)


def flush_telemetry(timeout_millis: int = 5000) -> bool:
    if _TRACER_PROVIDER is None:
        return True
    return _TRACER_PROVIDER.force_flush(timeout_millis=timeout_millis)
