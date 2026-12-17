from __future__ import annotations

import ssl
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment / .env with local 1xxxx defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=_default_project_root)

    # Local service endpoints (127.0.0.1 only)
    oxigraph_url: str = "http://127.0.0.1:17878"
    temporal_target: str = "127.0.0.1:17233"
    temporal_ui_url: str = "http://127.0.0.1:18233"
    temporal_task_queue: str = "agent-action-queue"
    opa_url: str = "http://127.0.0.1:18181"
    qdrant_url: str = "http://127.0.0.1:16333"
    qdrant_collection: str = "agent_docs"
    postgres_dsn: str = "postgresql://agent:localdev_not_for_prod@127.0.0.1:15432/agentdb"
    phoenix_ui_url: str = "http://127.0.0.1:16006"
    phoenix_otlp_endpoint: str = "http://127.0.0.1:16006/v1/traces"

    # Explicit bounded timeouts (seconds)
    http_timeout_sec: float = 10.0
    llm_timeout_sec: float = 30.0
    db_timeout_sec: float = 5.0

    # LLM settings
    llm_provider: Literal["mock", "replay", "record", "openai", "gemini", "anthropic"] = "mock"
    llm_cassette_path: str = "tests/fixtures/llm_cassette.json"
    llm_record_target: Literal["openai", "gemini", "anthropic"] = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-latest"

    # Embedding settings
    embedding_provider: Literal["local", "openai", "gemini"] = "local"

    def get_ssl_context(self) -> ssl.SSLContext:
        """Create default SSL context honoring SSL_CERT_FILE / system trust store."""
        return ssl.create_default_context()

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else self.project_root / p


def get_settings() -> Settings:
    return Settings()
