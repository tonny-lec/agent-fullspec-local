from __future__ import annotations

import psycopg

from agent_fullspec.config import Settings

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    trace_id TEXT,
    actor_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    decision TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_audit_log_tenant_created
    ON audit_log (tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS agent_memory (
    id SERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_agent_memory_tenant_session
    ON agent_memory (tenant_id, session_id, created_at DESC);
"""


class MemoryLedger:
    """PostgreSQL idempotency ledger and bounded session memory store."""

    def __init__(self, settings: Settings) -> None:
        self._dsn = settings.postgres_dsn
        self._connect_timeout = max(1, int(settings.db_timeout_sec))
        self._statement_timeout_ms = max(500, int(settings.db_timeout_sec * 1000))

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(
            self._dsn,
            connect_timeout=self._connect_timeout,
            options=f"-c statement_timeout={self._statement_timeout_ms}",
        )

    def health_check(self) -> bool:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    row = cur.fetchone()
                    return row is not None and row[0] == 1
        except psycopg.Error:
            return False

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(_SCHEMA_SQL)
            conn.commit()

    def record_audit_idempotent(
        self,
        idempotency_key: str,
        trace_id: str | None,
        actor_id: str,
        tenant_id: str,
        resource_id: str,
        action_type: str,
        decision: str,
        summary: str,
    ) -> bool:
        """Insert audit row once per idempotency_key. Returns True if inserted, False if duplicate."""
        sql = """
        INSERT INTO audit_log (
            idempotency_key, trace_id, actor_id, tenant_id,
            resource_id, action_type, decision, summary
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (idempotency_key) DO NOTHING
        RETURNING id
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        idempotency_key,
                        trace_id,
                        actor_id,
                        tenant_id,
                        resource_id,
                        action_type,
                        decision,
                        summary[:2000],
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        return row is not None

    def list_audits(self, tenant_id: str, limit: int = 20) -> list[dict[str, str]]:
        bounded_limit = max(1, min(limit, 100))
        sql = """
        SELECT idempotency_key, actor_id, resource_id, action_type, decision, summary
        FROM audit_log
        WHERE tenant_id = %s
        ORDER BY created_at DESC, id DESC
        LIMIT %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tenant_id, bounded_limit))
                rows = cur.fetchall()
        return [
            {
                "idempotency_key": r[0],
                "actor_id": r[1],
                "resource_id": r[2],
                "action_type": r[3],
                "decision": r[4],
                "summary": r[5],
            }
            for r in rows
        ]

    def append_memory(self, tenant_id: str, session_id: str, role: str, content: str) -> None:
        sql = """
        INSERT INTO agent_memory (tenant_id, session_id, role, content)
        VALUES (%s, %s, %s, %s)
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tenant_id, session_id, role, content[:4000]))
            conn.commit()

    def get_recent_memory(
        self,
        tenant_id: str,
        session_id: str,
        limit: int = 10,
    ) -> list[dict[str, str]]:
        bounded_limit = max(1, min(limit, 50))
        sql = """
        SELECT role, content
        FROM agent_memory
        WHERE tenant_id = %s AND session_id = %s
        ORDER BY created_at DESC, id DESC
        LIMIT %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tenant_id, session_id, bounded_limit))
                rows = cur.fetchall()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]
