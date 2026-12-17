from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import psycopg
from dotenv import dotenv_values
from rdflib import Graph, Literal as RDFLiteral, RDF, RDFS

from agent_fullspec.config import Settings
from agent_fullspec.ingest.models import DbSchemaSourceConfig, HttpApiSourceConfig, IngestedChunk
from agent_fullspec.ingest.safety import EX, make_safe_entity_id, redact_record


def resolve_env_value(var_name: str, project_root: Path) -> str:
    """Resolve a secret/DSN from os.environ first, falling back to project_root/.env."""
    direct = os.environ.get(var_name, "")
    if direct:
        return direct
    env_path = project_root / ".env"
    if not env_path.exists():
        return ""
    parsed = dotenv_values(env_path)
    val = parsed.get(var_name)
    return str(val) if val else ""


def _ingest_sqlite_schema(
    cfg: DbSchemaSourceConfig,
    graph: Graph,
    settings: Settings,
    base_dir: Path,
) -> list[IngestedChunk]:
    raw_path = (
        resolve_env_value(cfg.dsn_env, settings.project_root) if cfg.dsn_env else cfg.dsn_or_path
    )
    if not raw_path:
        raise ValueError(f"SQLite path missing for source {cfg.name}")
    db_path = Path(raw_path)
    if not db_path.is_absolute():
        db_path = base_dir / db_path
    resolved = db_path.resolve(strict=True)
    uri = f"file:{resolved}?mode=ro"

    conn = sqlite3.connect(uri, uri=True, timeout=settings.db_timeout_sec)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT ?",
            (cfg.max_tables,),
        )
        tables = [row[0] for row in cur.fetchall()]
        chunks: list[IngestedChunk] = []

        for table_name in tables:
            safe_tbl = table_name.replace('"', '""')
            cur.execute(f'PRAGMA table_info("{safe_tbl}")')
            cols = [f"{r[1]}:{r[2]}" for r in cur.fetchall()]
            cur.execute(f'PRAGMA foreign_key_list("{safe_tbl}")')
            fk_targets = sorted({str(r[2]) for r in cur.fetchall() if r[2]})

            table_id = make_safe_entity_id("tbl", f"{cfg.name}:{table_name}")
            node_uri = EX[table_id]
            graph.add((node_uri, RDF.type, EX.DatabaseTable))
            graph.add((node_uri, RDF.type, EX.Resource))
            graph.add((node_uri, RDFS.label, RDFLiteral(table_name[:200])))
            graph.add((node_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
            graph.add((node_uri, EX.sensitivity, RDFLiteral("internal")))
            graph.add((node_uri, EX.sourcePath, RDFLiteral(f"sqlite:{table_name}")))
            for col in cols[:50]:
                graph.add((node_uri, EX.hasColumn, RDFLiteral(col[:120])))
            for target_tbl in fk_targets:
                target_id = make_safe_entity_id("tbl", f"{cfg.name}:{target_tbl}")
                graph.add((node_uri, EX.dependsOn, EX[target_id]))

            content = (
                f"Table {table_name} (sqlite). Columns: {', '.join(cols)}. "
                f"Foreign keys: {', '.join(fk_targets) if fk_targets else 'none'}."
            )
            chunks.append(
                IngestedChunk(
                    doc_id=f"{table_id}-schema"[:128],
                    title=f"{cfg.name}: table {table_name}"[:200],
                    content=content[:4000],
                    tenant_id=cfg.tenant_id,
                    allowed_roles=cfg.allowed_roles,
                    resource_id=table_id,
                    source_name=cfg.name,
                    source_type=cfg.type,
                    source_path=f"sqlite:{table_name}"[:500],
                )
            )
        return chunks
    finally:
        conn.close()


def _ingest_postgres_schema(
    cfg: DbSchemaSourceConfig,
    graph: Graph,
    settings: Settings,
) -> list[IngestedChunk]:
    dsn = resolve_env_value(cfg.dsn_env, settings.project_root) if cfg.dsn_env else cfg.dsn_or_path
    if not dsn:
        raise ValueError(f"PostgreSQL DSN missing for source {cfg.name}")

    connect_timeout = max(1, int(settings.db_timeout_sec))
    stmt_ms = max(500, int(settings.db_timeout_sec * 1000))
    chunks: list[IngestedChunk] = []

    with psycopg.connect(
        dsn,
        connect_timeout=connect_timeout,
        options=f"-c default_transaction_read_only=on -c statement_timeout={stmt_ms}",
    ) as conn:
        with conn.cursor() as cur:
            if cfg.schemas:
                cur.execute(
                    """
                    SELECT table_schema, table_name, table_type
                    FROM information_schema.tables
                    WHERE table_schema = ANY(%s)
                      AND table_type IN ('BASE TABLE', 'VIEW')
                    ORDER BY table_schema, table_name
                    LIMIT %s
                    """,
                    (cfg.schemas, cfg.max_tables),
                )
            else:
                cur.execute(
                    """
                    SELECT table_schema, table_name, table_type
                    FROM information_schema.tables
                    WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
                      AND table_type IN ('BASE TABLE', 'VIEW')
                    ORDER BY table_schema, table_name
                    LIMIT %s
                    """,
                    (cfg.max_tables,),
                )
            tables = [(r[0], r[1], r[2]) for r in cur.fetchall()]

            for table_schema, table_name, table_type in tables:
                cur.execute(
                    """
                    SELECT column_name, data_type
                    FROM information_schema.columns
                    WHERE table_schema = %s AND table_name = %s
                    ORDER BY ordinal_position
                    LIMIT 100
                    """,
                    (table_schema, table_name),
                )
                cols = [f"{r[0]}:{r[1]}" for r in cur.fetchall()]

                cur.execute(
                    """
                    SELECT DISTINCT ccu.table_schema, ccu.table_name
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.constraint_column_usage ccu
                      ON tc.constraint_name = ccu.constraint_name
                     AND tc.constraint_schema = ccu.constraint_schema
                    WHERE tc.constraint_type = 'FOREIGN KEY'
                      AND tc.table_schema = %s
                      AND tc.table_name = %s
                    LIMIT 50
                    """,
                    (table_schema, table_name),
                )
                fk_targets = sorted({(r[0], r[1]) for r in cur.fetchall() if r[0] and r[1]})

                qualified = table_name if table_schema == "public" else f"{table_schema}.{table_name}"
                table_id = make_safe_entity_id("tbl", f"{cfg.name}:{table_schema}.{table_name}")
                node_uri = EX[table_id]
                graph.add((node_uri, RDF.type, EX.DatabaseTable))
                graph.add((node_uri, RDF.type, EX.Resource))
                graph.add((node_uri, RDFS.label, RDFLiteral(qualified[:200])))
                graph.add((node_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
                graph.add((node_uri, EX.sensitivity, RDFLiteral("internal")))
                graph.add((node_uri, EX.sourcePath, RDFLiteral(f"postgres:{table_schema}.{table_name}")))
                for col in cols[:50]:
                    graph.add((node_uri, EX.hasColumn, RDFLiteral(col[:120])))
                for target_schema, target_tbl in fk_targets:
                    target_id = make_safe_entity_id("tbl", f"{cfg.name}:{target_schema}.{target_tbl}")
                    graph.add((node_uri, EX.dependsOn, EX[target_id]))

                fk_labels = [
                    t if s == "public" else f"{s}.{t}" for s, t in fk_targets
                ]
                kind_label = "view" if table_type == "VIEW" else "table"
                content = (
                    f"{kind_label.title()} {qualified} (postgres). Columns: {', '.join(cols)}. "
                    f"Foreign keys: {', '.join(fk_labels) if fk_labels else 'none'}."
                )
                chunks.append(
                    IngestedChunk(
                        doc_id=f"{table_id}-schema"[:128],
                        title=f"{cfg.name}: table {qualified}"[:200],
                        content=content[:4000],
                        tenant_id=cfg.tenant_id,
                        allowed_roles=cfg.allowed_roles,
                        resource_id=table_id,
                        source_name=cfg.name,
                        source_type=cfg.type,
                        source_path=f"postgres:{table_schema}.{table_name}"[:500],
                    )
                )
    return chunks


def ingest_db_schema(
    cfg: DbSchemaSourceConfig,
    graph: Graph,
    settings: Settings,
    base_dir: Path,
) -> list[IngestedChunk]:
    """Read table metadata and foreign keys in strict read-only mode."""
    if cfg.engine == "sqlite":
        return _ingest_sqlite_schema(cfg, graph, settings, base_dir)
    return _ingest_postgres_schema(cfg, graph, settings)


def _extract_by_dot_path(payload: Any, items_path: str) -> list[dict[str, Any]]:
    current = payload
    if items_path:
        for segment in items_path.split("."):
            if isinstance(current, dict) and segment in current:
                current = current[segment]
            else:
                return []
    if isinstance(current, list):
        return [item if isinstance(item, dict) else {"value": item} for item in current]
    if isinstance(current, dict):
        return [current]
    return []


def ingest_http_api(
    cfg: HttpApiSourceConfig,
    graph: Graph,
    settings: Settings,
) -> list[IngestedChunk]:
    """Fetch JSON from an allowlisted local/internal HTTP API with strict byte/timeout bounds."""
    parsed = urlparse(cfg.url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in set(cfg.allowed_hosts):
        raise ValueError(
            f"Blocked HTTP API host {parsed.hostname!r}: must be http/https and in allowed_hosts"
        )

    headers: dict[str, str] = {}
    for header_name, env_var in cfg.headers_env.items():
        val = resolve_env_value(env_var, settings.project_root)
        if val:
            headers[header_name] = val

    with httpx.Client(timeout=settings.http_timeout_sec, verify=settings.get_ssl_context()) as client:
        resp = client.request(cfg.method, cfg.url, headers=headers, json=cfg.json_body)
        resp.raise_for_status()
        if len(resp.content) > cfg.max_bytes:
            raise ValueError(
                f"HTTP API response exceeded max_bytes ({len(resp.content)} > {cfg.max_bytes})"
            )
        payload = json.loads(resp.content.decode("utf-8"))

    raw_items = _extract_by_dot_path(payload, cfg.items_path)[: cfg.max_items]
    chunks: list[IngestedChunk] = []

    for idx, raw_item in enumerate(raw_items):
        safe_item = redact_record(raw_item)
        item_key = str(safe_item.get(cfg.id_field, idx))
        title = str(safe_item.get(cfg.title_field, item_key))
        item_id = make_safe_entity_id("api", f"{cfg.name}:{item_key}")
        node_uri = EX[item_id]

        graph.add((node_uri, RDF.type, EX.ApiItem))
        graph.add((node_uri, RDF.type, EX.Resource))
        graph.add((node_uri, RDFS.label, RDFLiteral(title[:200])))
        graph.add((node_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
        graph.add((node_uri, EX.sensitivity, RDFLiteral("internal")))
        graph.add((node_uri, EX.sourcePath, RDFLiteral(f"{cfg.url}#{item_key}"[:500])))

        fields_to_render = cfg.text_fields or list(safe_item.keys())
        parts = [
            f"{k}: {safe_item[k]}"
            for k in fields_to_render
            if k in safe_item and safe_item[k] is not None and str(safe_item[k]).strip() != ""
        ]
        content = f"[{cfg.name} #{item_key}] " + " | ".join(parts)
        chunks.append(
            IngestedChunk(
                doc_id=f"{item_id}-item"[:128],
                title=f"{cfg.name}: {title}"[:200],
                content=content[:4000],
                tenant_id=cfg.tenant_id,
                allowed_roles=cfg.allowed_roles,
                resource_id=item_id,
                source_name=cfg.name,
                source_type=cfg.type,
                source_path=f"{cfg.url}#{item_key}"[:500],
            )
        )
    return chunks
