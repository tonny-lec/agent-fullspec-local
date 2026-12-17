from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import psycopg
import pytest
from openpyxl import Workbook
from rdflib import Graph, RDF

from agent_fullspec.config import Settings, get_settings
from agent_fullspec.ingest.external import ingest_db_schema, ingest_http_api, resolve_env_value
from agent_fullspec.ingest.models import (
    DbSchemaSourceConfig,
    DocSourceConfig,
    HttpApiSourceConfig,
    RepoSourceConfig,
    SourcesManifest,
    TabularSourceConfig,
)
from agent_fullspec.ingest.pipeline import ingest_all
from agent_fullspec.ingest.safety import EX, make_safe_entity_id
from agent_fullspec.memory import MemoryLedger
from agent_fullspec.ontology import OxigraphClient
from agent_fullspec.rag import RagStore


def _build_sample_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    harness_dir = tmp_path / "harness"
    repo_dir = harness_dir / "company-repo"
    docs_dir = harness_dir / "docs"
    data_dir = harness_dir / "data"
    outside_file = tmp_path / "outside_secret.md"
    outside_file.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    repo_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    # Create nested git repo
    subprocess.run(["git", "-C", str(repo_dir), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "dev@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Dev"], check=True)

    (repo_dir / "helper.py").write_text("def run():\n    return 'ok'\n", encoding="utf-8")
    (repo_dir / "app.py").write_text("import helper\n\ndef main():\n    return helper.run()\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "helper.py", "app.py"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True)

    # Untracked .env inside repo must never be ingested
    (repo_dir / ".env").write_text("SECRET_TOKEN=leaked_value\n", encoding="utf-8")

    # Docs + escaping symlink
    (docs_dir / "guide.md").write_text("# Setup\nRun worker cleanly.\n\n## Ops\nCheck queue.\n", encoding="utf-8")
    (docs_dir / "escape.md").symlink_to(outside_file)

    # Tabular: CSV, JSON, XLSX
    (data_dir / "master.csv").write_text(
        "id,name,depends_on,password\nsvc-a,Service A,svc-b,hunter2\nsvc-b,Service B,,supersecret\n",
        encoding="utf-8",
    )
    (data_dir / "items.json").write_text(
        json.dumps([{"id": "itm-1", "name": "Item One", "api_token": "tok-123"}]),
        encoding="utf-8",
    )
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["id", "name", "secret_key"])
    ws.append(["xl-1", "Excel Row", "xlsx-secret"])
    wb.save(data_dir / "catalog.xlsx")
    wb.close()

    return harness_dir, repo_dir, docs_dir


def test_nested_repo_readonly_secrets_and_symlink_escape(tmp_path: Path) -> None:
    harness_dir, repo_dir, docs_dir = _build_sample_workspace(tmp_path)
    data_dir = harness_dir / "data"
    out_ttl = tmp_path / "out" / "ingested.ttl"

    before_status = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    manifest = SourcesManifest(
        sources=[
            RepoSourceConfig(
                name="nested-repo",
                type="repo",
                path=str(repo_dir),
                tenant_id="tenant-a",
                allowed_roles=["operator", "admin"],
            ),
            DocSourceConfig(
                name="work-docs",
                type="docs",
                path=str(docs_dir),
                tenant_id="tenant-a",
                allowed_roles=["viewer", "operator"],
            ),
            TabularSourceConfig(
                name="work-tabular",
                type="tabular",
                path=str(data_dir),
                id_column="id",
                label_column="name",
                depends_on_column="depends_on",
                tenant_id="tenant-a",
                allowed_roles=["operator"],
            ),
        ]
    )

    settings = get_settings()
    summary = ingest_all(manifest, settings, push_to_stores=False, output_ttl_path=out_ttl)
    assert summary.total_chunks > 0
    assert out_ttl.exists()

    # Nested repo must remain 100% untouched
    after_status = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert after_status == before_status

    ttl_text = out_ttl.read_text(encoding="utf-8")
    assert "leaked_value" not in ttl_text
    assert "TOP_SECRET_OUTSIDE" not in ttl_text
    assert "hunter2" not in ttl_text

    g = Graph().parse(str(out_ttl), format="turtle")
    app_id = make_safe_entity_id("mod", "nested-repo:app.py")
    helper_id = make_safe_entity_id("mod", "nested-repo:helper.py")
    assert (EX[app_id], RDF.type, EX.CodeModule) in g
    assert (EX[app_id], EX.dependsOn, EX[helper_id]) in g

    svc_a_id = make_safe_entity_id("rec", "work-tabular:svc-a")
    svc_b_id = make_safe_entity_id("rec", "work-tabular:svc-b")
    assert (EX[svc_a_id], EX.dependsOn, EX[svc_b_id]) in g


def test_sqlite_readonly_schema_and_fk_graph(tmp_path: Path) -> None:
    db_path = tmp_path / "app.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT)")
    conn.execute(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id))"
    )
    conn.commit()
    conn.close()

    g = Graph()
    cfg = DbSchemaSourceConfig(
        name="local-sqlite",
        type="db_schema",
        engine="sqlite",
        dsn_or_path=str(db_path),
        tenant_id="tenant-a",
        allowed_roles=["operator"],
    )
    chunks = ingest_db_schema(cfg, g, get_settings(), tmp_path)
    assert len(chunks) == 2

    orders_id = make_safe_entity_id("tbl", "local-sqlite:orders")
    users_id = make_safe_entity_id("tbl", "local-sqlite:users")
    assert (EX[orders_id], RDF.type, EX.DatabaseTable) in g
    assert (EX[orders_id], EX.dependsOn, EX[users_id]) in g


def test_http_api_ingest_redaction_and_ssrf_block() -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.dumps(
                {
                    "Response": {
                        "Data": [
                            {
                                "Id": "item-1",
                                "Title": "Ticket A",
                                "Body": "Check worker",
                                "ApiSecret": "topsecret_value",
                            }
                        ]
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        g = Graph()
        cfg = HttpApiSourceConfig(
            name="local-api",
            type="http_api",
            url=f"http://127.0.0.1:{port}/api/items",
            method="POST",
            items_path="Response.Data",
            id_field="Id",
            title_field="Title",
            tenant_id="tenant-a",
            allowed_roles=["operator"],
        )
        chunks = ingest_http_api(cfg, g, get_settings())
        assert len(chunks) == 1
        assert "Ticket A" in chunks[0].content
        assert "topsecret_value" not in chunks[0].content
        assert "[REDACTED]" in chunks[0].content
    finally:
        server.shutdown()
        server.server_close()

    # SSRF non-allowlisted host must fail closed
    bad_cfg = HttpApiSourceConfig(
        name="bad-ssrf",
        type="http_api",
        url="http://169.254.169.254/latest/meta-data",
        tenant_id="tenant-a",
    )
    with pytest.raises(ValueError, match="allowed_hosts"):
        ingest_http_api(bad_cfg, Graph(), get_settings())


def test_live_ingest_into_oxigraph_and_qdrant(tmp_path: Path) -> None:
    settings = get_settings()
    if not OxigraphClient(settings).health_check() or not RagStore(settings).health_check():
        pytest.skip("Live Docker stack is not running; start with `docker compose up -d`")

    _, repo_dir, docs_dir = _build_sample_workspace(tmp_path)
    out_ttl = tmp_path / "live_ingested.ttl"
    manifest = SourcesManifest(
        sources=[
            RepoSourceConfig(
                name="live-repo",
                type="repo",
                path=str(repo_dir),
                tenant_id="tenant-a",
                allowed_roles=["operator"],
            ),
            DocSourceConfig(
                name="live-docs",
                type="docs",
                path=str(docs_dir),
                tenant_id="tenant-a",
                allowed_roles=["viewer", "operator"],
            ),
        ]
    )

    summary = ingest_all(manifest, settings, push_to_stores=True, output_ttl_path=out_ttl)
    assert summary.pushed_to_stores is True
    assert summary.total_chunks >= 3

    app_id = make_safe_entity_id("mod", "live-repo:app.py")
    helper_id = make_safe_entity_id("mod", "live-repo:helper.py")
    deps = OxigraphClient(settings).get_dependencies(app_id)
    assert helper_id in deps

    rag = RagStore(settings)
    viewer_hits = rag.search("helper.run", tenant_id="tenant-a", actor_role="viewer")
    assert all("live-repo" not in h.title for h in viewer_hits)

    op_hits = rag.search("helper.run", tenant_id="tenant-a", actor_role="operator")
    assert any("live-repo: app.py" in h.title for h in op_hits)


def test_docs_exclude_dirs_skips_nested_repo(tmp_path: Path) -> None:
    harness_dir = tmp_path / "harness"
    nested_dir = harness_dir / "nested"
    nested_dir.mkdir(parents=True)
    (harness_dir / "note.md").write_text("# Outer Note\nImportant harness note.\n", encoding="utf-8")
    (nested_dir / "secret_repo_doc.md").write_text("# Inner Repo\nShould be skipped.\n", encoding="utf-8")

    out_ttl = tmp_path / "exclude.ttl"
    manifest = SourcesManifest(
        sources=[
            DocSourceConfig(
                name="outer-docs",
                type="docs",
                path=str(harness_dir),
                tenant_id="tenant-a",
                allowed_roles=["viewer", "operator"],
                exclude_dirs=["nested"],
            )
        ]
    )
    summary = ingest_all(manifest, get_settings(), push_to_stores=False, output_ttl_path=out_ttl)
    assert summary.total_chunks == 1
    ttl_text = out_ttl.read_text(encoding="utf-8")
    assert "note.md" in ttl_text
    assert "secret_repo_doc.md" not in ttl_text


def test_mjs_relative_imports_and_sql_ddl_extraction(tmp_path: Path) -> None:
    repo_dir = tmp_path / "esm-repo"
    (repo_dir / "sql").mkdir(parents=True)
    (repo_dir / "src" / "handlers").mkdir(parents=True)
    (repo_dir / "src" / "services").mkdir(parents=True)

    (repo_dir / "sql" / "schema.sql").write_text(
        """
        CREATE TABLE public.master_metrics (
            id INT PRIMARY KEY
        );
        CREATE TABLE public.quality_reports (
            id INT PRIMARY KEY,
            metric_id INT REFERENCES public.master_metrics(id)
        );
        CREATE OR REPLACE VIEW public.v_quality_summary AS
        SELECT * FROM public.quality_reports JOIN public.master_metrics ON 1=1;
        """,
        encoding="utf-8",
    )
    (repo_dir / "src" / "index.mjs").write_text(
        "import { handle } from './handlers/report.mjs';\nexport const run = () => handle();\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "handlers" / "report.mjs").write_text(
        "import { loadQuality } from '../services/db.mjs';\nexport const handle = () => loadQuality();\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "services" / "db.mjs").write_text(
        "export const loadQuality = () => 'SELECT * FROM quality_reports';\n",
        encoding="utf-8",
    )

    out_ttl = tmp_path / "esm_sql.ttl"
    manifest = SourcesManifest(
        sources=[
            RepoSourceConfig(
                name="esm-app",
                type="repo",
                path=str(repo_dir),
                tenant_id="tenant-a",
                allowed_roles=["operator"],
            )
        ]
    )
    ingest_all(manifest, get_settings(), push_to_stores=False, output_ttl_path=out_ttl)
    g = Graph().parse(str(out_ttl), format="turtle")

    idx_id = make_safe_entity_id("mod", "esm-app:src/index.mjs")
    rpt_id = make_safe_entity_id("mod", "esm-app:src/handlers/report.mjs")
    db_id = make_safe_entity_id("mod", "esm-app:src/services/db.mjs")
    assert (EX[idx_id], EX.dependsOn, EX[rpt_id]) in g
    assert (EX[rpt_id], EX.dependsOn, EX[db_id]) in g

    metrics_tbl = make_safe_entity_id("tbl", "esm-app:master_metrics")
    reports_tbl = make_safe_entity_id("tbl", "esm-app:quality_reports")
    summary_view = make_safe_entity_id("tbl", "esm-app:v_quality_summary")
    assert (EX[metrics_tbl], RDF.type, EX.DatabaseTable) in g
    assert (EX[reports_tbl], RDF.type, EX.DatabaseTable) in g
    assert (EX[summary_view], RDF.type, EX.DatabaseTable) in g
    assert (EX[reports_tbl], EX.dependsOn, EX[metrics_tbl]) in g
    assert (EX[summary_view], EX.dependsOn, EX[reports_tbl]) in g
    assert (EX[db_id], EX.dependsOn, EX[reports_tbl]) in g


def test_live_ingest_clean_rebuild_purges_excluded_and_sparql_escaping(tmp_path: Path) -> None:
    settings = get_settings()
    if not OxigraphClient(settings).health_check() or not RagStore(settings).health_check():
        pytest.skip("Live Docker stack is not running; start with `docker compose up -d`")

    docs_root = tmp_path / "docs"
    bk_dir = docs_root / "bk"
    bk_dir.mkdir(parents=True)
    (docs_root / "active.md").write_text("# Active\nactive_marker current spec\n", encoding="utf-8")
    (bk_dir / "legacy.md").write_text("# Legacy\nlegacy_marker old backup spec\n", encoding="utf-8")

    # 1. Initial ingest includes bk/legacy.md
    m1 = SourcesManifest(
        sources=[
            DocSourceConfig(
                name="clean-docs",
                type="docs",
                path=str(docs_root),
                tenant_id="tenant-a",
                allowed_roles=["operator"],
            )
        ]
    )
    ingest_all(m1, settings, push_to_stores=True, output_ttl_path=tmp_path / "m1.ttl")
    rag = RagStore(settings)
    assert any("legacy_marker" in h.content for h in rag.search("legacy_marker", "tenant-a", "operator"))

    # 2. Re-ingest with exclude_dirs=["bk"] and clean_qdrant=True purges legacy_marker
    m2 = SourcesManifest(
        sources=[
            DocSourceConfig(
                name="clean-docs",
                type="docs",
                path=str(docs_root),
                tenant_id="tenant-a",
                allowed_roles=["operator"],
                exclude_dirs=["bk"],
            )
        ]
    )
    ingest_all(m2, settings, push_to_stores=True, output_ttl_path=tmp_path / "m2.ttl")
    assert not any("legacy_marker" in h.content for h in rag.search("legacy_marker", "tenant-a", "operator"))
    assert any("active_marker" in h.content for h in rag.search("active_marker", "tenant-a", "operator"))

    # 3. SPARQL literal escaping must safely handle quotes/backslashes without query failure
    escaped_res = OxigraphClient(settings).search_entities(
        keyword='bad"\\quote',
        tenant_id="tenant-a",
    )
    assert escaped_res == []


def test_resolve_secret_from_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_DB_DSN", raising=False)
    monkeypatch.delenv("TEST_API_TOKEN", raising=False)
    (tmp_path / ".env").write_text(
        "TEST_DB_DSN=sqlite:///unused\nTEST_API_TOKEN=tok-from-dotenv\n",
        encoding="utf-8",
    )

    assert resolve_env_value("TEST_DB_DSN", tmp_path) == "sqlite:///unused"
    assert resolve_env_value("TEST_API_TOKEN", tmp_path) == "tok-from-dotenv"

    monkeypatch.setenv("TEST_API_TOKEN", "tok-from-os-env")
    assert resolve_env_value("TEST_API_TOKEN", tmp_path) == "tok-from-os-env"


def test_live_postgres_db_schema_multi_schema_and_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    ledger = MemoryLedger(settings)
    if not ledger.health_check():
        pytest.skip("Live Docker Postgres is not running; start with `docker compose up -d`")

    ledger.ensure_schema()
    monkeypatch.delenv("WORK_PG_DSN", raising=False)
    (tmp_path / ".env").write_text(
        f"WORK_PG_DSN={settings.postgres_dsn}\n",
        encoding="utf-8",
    )
    local_settings = Settings(project_root=tmp_path)

    with psycopg.connect(settings.postgres_dsn, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS test_bi")
            cur.execute("CREATE TABLE IF NOT EXISTS test_bi.dim_items (id INT PRIMARY KEY)")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS test_bi.fact_orders "
                "(id INT PRIMARY KEY, item_id INT REFERENCES test_bi.dim_items(id))"
            )
            cur.execute("CREATE OR REPLACE VIEW test_bi.v_orders AS SELECT id FROM test_bi.fact_orders")
        conn.commit()

    try:
        g = Graph()
        cfg = DbSchemaSourceConfig(
            name="live-pg",
            type="db_schema",
            engine="postgres",
            dsn_env="WORK_PG_DSN",
            tenant_id="tenant-a",
            allowed_roles=["operator"],
        )
        chunks = ingest_db_schema(cfg, g, local_settings, tmp_path)
        titles = {c.title for c in chunks}
        assert "live-pg: table audit_log" in titles
        assert "live-pg: table test_bi.dim_items" in titles
        assert "live-pg: table test_bi.fact_orders" in titles
        assert "live-pg: table test_bi.v_orders" in titles

        fact_id = make_safe_entity_id("tbl", "live-pg:test_bi.fact_orders")
        dim_id = make_safe_entity_id("tbl", "live-pg:test_bi.dim_items")
        view_id = make_safe_entity_id("tbl", "live-pg:test_bi.v_orders")
        assert (EX[fact_id], RDF.type, EX.DatabaseTable) in g
        assert (EX[view_id], RDF.type, EX.DatabaseTable) in g
        assert (EX[fact_id], EX.dependsOn, EX[dim_id]) in g
    finally:
        with psycopg.connect(settings.postgres_dsn, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute("DROP SCHEMA IF EXISTS test_bi CASCADE")
            conn.commit()
