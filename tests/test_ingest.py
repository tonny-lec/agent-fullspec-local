from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from openpyxl import Workbook
from rdflib import Graph, RDF

from agent_fullspec.config import get_settings
from agent_fullspec.ingest.external import ingest_db_schema, ingest_http_api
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
