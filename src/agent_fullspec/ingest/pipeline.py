from __future__ import annotations

from pathlib import Path

import yaml
from rdflib import Graph

from agent_fullspec.config import Settings
from agent_fullspec.ingest.docs import ingest_docs
from agent_fullspec.ingest.external import ingest_db_schema, ingest_http_api
from agent_fullspec.ingest.models import (
    DbSchemaSourceConfig,
    DocSourceConfig,
    HttpApiSourceConfig,
    IngestedChunk,
    IngestSummary,
    RepoSourceConfig,
    SourceIngestStats,
    SourcesManifest,
    TabularSourceConfig,
)
from agent_fullspec.ingest.repo import ingest_repo
from agent_fullspec.ingest.safety import EX
from agent_fullspec.ingest.tabular import ingest_tabular
from agent_fullspec.ontology import OxigraphClient
from agent_fullspec.rag import RagStore

_STARTER_MANIFEST = """# このフォルダ (local_workspace/) は .gitignore 対象です。
# 実務リポジトリは一切書き換えず、読み取り専用で RAG (Qdrant) とオントロジー (Oxigraph) に取り込みます。

sources:
  # 1. Markdown / テキスト（仕様書・手順書・議事録など）
  - name: local-notes
    type: docs
    path: local_workspace/docs
    tenant_id: tenant-a
    allowed_roles: [viewer, operator, admin]

  # 2. CSV / Excel (.xlsx) / JSON（台帳・マスタ等）
  # - name: master-sheet
  #   type: tabular
  #   path: local_workspace/data
  #   id_column: id
  #   label_column: name
  #   depends_on_column: depends_on
  #   tenant_id: tenant-a
  #   allowed_roles: [operator, admin]

  # 3. 入れ子にした実務Gitリポジトリ（読み取り専用・.env等は自動除外）
  # - name: work-app
  #   type: repo
  #   path: ../your-company-repo
  #   tenant_id: tenant-a
  #   allowed_roles: [operator, admin]

  # 4. ローカルDBスキーマ（SQLite / PostgreSQL 読み取り専用）
  # - name: work-db
  #   type: db_schema
  #   engine: sqlite
  #   dsn_or_path: ../your-app/local.db
  #   tenant_id: tenant-a
  #   allowed_roles: [operator, admin]

  # 5. ローカル稼働中の業務ツールAPI（JSON REST API）
  # - name: local-app-api
  #   type: http_api
  #   url: http://127.0.0.1:8080/api/items
  #   method: GET
  #   allowed_hosts: [127.0.0.1, localhost]
  #   items_path: items
  #   id_field: id
  #   title_field: title
  #   tenant_id: tenant-a
  #   allowed_roles: [operator, admin]

extra_ontology_files:
  - local_workspace/ontology/custom_schema.ttl
"""

_STARTER_NOTE = """# Local Workspace Notes

ここに実務の Markdown / テキストを置くと、`uv run agent ingest` で Qdrant と Oxigraph に取り込まれます。
このディレクトリは `.gitignore` により GitHub に送信されません。
"""

_STARTER_ONTOLOGY = """@prefix ex:   <http://example.org/agent#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

# 実務固有のクラス・関係をここに追加できます（.gitignore 対象）
"""


def scaffold_local_workspace(settings: Settings) -> Path:
    """Create local_workspace/ skeleton directories and starter config without overwriting user edits."""
    ws = settings.project_root / "local_workspace"
    for sub in ("docs", "data", "ontology", "generated"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    manifest_path = ws / "sources.yaml"
    if not manifest_path.exists():
        manifest_path.write_text(_STARTER_MANIFEST, encoding="utf-8")

    note_path = ws / "docs" / "README_LOCAL.md"
    if not note_path.exists():
        note_path.write_text(_STARTER_NOTE, encoding="utf-8")

    onto_path = ws / "ontology" / "custom_schema.ttl"
    if not onto_path.exists():
        onto_path.write_text(_STARTER_ONTOLOGY, encoding="utf-8")

    return manifest_path


def load_manifest(manifest_path: Path) -> SourcesManifest:
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if raw is None:
        return SourcesManifest()
    return SourcesManifest.model_validate(raw)


def ingest_all(
    manifest: SourcesManifest,
    settings: Settings,
    push_to_stores: bool = True,
    clean_qdrant: bool = True,
    output_ttl_path: Path | None = None,
    base_dir: Path | None = None,
) -> IngestSummary:
    """Run all configured read-only ingesters and optionally push graph+chunks to Oxigraph & Qdrant."""
    resolve_base = base_dir or settings.project_root
    graph = Graph()
    graph.bind("ex", EX)

    all_chunks: list[IngestedChunk] = []
    stats: list[SourceIngestStats] = []

    for src in manifest.sources:
        before_triples = len(graph)
        if isinstance(src, DocSourceConfig):
            chunks = ingest_docs(src, graph, resolve_base)
        elif isinstance(src, TabularSourceConfig):
            chunks = ingest_tabular(src, graph, resolve_base)
        elif isinstance(src, RepoSourceConfig):
            chunks = ingest_repo(src, graph, resolve_base)
        elif isinstance(src, DbSchemaSourceConfig):
            chunks = ingest_db_schema(src, graph, settings, resolve_base)
        elif isinstance(src, HttpApiSourceConfig):
            chunks = ingest_http_api(src, graph, settings)
        else:  # pragma: no cover - discriminated union covers all types
            raise ValueError(f"Unsupported source config: {src}")

        after_triples = len(graph)
        all_chunks.extend(chunks)
        stats.append(
            SourceIngestStats(
                name=src.name,
                type=src.type,
                chunks=len(chunks),
                triples_added=after_triples - before_triples,
            )
        )

    ttl_out = output_ttl_path or (settings.project_root / "local_workspace" / "generated" / "ingested_graph.ttl")
    ttl_out.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(destination=str(ttl_out), format="turtle")

    if push_to_stores:
        ttl_files: list[Path] = [
            settings.project_root / "ontology" / "schema.ttl",
            settings.project_root / "ontology" / "seed_data.ttl",
        ]
        for rel_onto in manifest.extra_ontology_files:
            p = Path(rel_onto)
            full_p = p if p.is_absolute() else (resolve_base / p)
            if full_p.exists():
                ttl_files.append(full_p)
        ttl_files.append(ttl_out)

        OxigraphClient(settings).seed_files(ttl_files)
        rag = RagStore(settings)
        if clean_qdrant:
            rag.reset_collection()
        rag.upsert_chunks(all_chunks)

    return IngestSummary(
        total_chunks=len(all_chunks),
        total_triples=len(graph),
        output_ttl_path=str(ttl_out),
        pushed_to_stores=push_to_stores,
        sources=stats,
    )
