"""Strictly read-only multi-source ingestion into Oxigraph (RDF) and Qdrant (RAG)."""

from agent_fullspec.ingest.models import (
    DbSchemaSourceConfig,
    DocSourceConfig,
    HttpApiSourceConfig,
    IngestedChunk,
    IngestSummary,
    RepoSourceConfig,
    SourcesManifest,
    TabularSourceConfig,
)
from agent_fullspec.ingest.pipeline import ingest_all, load_manifest, scaffold_local_workspace

__all__ = [
    "DbSchemaSourceConfig",
    "DocSourceConfig",
    "HttpApiSourceConfig",
    "IngestSummary",
    "IngestedChunk",
    "RepoSourceConfig",
    "SourcesManifest",
    "TabularSourceConfig",
    "ingest_all",
    "load_manifest",
    "scaffold_local_workspace",
]
