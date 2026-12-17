from __future__ import annotations

import re
from pathlib import Path

from rdflib import Graph, Literal as RDFLiteral, RDF, RDFS

from agent_fullspec.ingest.models import DocSourceConfig, IngestedChunk
from agent_fullspec.ingest.safety import (
    EX,
    chunk_text,
    make_safe_entity_id,
    normalize_extensions,
    safe_iter_files,
)

_HEADING_RE = re.compile(r"(?=^#{1,3}\s+)", re.MULTILINE)


def _split_markdown_sections(text: str) -> list[str]:
    parts = [p.strip() for p in _HEADING_RE.split(text) if p.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def ingest_docs(cfg: DocSourceConfig, graph: Graph, base_dir: Path) -> list[IngestedChunk]:
    """Read Markdown/text files read-only and emit Document triples + RAG chunks."""
    root = Path(cfg.path)
    if not root.is_absolute():
        root = base_dir / root
    root_resolved = root.resolve(strict=True)

    files = safe_iter_files(
        root=root_resolved,
        extensions=normalize_extensions(cfg.extensions),
        max_files=cfg.max_files,
        max_file_bytes=cfg.max_file_bytes,
        extra_ignored_dirs=set(cfg.exclude_dirs),
    )

    chunks: list[IngestedChunk] = []
    for fpath in files:
        rel = str(fpath.relative_to(root_resolved)) if root_resolved.is_dir() else fpath.name
        text = fpath.read_text(encoding="utf-8", errors="replace")
        resource_id = make_safe_entity_id("doc", f"{cfg.name}:{rel}")
        node_uri = EX[resource_id]

        graph.add((node_uri, RDF.type, EX.Document))
        graph.add((node_uri, RDF.type, EX.Resource))
        graph.add((node_uri, RDFS.label, RDFLiteral(rel[:200])))
        graph.add((node_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
        graph.add((node_uri, EX.sensitivity, RDFLiteral("internal")))
        graph.add((node_uri, EX.sourcePath, RDFLiteral(rel[:500])))

        section_idx = 0
        for section in _split_markdown_sections(text):
            for piece in chunk_text(section):
                doc_id = f"{resource_id}-c{section_idx}"
                section_idx += 1
                chunks.append(
                    IngestedChunk(
                        doc_id=doc_id[:128],
                        title=f"{cfg.name}: {rel}"[:200],
                        content=piece[:4000],
                        tenant_id=cfg.tenant_id,
                        allowed_roles=cfg.allowed_roles,
                        resource_id=resource_id,
                        source_name=cfg.name,
                        source_type=cfg.type,
                        source_path=rel[:500],
                    )
                )
    return chunks
