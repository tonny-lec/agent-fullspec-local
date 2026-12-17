from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from rdflib import Graph, Literal as RDFLiteral, RDF, RDFS

from agent_fullspec.ingest.models import IngestedChunk, TabularSourceConfig
from agent_fullspec.ingest.safety import (
    EX,
    is_secret_or_ignored_path,
    make_safe_entity_id,
    redact_record,
    safe_iter_files,
)


def _read_csv_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))
            if len(rows) >= max_rows:
                break
    return rows


def _read_json_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    rows.append(obj)
                else:
                    rows.append({"value": obj})
                if len(rows) >= max_rows:
                    break
        return rows

    loaded = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(loaded, list):
        return [r if isinstance(r, dict) else {"value": r} for r in loaded[:max_rows]]
    if isinstance(loaded, dict):
        return [loaded]
    return [{"value": loaded}]


def _read_xlsx_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    wb = load_workbook(filename=str(path), read_only=True, data_only=True)
    rows: list[dict[str, Any]] = []
    try:
        for sheet in wb.worksheets:
            it = sheet.iter_rows(values_only=True)
            header_row = next(it, None)
            if header_row is None:
                continue
            headers = [
                str(col).strip() if col is not None and str(col).strip() else f"col_{idx}"
                for idx, col in enumerate(header_row)
            ]
            for raw_row in it:
                if all(cell is None for cell in raw_row):
                    continue
                record: dict[str, Any] = {"_sheet": sheet.title}
                for idx, col_name in enumerate(headers):
                    record[col_name] = raw_row[idx] if idx < len(raw_row) else None
                rows.append(record)
                if len(rows) >= max_rows:
                    return rows
    finally:
        wb.close()
    return rows


def _load_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _read_csv_rows(path, max_rows)
    if suffix in (".json", ".jsonl"):
        return _read_json_rows(path, max_rows)
    if suffix == ".xlsx":
        return _read_xlsx_rows(path, max_rows)
    return []


def ingest_tabular(cfg: TabularSourceConfig, graph: Graph, base_dir: Path) -> list[IngestedChunk]:
    """Read CSV/JSON/JSONL/XLSX read-only, redact secrets, and emit TabularRecord triples."""
    root = Path(cfg.path)
    if not root.is_absolute():
        root = base_dir / root
    root_resolved = root.resolve(strict=True)

    files = safe_iter_files(
        root=root_resolved,
        extensions={".csv", ".json", ".jsonl", ".xlsx"},
        max_files=100,
        max_file_bytes=cfg.max_file_bytes,
    )

    chunks: list[IngestedChunk] = []
    for fpath in files:
        if is_secret_or_ignored_path(fpath):
            continue
        rel = str(fpath.relative_to(root_resolved)) if root_resolved.is_dir() else fpath.name
        raw_rows = _load_rows(fpath, cfg.max_rows)
        key_to_uri: dict[str, str] = {}
        prepared: list[tuple[str, str, dict[str, Any]]] = []

        for idx, raw_row in enumerate(raw_rows):
            safe_row = redact_record(raw_row)
            raw_id = (
                str(safe_row.get(cfg.id_column, "")).strip()
                if cfg.id_column and safe_row.get(cfg.id_column) is not None
                else f"{rel}:{idx}"
            )
            if not raw_id:
                raw_id = f"{rel}:{idx}"
            entity_id = make_safe_entity_id("rec", f"{cfg.name}:{raw_id}")
            key_to_uri[raw_id] = entity_id
            prepared.append((entity_id, raw_id, safe_row))

        for entity_id, raw_id, safe_row in prepared:
            node_uri = EX[entity_id]
            label = (
                str(safe_row.get(cfg.label_column, raw_id))
                if cfg.label_column and safe_row.get(cfg.label_column) is not None
                else raw_id
            )
            graph.add((node_uri, RDF.type, EX.TabularRecord))
            graph.add((node_uri, RDF.type, EX.Resource))
            graph.add((node_uri, RDFS.label, RDFLiteral(label[:200])))
            graph.add((node_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
            graph.add((node_uri, EX.sensitivity, RDFLiteral(cfg.sensitivity)))
            graph.add((node_uri, EX.sourcePath, RDFLiteral(rel[:500])))

            if cfg.depends_on_column and safe_row.get(cfg.depends_on_column):
                dep_raw = str(safe_row[cfg.depends_on_column]).strip()
                for part in [p.strip() for p in dep_raw.split(",") if p.strip()]:
                    target_id = key_to_uri.get(part) or make_safe_entity_id("rec", f"{cfg.name}:{part}")
                    graph.add((node_uri, EX.dependsOn, EX[target_id]))

            summary_pairs = [
                f"{k}: {v}"
                for k, v in safe_row.items()
                if v is not None and str(v).strip() != ""
            ]
            content = f"[{rel}] " + " | ".join(summary_pairs)
            chunks.append(
                IngestedChunk(
                    doc_id=f"{entity_id}-row"[:128],
                    title=f"{cfg.name}: {label}"[:200],
                    content=content[:4000],
                    tenant_id=cfg.tenant_id,
                    allowed_roles=cfg.allowed_roles,
                    resource_id=entity_id,
                    source_name=cfg.name,
                    source_type=cfg.type,
                    source_path=rel[:500],
                )
            )
    return chunks
