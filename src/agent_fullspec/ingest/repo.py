from __future__ import annotations

import posixpath
import re
import subprocess
from pathlib import Path

from rdflib import Graph, Literal as RDFLiteral, RDF, RDFS

from agent_fullspec.ingest.models import IngestedChunk, RepoSourceConfig
from agent_fullspec.ingest.safety import (
    EX,
    chunk_text,
    is_secret_or_ignored_path,
    is_within_root,
    make_safe_entity_id,
    normalize_extensions,
    safe_iter_files,
)

_PY_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))",
    re.MULTILINE,
)
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+.*?\s+from\s+|export\s+.*?\s+from\s+|import\s+|import\(\s*|require\(\s*)['"]([^'"]+)['"]""",
    re.MULTILINE,
)
_CS_USING_RE = re.compile(r"^\s*using\s+([A-Za-z0-9_.]+)\s*;", re.MULTILINE)

_SQL_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_SQL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_SQL_CREATE_TABLE_RE = re.compile(
    r"\bCREATE\s+(?:(?:TEMP|TEMPORARY|UNLOGGED)\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"([A-Za-z_\"`\[\]0-9$.]+)",
    re.IGNORECASE,
)
_SQL_CREATE_VIEW_RE = re.compile(
    r"\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:MATERIALIZED\s+)?VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"([A-Za-z_\"`\[\]0-9$.]+)",
    re.IGNORECASE,
)
_SQL_REF_RE = re.compile(
    r"\bREFERENCES\s+([A-Za-z_\"`\[\]0-9$.]+)",
    re.IGNORECASE,
)
_SQL_FROM_JOIN_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+([A-Za-z_\"`\[\]0-9$.]+)",
    re.IGNORECASE,
)

_JS_EXTENSIONS = frozenset({".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"})
_CODE_EXTENSIONS = _JS_EXTENSIONS | frozenset({".py", ".cs", ".go", ".rs"})

_EXT_LANG = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".sql": "sql",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
}


def _git_ls_files_readonly(
    root_resolved: Path,
    extensions: set[str],
    max_files: int,
    max_file_bytes: int,
) -> list[Path] | None:
    if not (root_resolved / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(root_resolved), "ls-files"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
        shell=False,
    )
    if proc.returncode != 0:
        return None

    files: list[Path] = []
    for rel_line in sorted(proc.stdout.splitlines()):
        rel_clean = rel_line.strip()
        if not rel_clean:
            continue
        candidate = root_resolved / rel_clean
        if is_secret_or_ignored_path(candidate):
            continue
        if not is_within_root(candidate, root_resolved):
            continue
        if extensions and candidate.suffix.lower() not in extensions:
            continue
        try:
            stat = candidate.stat()
        except OSError:
            continue
        if not candidate.is_file() or stat.st_size == 0 or stat.st_size > max_file_bytes:
            continue
        files.append(candidate)
        if len(files) >= max_files:
            break
    return files


def _clean_sql_ident(raw: str) -> str:
    stripped = raw.strip().strip('"`[]')
    if "." in stripped:
        stripped = stripped.split(".")[-1]
    return stripped.strip('"`[]').lower()


def _strip_sql_comments(sql_text: str) -> str:
    no_block = _SQL_BLOCK_COMMENT_RE.sub(" ", sql_text)
    return _SQL_LINE_COMMENT_RE.sub(" ", no_block)


def _ensure_table_node(
    graph: Graph,
    repo_name: str,
    tenant_id: str,
    table_name: str,
    source_rel: str,
    table_map: dict[str, str],
) -> str:
    tbl_id = table_map.get(table_name)
    if tbl_id is None:
        tbl_id = make_safe_entity_id("tbl", f"{repo_name}:{table_name}")
        table_map[table_name] = tbl_id
        tbl_uri = EX[tbl_id]
        graph.add((tbl_uri, RDF.type, EX.DatabaseTable))
        graph.add((tbl_uri, RDF.type, EX.Resource))
        graph.add((tbl_uri, RDFS.label, RDFLiteral(table_name[:200])))
        graph.add((tbl_uri, EX.tenantId, RDFLiteral(tenant_id)))
        graph.add((tbl_uri, EX.sensitivity, RDFLiteral("internal")))
        graph.add((tbl_uri, EX.sourcePath, RDFLiteral(source_rel[:500])))
    return tbl_id


def _extract_sql_relations(
    sql_text: str,
    repo_name: str,
    tenant_id: str,
    source_rel: str,
    mod_id: str,
    graph: Graph,
    table_map: dict[str, str],
) -> None:
    cleaned = _strip_sql_comments(sql_text)
    statements = [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]

    for stmt in statements:
        tbl_match = _SQL_CREATE_TABLE_RE.search(stmt)
        if tbl_match:
            tbl_name = _clean_sql_ident(tbl_match.group(1))
            if tbl_name:
                tbl_id = _ensure_table_node(graph, repo_name, tenant_id, tbl_name, source_rel, table_map)
                graph.add((EX[mod_id], EX.dependsOn, EX[tbl_id]))
                for ref_raw in _SQL_REF_RE.findall(stmt):
                    ref_name = _clean_sql_ident(ref_raw)
                    if ref_name and ref_name != tbl_name:
                        ref_id = _ensure_table_node(
                            graph, repo_name, tenant_id, ref_name, source_rel, table_map
                        )
                        graph.add((EX[tbl_id], EX.dependsOn, EX[ref_id]))
            continue

        view_match = _SQL_CREATE_VIEW_RE.search(stmt)
        if view_match:
            view_name = _clean_sql_ident(view_match.group(1))
            if view_name:
                view_id = _ensure_table_node(graph, repo_name, tenant_id, view_name, source_rel, table_map)
                graph.add((EX[mod_id], EX.dependsOn, EX[view_id]))
                for dep_raw in _SQL_FROM_JOIN_RE.findall(stmt):
                    dep_name = _clean_sql_ident(dep_raw)
                    if dep_name and dep_name != view_name:
                        dep_id = _ensure_table_node(
                            graph, repo_name, tenant_id, dep_name, source_rel, table_map
                        )
                        graph.add((EX[view_id], EX.dependsOn, EX[dep_id]))


def _resolve_import_targets(
    rel: str,
    suffix: str,
    text: str,
    path_to_id: dict[str, str],
    stem_to_id: dict[str, str],
    basename_to_ids: dict[str, list[str]],
) -> list[str]:
    targets: list[str] = []
    parent = posixpath.dirname(rel)

    if suffix == ".py":
        for from_mod, imp_mod in _PY_IMPORT_RE.findall(text):
            mod = (from_mod or imp_mod).lstrip(".")
            if not mod:
                continue
            as_path = mod.replace(".", "/")
            hit = stem_to_id.get(as_path) or path_to_id.get(f"{as_path}.py")
            if hit:
                targets.append(hit)
                continue
            short = mod.split(".")[-1]
            cands = basename_to_ids.get(short, [])
            if len(cands) == 1:
                targets.append(cands[0])
        return targets

    if suffix in _JS_EXTENSIONS:
        for raw in _JS_IMPORT_RE.findall(text):
            spec = raw.strip()
            if not spec:
                continue
            if spec.startswith("."):
                joined = posixpath.normpath(posixpath.join(parent, spec)) if parent else posixpath.normpath(spec)
                joined = joined.lstrip("./")
                no_ext = joined.rsplit(".", 1)[0] if "." in posixpath.basename(joined) else joined
                hit = (
                    path_to_id.get(joined)
                    or stem_to_id.get(no_ext)
                    or stem_to_id.get(f"{no_ext}/index")
                )
                if hit:
                    targets.append(hit)
                    continue
            stem_name = Path(spec).stem
            cands = basename_to_ids.get(stem_name, [])
            if len(cands) == 1:
                targets.append(cands[0])
        return targets

    if suffix == ".cs":
        for ns in _CS_USING_RE.findall(text):
            as_path = ns.replace(".", "/")
            hit = stem_to_id.get(as_path)
            if hit:
                targets.append(hit)
                continue
            short = ns.split(".")[-1]
            cands = basename_to_ids.get(short, [])
            if len(cands) == 1:
                targets.append(cands[0])
    return targets


def ingest_repo(cfg: RepoSourceConfig, graph: Graph, base_dir: Path) -> list[IngestedChunk]:
    """Read a nested repository strictly read-only without creating or modifying any file inside it."""
    root = Path(cfg.path)
    if not root.is_absolute():
        root = base_dir / root
    root_resolved = root.resolve(strict=True)
    extensions = normalize_extensions(cfg.extensions)

    files = _git_ls_files_readonly(root_resolved, extensions, cfg.max_files, cfg.max_file_bytes)
    if files is None:
        files = safe_iter_files(root_resolved, extensions, cfg.max_files, cfg.max_file_bytes)

    repo_id = make_safe_entity_id("repo", cfg.name)
    repo_uri = EX[repo_id]
    graph.add((repo_uri, RDF.type, EX.Repository))
    graph.add((repo_uri, RDF.type, EX.Resource))
    graph.add((repo_uri, RDFS.label, RDFLiteral(cfg.name)))
    graph.add((repo_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
    graph.add((repo_uri, EX.sensitivity, RDFLiteral("internal")))
    graph.add((repo_uri, EX.sourcePath, RDFLiteral(root_resolved.name)))

    path_to_id: dict[str, str] = {}
    stem_to_id: dict[str, str] = {}
    basename_to_ids: dict[str, list[str]] = {}
    file_entries: list[tuple[Path, str, str]] = []
    for fpath in files:
        rel = str(fpath.relative_to(root_resolved)).replace("\\", "/")
        mod_id = make_safe_entity_id("mod", f"{cfg.name}:{rel}")
        file_entries.append((fpath, rel, mod_id))
        path_to_id[rel] = mod_id
        no_ext = rel.rsplit(".", 1)[0] if "." in posixpath.basename(rel) else rel
        stem_to_id[no_ext] = mod_id
        basename_to_ids.setdefault(fpath.stem, []).append(mod_id)

    chunks: list[IngestedChunk] = []
    table_map: dict[str, str] = {}
    code_texts: list[tuple[str, str]] = []

    for fpath, rel, mod_id in file_entries:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        mod_uri = EX[mod_id]
        suffix = fpath.suffix.lower()
        lang = _EXT_LANG.get(suffix, "text")

        graph.add((mod_uri, RDF.type, EX.CodeModule))
        graph.add((mod_uri, RDF.type, EX.Resource))
        graph.add((mod_uri, RDFS.label, RDFLiteral(rel[:200])))
        graph.add((mod_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
        graph.add((mod_uri, EX.sensitivity, RDFLiteral("internal")))
        graph.add((mod_uri, EX.sourcePath, RDFLiteral(rel[:500])))
        graph.add((mod_uri, EX.language, RDFLiteral(lang)))
        graph.add((repo_uri, EX.containsModule, mod_uri))

        if suffix == ".sql":
            _extract_sql_relations(text, cfg.name, cfg.tenant_id, rel, mod_id, graph, table_map)
        elif suffix in _CODE_EXTENSIONS:
            code_texts.append((mod_id, text))
            for target_id in _resolve_import_targets(
                rel, suffix, text, path_to_id, stem_to_id, basename_to_ids
            ):
                if target_id != mod_id:
                    graph.add((mod_uri, EX.dependsOn, EX[target_id]))

        for idx, piece in enumerate(chunk_text(text, max_chars=1400, overlap=150)):
            chunks.append(
                IngestedChunk(
                    doc_id=f"{mod_id}-c{idx}"[:128],
                    title=f"{cfg.name}: {rel}"[:200],
                    content=piece[:4000],
                    tenant_id=cfg.tenant_id,
                    allowed_roles=cfg.allowed_roles,
                    resource_id=mod_id,
                    source_name=cfg.name,
                    source_type=cfg.type,
                    source_path=rel[:500],
                )
            )

    # Link code modules to SQL tables mentioned by whole-word name
    table_patterns = [
        (tbl_name, tbl_id, re.compile(rf"\b{re.escape(tbl_name)}\b", re.IGNORECASE))
        for tbl_name, tbl_id in table_map.items()
        if len(tbl_name) >= 4
    ]
    for mod_id, text in code_texts:
        mod_uri = EX[mod_id]
        for _, tbl_id, pat in table_patterns:
            if pat.search(text):
                graph.add((mod_uri, EX.dependsOn, EX[tbl_id]))

    return chunks
