from __future__ import annotations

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

_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))", re.MULTILINE)
_JS_IMPORT_RE = re.compile(r"""(?:import\s+.*?\s+from\s+|require\()\s*['"]([^'"]+)['"]""", re.MULTILINE)
_CS_USING_RE = re.compile(r"^\s*using\s+([A-Za-z0-9_.]+)\s*;", re.MULTILINE)

_EXT_LANG = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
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


def _extract_import_tokens(suffix: str, text: str) -> list[str]:
    tokens: list[str] = []
    if suffix == ".py":
        for from_mod, imp_mod in _PY_IMPORT_RE.findall(text):
            mod = (from_mod or imp_mod).lstrip(".")
            if mod:
                tokens.append(mod.replace(".", "/"))
                tokens.append(mod.split(".")[-1])
    elif suffix in (".ts", ".tsx", ".js", ".jsx"):
        for raw in _JS_IMPORT_RE.findall(text):
            clean = raw.lstrip("./")
            if clean:
                tokens.append(clean)
                tokens.append(Path(clean).stem)
    elif suffix == ".cs":
        for ns in _CS_USING_RE.findall(text):
            tokens.append(ns.replace(".", "/"))
            tokens.append(ns.split(".")[-1])
    return [t for t in tokens if t]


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

    # Map relative path stems & dot-modules to entity IDs for internal dependency resolution
    stem_to_id: dict[str, str] = {}
    file_entries: list[tuple[Path, str, str]] = []
    for fpath in files:
        rel = str(fpath.relative_to(root_resolved)).replace("\\", "/")
        mod_id = make_safe_entity_id("mod", f"{cfg.name}:{rel}")
        file_entries.append((fpath, rel, mod_id))
        no_ext = rel.rsplit(".", 1)[0]
        stem_to_id[no_ext] = mod_id
        stem_to_id[fpath.stem] = mod_id

    chunks: list[IngestedChunk] = []
    for fpath, rel, mod_id in file_entries:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        mod_uri = EX[mod_id]
        lang = _EXT_LANG.get(fpath.suffix.lower(), "text")

        graph.add((mod_uri, RDF.type, EX.CodeModule))
        graph.add((mod_uri, RDF.type, EX.Resource))
        graph.add((mod_uri, RDFS.label, RDFLiteral(rel[:200])))
        graph.add((mod_uri, EX.tenantId, RDFLiteral(cfg.tenant_id)))
        graph.add((mod_uri, EX.sensitivity, RDFLiteral("internal")))
        graph.add((mod_uri, EX.sourcePath, RDFLiteral(rel[:500])))
        graph.add((mod_uri, EX.language, RDFLiteral(lang)))
        graph.add((repo_uri, EX.containsModule, mod_uri))

        for tok in _extract_import_tokens(fpath.suffix.lower(), text):
            target_id = stem_to_id.get(tok)
            if target_id and target_id != mod_id:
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
    return chunks
