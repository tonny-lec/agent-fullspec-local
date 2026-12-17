from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from rdflib import Namespace

EX = Namespace("http://example.org/agent#")

IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        "bin",
        "obj",
        "target",
    }
)

_SECRET_FILENAME_PATTERNS = (
    re.compile(r"^\.env($|\.)", re.IGNORECASE),
    re.compile(r"\.(pem|key|crt|cer|p12|pfx|jks|kdbx)$", re.IGNORECASE),
    re.compile(r"^id_(rsa|ed25519|ecdsa|dsa)", re.IGNORECASE),
    re.compile(r"(secret|credential|private_key)", re.IGNORECASE),
)

_SENSITIVE_FIELD_RE = re.compile(
    r"(password|passwd|secret|token|api_?key|authorization|credential|private_?key)",
    re.IGNORECASE,
)

_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def is_secret_or_ignored_path(path: Path) -> bool:
    """Return True if any directory component is ignored or the filename looks sensitive."""
    for part in path.parts:
        if part in IGNORED_DIR_NAMES:
            return True
    name = path.name
    return any(pat.search(name) for pat in _SECRET_FILENAME_PATTERNS)


def normalize_extensions(extensions: list[str]) -> set[str]:
    return {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}


def is_within_root(candidate: Path, root_resolved: Path) -> bool:
    """Reject symlinks resolving outside root_resolved."""
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return False
    return resolved.is_relative_to(root_resolved)


def safe_iter_files(
    root: Path,
    extensions: set[str],
    max_files: int,
    max_file_bytes: int,
    extra_ignored_dirs: set[str] | None = None,
) -> list[Path]:
    """Safely walk root without following symlinks outside root or reading secret/oversized files."""
    if not root.exists():
        raise FileNotFoundError(f"Configured source path does not exist: {root}")
    root_resolved = root.resolve(strict=True)
    ignored_dirs = IGNORED_DIR_NAMES | (extra_ignored_dirs or set())

    if root_resolved.is_file():
        if (
            not is_secret_or_ignored_path(root_resolved)
            and (not extensions or root_resolved.suffix.lower() in extensions)
            and root_resolved.stat().st_size <= max_file_bytes
        ):
            return [root_resolved]
        return []

    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in ignored_dirs)
        current_dir = Path(dirpath)
        for fname in sorted(filenames):
            candidate = current_dir / fname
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
            if not candidate.is_file() or stat.st_size > max_file_bytes or stat.st_size == 0:
                continue
            collected.append(candidate)
            if len(collected) >= max_files:
                return collected
    return collected


def make_safe_entity_id(prefix: str, raw: str) -> str:
    """Produce a deterministic ID matching ^[A-Za-z0-9_-]{1,64}$ without truncation collisions."""
    clean_prefix = _SLUG_UNSAFE_RE.sub("-", prefix).strip("-") or "id"
    slug = _SLUG_UNSAFE_RE.sub("-", raw).strip("-")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    if slug and len(clean_prefix) + 1 + len(slug) + 1 + len(digest) <= 64:
        candidate = f"{clean_prefix}-{slug}-{digest}"
    else:
        head_budget = max(8, 64 - len(clean_prefix) - 1 - len(digest) - 1)
        trimmed = (slug or "item")[:head_budget].rstrip("-")
        candidate = f"{clean_prefix}-{trimmed}-{digest}"
    return candidate[:64]


def redact_record(record: dict[str, Any]) -> dict[str, Any]:
    """Redact values whose key matches sensitive field patterns."""
    cleaned: dict[str, Any] = {}
    for k, v in record.items():
        key_str = str(k)
        if _SENSITIVE_FIELD_RE.search(key_str):
            cleaned[key_str] = "[REDACTED]"
        elif isinstance(v, dict):
            cleaned[key_str] = redact_record(v)
        elif isinstance(v, list):
            cleaned[key_str] = [redact_record(i) if isinstance(i, dict) else i for i in v]
        else:
            cleaned[key_str] = v
    return cleaned


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Split text cleanly into bounded overlapping chunks."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    chunks: list[str] = []
    step = max(100, max_chars - overlap)
    start = 0
    while start < len(stripped):
        piece = stripped[start : start + max_chars].strip()
        if piece:
            chunks.append(piece)
        if start + max_chars >= len(stripped):
            break
        start += step
    return chunks
