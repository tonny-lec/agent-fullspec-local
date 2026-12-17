from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import Field, field_validator

from agent_fullspec.models import StrictModel, validate_safe_id

RoleName = Literal["viewer", "operator", "admin"]
SensitivityLevel = Literal["public", "internal", "restricted"]


class _BaseSourceConfig(StrictModel):
    name: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    allowed_roles: list[RoleName] = Field(default_factory=lambda: ["operator", "admin"], min_length=1)

    @field_validator("name", "tenant_id")
    @classmethod
    def _check_ids(cls, v: str) -> str:
        return validate_safe_id(v)


class DocSourceConfig(_BaseSourceConfig):
    type: Literal["docs"]
    path: str = Field(..., min_length=1, max_length=500)
    extensions: list[str] = Field(default_factory=lambda: [".md", ".txt"])
    exclude_dirs: list[str] = Field(default_factory=list, max_length=50)
    max_files: int = Field(default=500, ge=1, le=5000)
    max_file_bytes: int = Field(default=2_000_000, ge=1024, le=20_000_000)


class TabularSourceConfig(_BaseSourceConfig):
    type: Literal["tabular"]
    path: str = Field(..., min_length=1, max_length=500)
    id_column: str | None = Field(default=None, max_length=128)
    label_column: str | None = Field(default=None, max_length=128)
    depends_on_column: str | None = Field(default=None, max_length=128)
    sensitivity: SensitivityLevel = "internal"
    max_rows: int = Field(default=500, ge=1, le=10000)
    max_file_bytes: int = Field(default=2_000_000, ge=1024, le=20_000_000)


class RepoSourceConfig(_BaseSourceConfig):
    type: Literal["repo"]
    path: str = Field(..., min_length=1, max_length=500)
    extensions: list[str] = Field(
        default_factory=lambda: [
            ".py",
            ".ts",
            ".tsx",
            ".mts",
            ".cts",
            ".js",
            ".jsx",
            ".mjs",
            ".cjs",
            ".cs",
            ".go",
            ".rs",
            ".sql",
            ".md",
            ".yaml",
            ".yml",
        ]
    )
    max_files: int = Field(default=500, ge=1, le=5000)
    max_file_bytes: int = Field(default=500_000, ge=1024, le=5_000_000)


class DbSchemaSourceConfig(_BaseSourceConfig):
    type: Literal["db_schema"]
    engine: Literal["sqlite", "postgres"]
    dsn_or_path: str = Field(default="", max_length=500)
    dsn_env: str | None = Field(default=None, max_length=128)
    schemas: list[str] = Field(default_factory=list, max_length=50)
    max_tables: int = Field(default=200, ge=1, le=2000)


class HttpApiSourceConfig(_BaseSourceConfig):
    type: Literal["http_api"]
    url: str = Field(..., min_length=1, max_length=1000)
    method: Literal["GET", "POST"] = "GET"
    json_body: dict[str, Any] | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost"], min_length=1)
    items_path: str = Field(default="", max_length=200)
    id_field: str = Field(default="id", min_length=1, max_length=128)
    title_field: str = Field(default="title", min_length=1, max_length=128)
    text_fields: list[str] = Field(default_factory=list, max_length=20)
    max_items: int = Field(default=200, ge=1, le=2000)
    max_bytes: int = Field(default=5_000_000, ge=1024, le=20_000_000)


SourceConfig = Annotated[
    Union[
        DocSourceConfig,
        TabularSourceConfig,
        RepoSourceConfig,
        DbSchemaSourceConfig,
        HttpApiSourceConfig,
    ],
    Field(discriminator="type"),
]


class SourcesManifest(StrictModel):
    sources: list[SourceConfig] = Field(default_factory=list)
    extra_ontology_files: list[str] = Field(default_factory=list)


class IngestedChunk(StrictModel):
    doc_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=4000)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    allowed_roles: list[RoleName] = Field(..., min_length=1)
    resource_id: str = Field(..., min_length=1, max_length=64)
    source_name: str = Field(..., min_length=1, max_length=64)
    source_type: str = Field(..., min_length=1, max_length=32)
    source_path: str = Field(..., min_length=1, max_length=500)


class SourceIngestStats(StrictModel):
    name: str
    type: str
    chunks: int
    triples_added: int


class IngestSummary(StrictModel):
    total_chunks: int
    total_triples: int
    output_ttl_path: str | None = None
    pushed_to_stores: bool = False
    sources: list[SourceIngestStats] = Field(default_factory=list)
