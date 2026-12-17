from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

import httpx
from pyshacl import validate as shacl_validate
from rdflib import Graph, Literal as RDFLiteral, Namespace, RDF

from agent_fullspec.config import Settings
from agent_fullspec.models import ActionRequestInput, ResourceRef, validate_safe_id

EX = Namespace("http://example.org/agent#")
_EX_PREFIX = "http://example.org/agent#"


def _safe_ex_uri(entity_id: str):
    validated = validate_safe_id(entity_id)
    return EX[validated]


def validate_action_request_shacl(
    req: ActionRequestInput,
    shapes_path: Path,
    resource: ResourceRef | None = None,
) -> tuple[bool, str]:
    """Build an RDF graph from validated request models and validate against SHACL shapes."""
    data_graph = Graph()
    data_graph.bind("ex", EX)

    req_uri = _safe_ex_uri(f"req-{req.idempotency_key}")
    actor_uri = _safe_ex_uri(req.actor.actor_id)
    res_uri = _safe_ex_uri(req.target_resource_id)

    data_graph.add((req_uri, RDF.type, EX.ActionRequest))
    data_graph.add((req_uri, EX.actor, actor_uri))
    data_graph.add((req_uri, EX.targetResource, res_uri))
    data_graph.add((req_uri, EX.actionType, RDFLiteral(req.action_type)))
    data_graph.add((req_uri, EX.riskLevel, RDFLiteral(req.risk_level)))
    data_graph.add((req_uri, EX.idempotencyKey, RDFLiteral(req.idempotency_key)))

    if resource is not None:
        data_graph.add((res_uri, RDF.type, EX.Resource))
        data_graph.add((res_uri, EX.tenantId, RDFLiteral(resource.tenant_id)))
        data_graph.add((res_uri, EX.sensitivity, RDFLiteral(resource.sensitivity)))

    shapes_graph = Graph()
    shapes_graph.parse(str(shapes_path), format="turtle")

    conforms, _, results_text = shacl_validate(
        data_graph,
        shacl_graph=shapes_graph,
        inference="none",
        abort_on_first=False,
    )
    return bool(conforms), str(results_text)[:4000]


_RDF_TYPE_ALLOWLIST = {
    "any": "ex:Resource",
    "Resource": "ex:Resource",
    "CodeModule": "ex:CodeModule",
    "DatabaseTable": "ex:DatabaseTable",
    "Document": "ex:Document",
    "TabularRecord": "ex:TabularRecord",
    "ApiItem": "ex:ApiItem",
}


def _escape_sparql_string(value: str) -> str:
    cleaned = value.replace("\r", " ").replace("\n", " ")[:128]
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


class OxigraphClient:
    """HTTP SPARQL / Graph Store client for Oxigraph with explicit timeouts and ID safety."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.oxigraph_url.rstrip("/")
        self._timeout = settings.http_timeout_sec
        self._ssl_context = settings.get_ssl_context()

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self._timeout, verify=self._ssl_context)

    def _run_sparql_select(self, sparql: str) -> list[dict[str, dict[str, str]]]:
        with self._client() as client:
            resp = client.post(
                f"{self._base_url}/query",
                content=sparql,
                headers={
                    "Content-Type": "application/sparql-query",
                    "Accept": "application/sparql-results+json",
                },
            )
            resp.raise_for_status()
            return resp.json().get("results", {}).get("bindings", [])

    def health_check(self) -> bool:
        query = "ASK { ?s ?p ?o }"
        try:
            with self._client() as client:
                resp = client.post(
                    f"{self._base_url}/query",
                    content=query,
                    headers={
                        "Content-Type": "application/sparql-query",
                        "Accept": "application/sparql-results+json",
                    },
                )
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def seed_files(self, ttl_paths: list[Path]) -> None:
        """Replace the default graph cleanly with the provided Turtle ontology & seed files."""
        merged = Graph()
        for path in ttl_paths:
            merged.parse(str(path), format="turtle")
        payload = merged.serialize(format="turtle")
        with self._client() as client:
            resp = client.put(
                f"{self._base_url}/store?default",
                content=payload,
                headers={"Content-Type": "text/turtle"},
            )
            resp.raise_for_status()

    def get_resource(self, resource_id: str) -> ResourceRef | None:
        safe_id = validate_safe_id(resource_id)
        sparql = f"""
PREFIX ex: <{_EX_PREFIX}>
SELECT ?tenantId ?sensitivity
WHERE {{
  ex:{safe_id} a ex:Resource ;
              ex:tenantId ?tenantId ;
              ex:sensitivity ?sensitivity .
}}
LIMIT 1
"""
        bindings = self._run_sparql_select(sparql)
        if not bindings:
            return None
        row = bindings[0]
        sensitivity_raw = row["sensitivity"]["value"]
        if sensitivity_raw not in ("public", "internal", "restricted"):
            raise ValueError(f"Unexpected sensitivity value in graph: {sensitivity_raw!r}")
        return ResourceRef(
            resource_id=safe_id,
            tenant_id=row["tenantId"]["value"],
            sensitivity=cast(Literal["public", "internal", "restricted"], sensitivity_raw),
        )

    def get_dependencies(self, resource_id: str, limit: int = 50) -> list[str]:
        safe_id = validate_safe_id(resource_id)
        bounded_limit = max(1, min(limit, 100))
        sparql = f"""
PREFIX ex: <{_EX_PREFIX}>
SELECT DISTINCT ?dep
WHERE {{
  ex:{safe_id} ex:dependsOn+ ?dep .
}}
ORDER BY ?dep
LIMIT {bounded_limit}
"""
        bindings = self._run_sparql_select(sparql)
        return [row["dep"]["value"].removeprefix(_EX_PREFIX) for row in bindings]

    def get_dependents(self, resource_id: str, limit: int = 50) -> list[str]:
        """Return upstream entities that transitively depend on resource_id."""
        safe_id = validate_safe_id(resource_id)
        bounded_limit = max(1, min(limit, 100))
        sparql = f"""
PREFIX ex: <{_EX_PREFIX}>
SELECT DISTINCT ?src
WHERE {{
  ?src ex:dependsOn+ ex:{safe_id} .
}}
ORDER BY ?src
LIMIT {bounded_limit}
"""
        bindings = self._run_sparql_select(sparql)
        return [row["src"]["value"].removeprefix(_EX_PREFIX) for row in bindings]

    def search_entities(
        self,
        keyword: str,
        tenant_id: str,
        rdf_type: str = "any",
        limit: int = 20,
    ) -> list[dict[str, str]]:
        """Safely search tenant entities in Oxigraph by allowlisted rdf:type and keyword filter."""
        safe_tenant = validate_safe_id(tenant_id)
        sparql_type = _RDF_TYPE_ALLOWLIST.get(rdf_type)
        if sparql_type is None:
            raise ValueError(f"Unsupported rdf_type: {rdf_type!r}")
        bounded_limit = max(1, min(limit, 50))
        needle = keyword.strip().lower()
        filter_clause = ""
        if needle:
            escaped = _escape_sparql_string(needle)
            filter_clause = (
                f'  FILTER (CONTAINS(LCASE(STR(?s)), "{escaped}") '
                f'|| CONTAINS(LCASE(COALESCE(STR(?label), "")), "{escaped}") '
                f'|| CONTAINS(LCASE(COALESCE(STR(?path), "")), "{escaped}"))\n'
            )

        sparql = f"""
PREFIX ex: <{_EX_PREFIX}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?s ?label ?path ?sensitivity
WHERE {{
  ?s a {sparql_type} ;
     ex:tenantId "{safe_tenant}" .
  OPTIONAL {{ ?s rdfs:label ?label }}
  OPTIONAL {{ ?s ex:sourcePath ?path }}
  OPTIONAL {{ ?s ex:sensitivity ?sensitivity }}
{filter_clause}}}
ORDER BY ?s
LIMIT {bounded_limit}
"""
        bindings = self._run_sparql_select(sparql)
        return [
            {
                "entity_id": row["s"]["value"].removeprefix(_EX_PREFIX),
                "label": row.get("label", {}).get("value", ""),
                "source_path": row.get("path", {}).get("value", ""),
                "sensitivity": row.get("sensitivity", {}).get("value", ""),
            }
            for row in bindings
        ]
