"""Metadata-only fallback discovery for verified arXiv papers."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from typing import Any

import requests

logger = logging.getLogger(__name__)

SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SEMANTIC_SCHOLAR_FIELDS = "title,abstract,year,authors,externalIds,fieldsOfStudy"
REQUEST_TIMEOUT_SECONDS = (5.0, 25.0)
FALLBACK_CANDIDATE_MULTIPLIER = 3
FALLBACK_CANDIDATE_LIMIT = 30

_ARXIV_ID_RE = re.compile(
    r"^(?P<base>"
    r"(?:\d{4}\.\d{4,5})"
    r"|"
    r"(?:[a-z][a-z0-9.-]+(?:/[a-z][a-z0-9.-]+)?/\d{7})"
    r")"
    r"(?:v(?P<version>\d+))?$",
    re.IGNORECASE,
)

_CITE_AS_RE = re.compile(
    r"<https://arxiv\.org/abs/(?P<identifier>[^>]+v\d+)>"
    r'\s*;\s*rel="?cite-as"?',
    re.IGNORECASE,
)

_HISTORY_VERSION_RE = re.compile(r"\[v(?P<version>\d+)\]", re.IGNORECASE)


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "StructLitRAG/1.0 academic metadata discovery",
    }
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    return headers


def _arxiv_headers() -> dict[str, str]:
    return {
        "Accept": "text/html,application/xhtml+xml",
        "User-Agent": "StructLitRAG/1.0 academic metadata discovery",
    }


def _normalize_external_arxiv_id(value: Any) -> tuple[str, int | None]:
    if not isinstance(value, str):
        raise ValueError("Semantic Scholar record has no arXiv identifier")

    identifier = value.strip()
    identifier = identifier.removeprefix("arXiv:").removeprefix("ARXIV:")

    match = _ARXIV_ID_RE.fullmatch(identifier)
    if match is None:
        raise ValueError("Semantic Scholar returned an invalid arXiv identifier")

    base = match.group("base").lower()
    version_text = match.group("version")
    version = int(version_text) if version_text is not None else None

    if version is not None and version < 1:
        raise ValueError("arXiv version must be positive")

    return base, version


def _response_status(error: requests.HTTPError) -> int | None:
    response = error.response
    return response.status_code if response is not None else None


def resolve_latest_arxiv_id(
    base_id: str,
    *,
    session: requests.Session,
) -> str:
    """Resolve a bare arXiv ID through its normal abstract page.

    The export API is deliberately not used here because this function is the
    fallback for export-API unavailability.
    """

    response = session.get(
        f"https://arxiv.org/abs/{base_id}",
        headers=_arxiv_headers(),
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    link_header = response.headers.get("Link", "")
    cite_as = _CITE_AS_RE.search(link_header)
    if cite_as is not None:
        candidate = cite_as.group("identifier")
        candidate_base, candidate_version = _normalize_external_arxiv_id(candidate)
        if candidate_base == base_id and candidate_version is not None:
            return f"{candidate_base}v{candidate_version}"

    versions = [
        int(match.group("version")) for match in _HISTORY_VERSION_RE.finditer(response.text)
    ]
    if not versions:
        raise ValueError("could not resolve the latest arXiv version safely")

    return f"{base_id}v{max(versions)}"


def _author_names(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    names: list[str] = []
    for author in value:
        if not isinstance(author, Mapping):
            continue
        name = author.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())

    return names


def _categories(value: Any) -> list[str]:
    if not isinstance(value, list):
        return ["arXiv"]

    categories = [item.strip() for item in value if isinstance(item, str) and item.strip()]
    return categories or ["arXiv"]


def search_arxiv_papers_via_semantic_scholar(
    topic: str,
    max_results: int,
    *,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Return relevance-ranked, exactly versioned arXiv metadata.

    Semantic Scholar provides discovery ranking. Only records with an arXiv
    external ID are accepted. The normal arXiv abstract page resolves the exact
    latest version without calling export.arxiv.org.
    """

    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must not be empty")
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError("max_results must be an integer")
    if max_results < 1:
        raise ValueError("max_results must be positive")

    active_session = session or requests.Session()
    candidate_limit = min(
        FALLBACK_CANDIDATE_LIMIT,
        max(max_results * FALLBACK_CANDIDATE_MULTIPLIER, max_results),
    )

    response = active_session.get(
        SEMANTIC_SCHOLAR_SEARCH_URL,
        params={
            "query": topic.strip(),
            "limit": candidate_limit,
            "fields": SEMANTIC_SCHOLAR_FIELDS,
        },
        headers=_headers(),
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    payload = response.json()
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise ValueError("Semantic Scholar returned an invalid search payload")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for row in rows:
        if not isinstance(row, Mapping):
            continue

        external_ids = row.get("externalIds")
        if not isinstance(external_ids, Mapping):
            continue

        try:
            base_id, supplied_version = _normalize_external_arxiv_id(external_ids.get("ArXiv"))
        except ValueError:
            continue

        try:
            paper_id = (
                f"{base_id}v{supplied_version}"
                if supplied_version is not None
                else resolve_latest_arxiv_id(
                    base_id,
                    session=active_session,
                )
            )
        except requests.HTTPError as error:
            status = _response_status(error)
            if status == 429 or (status is not None and status >= 500):
                raise
            continue
        except (requests.RequestException, ValueError):
            continue

        if paper_id in seen_ids:
            continue

        title = row.get("title")
        abstract = row.get("abstract")
        year = row.get("year")
        authors = _author_names(row.get("authors"))

        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(abstract, str)
            or not abstract.strip()
            or abstract.strip().upper().startswith("[WITHDRAWN]")
            or isinstance(year, bool)
            or not isinstance(year, int)
            or not authors
        ):
            continue

        seen_ids.add(paper_id)
        records.append(
            {
                "id": paper_id,
                "title": title.strip(),
                "authors": authors,
                "year": year,
                "abstract": abstract.strip(),
                "pdf_url": f"https://arxiv.org/pdf/{paper_id}.pdf",
                "categories": _categories(row.get("fieldsOfStudy")),
            }
        )

        if len(records) >= max_results:
            break

    logger.info(
        "Semantic Scholar fallback returned %s verified arXiv papers",
        len(records),
    )
    return records


__all__ = [
    "search_arxiv_papers_via_semantic_scholar",
    "resolve_latest_arxiv_id",
]
