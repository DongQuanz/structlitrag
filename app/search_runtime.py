"""Process-local identity registry for Gradio paper discovery.

Portable Gradio state stores only exact identities and search summaries. Full accepted
catalogs and discovery results stay in this registry and are never serialized into UI state.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RuntimeAuthorityMissing(LookupError):
    """Raised when portable state points to runtime authority that no longer exists."""


class SearchEventAlreadyConsumed(RuntimeError):
    """Raised when a consumed event cannot replay its retained result safely."""


def _identity(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 identity")
    return value


def search_event_identity(
    *,
    request_id: str,
    prior_search_ids: Sequence[str],
) -> str:
    """Bind one callback delivery to the exact portable pre-submission state."""
    from src.application.models import IDENTITY_VERSION, identity_digest

    request = _identity(request_id, "request_id")
    prior = tuple(_identity(value, "prior_search_id") for value in prior_search_ids)
    if len(prior) != len(set(prior)):
        raise ValueError("prior search identities must be unique")
    return identity_digest(
        {
            "identity_type": "gradio_search_event",
            "identity_version": IDENTITY_VERSION,
            "schema_version": 1,
            "source_mode": "arxiv",
            "request_id": request,
            "prior_search_ids": list(prior),
        }
    )


class PaperDiscoveryRuntimeRegistry:
    """Identity-keyed catalogs, results, and one-use explicit search events."""

    def __init__(self) -> None:
        self._catalogs: dict[str, Any] = {}
        self._search_results: dict[str, Any] = {}
        self._events: dict[str, str | None] = {}

    def register_fixed_catalog(self, catalog: Any) -> str:
        from src.application.fixed_corpus_selection import FixedCorpusCatalog

        if not isinstance(catalog, FixedCorpusCatalog):
            raise TypeError("catalog must be a FixedCorpusCatalog")
        self._catalogs[catalog.catalog_id] = catalog
        return catalog.catalog_id

    def fixed_catalog(self, catalog_id: str) -> Any:
        identity = _identity(catalog_id, "catalog_id")
        catalog = self._catalogs.get(identity)
        if catalog is None or getattr(catalog, "catalog_id", None) != identity:
            raise RuntimeAuthorityMissing("fixed-corpus catalog authority is unavailable")
        return catalog

    def register_search_result(self, result: Any) -> str:
        from src.application.discovery import LiteratureSearchResult

        if not isinstance(result, LiteratureSearchResult):
            raise TypeError("result must be a LiteratureSearchResult")
        self._search_results[result.result_id] = result
        return result.result_id

    def search_result(self, result_id: str) -> Any:
        identity = _identity(result_id, "result_id")
        result = self._search_results.get(identity)
        if result is None or getattr(result, "result_id", None) != identity:
            raise RuntimeAuthorityMissing("retained search authority is unavailable")
        return result

    def execute_search_once(
        self,
        *,
        event_id: str,
        request: Any,
        search_service: Callable[[Any], Any],
    ) -> tuple[Any, bool]:
        """Execute at most once for an event, replaying only an intact exact result."""
        from src.application.discovery import LiteratureSearchRequest, LiteratureSearchResult

        event = _identity(event_id, "event_id")
        if not isinstance(request, LiteratureSearchRequest):
            raise TypeError("request must be a LiteratureSearchRequest")
        if not callable(search_service):
            raise TypeError("search_service must be callable")
        if event in self._events:
            result_id = self._events[event]
            if result_id is None:
                raise SearchEventAlreadyConsumed(
                    "the search event was consumed without retained runtime authority"
                )
            result = self.search_result(result_id)
            if result.request.request_id != request.request_id:
                raise SearchEventAlreadyConsumed("search event request authority changed")
            return result, True

        self._events[event] = None
        result = search_service(request)
        if not isinstance(result, LiteratureSearchResult):
            raise TypeError("search service returned an invalid result authority")
        if result.request.request_id != request.request_id:
            raise ValueError("search service returned a different request authority")
        self.register_search_result(result)
        self._events[event] = result.result_id
        return result, False

    def forget_search_result(self, result_id: str) -> None:
        """Drop one runtime result without altering portable state or event history."""
        self._search_results.pop(_identity(result_id, "result_id"), None)

    def clear(self) -> None:
        """Forget process-local authority without touching portable state."""
        self._catalogs.clear()
        self._search_results.clear()
        self._events.clear()

    def inventory(self) -> Mapping[str, int]:
        """Return counts only; never expose runtime objects or identities."""
        return {
            "catalog_count": len(self._catalogs),
            "search_result_count": len(self._search_results),
            "search_event_count": len(self._events),
        }


_DEFAULT_RUNTIME = PaperDiscoveryRuntimeRegistry()


def default_paper_discovery_runtime() -> PaperDiscoveryRuntimeRegistry:
    return _DEFAULT_RUNTIME


__all__ = [
    "PaperDiscoveryRuntimeRegistry",
    "RuntimeAuthorityMissing",
    "SearchEventAlreadyConsumed",
    "default_paper_discovery_runtime",
    "search_event_identity",
]
