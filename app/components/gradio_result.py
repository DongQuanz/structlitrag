"""Pane 3 explicit generation, exact runtime caching, and safe result projection."""

from __future__ import annotations

import base64
import html
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.components.gradio_configuration import (
    ReviewRequestAuthority,
    validate_review_configuration,
)
from app.components.gradio_papers import Pane1Services, pane1_view
from app.gradio_state import (
    clear_result_reference,
    migrate_gradio_state,
    set_result_reference,
    set_result_status,
)
from app.i18n import message
from app.review_result import (
    BIBTEX_FILENAME,
    BIBTEX_MIME,
    LATEX_FILENAME,
    LATEX_MIME,
    REVIEW_MARKDOWN_FILENAME,
    REVIEW_MARKDOWN_MIME,
    PublicReviewResult,
    build_public_review_result,
)

_PROGRESS_KEYS = {
    "preparation": "result.progress.preparing_papers",
    "indexing": "result.progress.preparing_index",
    "analysis": "result.progress.analyzing",
    "matrix": "result.progress.writing",
    "review_rendering": "result.progress.writing",
}
_PROGRESS_ORDER = (
    "result.progress.preparing_papers",
    "result.progress.preparing_index",
    "result.progress.analyzing",
    "result.progress.writing",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RESULT_STATUS_KEYS = {
    "empty": "result.status.empty",
    "ready": "result.status.ready",
    "configuration_invalid": "result.recovery.configuration_invalid",
    "generation_failed": "result.recovery.generation_failed",
    "runtime_missing": "result.recovery.runtime_missing",
    "projection_failed": "result.recovery.projection_failed",
}


class RuntimeResultMissing(LookupError):
    """Raised when a portable result reference has lost process-local authority."""


class GenerationIntentActive(RuntimeError):
    """Raised when duplicate callback delivery arrives while one intent is active."""


class GenerationContractError(ValueError):
    """Stable content-free failure at the Pane 3 generation boundary."""


GenerationBoundary = Callable[[ReviewRequestAuthority, Pane1Services, Callable[[Any], None]], Any]
ProgressSink = Callable[[str], None]


class Pane3RuntimeRegistry:
    """Process-local exact results and one-use generation intent authority."""

    def __init__(self) -> None:
        self._results: dict[str, Any] = {}
        self._intents: dict[str, str | None] = {}

    @staticmethod
    def _validated_result(result: Any) -> Any:
        from src.application.models import GenerateReviewResult

        if type(result) is not GenerateReviewResult:
            raise GenerationContractError("generation_result_invalid")
        return GenerateReviewResult.from_dict(result.to_dict())

    def result(self, result_id: str) -> Any:
        result = self._results.get(result_id)
        if result is None or getattr(result, "result_id", None) != result_id:
            raise RuntimeResultMissing("review result runtime authority is unavailable")
        return result

    def execute_once(
        self,
        *,
        intent_id: str,
        operation: Callable[[], Any],
        validator: Callable[[Any], None] | None = None,
    ) -> tuple[Any, bool]:
        if not isinstance(intent_id, str) or _SHA256_RE.fullmatch(intent_id) is None:
            raise GenerationContractError("generation_intent_invalid")
        if validator is not None and not callable(validator):
            raise TypeError("validator must be callable")
        if intent_id in self._intents:
            result_id = self._intents[intent_id]
            if result_id is None:
                raise GenerationIntentActive("generation intent is already active")
            return self.result(result_id), True
        self._intents[intent_id] = None
        try:
            result = self._validated_result(operation())
            if validator is not None:
                validator(result)
        except Exception:
            self._intents.pop(intent_id, None)
            raise
        self._results[result.result_id] = result
        self._intents[intent_id] = result.result_id
        return result, False

    def forget_result(self, result_id: str) -> None:
        self._results.pop(result_id, None)

    def clear(self) -> None:
        self._results.clear()
        self._intents.clear()

    def inventory(self) -> Mapping[str, int]:
        return {"result_count": len(self._results), "intent_count": len(self._intents)}


def _unconfigured_generation(
    _authority: ReviewRequestAuthority,
    _papers: Pane1Services,
    _progress: Callable[[Any], None],
) -> Any:
    raise GenerationContractError("generation_boundary_unavailable")


def _default_generation(
    authority: ReviewRequestAuthority,
    papers: Pane1Services,
    progress: Callable[[Any], None],
) -> Any:
    from app.default_services import generate_default_review

    return generate_default_review(authority, papers, progress)


@dataclass(frozen=True, slots=True)
class Pane3Services:
    runtime: Pane3RuntimeRegistry
    generate: GenerationBoundary = _unconfigured_generation

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, Pane3RuntimeRegistry):
            raise TypeError("runtime must be a Pane3RuntimeRegistry")
        if not callable(self.generate):
            raise TypeError("generate must be callable")


_DEFAULT_RUNTIME = Pane3RuntimeRegistry()


def default_pane3_services() -> Pane3Services:
    return Pane3Services(runtime=_DEFAULT_RUNTIME, generate=_default_generation)


def _validate_result_authority(result: Any, authority: ReviewRequestAuthority) -> None:
    request = result.request
    requested = tuple(sorted(authority.selected_papers))
    actual = tuple((paper.paper_id, paper.source_version) for paper in request.selected_papers)
    if (
        request.source_mode.value != authority.source_mode
        or request.topic != authority.topic
        or request.dimensions != authority.dimensions
        or actual != requested
    ):
        raise GenerationContractError("generation_result_authority_mismatch")


def _data_download(
    *,
    label: str,
    filename: str,
    mime: str,
    payload: bytes,
) -> str:
    encoded = base64.b64encode(payload).decode("ascii")
    return (
        f'<a class="slr-download" download="{html.escape(filename)}" '
        f'href="data:{html.escape(mime)};base64,{encoded}">{html.escape(label)}</a>'
    )


def _downloads_html(locale: str, public: PublicReviewResult) -> str:
    downloads = (
        (
            message(locale, "result.download.markdown"),
            REVIEW_MARKDOWN_FILENAME,
            REVIEW_MARKDOWN_MIME,
            public.review_markdown_bytes,
        ),
        (
            message(locale, "result.download.bibtex"),
            BIBTEX_FILENAME,
            BIBTEX_MIME,
            public.bibtex_bytes,
        ),
        (
            message(locale, "result.download.latex"),
            LATEX_FILENAME,
            LATEX_MIME,
            public.latex_bytes,
        ),
    )
    return (
        f'<nav class="slr-downloads" aria-label="{html.escape(message(locale, "a11y.downloads"))}">'
        + "".join(
            _data_download(label=label, filename=filename, mime=mime, payload=payload)
            for label, filename, mime, payload in downloads
        )
        + "</nav>"
    )


def _empty_view(state: Mapping[str, Any], *, message_key: str | None = None) -> dict[str, Any]:
    current = migrate_gradio_state(state)
    locale = current["locale"]
    resolved_key = message_key or _RESULT_STATUS_KEYS[current["result_status"]]
    return {
        "state": current,
        "generate_label": message(
            locale,
            "result.retry" if resolved_key.startswith("result.recovery.") else "result.generate",
        ),
        "status": message(locale, resolved_key),
        "progress": "",
        "review_markdown": "",
        "selected_heading": message(locale, "result.selected.heading"),
        "selected_markdown": "",
        "references_heading": message(locale, "result.references.heading"),
        "references_markdown": "",
        "warning": "",
        "warning_visible": False,
        "disclaimer": message(locale, "result.disclaimer"),
        "downloads_html": "",
        "has_result": False,
    }


def _projected_view(
    state: Mapping[str, Any],
    public: PublicReviewResult,
    *,
    progress_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    current = set_result_status(state, "ready")
    locale = current["locale"]
    view = _empty_view(current, message_key="result.status.ready")
    view.update(
        {
            "progress": "\n".join(f"- {message(locale, key)}" for key in progress_keys),
            "review_markdown": public.review_display_markdown,
            "selected_markdown": "\n".join(
                f"{index}. {html.escape(title)}"
                for index, title in enumerate(public.selected_titles, start=1)
            ),
            "references_markdown": "\n".join(
                html.escape(reference) for reference in public.references
            ),
            "warning": message(locale, "result.warning") if public.quality_notice else "",
            "warning_visible": public.quality_notice is not None,
            "downloads_html": _downloads_html(locale, public),
            "has_result": True,
        }
    )
    return view


def result_view(
    state: Mapping[str, Any],
    services: Pane3Services | None = None,
) -> dict[str, Any]:
    """Passively resolve and project one exact cached result; never regenerate."""
    current = migrate_gradio_state(state)
    reference = current["result_reference"]
    if reference is None:
        return _empty_view(current)
    active = services or default_pane3_services()
    try:
        result = active.runtime.result(reference["result_id"])
        if result.request.request_id != reference["request_id"]:
            raise RuntimeResultMissing("review request authority changed")
    except RuntimeResultMissing:
        missing = set_result_status(clear_result_reference(current), "runtime_missing")
        return _empty_view(missing)
    try:
        public = build_public_review_result(result)
    except Exception:
        return _empty_view(set_result_status(current, "projection_failed"))
    return _projected_view(current, public)


def generate_result(
    state: Mapping[str, Any],
    paper_services: Pane1Services,
    services: Pane3Services | None = None,
    *,
    progress_sink: ProgressSink | None = None,
) -> dict[str, Any]:
    """Execute exactly one unified generation call for one explicit validated intent."""
    current = migrate_gradio_state(state)
    active = services or default_pane3_services()
    papers = pane1_view(current, paper_services)
    validation = validate_review_configuration(
        current,
        basket_runtime_ready=papers["basket_runtime_ready"],
    )
    if not validation.valid or validation.authority is None:
        invalid = set_result_status(clear_result_reference(current), "configuration_invalid")
        return _empty_view(invalid)
    authority = validation.authority
    progress_keys: list[str] = []
    last_progress_sequence = 0

    def progress_callback(event: Any) -> None:
        nonlocal last_progress_sequence
        from src.application.review_generation import GenerateReviewProgressEvent

        if type(event) is not GenerateReviewProgressEvent:
            raise GenerationContractError("generation_progress_invalid")
        if event.sequence != last_progress_sequence + 1:
            raise GenerationContractError("generation_progress_invalid")
        last_progress_sequence = event.sequence
        state_value = getattr(getattr(event, "state", None), "value", getattr(event, "state", None))
        stage = getattr(getattr(event, "stage", None), "value", getattr(event, "stage", None))
        key = _PROGRESS_KEYS.get(stage) if state_value == "started" else None
        if key is not None and (not progress_keys or progress_keys[-1] != key):
            progress_keys.append(key)
            if progress_sink is not None:
                progress_sink(message(current["locale"], key))

    def validate_generated_result(candidate: Any) -> None:
        _validate_result_authority(candidate, authority)
        if tuple(progress_keys) != _PROGRESS_ORDER:
            raise GenerationContractError("generation_progress_invalid")
        build_public_review_result(candidate)

    try:
        result, replayed = active.runtime.execute_once(
            intent_id=authority.request_authority_id,
            operation=lambda: active.generate(authority, paper_services, progress_callback),
            validator=validate_generated_result,
        )
        updated = set_result_reference(
            current,
            result_id=result.result_id,
            request_id=result.request.request_id,
        )
        public = build_public_review_result(result)
    except Exception:
        failed = set_result_status(clear_result_reference(current), "generation_failed")
        return _empty_view(failed)
    return _projected_view(
        updated,
        public,
        progress_keys=_PROGRESS_ORDER if replayed else tuple(progress_keys),
    )


__all__ = [
    "GenerationBoundary",
    "GenerationContractError",
    "GenerationIntentActive",
    "Pane3RuntimeRegistry",
    "Pane3Services",
    "ProgressSink",
    "RuntimeResultMissing",
    "default_pane3_services",
    "generate_result",
    "result_view",
]
