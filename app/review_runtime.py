"""Exactly-once generation runtime independent of Gradio presentation."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.paper_discovery import PaperDiscoveryServices
from app.review_authority import ReviewRequestAuthority, rebind_review_authority

_PROGRESS_STAGE_MAP = {
    "preparation": "preparing_papers",
    "indexing": "preparing_index",
    "analysis": "analyzing",
    "matrix": "writing",
    "review_rendering": "writing",
}
_PROGRESS_ORDER = (
    "preparing_papers",
    "preparing_index",
    "analyzing",
    "writing",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RuntimeResultMissing(LookupError):
    """Raised when a portable result reference lost process-local authority."""


class GenerationIntentActive(RuntimeError):
    """Raised when duplicate delivery arrives while generation is active."""


class GenerationContractError(ValueError):
    """Stable failure at the public generation boundary."""


GenerationBoundary = Callable[
    [ReviewRequestAuthority, PaperDiscoveryServices, Callable[[Any], None]],
    Any,
]


class ReviewRuntimeRegistry:
    """Process-local exact results and one-use generation intents."""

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
            raise RuntimeResultMissing(
                "review result runtime authority is unavailable"
            )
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
        return {
            "result_count": len(self._results),
            "intent_count": len(self._intents),
        }


@dataclass(frozen=True, slots=True)
class ReviewGenerationServices:
    runtime: ReviewRuntimeRegistry
    generate: GenerationBoundary

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, ReviewRuntimeRegistry):
            raise TypeError("runtime must be a ReviewRuntimeRegistry")
        if not callable(self.generate):
            raise TypeError("generate must be callable")


@dataclass(frozen=True, slots=True)
class ReviewGenerationExecution:
    result: Any
    authority: ReviewRequestAuthority
    replayed: bool
    progress_stages: tuple[str, ...]
    skipped_papers: tuple[tuple[str, str], ...] = ()


def _default_generation(
    authority: ReviewRequestAuthority,
    papers: PaperDiscoveryServices,
    progress: Callable[[Any], None],
) -> Any:
    from app.default_services import generate_default_review

    return generate_default_review(authority, papers, progress)


_DEFAULT_RUNTIME = ReviewRuntimeRegistry()


def default_review_generation_services() -> ReviewGenerationServices:
    return ReviewGenerationServices(
        runtime=_DEFAULT_RUNTIME,
        generate=_default_generation,
    )


def _validate_result_authority(
    result: Any,
    authority: ReviewRequestAuthority,
) -> None:
    request = result.request
    requested = tuple(sorted(authority.selected_papers))
    actual = tuple(
        (paper.paper_id, paper.source_version)
        for paper in request.selected_papers
    )
    if (
        request.source_mode.value != authority.source_mode
        or request.topic != authority.topic
        or request.dimensions != authority.dimensions
        or actual != requested
    ):
        raise GenerationContractError("generation_result_authority_mismatch")


def run_review_generation(
    authority: ReviewRequestAuthority,
    paper_services: PaperDiscoveryServices,
    services: ReviewGenerationServices | None = None,
    *,
    progress_sink: Callable[[str], None] | None = None,
) -> ReviewGenerationExecution:
    """Execute generation and explicitly salvage usable arXiv papers when possible."""

    if not isinstance(authority, ReviewRequestAuthority):
        raise TypeError("authority must be a ReviewRequestAuthority")
    if not isinstance(paper_services, PaperDiscoveryServices):
        raise TypeError("paper_services must be PaperDiscoveryServices")

    active = services or default_review_generation_services()
    progress_stages: list[str] = []
    last_sequence = 0

    def progress_callback(event: Any) -> None:
        nonlocal last_sequence
        from src.application.review_generation import GenerateReviewProgressEvent

        if type(event) is not GenerateReviewProgressEvent:
            raise GenerationContractError("generation_progress_invalid")
        if event.sequence != last_sequence + 1:
            raise GenerationContractError("generation_progress_invalid")
        last_sequence = event.sequence
        state_value = getattr(
            getattr(event, "state", None),
            "value",
            getattr(event, "state", None),
        )
        stage_value = getattr(
            getattr(event, "stage", None),
            "value",
            getattr(event, "stage", None),
        )
        stage = _PROGRESS_STAGE_MAP.get(stage_value) if state_value == "started" else None
        if stage is not None and (not progress_stages or progress_stages[-1] != stage):
            progress_stages.append(stage)
            if progress_sink is not None:
                progress_sink(stage)

    def execute(effective: ReviewRequestAuthority) -> tuple[Any, bool]:
        def validate_generated_result(candidate: Any) -> None:
            # The runtime validates canonical generation authority only. Public
            # projections are presentation concerns and must not make a valid
            # generated Matrix disappear from the process-local result cache.
            _validate_result_authority(candidate, effective)

        return active.runtime.execute_once(
            intent_id=effective.request_authority_id,
            operation=lambda: active.generate(
                effective,
                paper_services,
                progress_callback,
            ),
            validator=validate_generated_result,
        )

    effective = authority
    skipped: tuple[tuple[str, str], ...] = ()
    try:
        result, replayed = execute(effective)
    except Exception as error:
        from src.application.arxiv_review import ArxivReviewError

        recoverable_codes = {
            "download_failed",
            "invalid_pdf",
            "empty_parsed_text",
            "parse_failed",
            "scanned_unsupported",
            "chunk_failed",
        }
        if not isinstance(error, ArxivReviewError) or authority.source_mode != "arxiv":
            raise
        failed_ids = {
            record.paper_id
            for record in error.paper_records
            if record.error_code in recoverable_codes
        }
        skipped = tuple(
            paper for paper in authority.selected_papers if paper[0] in failed_ids
        )
        survivors = tuple(
            paper for paper in authority.selected_papers if paper[0] not in failed_ids
        )
        if not skipped or len(survivors) < 2:
            raise

        effective = rebind_review_authority(authority, survivors)
        progress_stages.clear()
        last_sequence = 0
        result, replayed = execute(effective)

    return ReviewGenerationExecution(
        result=result,
        authority=effective,
        replayed=replayed,
        progress_stages=(
            _PROGRESS_ORDER if replayed else tuple(progress_stages)
        ),
        skipped_papers=skipped,
    )


__all__ = [
    "GenerationBoundary",
    "GenerationContractError",
    "GenerationIntentActive",
    "ReviewGenerationExecution",
    "ReviewGenerationServices",
    "ReviewRuntimeRegistry",
    "RuntimeResultMissing",
    "default_review_generation_services",
    "run_review_generation",
]
