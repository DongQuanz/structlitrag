"""Pure dimension-query policy shared by product retrieval and evaluation."""

from __future__ import annotations

from src.dimensions import CANONICAL_DIMENSIONS

QUERY_POLICY_VERSION = "dimension-retrieval-v1"

DIMENSION_QUERIES: dict[str, str] = dict(
    zip(
        CANONICAL_DIMENSIONS,
        (
            "{topic}: research problem, challenge, motivation, gap in literature",
            "{topic}: proposed method, model architecture, algorithm, approach",
            "{topic}: dataset, benchmark, evaluation data, corpus, experimental setup",
            (
                "{topic}: experimental results, quantitative performance metrics, accuracy, "
                "SOTA benchmark comparison, ablation study, improvement, outperforms baseline"
            ),
            "{topic}: limitations, future work, weaknesses, drawbacks, scope",
        ),
        strict=True,
    )
)

VALID_DIMENSIONS = list(CANONICAL_DIMENSIONS)


def build_dimension_query(topic: str, dimension: str) -> str:
    """Build the accepted semantic query for one review dimension."""

    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic cannot be empty")
    if dimension not in DIMENSION_QUERIES:
        raise ValueError(f"Invalid dimension '{dimension}'. Choose from: {VALID_DIMENSIONS}")
    return DIMENSION_QUERIES[dimension].format(topic=topic.strip())


__all__ = [
    "DIMENSION_QUERIES",
    "QUERY_POLICY_VERSION",
    "VALID_DIMENSIONS",
    "build_dimension_query",
]
