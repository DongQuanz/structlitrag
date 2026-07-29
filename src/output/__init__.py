"""Output artifacts for StructLitRAG."""

from .matrix_builder import (
    CANONICAL_DIMENSIONS,
    LITERATURE_MATRIX_SCHEMA_VERSION,
    LiteratureMatrix,
    MatrixCell,
    MatrixRow,
    build_literature_matrix,
    to_display_rows,
)

__all__ = [
    "CANONICAL_DIMENSIONS",
    "LITERATURE_MATRIX_SCHEMA_VERSION",
    "LiteratureMatrix",
    "MatrixCell",
    "MatrixRow",
    "build_literature_matrix",
    "to_display_rows",
]
