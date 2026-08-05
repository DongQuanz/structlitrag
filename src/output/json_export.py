"""Strict canonical JSON loading and atomic workspace-export persistence."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.application.models import WorkspaceExport
from src.output.exporter import (
    WorkspaceExportValidationError,
    _normalize_payload,
    _workspace_export_from_payload,
    validate_workspace_export,
    workspace_export_to_dict,
)

_UTF8_BOM = b"\xef\xbb\xbf"


class WorkspaceExportWriteError(OSError):
    """Stable, path-free atomic-write failure."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"workspace export write failed: {code}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        normalized_key = unicodedata.normalize("NFC", key)
        if normalized_key in value:
            raise WorkspaceExportValidationError("duplicate_json_key")
        value[normalized_key] = item
    return value


def _reject_constant(_: str) -> None:
    raise WorkspaceExportValidationError("non_finite_number")


def _parse_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise WorkspaceExportValidationError("non_finite_number")
    return parsed


def _decode_workspace_json(data: bytes) -> Mapping[str, Any]:
    if data.startswith(_UTF8_BOM):
        raise WorkspaceExportValidationError("utf8_bom_forbidden")
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise WorkspaceExportValidationError("utf8_invalid") from None
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
            parse_float=_parse_float,
        )
    except WorkspaceExportValidationError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError):
        raise WorkspaceExportValidationError("json_invalid") from None
    if not isinstance(value, Mapping):
        raise WorkspaceExportValidationError("top_level_type_invalid")
    return value


def canonical_workspace_json_bytes(export: WorkspaceExport) -> bytes:
    """Encode one validated export using the exact canonical payload rules."""
    payload = _normalize_payload(workspace_export_to_dict(export))
    try:
        text = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        raise WorkspaceExportValidationError("canonical_encoding_failed") from None
    return text.encode("utf-8")


def load_workspace_export(data: bytes | bytearray | memoryview) -> WorkspaceExport:
    """Strictly load canonical UTF-8 bytes and reproduce them byte-for-byte."""
    if not isinstance(data, bytes | bytearray | memoryview):
        raise WorkspaceExportValidationError("loader_input_type_invalid")
    supplied = bytes(data)
    value = _decode_workspace_json(supplied)
    export = _workspace_export_from_payload(value)
    if canonical_workspace_json_bytes(export) != supplied:
        raise WorkspaceExportValidationError("canonical_bytes_required")
    return export


def write_workspace_export_atomic(
    export: WorkspaceExport,
    destination: str | os.PathLike[str],
) -> None:
    """Validate, verify through the loader, then atomically replace one target."""
    canonical = canonical_workspace_json_bytes(export)
    validate_workspace_export(export)
    try:
        destination_path = Path(destination)
    except (TypeError, ValueError):
        raise WorkspaceExportWriteError("destination_invalid") from None
    parent = destination_path.parent
    descriptor: int | None = None
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=parent,
            prefix=f".{destination_path.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as file:
            descriptor = None
            file.write(canonical)
            file.flush()
            os.fsync(file.fileno())
        written = temporary_path.read_bytes()
        restored = load_workspace_export(written)
        if restored != export or canonical_workspace_json_bytes(restored) != canonical:
            raise WorkspaceExportWriteError("temporary_verification_failed")
        os.replace(temporary_path, destination_path)
        temporary_path = None
    except WorkspaceExportValidationError:
        raise WorkspaceExportWriteError("temporary_validation_failed") from None
    except WorkspaceExportWriteError:
        raise
    except OSError:
        raise WorkspaceExportWriteError("filesystem_operation_failed") from None
    except Exception:
        raise WorkspaceExportWriteError("write_verification_failed") from None
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


__all__ = [
    "WorkspaceExportWriteError",
    "canonical_workspace_json_bytes",
    "load_workspace_export",
    "write_workspace_export_atomic",
]
