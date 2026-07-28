from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import query


def test_query_main_writes_sprint2_output_json(
    monkeypatch: Any,
    tmp_path: Path,
    capsys: Any,
) -> None:
    paper_summaries = {
        "paper-1": {
            "summary": "Uses patch-based transformer modeling.",
            "title": "Patch Models",
            "authors": "Smith",
            "year": 2020,
        }
    }
    synthesis = "A validated synthesis paragraph with enough context [Smith2020]."
    synthesis_outcome = {
        "synthesis": synthesis,
        "status": "success",
        "generation_mode": "claude_sonnet",
        "contract_compliant": True,
        "fallback_reason": None,
        "warnings": [],
        "citations_validated": True,
        "citation_registry": [
            {"paper_id": "paper-1", "grounding_key": "Smith2020", "render_number": 1}
        ],
        "validation_failures": [],
        "observed_word_count": 151,
        "observed_sentence_count": 4,
        "observed_citations": ["[Smith2020]"],
        "unknown_citations": [],
        "citation_validation_details": {
            "sentences": [
                {
                    "index": 1,
                    "has_recognized_citation": True,
                    "has_terminal_citation": True,
                    "observed_citations": ["[Smith2020]"],
                }
            ],
            "missing_terminal_citation_indexes": [],
        },
        "model_stages": {
            "extraction": {"status": "success", "model": "haiku"},
            "synthesis": {
                "status": "success_after_repair",
                "model": "sonnet",
                "api_completed": True,
                "attempts": 2,
                "repair_attempted": True,
                "initial_validation_failures": ["missing_terminal_citation"],
                "repair_validation_failures": [],
            },
        },
    }
    service_result = {
        "topic": "vision transformer",
        "dimension": "Method",
        "top_k": 5,
        "n_papers": 1,
        "provenance_status": "available",
        "retrieval_snapshot": [
            {
                "retrieval_ref": "retrieval:0001:paper-1:0001",
                "chunk_id": "paper-1:0001",
                "paper_id": "paper-1",
                "score": 0.9,
                "text_ref": "chunk:paper-1:0001",
                "char_offset": 12,
            }
        ],
        "paper_summaries": paper_summaries,
        "citation_registry": synthesis_outcome["citation_registry"],
        "synthesis": synthesis,
        "status": "success",
        "generation_mode": "claude_sonnet",
        "contract_compliant": True,
        "fallback_reason": None,
        "warnings": [],
        "citations_validated": True,
        "validation_failures": [],
        "observed_word_count": 151,
        "observed_sentence_count": 4,
        "observed_citations": ["[Smith2020]"],
        "unknown_citations": [],
        "citation_validation_details": synthesis_outcome["citation_validation_details"],
        "model_stages": synthesis_outcome["model_stages"],
    }
    service_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        query,
        "parse_args",
        lambda: type(
            "Args",
            (),
            {
                "topic": "vision transformer",
                "dimension": "Method",
                "top_k": 5,
                "index_dir": "data/index",
                "chunks": "data/chunks/chunks.json",
                "output_dir": str(tmp_path),
            },
        )(),
    )

    def fake_run_dimension(**kwargs: Any) -> dict[str, Any]:
        assert kwargs.pop("progress_callback") is query._print_progress
        service_calls.append(kwargs)
        return service_result

    monkeypatch.setattr(query, "run_dimension", fake_run_dimension)

    query.main()

    output = json.loads((tmp_path / "vision_transformer_Method.json").read_text(encoding="utf-8"))
    assert service_calls == [
        {
            "topic": "vision transformer",
            "dimension": "Method",
            "index_dir": "data/index",
            "chunks_path": "data/chunks/chunks.json",
            "top_k": 5,
        }
    ]
    assert output == service_result
    assert output["model_stages"]["synthesis"]["status"] == "success_after_repair"
    assert output["model_stages"]["synthesis"]["attempts"] == 2
    assert output["model_stages"]["synthesis"]["repair_attempted"] is True
    captured = capsys.readouterr()
    assert "SYNTHESIS - METHOD" in captured.out
    assert captured.err == ""


def test_query_main_preserves_degraded_json_and_warns_on_stderr(
    monkeypatch: Any,
    tmp_path: Path,
    capsys: Any,
) -> None:
    fallback_text = "Context-only fallback evidence [Smith2020]."
    paper_summaries = {
        "paper-1": {
            "summary": "Uses patch-based transformer modeling.",
            "title": "Patch Models",
            "authors": "Smith",
            "year": 2020,
        }
    }
    outcome = {
        "synthesis": fallback_text,
        "status": "degraded",
        "generation_mode": "local_fallback",
        "contract_compliant": False,
        "fallback_reason": "synthesis_word_count_violation",
        "warnings": [
            "Claude synthesis was unavailable or failed validation; local fallback was returned."
        ],
        "citations_validated": False,
        "citation_registry": [
            {"paper_id": "paper-1", "grounding_key": "Smith2020", "render_number": 1}
        ],
        "validation_failures": ["word_count_below_minimum"],
        "observed_word_count": 6,
        "observed_sentence_count": 1,
        "observed_citations": ["[Smith2020]"],
        "unknown_citations": [],
        "citation_validation_details": {
            "sentences": [
                {
                    "index": 1,
                    "has_recognized_citation": True,
                    "has_terminal_citation": False,
                    "observed_citations": ["[Smith2020]"],
                }
            ],
            "missing_terminal_citation_indexes": [1],
        },
        "model_stages": {
            "extraction": {"status": "success", "model": "haiku"},
            "synthesis": {
                "status": "validation_failed",
                "model": "sonnet",
                "api_completed": True,
            },
        },
    }
    service_result = {
        "topic": "vision transformer",
        "dimension": "Method",
        "top_k": 1,
        "n_papers": 1,
        "provenance_status": "available",
        "retrieval_snapshot": [
            {
                "retrieval_ref": "retrieval:0001:paper-1:0001",
                "chunk_id": "paper-1:0001",
                "paper_id": "paper-1",
                "score": 0.9,
                "text_ref": "chunk:paper-1:0001",
                "char_offset": None,
            }
        ],
        "paper_summaries": paper_summaries,
        "citation_registry": outcome["citation_registry"],
        "synthesis": fallback_text,
        "status": "degraded",
        "generation_mode": "local_fallback",
        "contract_compliant": False,
        "fallback_reason": "synthesis_word_count_violation",
        "warnings": outcome["warnings"],
        "citations_validated": False,
        "validation_failures": ["word_count_below_minimum"],
        "observed_word_count": 6,
        "observed_sentence_count": 1,
        "observed_citations": ["[Smith2020]"],
        "unknown_citations": [],
        "citation_validation_details": outcome["citation_validation_details"],
        "model_stages": outcome["model_stages"],
    }
    monkeypatch.setattr(
        query,
        "parse_args",
        lambda: type(
            "Args",
            (),
            {
                "topic": "vision transformer",
                "dimension": "Method",
                "top_k": 1,
                "index_dir": "unused-index",
                "chunks": "unused-chunks.json",
                "output_dir": str(tmp_path),
            },
        )(),
    )
    monkeypatch.setattr(query, "run_dimension", lambda **_kwargs: service_result)

    query.main()

    output_path = tmp_path / "vision_transformer_Method.json"
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["synthesis"] == fallback_text
    assert output["status"] == "degraded"
    assert output["generation_mode"] == "local_fallback"
    assert output["contract_compliant"] is False
    assert output["fallback_reason"] == "synthesis_word_count_violation"
    assert output["citations_validated"] is False
    assert output["validation_failures"] == ["word_count_below_minimum"]
    assert output["observed_word_count"] == 6
    assert output["observed_sentence_count"] == 1
    assert output["observed_citations"] == ["[Smith2020]"]
    assert output["unknown_citations"] == []
    assert output["citation_validation_details"] == outcome["citation_validation_details"]
    assert set(
        {
            "topic",
            "dimension",
            "top_k",
            "n_papers",
            "paper_summaries",
            "synthesis",
        }
    ).issubset(output)
    assert json.loads(json.dumps(output)) == output

    captured = capsys.readouterr()
    assert "WARNING:" not in captured.out
    assert "synthesis_word_count_violation" in captured.err
    assert "normal 150-200-word synthesis contract was not satisfied" in captured.err
