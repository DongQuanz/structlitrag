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
    chunks = [
        {
            "paper_id": "paper-1",
            "title": "Patch Models",
            "authors": "Smith",
            "year": 2020,
            "text": "chunk text",
        }
    ]
    paper_summaries = {
        "paper-1": {
            "summary": "Uses patch-based transformer modeling.",
            "title": "Patch Models",
            "authors": "Smith",
            "year": 2020,
        }
    }
    synthesis = "A synthesis paragraph with enough context [Smith2020]."
    retrieve_calls: list[dict[str, Any]] = []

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

    def fake_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
        retrieve_calls.append(kwargs)
        return chunks

    monkeypatch.setattr(query, "retrieve", fake_retrieve)
    monkeypatch.setattr(
        query,
        "extract_per_paper",
        lambda *_args, **_kwargs: paper_summaries,
    )
    monkeypatch.setattr(
        query,
        "synthesize_dimension",
        lambda *_args, **_kwargs: synthesis,
    )

    query.main()

    output = json.loads(
        (tmp_path / "vision_transformer_Method.json").read_text(encoding="utf-8")
    )
    assert retrieve_calls == [
        {
            "topic": "vision transformer",
            "dimension": "Method",
            "index_dir": "data/index",
            "chunks_path": "data/chunks/chunks.json",
            "top_k": 5,
        }
    ]
    assert output == {
        "topic": "vision transformer",
        "dimension": "Method",
        "top_k": 5,
        "n_papers": 1,
        "paper_summaries": paper_summaries,
        "synthesis": synthesis,
    }
    assert "SYNTHESIS - METHOD" in capsys.readouterr().out
