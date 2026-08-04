from __future__ import annotations

import json

from src.application.models import GenerateReviewResult
from src.evaluation.records import UsageRecord
from src.evaluation.runner import ExecutionReceipt


def test_execution_receipt_envelopes_application_floats_as_json_text(monkeypatch) -> None:
    result = object.__new__(GenerateReviewResult)
    application_json = json.dumps(
        {
            "analysis_runs": [
                {
                    "retrieval_snapshot": [
                        {"score": 0.8123456789},
                    ]
                }
            ]
        },
        separators=(",", ":"),
    )
    monkeypatch.setattr(GenerateReviewResult, "to_json", lambda self: application_json)
    monkeypatch.setattr(
        GenerateReviewResult,
        "from_json",
        classmethod(lambda cls, text: result if text == application_json else None),
    )

    receipt = ExecutionReceipt(
        result=result,
        fixture=None,
        usage=UsageRecord.not_executed(),
    )
    encoded = receipt.canonical_bytes()
    retained = json.loads(encoded)

    assert retained["result"] == application_json
    assert isinstance(retained["result"], str)
    restored = ExecutionReceipt.from_json(encoded)
    assert restored.result is result
