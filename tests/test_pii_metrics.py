"""Missing prediction rows must not silently improve the PII score."""
import json
import sys

import pytest

from dialog_deid.evaluation import pii_metrics


def test_missing_prediction_counts_as_false_negative(tmp_path, monkeypatch):
    gold = tmp_path / "reference.jsonl"
    predictions = tmp_path / "predictions"
    session = predictions / "sample"
    session.mkdir(parents=True)
    output = tmp_path / "metrics.json"
    rows = [
        json.dumps({"session_id": "sample", "segment_index": i, "entities": [
            {"category": "NAME", "start_char": 0, "end_char": 4},
        ]})
        for i in range(2)
    ]
    gold.write_text("\n".join(rows))
    (session / "pred.jsonl").write_text(rows[0])
    monkeypatch.setattr(sys, "argv", ["pii_metrics", "-g", str(gold), "-p", str(predictions),
                                     "-o", str(output)])
    pii_metrics.main()
    scores = json.loads(output.read_text())
    assert scores["metrics"]["Names"] == {"tp": 1, "fp": 0, "fn": 1}
    assert scores["micro_f1"] == pytest.approx(2 / 3)
    assert scores["missing_predictions"] == 1
