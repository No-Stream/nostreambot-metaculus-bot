import json
from dataclasses import dataclass

import pytest

from metaculus_bot.backtest.live.runner import _reviewed_snapshot


@pytest.mark.parametrize("delimiter", ["\u2028", "\x85", "\f", ""])
def test_review_requires_original_and_matches_delivered_text(tmp_path, monkeypatch, delimiter):
    line = "drop" + delimiter
    original = f"keep\n{line}\r\n{line}\n"

    @dataclass
    class Snapshot:
        question_id: int = 1
        gathered_date: str = "2026-01-01"
        research: str = "keep\n"

    monkeypatch.setattr("metaculus_bot.backtest.live.runner.load_snapshot", lambda _: Snapshot())
    review = {
        "status": "reviewed",
        "reviewer": "a",
        "notes": "",
        "remove_lines": [line],
        "review_input": original,
    }
    (tmp_path / "redaction_review.json").write_text(json.dumps(review))
    with pytest.raises(ValueError, match="Missing original"):
        _reviewed_snapshot(tmp_path, 1)
    (tmp_path / "review_input.md").write_text(original)
    assert _reviewed_snapshot(tmp_path, 1).research == "keep\n"
    _reviewed_snapshot(tmp_path, 1, resumed=True)
    monkeypatch.setattr("metaculus_bot.backtest.live.runner.load_snapshot", lambda _: Snapshot(research="edited"))
    with pytest.raises(ValueError, match="briefing changed"):
        _reviewed_snapshot(tmp_path, 1)
    with pytest.raises(ValueError, match="briefing changed"):
        _reviewed_snapshot(tmp_path, 1, resumed=True)
    review["review_input"] = "edited"
    (tmp_path / "redaction_review.json").write_text(json.dumps(review))
    with pytest.raises(ValueError, match="Review input changed"):
        _reviewed_snapshot(tmp_path, 1)
