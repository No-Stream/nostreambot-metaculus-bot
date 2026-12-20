import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.live.manifest import build_prospective_manifest, live_question
from metaculus_bot.backtest.live.resolutions import refresh_resolutions, score_stored_forecasts
from metaculus_bot.backtest.manifest import Manifest, load_manifest, manifest_resolution, write_manifest
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SCORED, score_reply
from metaculus_bot.backtest.run_dir import CallRow, append_row, load_rows
from tests.backtest.backtest_fakes import _question, first_reply


class TestResolutions:
    @pytest.fixture
    def prospective(self, tmp_path: Path) -> Manifest:
        types = {101: "binary", 102: "multiple_choice", 103: "numeric", 104: "discrete", 105: "binary", 106: "binary"}
        for qid in types:
            (tmp_path / f"{qid}.jsonl").write_text(
                json.dumps({"qid": qid, "post_id": qid + 100, "timestamp": "2026-12-05T12:05:42+00:00"})
            )

        def fetch(post: int, qid: int) -> MetaculusQuestion:
            question = _question(qid, post, types[qid], "original")
            question.resolution_string = None
            return question

        manifest = build_prospective_manifest(list(types), archive_dir=tmp_path, fetch=fetch, now=datetime.now(UTC))
        write_manifest(manifest, tmp_path / "manifest.json")
        return manifest

    def test_refresh_preserves_inputs(self, prospective: Manifest, tmp_path: Path) -> None:
        answers = {101: "no", 102: "B", 103: "55.5", 104: "above_upper_bound", 105: None, 106: "annulled"}
        questions = {entry.question_id: live_question(entry) for entry in prospective.questions}

        def fetch(post: int, qid: int) -> MetaculusQuestion:
            question = questions[qid]
            question.question_text = "edited"
            question.resolution_string = answers[qid]
            return question

        assert refresh_resolutions(tmp_path, fetch=fetch) == {
            101: "resolved",
            102: "resolved",
            103: "resolved",
            104: "resolved",
            105: "open",
            106: "annulled",
        }
        entries = load_manifest(tmp_path / "manifest.json").questions
        assert [e.question_json for e in entries] == [e.question_json for e in prospective.questions]
        assert [e.resolution_parsed for e in entries] == [False, "B", 55.5, "above_upper_bound", None, None]
        assert entries[0].resolution_parsed is False
        for entry in entries:
            assert entry.api_resolution_string == answers[entry.question_id]
            assert entry.resolution_raw == (answers[entry.question_id] or "")

    async def test_scores_once_without_reply_or_parser(self, prospective: Manifest, tmp_path: Path) -> None:
        answers = {101: "yes", 102: "B", 103: "55.5", 104: "43", 105: None, 106: "ambiguous"}
        questions = {entry.question_id: live_question(entry) for entry in prospective.questions}

        def fetch(post: int, qid: int) -> MetaculusQuestion:
            question = questions[qid]
            question.resolution_string = answers[qid]
            return question

        refresh_resolutions(tmp_path, fetch=fetch)
        path = tmp_path / "calls.jsonl"
        expected = {}
        for entry in load_manifest(tmp_path / "manifest.json").questions:
            question = live_question(entry)
            qid = entry.question_id
            row = CallRow(
                qid,
                entry.qtype,
                "simple",
                "haiku",
                1,
                STATUS_FORECAST_EXTRACTED,
                "",
                forecast=0.4,
                rung="block",
                block_present=True,
            )
            if entry.resolution_parsed is not None:
                result = await score_reply(
                    question,
                    manifest_resolution(entry, question),
                    first_reply(entry.qtype, "test"),
                    MagicMock(),
                    model_name="test",
                )
                row.forecast = result.cdf if result.cdf is not None else result.forecast
                expected[qid] = result.score
            append_row(path, row)
        with patch("metaculus_bot.backtest.reply_scoring.extract_reply") as extract:
            assert score_stored_forecasts(tmp_path) == len(expected)
            assert score_stored_forecasts(tmp_path) == 0
            extract.assert_not_called()
        rows = load_rows(path)
        assert {row.question_id: row.score for row in rows if row.status == STATUS_SCORED} == expected
        assert {row.question_id for row in rows if row.status == STATUS_FORECAST_EXTRACTED} == {105, 106}
        old_score = next(row.score for row in rows if row.question_id == 101)
        answers[101] = "no"
        refresh_resolutions(tmp_path, fetch=fetch)
        assert score_stored_forecasts(tmp_path) == 1
        assert next(row.score for row in load_rows(path) if row.question_id == 101) != old_score
        assert score_stored_forecasts(tmp_path) == 0
