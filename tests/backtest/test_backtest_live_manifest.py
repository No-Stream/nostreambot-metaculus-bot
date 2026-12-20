import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from forecasting_tools.data_models.questions import MetaculusQuestion, QuestionState

from metaculus_bot.backtest.live.manifest import build_prospective_manifest, live_question
from metaculus_bot.backtest.manifest import load_manifest, write_manifest
from tests.backtest.backtest_fakes import FakeRound, write_fake_round


class TestProspectiveManifest:
    @pytest.fixture
    def archive(self, tmp_path: Path) -> FakeRound:
        archive = write_fake_round(tmp_path)
        for qid in (101, 102):
            records = [
                {"qid": qid, "on_post": qid + 100, "timestamp": "2026-12-05T12:08:36Z"},
                {"qid": qid, "post_id": 999, "timestamp": "2026-12-05T12:05:42+00:00"},
            ]
            (archive.archive_dir / f"{qid}.jsonl").write_text("\n".join(map(json.dumps, records)))
        return archive

    def test_round_trip_keeps_closed_question_and_background(self, archive: FakeRound, tmp_path: Path) -> None:
        now = datetime.now(UTC)

        def fetch(post_id: int, qid: int) -> list[MetaculusQuestion]:
            questions = archive.fetch(post_id, qid)
            assert isinstance(questions, list)
            for question in questions:
                question.state = QuestionState.CLOSED
                question.resolution_string = None
            return questions

        manifest = build_prospective_manifest([102], archive_dir=archive.archive_dir, fetch=fetch, now=now)
        assert archive.fetch_calls == [(202, 102)]
        path = tmp_path / "manifest.json"
        write_manifest(manifest, path)
        (entry,) = load_manifest(path).questions
        assert entry.resolution_parsed is entry.api_resolution_string is None
        assert datetime.fromisoformat(entry.archive_timestamp) == now
        expected = next(q for q in fetch(202, 102) if q.id_of_question == 102)
        assert live_question(entry).to_json() == expected.to_json()

    def test_rejects_known_answer(self, archive: FakeRound) -> None:
        with pytest.raises(ValueError, match="101"):
            build_prospective_manifest(
                [101], archive_dir=archive.archive_dir, fetch=archive.fetch, now=datetime.now(UTC)
            )
