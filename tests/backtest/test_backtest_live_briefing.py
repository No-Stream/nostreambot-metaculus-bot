import json
from pathlib import Path
from unittest.mock import AsyncMock

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.live import briefing
from metaculus_bot.research.fetch_ladder import run_cache
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.orchestrator import Briefing
from metaculus_bot.research.provider_diagnostics import ProviderResult
from metaculus_bot.research.workspace import workspace
from tests.backtest.backtest_fakes import _question


class TestBriefing:
    async def test_snapshot_and_workspace_isolation(self, tmp_path: Path, monkeypatch):
        url = "https://example.org/file.txt"
        image = ImageView("id", url, url, "digest", 1, 1, 1, 1, None, b"pixels", (url,))
        monkeypatch.setattr(briefing, "resolution_image_views", AsyncMock(return_value=[image]))

        async def gather(question: MetaculusQuestion):
            ws = workspace.get()
            assert ws
            ws.publish(url, b"data", "text/plain", date="today")
            run_cache.put(url, run_cache.TextRead(url, "page", 200, "text/plain"), route="direct")
            assert run_cache.source_read_for(url)
            table = "| Market | Relation | Status |\n| --- | --- | --- |\n| X | same_quantity | open |\n| Y | adjacent | open |"
            return Briefing(table, [ProviderResult("prediction_market", "ok", len(table), 10)], None, [], [url])

        snapshot = await briefing.gather_and_snapshot(_question(1, 2, "binary", "Title"), tmp_path, gather=gather)
        assert not run_cache.source_read_for(url)
        loaded = briefing.load_snapshot(tmp_path)
        assert loaded == snapshot
        assert loaded.images == [image]
        assert [row["market"] for row in loaded.market_flags] == ["X"]
        first, a = briefing.arm_workspace(loaded)
        second, b = briefing.arm_workspace(loaded)
        with first, second:
            name = a.latest[url]
            (a.cwd / name).write_bytes(b"changed")
            a.sources.clear()
            assert b.sources[name] == url
            assert b.dates[name] == "today"
            assert (b.cwd / name).read_bytes() == b"data"
            assert b.used == 4

    async def test_snapshot_removes_metaculus_provider_lines_and_records_them(self, tmp_path: Path, monkeypatch):
        question = _question(1, 2, "binary", "What does Metaculus expect?")
        question.resolution_criteria = "Metaculus criteria use the published report."
        question.fine_print = "Metaculus details are in the question."
        dropped = [
            "Crowd estimate: METACULUS gives 0.72.\n",
            "Metaculus details are in the question.\n",
            "- https://www.metaculus.com/questions/2/\n",
        ]
        research = "\n".join(
            [
                question.question_text,
                dropped[0].rstrip(),
                question.resolution_criteria,
                dropped[1].rstrip(),
                "Other evidence.",
                dropped[2].rstrip(),
            ]
        )
        monkeypatch.setattr(briefing, "resolution_image_views", AsyncMock(return_value=[]))

        async def gather(question: MetaculusQuestion):
            return Briefing(research, [], None, [], [])

        snapshot = await briefing.gather_and_snapshot(question, tmp_path, gather=gather)
        data = json.loads((tmp_path / "briefing.json").read_text())

        assert (
            snapshot.research
            == "\n".join([question.question_text, question.resolution_criteria, "Other evidence."]) + "\n"
        )
        assert data["metaculus_briefing_lines_dropped"] == 3
        assert data["metaculus_briefing_dropped_text"] == [line.rstrip("\n") for line in dropped]
        assert snapshot.flags()["metaculus_briefing_lines_dropped"] == 3

    async def test_resume_filters_old_briefing_in_memory(self, tmp_path: Path):
        question = _question(1, 2, "binary", "What does Metaculus expect?")
        question.resolution_criteria = "Metaculus criteria use the published report."
        unfiltered = "\n".join(
            [
                question.question_text,
                "Crowd estimate: Metaculus gives 0.72.",
                question.resolution_criteria,
                "Other evidence.",
            ]
        )
        (tmp_path / "workspace").mkdir()
        (tmp_path / "briefing.md").write_text(unfiltered)
        snapshot_data = {
            "question_id": question.id_of_question,
            "workspace_state": {"sources": {}, "latest": {}, "dates": {}, "content_types": {}, "used": 0},
            "images": [],
            "provider_results": [],
            "market_flags": [],
            "resolution_source_urls": [],
            "resolution_image_urls": [],
            "spend_usd": 0.0,
            "unpriced_calls": {},
            "started_utc": "started",
            "finished_utc": "finished",
        }
        (tmp_path / "briefing.json").write_text(json.dumps(snapshot_data))
        before_markdown = (tmp_path / "briefing.md").read_text()
        before_json = (tmp_path / "briefing.json").read_text()

        snapshot = await briefing.gather_and_snapshot(question, tmp_path, gather=AsyncMock())

        assert snapshot.research == "\n".join([question.question_text, question.resolution_criteria, "Other evidence."])
        assert snapshot.flags()["metaculus_briefing_lines_dropped"] == 1
        assert snapshot.metaculus_briefing_dropped_text == ["Crowd estimate: Metaculus gives 0.72."]
        assert (tmp_path / "briefing.md").read_text() == before_markdown
        assert (tmp_path / "briefing.json").read_text() == before_json
