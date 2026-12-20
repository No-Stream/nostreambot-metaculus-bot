import json
from datetime import UTC, datetime
from pathlib import Path

from metaculus_bot.backtest.live import briefing
from metaculus_bot.backtest.live.archive import build_archive
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.research.workspace import PythonWorkspace
from tests.backtest.backtest_fakes import _question


class TestBriefingLeakControl:
    def test_source_sections_and_protected_question(self, tmp_path):
        title = "Will the Long March 10A lift off before 2027?"
        faq = "https://www.metaculus.com/faq/#definitions"
        question = _question(12, 99, "binary", title).model_copy(
            update={"fine_print": f"See [FAQ]({faq})", "close_time": datetime(2026, 12, 1, tzinfo=UTC)}
        )
        research = f"""### Web Research (Google Search via Gemini)
[Other](https://metaculus.com/q)
### Web Research (Native Search)
[{title}](https://example.org)
### News Articles (AskNews)
Community median: 0.61 from 800 forecasters.
Related news
### Resolution Source Snapshot
Reference: {faq}"""
        record = {
            "run_mode": "tournament",
            "timestamp": "2026-11-30T00:00:00Z",
            "post_id": 99,
            "research_text": research,
        }
        (tmp_path / "latest").mkdir()
        (tmp_path / "latest/12.json").write_text(json.dumps(dict(record, source="artifact")))
        snapshot = build_archive(question, tmp_path / "brief", tmp_path / "by_qid")
        assert snapshot.flags()["provider_source_hit"]
        assert [h["provider"] for h in snapshot.flags()["provider_source_hits"]] == ["gemini_search", "native_search"]
        assert snapshot.metaculus_briefing_lines_dropped == 1
        assert snapshot.research.splitlines()[2:] == [
            "## News Articles (AskNews)",
            "Related news",
            "",
            "---",
            "",
            "## Resolution Source Snapshot",
            f"Reference: {faq}",
        ]

    def test_arm_copy_removes_a_forecast_page_without_mutating_the_saved_workspace(self, tmp_path: Path) -> None:
        original_workspace = PythonWorkspace(tmp_path / "briefing" / "workspace")
        source_url = "https://www.metaculus.com/questions/46827/"
        source_name = original_workspace.publish(source_url, b"Forecast data", "text/plain")
        source_path = original_workspace.cwd / source_name
        snapshot = briefing.BriefingSnapshot(
            question_id=47085,
            research="",
            workspace_dir=original_workspace.path,
            workspace_state={
                "sources": original_workspace.sources,
                "latest": original_workspace.latest,
                "dates": original_workspace.dates,
                "content_types": original_workspace.content_types,
                "used": original_workspace.used,
            },
            images=[],
            provider_results=[],
            market_flags=[],
            spend_usd=0.0,
            unpriced_calls={},
            started_utc="",
            finished_utc="",
        )
        gate = LeakGate("Will the question resolve?", tmp_path / "sessions" / "simple")

        temp, arm_workspace = briefing.arm_workspace(snapshot, gate=gate)
        with temp:
            assert not (arm_workspace.cwd / source_name).exists()
            assert source_path.read_text() == "Forecast data"
            assert gate.count == 1
