import asyncio
import json
from pathlib import Path

from forecasting_tools import GeneralLlm

from metaculus_bot.backtest.live import briefing
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.prompts import outside_venue_market_odds_requested, web_research_prompt
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.provider_diagnostics import ProviderResult
from metaculus_bot.research.section_format import provider_header
from metaculus_bot.research.workspace import PythonWorkspace
from tests.backtest.backtest_fakes import _question


class TestBriefingLeakControl:
    async def test_source_hit_drops_its_provider_section_and_keeps_related_news(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        question = _question(
            47085,
            46827,
            "multiple_choice",
            'Which AI lab will have the top-scoring model on the Arena "Creative Writing" leaderboard on January 1, 2027?',
        )
        native = provider_header("gemini_search")
        native += (
            "\n### Crowd Forecasting Data\n* **Metaculus:** the recorded community forecast was "
            "Anthropic 49.7%, Google 36.9%, OpenAI 6.2%, and Other 2.8%. "
            "[Exact question](https://www.metaculus.com/questions/46827/)\n"
        )
        native += "\n### Sources\n[1] metaculus.com — https://www.metaculus.com/questions/46827/\n"
        native_search = provider_header("native_search") + "\nA result with a forecast title was returned.\n"
        news = (
            provider_header("asknews")
            + "\nA related news report describes the leaderboard. [Article](https://example.org/related)\n"
        )
        news += "\n---\n\nHistorical results provide a separate comparison.\n"
        market = provider_header("prediction_market") + "\nA market on the same quantity was observed.\n"
        research = "\n\n---\n\n".join((native, native_search, news, market))
        monkeypatch.setattr(briefing, "resolution_image_views", lambda _urls: _no_images())

        async def gather(_question):
            return briefing.Briefing(
                research,
                [
                    ProviderResult("gemini_search", "ok", len(native), 1),
                    ProviderResult(
                        "native_search",
                        "ok",
                        len(native_search),
                        1,
                        details={"annotations": [{"title": "Question forecast", "url": "https://metaculus.com/q/"}]},
                    ),
                    ProviderResult("asknews", "ok", len(news), 1),
                    ProviderResult("prediction_market", "ok", len(market), 1),
                ],
                None,
                [],
                [],
            )

        snapshot = await briefing.gather_and_snapshot(question, tmp_path, gather=gather)
        saved = json.loads((tmp_path / "briefing.json").read_text())

        assert "Anthropic 49.7%" not in snapshot.research
        assert "A result with a forecast title" not in snapshot.research
        assert "A related news report" in snapshot.research
        assert "Historical results provide a separate comparison." in snapshot.research
        assert market in snapshot.research
        assert snapshot.flags()["provider_source_hit"] is True
        assert saved["provider_source_hits"]

    async def test_provider_without_sources_is_line_gated_and_question_text_is_protected(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        question = _question(47085, 46827, "multiple_choice", "Will a listed model win the tournament?")
        research = "\n".join(
            (
                provider_header("custom"),
                question.question_text,
                "Community median: 0.61 from 800 forecasters.",
                "The question has a long forecast horizon.",
            )
        )
        monkeypatch.setattr(briefing, "resolution_image_views", lambda _urls: _no_images())

        async def gather(_question):
            return briefing.Briefing(
                research,
                [ProviderResult("custom", "ok", len(research), 1)],
                None,
                [],
                [],
            )

        snapshot = await briefing.gather_and_snapshot(question, tmp_path, gather=gather)
        saved = json.loads((tmp_path / "briefing.json").read_text())

        assert question.question_text in snapshot.research
        assert "Community median" not in snapshot.research
        assert "The question has a long forecast horizon." in snapshot.research
        assert saved["providers_without_source_list"] == ["custom"]
        assert snapshot.flags()["briefing_leak_count"] == 1

    async def test_orchestrators_scope_prompt_suppression_independently(self) -> None:
        llm = GeneralLlm(model="test/model", temperature=0.0)
        bench = ResearchOrchestrator(
            default_llm=llm,
            summarizer_llm=llm,
            suppress_outside_venue_market_odds=True,
        )
        production = ResearchOrchestrator(default_llm=llm, summarizer_llm=llm)
        observed: dict[str, str] = {}

        async def render(name: str) -> str:
            research = web_research_prompt("Question", resolution_criteria="Rule", fine_print="")
            observed[name] = research
            return research

        async def run(orchestrator: ResearchOrchestrator, name: str) -> None:
            await orchestrator._run_providers_parallel(
                _question(1 if name == "bench" else 2, 1, "binary", "Question"),
                [(lambda _question: render(name), "custom")],
            )

        await asyncio.gather(run(bench, "bench"), run(production, "production"))

        assert observed["bench"] != observed["production"]
        assert outside_venue_market_odds_requested() is True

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


async def _no_images():
    return []
