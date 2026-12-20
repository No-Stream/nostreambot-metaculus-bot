import json
import time
from unittest.mock import AsyncMock, Mock

import pytest
from forecasting_tools import BinaryQuestion

from metaculus_bot.backtest.experiments.research_protocol import RESEARCH_PROTOCOL
from metaculus_bot.backtest.live.briefing import BriefingSnapshot
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.backtest.live.session import LiveDeps, LiveOptions, run_session
from metaculus_bot.constants import EXA_API_KEY_ENV
from metaculus_bot.research.agentic import tools
from metaculus_bot.research.agentic.tool_backends import _format_exa_results
from metaculus_bot.research.agentic.types import ToolOutcome
from tests.agentic_fakes import FakeLlm, response, tool_call, tool_spec
from tests.backtest.backtest_fakes import _question, first_reply
from tests.backtest.test_research_rigor_protocol import batch, plan


class TestLeakGate:
    @pytest.fixture
    def gate(self, tmp_path):
        return LeakGate("What will be the lowest temperature at Summit, Greenland during December 2026?", tmp_path)

    def test_two_distinct_shingles(self, gate):
        assert gate.rule("What will be the lowest temperature at Summit, Gre | Forecasting Agent") == "title"
        assert gate.rule("Lowest temperature at Summit Greenland during December") == "title"
        assert gate.rule("Lowest temperature at Summit Greenland during") is None
        assert gate.rule("The Met Office forecasts snow at Summit, Greenland") is None

    @pytest.mark.parametrize("host", ["llmodds.com", "vortavor.com", "asturna.com"])
    def test_agent_forecast_urls(self, gate, host):
        assert gate.rule(f"https://{host}/questions/46732") == "url"

    def test_related_market_urls(self, gate):
        assert gate.rule("https://polymarket.com/event/related") is None

    def test_embedded_domain(self, gate):
        assert gate.rule("https://proxy.org/?next=https%253A%252F%252Fwww.metaculus.com%252Fq") == "url"
        assert gate.rule("https://notmetaculus.com/") is None

    @pytest.mark.parametrize(
        "line",
        [
            "Crowd probabilities — exact question",
            "Crowd Forecasting Data",
            "535 forecasters",
            "Latest estimate -55.3 °C",
            "-55.0 Submitted p50",
            "Good Judgment Open",
            "INFER",
        ],
    )
    def test_attribution(self, gate, line):
        assert gate.line_rule(line) == "attribution"

    def test_resuming_preserves_prior_drops(self, gate, tmp_path):
        gate.lines("Crowd forecast 50%", "first")
        resumed = LeakGate("Question", tmp_path)
        resumed.lines("Latest estimate 55%", "second")
        records = (tmp_path / "leak_gate.jsonl").read_text().splitlines()
        assert [json.loads(record)["location"] for record in records] == ["first", "second"]

    def test_line_log(self, gate, tmp_path):
        kept = 'File "/home/jan/workspace/metaculus-bot/main.py"\nPolymarket prices for related events\n'
        removed = "The Metaculus community median was -55.3 °C"
        assert gate.lines(kept + removed, "python") == kept
        assert gate.count == 1
        assert json.loads((tmp_path / "leak_gate.jsonl").read_text())["text"] == removed


class TestModelExposure:
    @pytest.mark.parametrize("arm", ["simple", "rigor"])
    async def test_every_model_request(self, arm, tmp_path, monkeypatch):
        title = "What will be the lowest temperature at Summit, Greenland during December 2026?"
        question = _question(1, 2, "binary", title)
        assert isinstance(question, BinaryQuestion)
        assert question.id_of_question is not None
        workspace = tmp_path / "briefing" / "workspace"
        workspace.mkdir(parents=True)
        snapshot = BriefingSnapshot(
            question_id=question.id_of_question,
            research="sample",
            workspace_dir=workspace,
            workspace_state={"sources": {}, "latest": {}, "dates": {}, "content_types": {}, "used": 0},
            images=[],
            provider_results=[],
            market_flags=[],
            spend_usd=0,
            unpriced_calls={},
            started_utc="started",
            finished_utc="finished",
        )
        leak = "The Metaculus community median was -55.3 °C"
        python = AsyncMock(return_value=ToolOutcome(content_markdown=f"{leak}\nobserved-42", method="python"))
        monkeypatch.setattr("metaculus_bot.forecaster.python_tool.run_python", python)
        mirror = "https://example.org/copied"
        station = "https://example.org/station"
        search = [
            {"title": title, "url": mirror, "highlights": ["median-55.3"]},
            {"title": "Summit station", "url": station, "highlights": ["measured-50.5"]},
        ]
        monkeypatch.setenv(EXA_API_KEY_ENV, "test")
        monkeypatch.setattr(tools, "_call_exa_search", AsyncMock(return_value=search))
        script = [batch(plan())] if arm == "rigor" else []
        script += [
            batch(
                tool_call("loop", "run_python", {"code": "print(42)"}),
                tool_call("failed", "fetch", {"url": "https://example.org"}),
                tool_call("search", "search_web", {"query": "Summit observations"}),
            ),
            response("report"),
        ]
        if arm == "rigor":
            script.append(response("stop"))
        script += [
            batch(tool_call("continuation", "run_python", {"code": "print(42)"})),
            response(first_reply("binary", "final")),
        ]
        llm = FakeLlm(script)
        deps = LiveDeps(
            build_tools=lambda *a, **kw: [
                tool_spec("run_python", python),
                tool_spec("fetch", AsyncMock(side_effect=ValueError(leak))),
                tool_spec("search_web", tools.search_web),
            ],
            llm_call_for=lambda config: llm,
            parser_factory=Mock(),
            now=time.monotonic,
        )
        result = await run_session(
            question,
            snapshot,
            arm,
            deps=deps,
            options=LiveOptions(RESEARCH_PROTOCOL, None, "low", 100, 1),
            directory=tmp_path,
        )
        assert python.await_count == 2
        for request in llm.calls:
            sent = json.dumps(request, ensure_ascii=False)
            assert all(token not in sent for token in (leak, mirror, "median-55.3"))
        if arm == "rigor":
            archive = json.loads((tmp_path / "protocol_archive.json").read_text())
            assert {item["source_url"] for item in archive["delivered_evidence"].values()} == {station}
        assert json.dumps(llm.calls[-1]).count("observed-42") >= 2
        drops = (tmp_path / "leak_gate.jsonl").read_text().splitlines()
        assert result.final_row.extra["leak_count"] == len(drops)
        assert {json.loads(drop)["rule"] for drop in drops} == {"title", "attribution"}


class TestNewsAndImages:
    async def test_news_without_article_url_drops_entire_matching_item(self):
        title = "What will be the lowest temperature at Summit, Greenland during December 2026?"
        gate = LeakGate(title)
        news = ToolOutcome(
            content_markdown=f"### {title}\nSource: Wire\nSummary: -55.3 °C\n\n### Weather\nSource: NOAA\nSummary: -50.5 °C"
        )
        result = await gate.wrap(tool_spec("search_news", AsyncMock(return_value=news))).handler(query="Summit")
        assert "-55.3" not in result.content_markdown
        assert "-50.5" in result.content_markdown

    async def test_image_request_removes_forecasting_site_before_acquisition(self):
        gate = LeakGate("Summit")
        weather = {"url": "https://noaa.gov/chart.png"}
        blocked = {"url": "https://www.metaculus.com/chart.png"}
        read = AsyncMock(return_value=ToolOutcome(content_markdown="chart"))
        await gate.wrap(tool_spec("view_image", read)).handler(images=[blocked, weather])
        read.assert_awaited_once_with(images=[weather])


def test_blank_line_title_first_result_is_checked_as_a_whole():
    title = "What will be the lowest temperature at Summit Greenland during December 2026?"
    gate = LeakGate(title)
    body = _format_exa_results(
        [
            {
                "title": "What will be the lowest temperature at Summit Greenland\n\nduring December 2026?",
                "url": "https://example.org/forecast",
                "highlights": ["Forecast value 55"],
            },
            {
                "title": "Station observations",
                "url": "https://example.org/station",
                "highlights": ["Measured value 42"],
            },
        ]
    )
    filtered = gate._search(ToolOutcome(content_markdown=body), "search", {})
    assert "Forecast value 55" not in filtered
    assert "Measured value 42" in filtered
