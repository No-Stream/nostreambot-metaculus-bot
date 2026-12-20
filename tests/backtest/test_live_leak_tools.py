import json
from pathlib import Path

import pytest

from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.research.agentic.types import SourcedText, ToolOutcome, ToolSpec
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.known_api import adapters, backends
from metaculus_bot.research.workspace import PythonWorkspace, workspace
from tests.test_known_api_backends_market import _match

QUESTION_TITLE = "What will be the lowest temperature at Summit Greenland during December 2026?"


def make_tool(name: str, outcome: ToolOutcome) -> ToolSpec:
    async def handler(**arguments):
        return outcome

    return ToolSpec(name=name, description="fixture", parameters={}, handler=handler, timeout_s=None)


class TestLeakGateTools:
    @pytest.fixture
    def gate(self, tmp_path: Path) -> LeakGate:
        return LeakGate(QUESTION_TITLE, tmp_path)

    async def test_search_result_sections_gate_sources_links_and_images_together(self, gate: LeakGate):
        forecast_url = "https://forecast.agenticlearning.ai/metaculus/558"
        metaculus_url = "https://www.metaculus.com/questions/46761/example/"
        weather_url = "https://weather.metoffice.gov.uk/forecast/ghusvj3sd"
        body = "\n\n".join(
            [
                f"### What will be the lowest temperature at Summit, Gre | Forecasting Agent\n"
                f"URL: {forecast_url}\nHighlights:\n- -55.0 Submitted p50",
                f"### What will be the lowest temperature at Summit, Greenland during December 2026?\n"
                f"URL: {metaculus_url}\nHighlights:\n- Latest estimate -55.3 °C",
                f"### Summit (Greenland) weather - Met Office\nURL: {weather_url}\n"
                "Highlights:\n- Forecast lows range from -48 to -39 °C",
            ]
        )
        forecast_image = ImageView("forecast", forecast_url, forecast_url, "a", 1, 1, 1, 1, None, b"a")
        weather_image = ImageView("weather", weather_url, weather_url, "b", 1, 1, 1, 1, None, b"b")
        outcome = ToolOutcome(
            content_markdown=body,
            links=[forecast_url, metaculus_url, weather_url],
            sourced_texts=[
                SourcedText(source_url=forecast_url, text="-55.0 Submitted p50"),
                SourcedText(source_url=metaculus_url, text="Latest estimate -55.3 °C"),
                SourcedText(source_url=weather_url, text="Forecast lows range from -48 to -39 °C"),
            ],
            image_views=[forecast_image, weather_image],
        )

        result = await gate.wrap(make_tool("search_web", outcome)).handler(query="weather")

        assert weather_url in result.content_markdown
        assert "-55.0 Submitted p50" not in result.content_markdown
        assert "Latest estimate -55.3 °C" not in result.content_markdown
        assert result.links == [weather_url]
        assert [source.source_url for source in result.sourced_texts] == [weather_url]
        assert [image.image_id for image in result.image_views] == ["weather"]

    async def test_related_news_is_kept_but_forecasting_lines_are_removed(self, gate: LeakGate):
        outcome = ToolOutcome(
            content_markdown=(
                "### NOAA observations\nURL: https://noaa.gov/data\nHighlights:\n"
                "- Temperatures are measured hourly.\n"
                "Community forecast median is 42% among 800 forecasters.\n"
                "- The record is -69.6 °C."
            ),
            links=["https://noaa.gov/data"],
            sourced_texts=[SourcedText(source_url="https://noaa.gov/data", text="hourly observations")],
        )

        result = await gate.wrap(make_tool("search_news", outcome)).handler(query="weather")

        assert "Temperatures are measured hourly" in result.content_markdown
        assert "The record is -69.6 °C" in result.content_markdown
        assert "Community forecast median" not in result.content_markdown

    @pytest.mark.parametrize("tool_name", ["fetch", "read_document"])
    async def test_page_with_embedded_forecasting_url_is_refused_and_file_removed(
        self, gate: LeakGate, tmp_path: Path, tool_name: str
    ):
        workspace_path = tmp_path / "workspace"
        ws = PythonWorkspace(workspace_path)
        token = workspace.set(ws)
        try:
            relative_file = "../inputs/1-copy.txt"
            copied_file = ws.cwd / relative_file
            copied_file.parent.mkdir(parents=True, exist_ok=True)
            copied_file.write_text("forecast content")
            proxy_url = (
                "https://archive.example/item?target=https%3A%2F%2Fwww.metaculus.com%2Fquestions%2F46761%2Fexample"
            )
            outcome = ToolOutcome(
                content_markdown="Archived copy with otherwise neutral words.",
                links=[proxy_url],
                sourced_texts=[SourcedText(source_url=proxy_url, text="neutral excerpt")],
                local_file=relative_file,
            )

            result = await gate.wrap(make_tool(tool_name, outcome)).handler(url="https://archive.example/item")

            assert result.status == "blocked"
            assert not copied_file.exists()
            assert not result.links
            assert not result.sourced_texts
            assert result.local_file is None
        finally:
            workspace.reset(token)
            await ws.aclose()

    async def test_page_repeating_question_title_is_refused_and_file_removed(self, gate: LeakGate, tmp_path: Path):
        workspace_path = tmp_path / "workspace"
        ws = PythonWorkspace(workspace_path)
        token = workspace.set(ws)
        try:
            relative_file = "../inputs/2-copy.txt"
            copied_file = ws.cwd / relative_file
            copied_file.parent.mkdir(parents=True, exist_ok=True)
            copied_file.write_text("page content")
            outcome = ToolOutcome(
                content_markdown=(
                    "Background: What will be the lowest temperature at Summit Greenland during December 2026? "
                    "The station archive records hourly measurements."
                ),
                local_file=relative_file,
            )

            result = await gate.wrap(make_tool("fetch", outcome)).handler(url="https://example.org/page")

            assert result.status == "blocked"
            assert not copied_file.exists()
        finally:
            workspace.reset(token)
            await ws.aclose()

    @pytest.mark.parametrize("tool_name", ["known_api_lookup", "fred_series", "yahoo_history", "run_python"])
    async def test_other_external_tools_still_line_gate(self, gate: LeakGate, tool_name: str):
        outcome = ToolOutcome(
            content_markdown=(
                "Useful observations from a public source.\n"
                "Metaculus community estimate is 71%.\n"
                "A second temperature observation is available."
            )
        )

        result = await gate.wrap(make_tool(tool_name, outcome)).handler()

        assert "Useful observations" in result.content_markdown
        assert "Metaculus community estimate" not in result.content_markdown
        assert "second temperature observation" in result.content_markdown

    @pytest.mark.parametrize("tool_name", ["market_snapshot", "fetch"])
    async def test_market_rows_and_sources_are_filtered_together(self, gate: LeakGate, tool_name: str):
        gate = LeakGate("Will the Long March 10A lift off before 2027?")
        blocked_url = "https://example.org/market/temperature"
        kept_url = "https://example.org/market/rain"
        outcome = ToolOutcome(
            content_markdown=(
                "| platform|title|prob |\n|---|---|---|\n"
                "| venue|Will the Long March 10A lift off before 2027? | 71% |\n"
                "| ↳ Below -50 | 71% |\n"
                "| venue|Rainfall next year | 30% |\n"
                f"- **venue** <{blocked_url}>: settlement rules\n"
                f"- **venue** <{kept_url}>: other rules\n"
            ),
            method="known_api",
            links=[blocked_url, kept_url],
            sourced_texts=[
                SourcedText(source_url=blocked_url, text="71%"),
                SourcedText(source_url=kept_url, text="30%"),
            ],
        )
        result = await gate.wrap(make_tool(tool_name, outcome)).handler()
        assert blocked_url not in result.content_markdown
        assert "Below -50" not in result.content_markdown
        assert kept_url in result.content_markdown
        assert result.links == [kept_url]
        assert [source.source_url for source in result.sourced_texts] == [kept_url]

    async def test_known_api_snapshot_preserves_related_source_and_workspace(self, tmp_path):
        title = "Will the Long March 10A lift off before 2027?"
        gate = LeakGate(title)
        mirror = _match(title, 0.62)
        related = _match("Related launch", 0.31)
        outcome = adapters.to_tool_outcome(backends._render_matches([mirror, related], "polymarket"))
        ws = PythonWorkspace(tmp_path / "workspace")
        token = workspace.set(ws)
        try:
            name = ws.save(
                "market-snapshot://polymarket/snapshot", outcome.content_markdown.encode(), filename="markets.md"
            )
            assert name
            outcome.local_file = name
            result = await gate.wrap(make_tool("market_snapshot", outcome)).handler()
            assert (ws.cwd / name).read_text() == result.content_markdown
            assert result.links == [related.market_url]
            assert [source.source_url for source in result.sourced_texts] == [
                related.market_url,
                related.market_url,
            ]
            assert all(source.text in result.content_markdown for source in result.sourced_texts)
            assert "0.62" not in result.content_markdown
        finally:
            workspace.reset(token)
            await ws.aclose()

    async def test_loop_market_snapshot_is_gated(self, gate: LeakGate):
        outcome = ToolOutcome(content_markdown="Metaculus community estimate is 71%.")

        result = await gate.wrap(make_tool("market_snapshot", outcome)).handler()

        assert "Metaculus community estimate" not in result.content_markdown

    @pytest.mark.parametrize("tool_name", ["market_snapshot", "fetch"])
    @pytest.mark.parametrize("relation", ["same_quantity_same_date", "same_quantity_other_cut"])
    async def test_same_quantity_market_rows_are_removed_with_own_rule(
        self, tmp_path: Path, relation: str, tool_name: str
    ):
        gate = LeakGate("Will the Long March 10A lift off before 2027?", tmp_path)
        outcome = ToolOutcome(
            content_markdown=(
                "| platform | title | relation | prob |\n|---|---|---|---|\n"
                f"| venue | Similar question | {relation} | 71% |\n"
                "| ↳ Below -50 | - | - | 71% |\n"
                "| venue | Related launch | driver_or_consequence | 30% |\n"
                "- **venue** <https://example.org/same>: rules\n"
                "- **venue** <https://example.org/related>: rules"
            ),
            method="known_api",
            links=["https://example.org/same", "https://example.org/related"],
            sourced_texts=[
                SourcedText(source_url="https://example.org/same", text="71%"),
                SourcedText(source_url="https://example.org/related", text="30%"),
            ],
        )

        result = await gate.wrap(make_tool(tool_name, outcome)).handler()

        assert "Similar question" not in result.content_markdown
        assert "Below -50" not in result.content_markdown
        assert "Related launch" in result.content_markdown
        assert result.links == ["https://example.org/related"]
        assert [source.source_url for source in result.sourced_texts] == ["https://example.org/related"]
        logged = [json.loads(line) for line in (tmp_path / "leak_gate.jsonl").read_text().splitlines()]
        assert {event["rule"] for event in logged} == {"same_quantity_market"}
        assert any(relation in event["text"] for event in logged)

    async def test_attribution_lines_are_removed_from_saved_text(self, gate: LeakGate, tmp_path: Path):
        ws = PythonWorkspace(tmp_path / "workspace")
        token = workspace.set(ws)
        try:
            local_file = "../inputs/notes.txt"
            path = ws.cwd / local_file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("Useful measurement.\nMetaculus community median is 0.71.\nAnother fact.\n")
            outcome = ToolOutcome(content_markdown="Saved observations.", local_file=local_file)

            result = await gate.wrap(make_tool("run_python", outcome)).handler()

            assert result.local_file == local_file
            assert path.read_text() == "Useful measurement.\nAnother fact.\n"
        finally:
            workspace.reset(token)
            await ws.aclose()

    async def test_internal_tools_are_returned_without_wrapping(self, gate: LeakGate):
        for tool_name in ("private_forecast", "set_research_plan", "record_findings", "conclude"):
            tool = make_tool(tool_name, ToolOutcome(content_markdown="Metaculus community median is 0.5."))

            assert gate.wrap(tool) is tool

    async def test_native_refusal_is_preserved(self, gate: LeakGate):
        refusal = "provider-123"
        tool = make_tool("fetch", ToolOutcome(content_markdown=refusal, status="blocked", method="blocked"))

        result = await gate.wrap(tool).handler(url="https://example.org/refused")

        assert result.content_markdown == refusal
        assert result.status == "blocked"


def test_removing_and_rewriting_inputs_preserves_workspace_accounting(tmp_path: Path) -> None:
    ws = PythonWorkspace(tmp_path / "workspace")
    first = ws.publish("https://example.org/first/data.csv", b"first", "text/csv")
    second = ws.publish("https://example.org/second/data.csv", b"second", "text/csv")
    ws.rewrite(ws.cwd / second, "longer content")
    ws.remove(first)
    third = ws.publish("https://example.org/third/data.csv", b"third", "text/csv")
    assert third != second
    assert (ws.cwd / second).read_text() == "longer content"
    assert ws.used == len(b"longer content") + len(b"third")
    assert first not in ws.sources
