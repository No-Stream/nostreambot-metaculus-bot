from pathlib import Path
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot.research import resolution_source, ts_fetch
from metaculus_bot.research.agentic import python_tool
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.fetch_ladder import run_cache
from metaculus_bot.research.known_api.tools import build_known_api_tools
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.resolution_fetch_result import FetchResult
from metaculus_bot.research.workspace import PythonWorkspace
from metaculus_bot.research.workspace import workspace as current_workspace
from tests.agentic_fakes import loop_config, response
from tests.pipeline_test_helpers import make_real_binary_question


class TestWorkspaceSeriesFiles:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_name", "arguments"),
        [
            ("fred_series", {"series_id": "DGS10", "start": "2000-01-01"}),
            ("yahoo_history", {"ticker": "TEST", "start": "2000-01-01"}),
        ],
    )
    async def test_full_series_is_available_to_python(self, tool_name, arguments, tmp_path: Path, monkeypatch):
        data = pd.Series(range(450), index=pd.date_range("2000-01-01", periods=450), dtype="float64")
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.setattr(ts_fetch, "fetch_series", lambda *args, **kwargs: data)
        workspace = PythonWorkspace(tmp_path)
        token = current_workspace.set(workspace)
        try:
            tool = next(tool for tool in build_known_api_tools(session=None) if tool.name == tool_name)
            outcome = await tool.handler(**arguments)
            assert outcome.local_file is not None
            filename = outcome.local_file
            assert len(pd.read_csv(workspace.cwd / filename)) == len(data)
            source = workspace.sources[filename]
            assert source in outcome.links
            result = await python_tool.run_python(
                f"import csv; print(sum(1 for _ in csv.DictReader(open({filename!r}))))",
                workspace,
            )
            assert result.status == "ok"
            assert result.content_markdown.splitlines()[-1] == str(len(data))
            assert workspace.sources[filename] == source
        finally:
            current_workspace.reset(token)
            await workspace.aclose()

    @pytest.mark.asyncio
    async def test_yahoo_columns_keep_distinct_workspace_files(self, tmp_path, monkeypatch):
        def fetch(spec, *args, **kwargs):
            value = 3 if spec.column == "Close" else 7
            return pd.Series([value], index=pd.to_datetime(["2020-01-01"]))

        monkeypatch.setattr(ts_fetch, "fetch_series", fetch)
        workspace = PythonWorkspace(tmp_path)
        token = current_workspace.set(workspace)
        try:
            tool = next(tool for tool in build_known_api_tools(session=None) if tool.name == "yahoo_history")
            close = await tool.handler(ticker="TEST", column="Close")
            high = await tool.handler(ticker="TEST", column="High")
            assert close.local_file != high.local_file
            assert close.local_file is not None
            assert high.local_file is not None
            assert pd.read_csv(workspace.cwd / close.local_file).iloc[0, 1] == 3
            assert pd.read_csv(workspace.cwd / high.local_file).iloc[0, 1] == 7
        finally:
            current_workspace.reset(token)

    @pytest.mark.asyncio
    async def test_long_history_and_fred_requests_preserve_files(self, tmp_path, monkeypatch):
        data = pd.Series(range(20000), index=pd.date_range("1950-01-01", periods=20000))
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.setattr(ts_fetch, "fetch_series", lambda *args, **kwargs: data)
        workspace = PythonWorkspace(tmp_path)
        token = current_workspace.set(workspace)
        try:
            tool = next(tool for tool in build_known_api_tools(session=None) if tool.name == "fred_series")
            full = await tool.handler(series_id="TEST", start="1950-01-01")
            window = await tool.handler(series_id="TEST", start="1960-01-01")
            release = await tool.handler(series_id="TEST", start="1950-01-01", first_release=True)
            assert full.local_file is not None
            assert window.local_file is not None
            assert release.local_file is not None
            assert len({full.local_file, window.local_file, release.local_file}) == 3
            assert len(pd.read_csv(workspace.cwd / full.local_file)) == len(data)
            assert len(pd.read_csv(workspace.cwd / window.local_file)) < len(data)
        finally:
            current_workspace.reset(token)

    @pytest.mark.asyncio
    async def test_cached_resolution_file_is_mounted_before_first_call(self, monkeypatch):
        url = "https://example.com/data.csv"
        image_url = "https://example.com/chart.png"
        csv_body = "x\n1\n"
        expected_total = sum(int(value) for value in csv_body.splitlines()[1:])
        run_cache.put(url, run_cache.TextRead(url, csv_body, 200, "text/csv", body=csv_body.encode()), route="direct")
        run_cache.put(
            image_url, run_cache.ImageRead(run_cache.ImageSource(image_url, b"image", "image/png"), 200), route="direct"
        )
        seen = []

        async def llm(messages, tools):
            workspace = current_workspace.get()
            assert list(workspace.sources.values()) == [url]
            filename = next(iter(workspace.sources))
            assert filename in messages[1]["content"]
            result = await python_tool.run_python(
                f"import csv; print(sum(int(row['x']) for row in csv.DictReader(open({filename!r}))))",
                workspace,
            )
            assert result.status == "ok"
            assert result.content_markdown.splitlines()[-1] == str(expected_total)
            assert workspace.sources[filename] == url
            seen.append(True)
            return response()

        result = None
        try:
            result = await run_agentic_loop(
                "system",
                "brief",
                [],
                loop_config(max_steps=1, wall_deadline_s=30),
                llm_call=llm,
                resolution_source_urls=[url, image_url],
            )
            assert seen
        finally:
            if result is not None and result.continuation_context is not None:
                await result.continuation_context.cleanup()
            run_cache.clear()

    @pytest.mark.asyncio
    async def test_resolution_files_flow_from_provider_to_loop(self, monkeypatch):
        url = "https://example.com/data.csv"
        csv_body = "x\n1\n"
        run_cache.put(url, run_cache.TextRead(url, csv_body, 200, "text/csv", body=csv_body.encode()), route="direct")
        result = FetchResult(url=url, status="success", text="data", http_status=200, content_type="text/csv")
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.setenv("RESOLUTION_SOURCE_ENABLED", "true")
        monkeypatch.setattr(resolution_source, "fetch_resolution_sources", AsyncMock(return_value=[result]))
        model = GeneralLlm(model="test/model")
        orchestrator = ResearchOrchestrator(default_llm=model, summarizer_llm=model)
        monkeypatch.setattr(
            orchestrator,
            "_select_research_providers",
            lambda **kwargs: [(resolution_source.resolution_source_provider(), "resolution_source")],
        )
        question = make_real_binary_question()
        question.resolution_criteria = url
        question.fine_print = ""
        observed = []

        async def llm(messages, tools):
            workspace = current_workspace.get()
            files = {name: (workspace.cwd / name).read_text() for name in workspace.sources}
            observed.append((dict(workspace.sources), messages[1]["content"], files))
            return response("Ready for forecasting.")

        monkeypatch.setattr("metaculus_bot.research.agentic.loop.build_default_llm_call", lambda config: llm)
        loop = None
        try:
            _, loop = await orchestrator.run_research_with_loop(question)
            assert observed
            sources, brief, file_contents = observed[0]
            assert list(sources.values()) == [url]
            filename = next(iter(sources))
            assert filename in brief
            assert file_contents[filename] == csv_body
            assert loop
            assert loop.continuation_context
            assert filename in loop.peer_transcript
            assert url in loop.peer_transcript
        finally:
            if loop is not None and loop.continuation_context is not None:
                await loop.continuation_context.cleanup()
            run_cache.clear()
