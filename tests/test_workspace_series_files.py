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
    async def test_full_series_is_available_for_citable_python(self, tool_name, arguments, tmp_path: Path, monkeypatch):
        data = pd.Series(range(450), index=pd.date_range("2000-01-01", periods=450), dtype="float64")
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.setattr(ts_fetch, "fetch_series", lambda *args, **kwargs: data)
        monkeypatch.setattr(python_tool, "namespaces_available", lambda: False)
        workspace = python_tool.PythonWorkspace(tmp_path)
        token = python_tool.workspace.set(workspace)
        try:
            tool = next(tool for tool in build_known_api_tools(session=None) if tool.name == tool_name)
            outcome = await tool.handler(**arguments)
            assert outcome.local_file is not None
            filename = outcome.local_file
            assert len(pd.read_csv(tmp_path / filename)) == len(data)
            source = workspace.sources[filename]
            result = await python_tool.run_python(
                f"import pandas as pd; print(len(pd.read_csv({filename!r})))",
                tmp_path,
                workspace.sources,
                input_files=[filename],
            )
            assert result.status == "ok"
            assert result.evidence_passages[0].source_url == source
        finally:
            python_tool.workspace.reset(token)

    @pytest.mark.asyncio
    async def test_cached_resolution_file_is_mounted_before_first_call(self, monkeypatch):
        url = "https://example.com/data.csv"
        image_url = "https://example.com/chart.png"
        run_cache.put(url, run_cache.TextRead(url, "x\n1\n", 200, "text/csv", body=b"x\n1\n"), route="direct")
        run_cache.put(
            image_url, run_cache.ImageRead(run_cache.ImageSource(image_url, b"image", "image/png"), 200), route="direct"
        )
        monkeypatch.setattr(python_tool, "namespaces_available", lambda: False)
        seen = []

        async def llm(messages, tools):
            workspace = python_tool.workspace.get()
            assert list(workspace.sources.values()) == [url]
            filename = next(iter(workspace.sources))
            assert filename in messages[1]["content"]
            result = await python_tool.run_python(
                "import csv; print(sum(int(row['x']) for row in csv.DictReader(open('" + filename + "'))))",
                workspace.path,
                workspace.sources,
                input_files=[filename],
            )
            assert result.evidence_passages[0].source_url == url
            seen.append(True)
            return response()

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
            if result.continuation_context:
                result.continuation_context.cleanup()
        finally:
            run_cache.clear()

    @pytest.mark.asyncio
    async def test_resolution_files_flow_from_provider_to_loop(self, monkeypatch):
        url = "https://example.com/data.csv"
        run_cache.put(url, run_cache.TextRead(url, "x\n1\n", 200, "text/csv", body=b"x\n1\n"), route="direct")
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
            workspace = python_tool.workspace.get()
            observed.append((dict(workspace.sources), messages[1]["content"]))
            return response(tool_calls=[])

        monkeypatch.setattr("metaculus_bot.research.agentic.loop.build_default_llm_call", lambda config: llm)
        try:
            await orchestrator.run_research_with_loop(question)
            assert observed
            files, brief = observed[0]
            assert list(files.values()) == [url]
            assert next(iter(files)) in brief
        finally:
            run_cache.clear()
