import asyncio
import logging
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from metaculus_bot import cli
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.backtest.live.rigor.protocol import RigorProtocol
from metaculus_bot.backtest.live.session import _forecast
from metaculus_bot.backtest.live.trace import Trace
from metaculus_bot.constants import ASKNEWS_OUT_OF_CREDITS_REASON
from metaculus_bot.forecaster import ContinuationForecaster
from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.agentic.fetch_outcomes import PlainFetchResult
from metaculus_bot.research.agentic.image_tools import ImageViewState, view_images
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.python_tool import run_python
from metaculus_bot.research.agentic.types import ContinuationContext, ToolOutcome
from metaculus_bot.research.known_api import backends
from metaculus_bot.research.known_api.result import KnownApiResult
from metaculus_bot.research.known_api.tools import build_known_api_tools
from metaculus_bot.research.workspace import PythonWorkspace
from metaculus_bot.run_status import RUN_STATUS
from scripts.telemetry.markers import parse_log_text
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call, tool_spec
from tests.pipeline_test_helpers import make_e2e_bot, make_real_binary_question
from tests.test_run_status_integration import _record_successful_model_and_publication_counts


class TestToolFailures:
    @pytest.mark.asyncio
    async def test_routine_research_outcomes_leave_gap_fill_clean(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        question = make_real_binary_question()
        python_workspace = PythonWorkspace(tmp_path / "python")
        observed: dict[str, tuple[str, str | None]] = {}

        async def run_broken_code(code: str) -> ToolOutcome:
            outcome = await run_python(code, python_workspace)
            observed["run_python"] = (outcome.status, outcome.error_type)
            return outcome

        async def failed_fetch(url: str) -> ToolOutcome:
            outcome = await agentic_tools.fetch(url)
            observed["fetch"] = (outcome.status, outcome.error_type)
            return outcome

        async def depleted_search(query: str) -> ToolOutcome:
            outcome = await agentic_tools.search_news(query)
            observed["search_news"] = (outcome.status, outcome.error_type)
            return outcome

        fetch_url = "https://example.org/unavailable"
        tools = [
            tool_spec(
                "run_python", run_broken_code, timeout_s=30.0
            ),  # a real interpreter starts slower than 0.1s under load
            tool_spec("fetch", failed_fetch),
            tool_spec("search_news", depleted_search),
        ]
        calls = [
            tool_call("python", "run_python", {"code": "raise RuntimeError('research code failed')"}),
            tool_call("fetch", "fetch", {"url": fetch_url}),
            tool_call("asknews", "search_news", {"query": "recent developments"}),
        ]
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False)
        RUN_STATUS.reset(stage="runtime")
        try:
            with (
                patch(
                    "metaculus_bot.research.agentic.loop.build_default_llm_call",
                    return_value=FakeLlm([response(tool_calls=calls), response("report")]),
                ),
                patch(
                    "metaculus_bot.research.agentic.tools._fetch_via_ladder",
                    return_value=PlainFetchResult("error", "plain", "HTTP 503 response", [], fetch_url),
                ),
                patch(
                    "metaculus_bot.research.agentic.tools.research_providers.asknews_out_of_credits", return_value=True
                ),
                patch("metaculus_bot.research.agentic_gap_fill.build_gap_fill_tools", return_value=tools),
            ):
                _, payload, result = await bot._research._run_gap_fill_passes(
                    question, "brief", fast_path=False, time_budget=None
                )
            assert payload is not None
            assert payload["telemetry"]["tool_errors"] == {}
            assert observed == {
                "run_python": ("error", None),
                "fetch": ("error", None),
                "search_news": ("error", ASKNEWS_OUT_OF_CREDITS_REASON),
            }
            assert result is not None
            assert result.findings
            assert bot._gap_fill_v2_error_count == 0
            assert RUN_STATUS.payload()["causes"] == []
        finally:
            await python_workspace.aclose()

    @pytest.mark.asyncio
    async def test_failed_tool_without_report_still_reaches_forecast_continuation(self):
        result = await run_agentic_loop(
            "",
            "",
            [
                tool_spec(
                    "fetch",
                    AsyncMock(
                        return_value=ToolOutcome(
                            content_markdown="temporary transport failure",
                            method="plain",
                            status="error",
                            error_type="ReadError",
                        )
                    ),
                )
            ],
            loop_config(),
            llm_call=FakeLlm([response(tool_calls=[tool_call("one", "fetch")]), response(""), response("forecast")]),
        )
        assert result.telemetry.tool_errors == {"fetch": ["ReadError"]}
        assert result.telemetry.error is None
        assert result.continuation_context
        forecast, error = await _forecast(
            make_real_binary_question(),
            result,
            Trace(),
            LeakGate("Question"),
            briefing="",
        )
        assert forecast == "forecast"
        assert error is None
        await result.continuation_context.cleanup()

    @pytest.mark.asyncio
    async def test_locked_cache_does_not_abort_report(self):
        def history(ticker, **kwargs):
            if ticker == "HYG":
                raise sqlite3.OperationalError("database is locked")
            return KnownApiResult(status="ok", content_markdown=ticker, source_url="https://example.org")

        calls = [tool_call(ticker, "yahoo_history", {"ticker": ticker}) for ticker in ("HYG", "^GSPC")]
        calls.append(tool_call("python", "run_python"))
        tools = build_known_api_tools(session=None)
        tools.append(tool_spec("run_python", AsyncMock(return_value=ToolOutcome(content_markdown="42"))))
        observed = {}
        with patch.object(backends, "_yahoo_history_sync", history):
            result = await run_agentic_loop(
                "",
                "",
                tools,
                loop_config(),
                llm_call=FakeLlm([response(tool_calls=calls), response("finished")]),
                tool_observer=lambda name, args, outcome: observed.update({args.get("ticker", name): outcome.status}),
            )
        assert observed == {"HYG": "error", "^GSPC": "ok", "run_python": "ok"}
        assert result.findings_markdown
        assert result.telemetry.error is None
        assert result.telemetry.tool_errors == {"yahoo_history": ["sqlite_cache_locked"]}
        assert result.continuation_context
        await result.continuation_context.cleanup()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rigor", [True, False])
    async def test_transport_failure_inside_leak_gate(self, rigor):
        gate = LeakGate("Question")
        protocol = RigorProtocol() if rigor else None
        if protocol:
            protocol.state.plan_skipped = True
        tools = [
            gate.wrap(tool_spec("fetch", AsyncMock(side_effect=httpx.ReadError("reset")))),
            gate.wrap(tool_spec("search_web", AsyncMock(return_value=ToolOutcome(content_markdown="result")))),
        ]
        calls = [tool_call(tool.name, tool.name) for tool in tools]
        observed = {}
        result = await run_agentic_loop(
            "",
            "",
            tools,
            loop_config(),
            protocol=protocol,
            llm_call=FakeLlm([response(tool_calls=calls), response("finished"), response("finished")]),
            tool_observer=lambda name, args, outcome: observed.update({name: outcome.status}),
        )
        assert observed == {"fetch": "error", "search_web": "ok"}
        assert result.telemetry.error is None
        assert result.continuation_context
        await result.continuation_context.cleanup()

    @pytest.mark.asyncio
    async def test_continuation_can_use_next_cell_after_broken_pipe(self, tmp_path: Path):
        calls = [tool_call(str(i), "run_python", {"code": "print(42)"}) for i in range(2)]
        llm = FakeLlm([response(tool_calls=calls), response("forecast")])
        context = ContinuationContext([], [], llm, "driver", PythonWorkspace(tmp_path))
        with patch(
            "metaculus_bot.forecaster.python_tool.run_python",
            side_effect=[BrokenPipeError(), ToolOutcome(content_markdown="42")],
        ) as run:
            assert await ContinuationForecaster("driver", context).invoke("forecast now") == "forecast"
        assert run.await_count == 2
        assert [reply["tool_call_id"] for reply in llm.calls[-1]["messages"][-2:]] == ["0", "1"]

    @pytest.mark.asyncio
    async def test_cancelled_continuation_propagates(self, tmp_path: Path):
        llm = FakeLlm([response(tool_calls=[tool_call("1", "run_python")])])
        context = ContinuationContext([], [], llm, "driver", PythonWorkspace(tmp_path))
        with (
            patch("metaculus_bot.forecaster.python_tool.run_python", side_effect=asyncio.CancelledError),
            pytest.raises(asyncio.CancelledError),
        ):
            await ContinuationForecaster("driver", context).invoke("forecast now")

    @pytest.mark.asyncio
    async def test_image_error_preserves_other_view(self):
        with patch(
            "metaculus_bot.research.agentic.image_tools.view_image",
            side_effect=[FileNotFoundError(), ToolOutcome(content_markdown="image", links=["https://example.org/b"])],
        ):
            result = await view_images(
                [{"url": "a"}, {"url": "b"}], state=ImageViewState(), acquire=AsyncMock(), timeout_s=1
            )
        assert result.links == ["https://example.org/b"]
        assert result.status == "ok"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ending", ["report", "crash", "empty"])
    async def test_gap_fill_status_after_tool_failure(self, ending, monkeypatch, caplog):
        abort = ending != "report"
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        caplog.set_level(logging.INFO)
        question = make_real_binary_question()
        llm = FakeLlm(
            [
                response(tool_calls=[tool_call("one", "fetch")]),
                RuntimeError("driver offline") if ending == "crash" else response("" if abort else "report"),
            ]
        )
        tool = tool_spec("fetch", AsyncMock(side_effect=httpx.ReadError("reset")))
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False)
        RUN_STATUS.reset(stage="runtime")
        with (
            patch("metaculus_bot.research.agentic.loop.build_default_llm_call", return_value=llm),
            patch("metaculus_bot.research.agentic_gap_fill.build_gap_fill_tools", return_value=[tool]),
        ):
            _, _, v2_result = await bot._research._run_gap_fill_passes(
                question, "brief", fast_path=False, time_budget=None
            )
        assert v2_result
        assert v2_result.continuation_context
        await v2_result.continuation_context.cleanup()
        assert bool(v2_result.findings) is not abort
        assert bot._gap_fill_v2_error_count == int(abort)
        if abort:
            _record_successful_model_and_publication_counts()
            RUN_STATUS.record_degradation_snapshot(bot._degradation_snapshot())
            with pytest.raises(SystemExit) as exit_info:
                cli._report_degradation_and_exit(
                    bot,
                    report_summary_error=None,
                    donated_below_floor=False,
                    fall_cup_reminder=False,
                    mantic_tournament_stale=False,
                )
            assert exit_info.value.code == 1
            status = RUN_STATUS.payload()
            assert status["outcome"] == "degraded"
            assert status["causes"][0]["error_type"] == "gap_fill_tool_failure"
            assert all(counts["succeeded"] == 1 for counts in status["publishing"].values())
        markers = parse_log_text(caplog.text, run_id="1", workflow="test", artifact="", run_date="", log_file="")
        (event,) = markers["research_tool_failure"]
        assert event["qid"] == question.id_of_question
        assert event["tool"] == "fetch"
        assert event["error"] == "ReadError"
        assert event["report"] == ("absent" if abort else "completed")

    @pytest.mark.asyncio
    async def test_invalid_market_venue_does_not_abort_batch(self):
        calls = [tool_call("market", "market_snapshot", {"venue": None, "market": "rates"})]
        result = await run_agentic_loop(
            "",
            "",
            build_known_api_tools(session=None),
            loop_config(),
            llm_call=FakeLlm([response(tool_calls=calls), response("report")]),
        )
        assert result.findings_markdown
        assert result.telemetry.tool_errors == {"market_snapshot": ["TypeError"]}
        assert result.continuation_context
        await result.continuation_context.cleanup()

    @pytest.mark.asyncio
    async def test_cancelling_research_cancels_active_tool(self):
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def fetch() -> ToolOutcome:
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()
            raise AssertionError("Unexpected completion")

        task = asyncio.create_task(
            run_agentic_loop(
                "",
                "",
                [tool_spec("fetch", fetch)],
                loop_config(),
                llm_call=FakeLlm([response(tool_calls=[tool_call("one", "fetch")])]),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()

    @pytest.mark.asyncio
    async def test_retry_reports_the_actual_second_failure(self):
        with patch.object(
            backends,
            "_yahoo_history_sync",
            side_effect=[sqlite3.OperationalError("database is locked"), ConnectionResetError()],
        ) as history:
            result = await backends.yahoo_history(ticker="HYG")
        assert result.error_type == "ConnectionResetError"
        assert history.call_count == 2
