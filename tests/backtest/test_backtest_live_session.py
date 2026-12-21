import json
import time
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import openai
import pytest
from forecasting_tools import BinaryQuestion
from litellm import ModelResponse, Usage

from metaculus_bot.backtest.experiments.research_protocol import RESEARCH_PROTOCOL
from metaculus_bot.backtest.live.briefing import BriefingSnapshot
from metaculus_bot.backtest.live.session import LiveDeps, LiveOptions, run_session
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SESSION_FAILED
from metaculus_bot.constants import CONTINUATION_MAX_STEPS, EXA_API_KEY_ENV
from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.agentic.types import LoopResult, LoopTelemetry, ToolOutcome
from tests.agentic_fakes import FakeLlm, prior_call, response, tool_call, tool_spec
from tests.backtest.backtest_fakes import _question, first_reply
from tests.backtest.test_research_rigor_protocol import batch, plan


class TestLiveSession:
    @pytest.fixture
    async def run(self, tmp_path: Path):
        question = _question(1, 2, "binary", "Title")
        assert isinstance(question, BinaryQuestion)
        assert question.id_of_question is not None
        workspace = tmp_path / "brief" / "workspace"
        workspace.mkdir(parents=True)
        snapshot = BriefingSnapshot(
            question_id=question.id_of_question,
            research="data",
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

        async def execute(script, *, arm="simple", tools=(), excluded_tools=()):
            deps = LiveDeps(
                build_tools=lambda *a, **kw: list(tools),
                llm_call_for=lambda config: FakeLlm(script),
                parser_factory=Mock(),
                now=time.monotonic,
            )
            return await run_session(
                question,
                snapshot,
                arm,
                deps=deps,
                options=LiveOptions(RESEARCH_PROTOCOL, None, "low", 100, 1, excluded_tools),
                directory=tmp_path,
            )

        return execute

    async def test_trace(self, run, tmp_path):
        reply = first_reply("binary", "final")
        result = await run([response(tool_calls=[prior_call()]), response("report"), response(reply)])
        assert result.final_row.status == result.pre_row.status == STATUS_FORECAST_EXTRACTED
        assert result.final_row.forecast == 0.4
        assert result.pre_row.forecast == 0.375
        assert json.loads((tmp_path / "messages.json").read_text())[-1]["content"] == reply
        assert len((tmp_path / "llm_calls.jsonl").read_text().splitlines()) == 3
        for file in ("tool_events.jsonl", "summary.json", "peer_inputs.json", "trace.md"):
            assert (tmp_path / file).is_file()

    async def test_rigor_summary_reports_plan_rejection(self, run):
        rejected = tool_call("before", "fetch", {"url": "https://example.org/source"})
        script = [
            batch(rejected),
            batch(plan()),
            response("done"),
            response("stop"),
            response(first_reply("binary", "final")),
        ]
        result = await run(script, arm="rigor", tools=[tool_spec("fetch", AsyncMock())])
        assert result.final_row.extra["plan_rejections"] == 1
        assert result.final_row.extra["findings_banked"] == 0

    async def test_session_usage_totals_are_split_by_phase(self, run):
        def paid(content, *, prompt, completion, reasoning, cached, cache_write, cost, tool_calls=None):
            result = response(content, tool_calls)
            cast(Any, result).usage = Usage(
                cost=cost,
                prompt_tokens=prompt,
                completion_tokens=completion,
                prompt_tokens_details={"cached_tokens": cached, "cache_write_tokens": cache_write},
                completion_tokens_details={"reasoning_tokens": reasoning},
            )
            return result

        result = await run(
            [
                paid(
                    "",
                    tool_calls=[prior_call()],
                    prompt=10,
                    completion=5,
                    reasoning=2,
                    cached=1,
                    cache_write=3,
                    cost=0.1,
                ),
                paid(
                    "report",
                    prompt=8,
                    completion=8,
                    reasoning=3,
                    cached=2,
                    cache_write=4,
                    cost=0.2,
                ),
                paid(
                    first_reply("binary", "final"),
                    prompt=20,
                    completion=10,
                    reasoning=4,
                    cached=3,
                    cache_write=5,
                    cost=0.3,
                ),
            ]
        )

        assert result.final_row.prompt_tokens == 38
        assert result.final_row.completion_tokens == 23
        assert result.final_row.reasoning_tokens == 9
        assert result.final_row.cached_tokens == 6
        assert result.final_row.cache_write_tokens == 12
        assert result.final_row.usage == {
            "research": {
                "calls": 2,
                "prompt_tokens": 18,
                "completion_tokens": 13,
                "reasoning_tokens": 5,
                "cached_tokens": 3,
                "cache_write_tokens": 7,
                "cost_usd": pytest.approx(0.3),
            },
            "continuation": {
                "calls": 1,
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "reasoning_tokens": 4,
                "cached_tokens": 3,
                "cache_write_tokens": 5,
                "cost_usd": pytest.approx(0.3),
            },
        }
        assert result.pre_row.reasoning_tokens == 0
        assert result.pre_row.usage is None

    async def test_pre_key(self, run, monkeypatch):
        monkeypatch.setattr("metaculus_bot.backtest.live.session.Trace.key_alias", lambda self: "donated")
        result = await run([batch(prior_call()), response("report"), response(first_reply("binary", "final"))])
        assert result.pre_row.key_alias == result.final_row.key_alias == "donated"

    @pytest.mark.parametrize("arm", ["simple", "rigor"])
    async def test_excluded_tools_are_removed_before_both_protocols(self, run, monkeypatch, arm):
        seen_tool_names = []

        async def capture_tools(system_prompt, user_brief, tools, config, **kwargs):
            seen_tool_names.extend(tool.name for tool in tools)
            return LoopResult("", LoopTelemetry(), [])

        monkeypatch.setattr("metaculus_bot.backtest.live.session.run_agentic_loop", capture_tools)
        await run(
            [],
            arm=arm,
            tools=[
                tool_spec("search_news", agentic_tools.search_news),
                tool_spec("search_web", agentic_tools.search_web),
            ],
            excluded_tools=("search_news",),
        )
        assert seen_tool_names == ["search_web"]

    @pytest.mark.parametrize("arm", ["simple", "rigor"])
    async def test_exclude_metaculus(self, run, monkeypatch, tmp_path, arm):
        blocked = "https://WWW.Metaculus.com:443/questions/1"
        allowed = "https://notmetaculus.com/data"
        results = [
            {"url": blocked, "title": "crowd-123", "highlights": ["anchor-456\n\n### Poll\nmore-789"]},
            {"title": "source-678", "highlights": ["no-url-901"]},
            {"url": allowed, "title": "report", "highlights": ["data-012"]},
            {"url": "https://metaculus.com/q", "title": "estimate-345\nsecond line"},
        ]
        monkeypatch.setenv(EXA_API_KEY_ENV, "test")
        monkeypatch.setattr(agentic_tools, "_call_exa_search", AsyncMock(return_value=results))
        read = AsyncMock(
            return_value=ToolOutcome(
                content_markdown=(
                    "The archive records three measurements from separate collection dates. "
                    "Each entry includes the station identifier, observation time, and the measured value. "
                    "The report compares those values with the prior quarter and notes where the collection "
                    "method changed. The source also documents the instrument used and the quality checks "
                    "applied before publication. These details let readers interpret the measurements in context."
                ),
                method="plain",
            )
        )
        tools = [
            tool_spec("search_web", agentic_tools.search_web),
            tool_spec("fetch", read),
            tool_spec("read_document", read),
        ]
        script = [batch(plan())] if arm == "rigor" else []
        script.append(
            batch(
                tool_call("search", "search_web", {"query": "crowd"}),
                tool_call("page", "fetch", {"url": blocked}),
                tool_call("doc", "read_document", {"url": "https://metaculus.com/question"}),
                tool_call("other", "fetch", {"url": allowed}),
            )
        )
        script.append(response("report"))
        if arm == "rigor":
            script.append(response("stop"))
        script.append(response(first_reply("binary", "final")))
        await run(script, arm=arm, tools=tools)
        read.assert_awaited_once_with(url=allowed)
        messages = json.loads((tmp_path / "messages.json").read_text())
        replies = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        assert "data-012" in replies["search"]
        assert "no-url-901" in replies["search"]
        assert not any(
            token in replies["search"] for token in (blocked, "crowd-123", "anchor-456", "more-789", "estimate-345")
        )
        assert replies["page"].split("\n\n")[-1] == replies["doc"].split("\n\n")[-1]
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["metaculus_search_results_dropped"] == 2
        assert summary["metaculus_reads_blocked"] == 2
        assert summary["distinct_fetch_urls"] == [allowed]
        if arm == "rigor":
            archive = json.loads((tmp_path / "protocol_archive.json").read_text())
            assert {item["source_url"] for item in archive["delivered_evidence"].values()} == {allowed}
        original = await tools[0].handler(query="crowd")
        assert blocked in original.content_markdown

    async def test_research_during_the_forecast_is_screened_and_recorded(self, run, tmp_path):
        blocked = "https://www.metaculus.com/questions/1"
        read = AsyncMock(return_value=ToolOutcome(content_markdown="The agency revised its table.", method="plain"))
        search = AsyncMock(return_value=ToolOutcome(content_markdown="No newer release."))
        late = [
            tool_call("open", "fetch", {"url": "https://example.org/table"}),
            tool_call("crowd", "fetch", {"url": blocked}),
            tool_call("search", "search_web", {"query": "newer release"}),
        ]
        result = await run(
            [response("report"), response(tool_calls=late), response(first_reply("binary", "final"))],
            tools=[tool_spec("fetch", read), tool_spec("search_web", search)],
        )
        assert result.final_row.status == STATUS_FORECAST_EXTRACTED
        assert [args.kwargs["url"] for args in read.await_args_list] == ["https://example.org/table"]
        assert result.final_row.extra["metaculus_reads_blocked"] == 1
        assert result.final_row.extra["unpriced_calls"]["exa"] == 1
        messages = json.loads((tmp_path / "messages.json").read_text())
        replies = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        assert "The agency revised its table." in replies["open"]
        assert list(replies) == ["open", "crowd", "search"]
        assert "The agency revised its table." in (tmp_path / "peer_inputs.json").read_text()

    @pytest.mark.parametrize(
        ("script", "cause"),
        [
            ([{"choices": [{"message": {"content": "no"}, "finish_reason": "refusal"}]}], "refusal"),
            ([response("report"), response("")], "empty_continuation"),
            ([response("report"), TimeoutError()], "continuation_timeout"),
            ([response("report"), openai.OpenAIError("failed")], "OpenAIError('failed')"),
            (
                [response("report")] + [response(tool_calls=[tool_call("id", "fetch")])] * CONTINUATION_MAX_STEPS,
                "continuation_step_exhausted",
            ),
        ],
    )
    async def test_failure(self, run, script, cause):
        result = await run(script)
        assert result.final_row.status == STATUS_SESSION_FAILED
        assert result.final_row.extra["failure_cause"] == cause
        assert result.pre_row.error == "no_pre_forecast"

    async def test_bug_propagates(self, run):
        with pytest.raises(AssertionError):
            await run([response("report"), AssertionError()])

    async def test_no_context(self, run, monkeypatch):
        monkeypatch.setattr(
            "metaculus_bot.backtest.live.session.run_agentic_loop",
            AsyncMock(return_value=LoopResult("", LoopTelemetry(deadline_hit=True), [])),
        )
        result = await run([])
        assert result.final_row.status == STATUS_SESSION_FAILED
        assert result.final_row.error == "no_continuation_context"

    async def test_continuation_python_and_cost(self, run, monkeypatch, tmp_path):
        python = AsyncMock(return_value=ToolOutcome(content_markdown="42", method="python"))
        monkeypatch.setattr("metaculus_bot.forecaster.python_tool.run_python", python)

        def paid(text):
            return ModelResponse(
                choices=[{"message": {"role": "assistant", "content": text}}],
                usage=Usage(cost=0.25, prompt_tokens=2, completion_tokens=1),
            )

        call = tool_call("calc", "run_python", {"code": "print(42)", "input_files": ["source"]})
        result = await run([paid("done"), response(tool_calls=[call]), paid(first_reply("binary", "final"))])
        assert result.final_row.cost_usd == pytest.approx(0.5)
        assert python.await_args is not None
        assert "input_files" not in python.await_args.kwargs
        messages = json.loads((tmp_path / "messages.json").read_text())
        assert messages[-2]["tool_call_id"] == "calc"
        assert json.loads(messages[-3]["tool_calls"][0]["function"]["arguments"])["input_files"] == ["source"]
