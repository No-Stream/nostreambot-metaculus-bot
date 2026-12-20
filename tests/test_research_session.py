import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot.forecaster import ContinuationForecaster
from metaculus_bot.research.agentic import python_tool
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript
from metaculus_bot.research.agentic.python_tool import run_python
from metaculus_bot.research.agentic.tools import build_gap_fill_tools
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.agentic_gap_fill import run_gap_fill_v2
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.provider_diagnostics import record_provider_detail
from metaculus_bot.research.workspace import PythonWorkspace
from scripts.telemetry.markers import parse_log_text
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call, tool_spec
from tests.pipeline_test_helpers import make_real_binary_question


@pytest.mark.asyncio
class TestResearchSession:
    async def _run_real_gap_fill(self, monkeypatch, responses):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)

        async def fetch():
            return ToolOutcome(content_markdown="usable evidence")

        monkeypatch.setattr(
            "metaculus_bot.research.agentic_gap_fill.build_gap_fill_tools",
            lambda *_args, **_kwargs: [tool_spec("fetch", fetch)],
        )
        transport = FakeLlm(responses)
        models: list[str] = []

        def build_driver(config):
            models.append(config.model)
            return transport

        monkeypatch.setattr("metaculus_bot.research.agentic.loop.build_default_llm_call", build_driver)
        result = await run_gap_fill_v2(
            make_real_binary_question(),
            "brief",
            is_benchmarking=False,
            remaining_research_s=lambda: 1000.0,
        )
        return result, transport, models

    async def test_private_prior_and_shared_revisions(self, caplog):
        async def fetch():
            return ToolOutcome(content_markdown="Most Probable | 30% | 2026-11-23")

        prior = {"question_type": "binary", "posterior_prob": 0.3841}
        calls = [tool_call("p", "private_forecast", prior), tool_call("a", "fetch")]
        report = "Correction: estimates refer to regions only."
        llm = FakeLlm(
            [response(tool_calls=calls), response("Check it again", [tool_call("b", "fetch")]), response(report)]
        )
        with caplog.at_level("INFO"):
            result = await run_agentic_loop("sys", "brief", [tool_spec("fetch", fetch)], loop_config(), llm_call=llm)
        peer = render_peer_transcript(result.transcript)
        assert peer.count("Most Probable | 30%") == 2
        assert peer.index("Check it again") < peer.index(report)
        assert "0.3841" not in peer
        assert result.continuation_context is not None
        assert "0.3841" in json.dumps(result.continuation_context.messages)
        assert "0.3841" in caplog.text
        assert result.findings_markdown.endswith(report)
        await result.continuation_context.cleanup()

    @pytest.mark.parametrize("opening", ["recorded", "missing", "invalid"])
    async def test_private_updates_never_replace_the_opening_forecast(self, opening, caplog):
        async def fetch():
            return ToolOutcome(content_markdown="Agency forecast 41%.")

        initial: dict[str, Any] = {"explanation": "private initial justification"}
        if opening == "recorded":
            initial.update({"question_type": "binary", "posterior_prob": 0.3816})
        first = [tool_call("source", "fetch")]
        if opening != "missing":
            first.append(tool_call("opening", "private_forecast", initial))
        updates = [
            tool_call("note", "private_forecast", {"explanation": "private revision after the survey"}),
            tool_call("partial", "private_forecast", {"posterior_prob": 0.4621}),
            tool_call("complete", "private_forecast", {"question_type": "binary", "posterior_prob": 0.5278}),
        ]
        implication = "The survey makes a rise more likely."
        llm = FakeLlm([response(tool_calls=first), response(implication, updates), response("Survey reviewed.")])
        with caplog.at_level("INFO"):
            result = await run_agentic_loop("sys", "brief", [tool_spec("fetch", fetch)], loop_config(), llm_call=llm)
        context = result.continuation_context
        assert context is not None
        try:
            assert result.telemetry.pre_forecast == opening
            assert result.telemetry.per_tool_counts == {"fetch": 1}
            replies = {m["tool_call_id"]: m["content"] for m in context.messages if m["role"] == "tool"}
            for update in updates:
                assert "status: error" not in replies[update.id].splitlines()
            peer = render_peer_transcript(result.transcript)
            assert peer.index("Agency forecast 41%") < peer.index(implication)
            for private in ("private revision after the survey", "0.4621", "0.5278"):
                assert private in json.dumps(context.messages)
                assert private not in peer
                assert private not in caplog.text
            assert "private initial justification" not in caplog.text
            markers = [m.split("GHOST_PRE_JSON: ")[1] for m in caplog.messages if "GHOST_PRE_JSON: " in m]
            assert [json.loads(m)["prob"] for m in markers] == ([0.3816] if opening == "recorded" else [])
        finally:
            await context.cleanup()

    async def test_cancelled_batch_keeps_completed_work(self):
        async def fast():
            return ToolOutcome(content_markdown="table 408")

        async def slow():
            await asyncio.sleep(5)

        calls = [tool_call("a", "fast"), tool_call("b", "slow")]
        result = await run_agentic_loop(
            "sys",
            "brief",
            [tool_spec("fast", fast), tool_spec("slow", slow, timeout_s=5)],
            loop_config(wall_deadline_s=0.15, conclude_threshold_s=0.01),
            llm_call=FakeLlm([response("draft", [*calls])]),
        )
        assert result.telemetry.deadline_hit
        assert not result.findings_markdown
        assert "table 408" in render_peer_transcript(result.transcript)
        assert result.continuation_context is not None
        assert [m["tool_call_id"] for m in result.continuation_context.messages if m["role"] == "tool"] == ["a", "b"]
        await result.continuation_context.cleanup()

    async def test_input_revisions_and_output_reuse(self, tmp_path: Path):
        ws = PythonWorkspace(tmp_path)
        url = "https://example.org/data.csv"
        first = ws.save(url, b"1")
        second = ws.save(url, b"2")
        try:
            outcome = await run_python(
                f"print('x'*20000); print(int(open('{first}').read()) + int(open('{second}').read()))", ws
            )
            assert outcome.truncated
            assert outcome.content_markdown.rstrip().endswith("3")
            reread = await run_python(f"print(len(open('{outcome.local_file}').read()))", ws)
            assert int(reread.content_markdown) == 20003
        finally:
            await ws.aclose()

    @pytest.mark.parametrize("kind", ["report", "empty", "length", "refusal", "failure"])
    async def test_reply_disposition(self, kind):
        text = "" if kind == "empty" else "Check the date."
        answer = {
            "choices": [
                {"message": {"content": text}, "finish_reason": kind if kind in {"length", "refusal"} else "stop"}
            ]
        }
        llm = FakeLlm([RuntimeError("transport") if kind == "failure" else answer])
        result = await run_agentic_loop("sys", "brief", [], loop_config(), llm_call=llm)
        assert len(llm.calls) == 1
        assert result.telemetry.stop_reason == {"report": "briefing_only", "failure": "error"}.get(kind, kind)
        assert bool(result.findings_markdown) == (kind == "report")
        assert result.telemetry.pre_forecast == "missing"
        if result.continuation_context:
            await result.continuation_context.cleanup()

    async def test_no_work_needed_does_not_invoke_fallback(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        llm = FakeLlm([response("The briefing already answers this.")])
        monkeypatch.setattr("metaculus_bot.research.agentic.loop.build_default_llm_call", lambda _: llm)
        result = await run_gap_fill_v2(make_real_binary_question(), "briefing", is_benchmarking=False)
        assert len(llm.calls) == 1
        assert result.research_loop_result is not None
        assert result.research_loop_result.exit_cause == "briefing_only"
        assert result.research_loop_result.continuation_context is not None
        await result.research_loop_result.continuation_context.cleanup()

    async def test_parallel_batch_and_write_up_at_budget(self, caplog):
        started = []
        ready = asyncio.Event()

        async def fetch(i):
            started.append(i)
            if len(started) == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=0.08)
            return ToolOutcome(content_markdown=f"measurement {i}")

        calls = [tool_call(str(i), "fetch", {"i": i}) for i in range(3)]
        llm = FakeLlm([response(tool_calls=calls), response("Both dates agree.")])
        with caplog.at_level("INFO"):
            result = await run_agentic_loop(
                "sys",
                "brief",
                [tool_spec("fetch", fetch)],
                loop_config(max_tool_calls=2),
                llm_call=llm,
                log_prefix="question=123 ",
            )
        assert ready.is_set()
        assert started == [0, 1]
        assert [m["tool_call_id"] for m in result.transcript if m["role"] == "tool"] == ["0", "1", "2"]
        assert "measurement 1" in render_peer_transcript(result.transcript)
        parsed = parse_log_text(
            caplog.text, run_id="run", workflow="test", artifact="archive", run_date="2026-12-11", log_file="test"
        )
        (session,) = parsed["research_session"]
        assert session["tool_calls"] == 2
        assert session["stop"] == "report"
        assert session["pre"] == "missing"
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()

    async def test_full_record_through_failed_retries_and_cutoff(self):
        rows = "Border crossings | Nov 16 | 350"

        async def fetch():
            return ToolOutcome(content_markdown=rows)

        async def search():
            raise ValueError("Unavailable")

        calls: list[Any] = [response(tool_calls=[tool_call("table", "fetch")])]
        calls.extend(response(tool_calls=[tool_call(f"try{i}", "search")]) for i in range(6))
        calls.append({"choices": [{"message": {"content": "A draft"}, "finish_reason": "length"}]})
        llm = FakeLlm(calls)
        result = await run_agentic_loop(
            "sys",
            "brief",
            [tool_spec("fetch", fetch), tool_spec("search", search)],
            loop_config(max_steps=9),
            llm_call=llm,
        )
        peer = render_peer_transcript(result.transcript)
        assert peer.index(rows) < peer.index("try0") < peer.index("try5") < peer.index("A draft")
        assert peer.count("Unavailable") == 6
        assert not result.findings_markdown
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()

    @pytest.mark.parametrize("invalid", [False, True])
    async def test_prior_survives_interrupted_first_turn_without_becoming_visible(self, invalid, caplog):
        prior = {"question_type": "binary", "posterior_prob": "secret" if invalid else 0.3123}
        call = tool_call("private", "private_forecast", prior)
        llm = FakeLlm(
            [
                {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "content": "draft",
                                "tool_calls": [{"id": call.id, "function": vars(call.function)}],
                            },
                        }
                    ]
                }
            ]
        )
        with caplog.at_level("INFO"):
            result = await run_agentic_loop("sys", "brief", [], loop_config(), llm_call=llm)
        assert result.telemetry.pre_forecast == ("invalid" if invalid else "recorded")
        assert ("GHOST_PRE_JSON:" in caplog.text) == (not invalid)
        assert str(prior["posterior_prob"]) not in render_peer_transcript(result.transcript)
        assert not result.findings_markdown
        assert result.continuation_context
        await result.continuation_context.cleanup()

    async def test_outer_research_deadline_keeps_the_result_and_marks_pending_calls(self):
        started = asyncio.Event()

        async def pending():
            started.set()
            await asyncio.Event().wait()

        config = loop_config(wall_deadline_s=30)
        config.remaining_research_s = lambda: 0.0
        llm = FakeLlm([response("I need more detail", [tool_call("unfinished", "fetch")])])
        task = asyncio.create_task(
            run_agentic_loop("sys", "brief", [tool_spec("fetch", pending)], config, llm_call=llm)
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        result = await task
        assert result.telemetry.deadline_hit
        assert not result.findings_markdown
        assert "I need more detail" in render_peer_transcript(result.transcript)
        assert result.continuation_context
        (tool,) = [m for m in result.continuation_context.messages if m["role"] == "tool"]
        assert tool["tool_call_id"] == "unfinished"
        await result.continuation_context.cleanup()

    @pytest.mark.parametrize("content", [None, "", "   "])
    async def test_empty_turn_after_tool_is_omitted_from_continuation(self, content):
        async def fetch():
            return ToolOutcome(content_markdown="evidence")

        llm = FakeLlm([response(tool_calls=[tool_call("a", "fetch")]), response(content)])
        result = await run_agentic_loop("sys", "brief", [tool_spec("fetch", fetch)], loop_config(), llm_call=llm)
        assert result.continuation_context is not None
        messages = result.continuation_context.messages
        assert any(message.get("tool_call_id") == "a" for message in messages)
        assert all(
            (message.get("content") or "").strip() or message.get("tool_calls")
            for message in messages
            if message["role"] == "assistant"
        )
        await result.continuation_context.cleanup()

    @pytest.mark.parametrize("content", [None, "", " \t "])
    async def test_outbound_forecast_continuation_keeps_tool_exchange_without_empty_turn(self, monkeypatch, content):
        result, transport, models = await self._run_real_gap_fill(
            monkeypatch,
            [
                response(tool_calls=[tool_call("fetch-id", "fetch")]),
                response(content),
                response("The forecast is ready."),
            ],
        )
        assert result.research_loop_result is not None
        context = result.research_loop_result.continuation_context
        assert context is not None
        assert result.research_loop_result.exit_cause == "empty"
        assert len(transport.calls) == 2
        assert models == [context.driver_model]

        try:
            assert (
                await ContinuationForecaster(context.driver_model, context).invoke("forecast")
                == "The forecast is ready."
            )
            outbound = transport.calls[-1]["messages"]
            assert any(call["id"] == "fetch-id" for message in outbound for call in message.get("tool_calls", []))
            tool_result_index = next(
                index for index, message in enumerate(outbound) if message.get("tool_call_id") == "fetch-id"
            )
            assert any(
                message.get("role") == "user" and message.get("content")
                for message in outbound[tool_result_index + 1 : -1]
            )
            assert not any(
                message.get("role") == "assistant"
                and not (message.get("content") or "").strip()
                and not message.get("tool_calls")
                and not message.get("thinking_blocks")
                and not message.get("reasoning_details")
                for message in outbound
            )
        finally:
            await context.cleanup()

    async def test_outbound_forecast_continuation_keeps_empty_text_thinking_block(self, monkeypatch):
        thinking = [{"type": "thinking", "thinking": "The tool result changed my estimate."}]
        result, transport, models = await self._run_real_gap_fill(
            monkeypatch,
            [
                response(tool_calls=[tool_call("fetch-id", "fetch")]),
                {"choices": [{"message": {"content": "", "thinking_blocks": thinking}, "finish_reason": "stop"}]},
                response("The forecast is ready."),
            ],
        )
        assert result.research_loop_result is not None
        context = result.research_loop_result.continuation_context
        assert context is not None
        assert len(transport.calls) == 2
        assert models == [context.driver_model]

        try:
            assert (
                await ContinuationForecaster(context.driver_model, context).invoke("forecast")
                == "The forecast is ready."
            )
            outbound = transport.calls[-1]["messages"]
            assert any(message.get("thinking_blocks") == thinking for message in outbound)
            assert any(message.get("tool_call_id") == "fetch-id" for message in outbound)
        finally:
            await context.cleanup()

    async def test_dispatch_failures_complete_all_calls_and_continue(self):
        async def slow():
            await asyncio.Event().wait()

        async def good():
            return ToolOutcome(content_markdown="usable evidence")

        malformed = tool_call("malformed", "good")
        malformed.function.arguments = "{"
        calls = [tool_call("slow", "slow"), tool_call("bad", "good", {"extra": 1}), malformed, tool_call("ok", "good")]
        result = await run_agentic_loop(
            "sys",
            "brief",
            [tool_spec("slow", slow), tool_spec("good", good)],
            loop_config(),
            llm_call=FakeLlm([response(tool_calls=calls), response("report")]),
        )
        replies = {
            message["tool_call_id"]: message["content"] for message in result.transcript if message["role"] == "tool"
        }
        assert set(replies) == {"slow", "bad", "malformed", "ok"}
        statuses = {
            key: dict(line.split(": ", 1) for line in value.partition("\n\n")[0].splitlines() if ": " in line)["status"]
            for key, value in replies.items()
        }
        assert statuses == {"slow": "timeout", "bad": "error", "malformed": "error", "ok": "ok"}
        assert result.findings_markdown.endswith("report")
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()

    @pytest.mark.parametrize(("remaining", "starts"), [(0.05, False), (0.2, True)])
    async def test_write_up_time_refuses_new_research(self, remaining, starts):
        clock = [0.0]
        started = []

        async def fetch():
            started.append(True)
            return ToolOutcome(content_markdown="evidence")

        async def llm(messages, tools):
            if len(messages) == 2:
                clock[0] = 1.0 - remaining
                return response(tool_calls=[tool_call("a", "fetch")])
            return response("report")

        result = await run_agentic_loop(
            "sys", "brief", [tool_spec("fetch", fetch)], loop_config(), llm_call=llm, now=lambda: clock[0]
        )
        assert bool(started) is starts
        assert any(message.get("tool_call_id") == "a" for message in result.transcript)
        assert result.findings_markdown.endswith("report")
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()

    async def test_driver_error_after_tool_preserves_exchange(self):
        async def fetch():
            return ToolOutcome(content_markdown="evidence")

        result = await run_agentic_loop(
            "sys",
            "brief",
            [tool_spec("fetch", fetch)],
            loop_config(),
            llm_call=FakeLlm([response(tool_calls=[tool_call("a", "fetch")]), RuntimeError("connection")]),
        )
        assert result.telemetry.stop_reason == "error"
        assert result.telemetry.error is not None
        assert result.continuation_context is not None
        assert any(message.get("tool_call_id") == "a" for message in result.continuation_context.messages)
        await result.continuation_context.cleanup()

    @pytest.mark.parametrize("finish_reason", ["stop", "length", "refusal"])
    async def test_thinking_block_survives_empty_text(self, finish_reason):
        reply = {
            "choices": [
                {
                    "message": {"content": "", "thinking_blocks": [{"type": "thinking", "thinking": "analysis"}]},
                    "finish_reason": finish_reason,
                }
            ]
        }
        result = await run_agentic_loop("sys", "brief", [], loop_config(), llm_call=FakeLlm([reply]))
        assert result.continuation_context is not None
        assert any(message.get("thinking_blocks") for message in result.continuation_context.messages)
        await result.continuation_context.cleanup()

    async def test_real_python_queue_finishes_before_phase_deadline(self, monkeypatch):
        monkeypatch.setattr(python_tool, "PYTHON_TIMEOUT_S", 1.0)
        monkeypatch.setattr(python_tool, "PYTHON_DISPATCH_GRACE_S", 0.1)
        calls = [
            tool_call(str(index), "run_python", {"code": f"import time; time.sleep(0.6); print({index})"})
            for index in range(2)
        ]
        result = await run_agentic_loop(
            "sys",
            "brief",
            build_gap_fill_tools("test"),
            loop_config(wall_deadline_s=5),
            llm_call=FakeLlm([response(tool_calls=calls), response("report")]),
        )
        replies = [message["content"] for message in result.transcript if message["role"] == "tool"]
        assert [int(reply.partition("\n\n")[2]) for reply in replies] == [0, 1]
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()

    async def test_phase_deadline_cancels_queued_python_without_starting_it(self):
        calls = [tool_call(str(index), "run_python", {"code": "import time; time.sleep(5)"}) for index in range(2)]
        result = await run_agentic_loop(
            "sys",
            "brief",
            build_gap_fill_tools("test"),
            loop_config(wall_deadline_s=0.3, conclude_threshold_s=0.01),
            llm_call=FakeLlm([response(tool_calls=calls)]),
        )
        assert result.telemetry.deadline_hit
        assert result.continuation_context is not None
        assert result.continuation_context.workspace is not None
        assert result.continuation_context.workspace.output_count == 1
        await result.continuation_context.cleanup()

    @pytest.mark.parametrize("orchestrated", [False, True])
    async def test_research_python_namespace_survives_into_forecast_continuation(self, monkeypatch, orchestrated):
        transport = FakeLlm(
            [
                response(tool_calls=[tool_call("research-python", "run_python", {"code": "research_value = 40"})]),
                response("Research is complete."),
                response(
                    tool_calls=[
                        tool_call(
                            "forecast-python", "run_python", {"code": "research_value += 2; print(research_value)"}
                        )
                    ]
                ),
                response("The computed result is 42."),
            ]
        )
        if orchestrated:
            monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
            monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)

            async def provider(_question):
                return "provider briefing"

            monkeypatch.setattr("metaculus_bot.research.agentic.loop.build_default_llm_call", lambda _: transport)
            llm = GeneralLlm(model="test-model", temperature=0.0)
            orchestrator = ResearchOrchestrator(
                default_llm=llm,
                summarizer_llm=llm,
                custom_provider=provider,
            )
            _, result = await orchestrator.run_research_with_loop(make_real_binary_question())

            assert result is not None
        else:
            result = await run_agentic_loop(
                "sys", "brief", build_gap_fill_tools("test"), loop_config(), llm_call=transport
            )

        context = result.continuation_context
        assert context is not None
        assert context.workspace is not None
        workspace_path = context.workspace.path
        process = context.workspace.process
        assert process is not None
        assert process.returncode is None
        try:
            forecast = ContinuationForecaster(context.driver_model, context)
            assert await forecast.invoke("forecast") == "The computed result is 42."
            continuation_call = transport.calls[-1]
            (python_reply,) = [
                message for message in continuation_call["messages"] if message.get("tool_call_id") == "forecast-python"
            ]
            assert python_reply["content"].rstrip().endswith("42")
        finally:
            await context.cleanup()
        assert context.workspace is None
        assert not workspace_path.exists()
        assert process.returncode is not None

    async def test_gather_briefing_returns_provider_bundle_and_resolution_urls(self, monkeypatch):
        question = make_real_binary_question()
        llm = GeneralLlm(model="test-model", temperature=0.0)
        orchestrator = ResearchOrchestrator(default_llm=llm, summarizer_llm=llm)

        async def native_search(_question):
            return "Native research"

        async def resolution_source(received_question):
            record_provider_detail(
                received_question.id_of_question,
                "resolution_source",
                {
                    "fetched_urls": ["https://example.org/resolution"],
                    "image_urls": ["https://example.org/chart.png"],
                },
            )
            return "Resolution source research"

        monkeypatch.setattr(
            orchestrator,
            "_select_research_providers",
            lambda fast_path=False: [
                (native_search, "native_search"),
                (resolution_source, "resolution_source"),
            ],
        )
        gap_fill = AsyncMock()
        monkeypatch.setattr("metaculus_bot.research.orchestrator.run_gap_fill_passes", gap_fill)

        briefing = await orchestrator.gather_briefing(question)

        assert "Native research" in briefing.research
        assert "Resolution source research" in briefing.research
        assert briefing.asknews_raw == ""
        assert [result.name for result in briefing.provider_results] == ["native_search", "resolution_source"]
        assert briefing.resolution_source_urls == ["https://example.org/resolution"]
        assert briefing.resolution_image_urls == ["https://example.org/chart.png"]
        gap_fill.assert_not_awaited()
