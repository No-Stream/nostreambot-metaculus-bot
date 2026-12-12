import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript
from metaculus_bot.research.agentic.python_tool import PythonWorkspace, run_python
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.agentic_gap_fill import run_gap_fill_v2
from scripts.telemetry.markers import parse_log_text
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call, tool_spec
from tests.pipeline_test_helpers import make_real_binary_question


@pytest.mark.asyncio
class TestResearchSession:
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
        result.continuation_context.cleanup()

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
        result.continuation_context.cleanup()

    async def test_input_revisions_and_output_reuse(self, tmp_path: Path):
        ws = PythonWorkspace(tmp_path)
        url = "https://example.org/data.csv"
        first = ws.save(url, b"1")
        second = ws.save(url, b"2")
        outcome = await run_python(
            f"print('x'*20000); print(int(open('{first}').read()) + int(open('{second}').read()))", ws
        )
        assert outcome.truncated
        assert outcome.content_markdown.rstrip().endswith("3")
        reread = await run_python(f"print(len(open('{outcome.local_file}').read()))", ws)
        assert int(reread.content_markdown) == 20003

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
            result.continuation_context.cleanup()

    async def test_no_work_needed_does_not_invoke_fallback(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        llm = FakeLlm([response("The briefing already answers this.")])
        monkeypatch.setattr("metaculus_bot.research.agentic.loop.build_default_llm_call", lambda _: llm)
        result = await run_gap_fill_v2(make_real_binary_question(), "briefing", is_benchmarking=False)
        assert len(llm.calls) == 1
        assert result.research_loop_result is not None
        assert result.research_loop_result.exit_cause == "briefing_only"
        assert result.research_loop_result.continuation_context is not None
        result.research_loop_result.continuation_context.cleanup()

    async def test_parallel_batch_and_write_up_at_budget(self, caplog):
        started = []
        ready = asyncio.Event()

        async def fetch(i):
            started.append(i)
            if len(started) == 2:
                ready.set()
            await ready.wait()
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
        result.continuation_context.cleanup()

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
        result.continuation_context.cleanup()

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
        result.continuation_context.cleanup()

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
        result.continuation_context.cleanup()
