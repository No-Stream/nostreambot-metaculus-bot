import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, call

import pytest

from metaculus_bot.backtest.live.rigor.protocol import RigorProtocol
from metaculus_bot.research import providers
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.tools import search_news
from metaculus_bot.research.agentic.types import LoopResult, ToolOutcome, ToolSpec
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.workspace import PythonWorkspace, workspace
from tests.agentic_fakes import FakeLlm, FakeResponse, FakeToolCall, loop_config, response, tool_call, tool_spec

SUPPLY_REPORT = (
    "Supply rose. Manufacturers shipped 320 units during November, compared with 275 in October. "
    "The monthly production survey covers all factories in the region and excludes imports. "
    "Two factories resumed operations after maintenance and accounted for the full increase."
)


def batch(*calls: FakeToolCall) -> FakeResponse:
    return response(tool_calls=list(calls))


def fetch(call_id: str, path: str = "report") -> FakeToolCall:
    return tool_call(call_id, "fetch", {"url": f"https://example.org/{path}"})


def plan(**fields: object) -> FakeToolCall:
    return tool_call("plan", "set_research_plan", {"gaps": [{"id": "gap_supply", "question": "Supply?"}], **fields})


def conclude(call_id: str, **fields: object) -> FakeToolCall:
    return tool_call(call_id, "conclude", fields)


async def run(
    llm: FakeLlm,
    *tools: ToolSpec,
    max_tool_calls: int = 14,
    max_steps: int = 10,
    now: Callable[[], float] | None = None,
) -> LoopResult:
    result = await run_agentic_loop(
        "system",
        "brief",
        list(tools),
        loop_config(max_tool_calls=max_tool_calls, max_steps=max_steps),
        llm_call=llm,
        protocol=RigorProtocol(),
        now=now,
    )
    assert result.continuation_context is not None
    await result.continuation_context.cleanup()
    json.dumps(result.protocol_archive)
    return result


@pytest.mark.asyncio
class TestRigorLoop:
    @pytest.fixture
    def handler(self) -> AsyncMock:
        return AsyncMock(return_value=ToolOutcome(content_markdown=SUPPLY_REPORT, method="plain"))

    async def test_run_python_schema_explains_citable_inputs(self, handler: AsyncMock) -> None:
        protocol = RigorProtocol()
        tools = protocol.tool_specs([tool_spec("run_python", handler)])
        schemas = protocol.tool_schemas(tools)
        python_schema = next(schema["function"] for schema in schemas if schema["function"]["name"] == "run_python")

        assert "input_files" in python_schema["parameters"]["properties"]

    async def test_valid_retry_precedes_fetch_without_skipping_plan_gate(self, handler: AsyncMock) -> None:
        llm = FakeLlm(
            [
                batch(tool_call("invalid", "set_research_plan", {}), fetch("blocked", "first")),
                batch(fetch("allowed"), plan()),
                response("done"),
                response("stop"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        archive = result.protocol_archive
        assert archive["plan"]
        assert not archive["plan_skipped"]
        assert archive["plan_nudges"] == 1
        assert result.protocol_counters.plan_nudges == 1
        assert result.protocol_counters.findings_banked == 0
        assert [r["call_id"] for r in archive["rejections"]] == ["invalid", "blocked"]
        handler.assert_awaited_once_with(url="https://example.org/report")

    async def test_plan_gate(self, handler: AsyncMock) -> None:
        tool = tool_spec("fetch", handler)
        llm = FakeLlm(
            [batch(fetch("before")), batch(plan()), batch(fetch("after")), response("done"), response("stop")]
        )
        result = await run(llm, tool)
        handler.assert_awaited_once_with(url="https://example.org/report")
        assert [r["call_id"] for r in result.protocol_archive["rejections"]] == ["before"]
        assert "gap_supply" in llm.calls[2]["messages"][-1]["content"]
        assert "private_forecast" not in {s["function"]["name"] for s in llm.calls[0]["tools"]}

        handler.reset_mock()
        llm = FakeLlm(
            [
                batch(fetch("a"), fetch("b")),
                batch(fetch("c")),
                batch(fetch("d")),
                batch(conclude("end")),
                response("done"),
            ]
        )
        result = await run(llm, tool)
        handler.assert_awaited_once()
        assert result.protocol_archive["plan_skipped"]
        assert [r["call_id"] for r in result.protocol_archive["rejections"]] == ["a", "b", "c"]
        assert result.telemetry.stop_reason == "concluded"

    async def test_evidence_refs_round_trip(self, handler: AsyncMock) -> None:
        proposal = {"claim": "Supply rose.", "evidence_refs": ["ev_1"]}
        proposals = [proposal, dict(proposal, evidence_refs=["ev_99"]), dict(proposal, quote="Invented")]
        llm = FakeLlm(
            [
                batch(plan()),
                batch(fetch("page")),
                batch(tool_call("bank", "record_findings", {"findings": proposals})),
                response("done"),
                response("stop"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        assert "[ev_1]" in llm.calls[2]["messages"][-1]["content"]
        (finding,) = result.protocol_archive["findings"]
        (support,) = finding["supports"]
        assert support["quote"] == handler.return_value.content_markdown
        assert support["source_url"] == "https://example.org/report"
        assert [r["call_id"] for r in result.protocol_archive["rejections"]] == ["bank", "bank"]
        assert result.protocol_archive["provenance_rejections"] == 2
        assert result.protocol_counters.findings_rejections == 2
        assert result.protocol_counters.provenance_rejections == 2
        assert result.protocol_counters.findings_banked == 1
        assert result.findings_markdown

    async def test_detachment_exemption(self, handler: AsyncMock) -> None:
        claim = "Supply will likely rise"
        quoted = 'The agency said "Supply will likely rise"'
        handler.return_value = ToolOutcome(content_markdown=f"Data pending.\n\n{claim}", method="plain")
        proposals = [
            {"claim": text, "evidence_refs": [ref]}
            for text, ref in [(claim, "ev_1"), (claim, "ev_2"), (quoted, "ev_1")]
        ]
        llm = FakeLlm(
            [
                batch(plan()),
                batch(fetch("page")),
                batch(tool_call("bank", "record_findings", {"findings": proposals})),
                response("done"),
                response("stop"),
            ]
        )
        archive = (await run(llm, tool_spec("fetch", handler))).protocol_archive
        assert archive["lint_rejections"] == 1
        assert [(f["claim"], f["evidence_refs"]) for f in archive["findings"]] == [
            (claim, ["ev_2"]),
            (quoted, ["ev_1"]),
        ]

    async def test_empty_wallet_cannot_cover_a_gap(self, handler, monkeypatch):
        monkeypatch.setattr(providers, "_ASKNEWS_OUT_OF_CREDITS", True)
        gaps = [{"id": name, "question": name} for name in ("gap_supply", "gap_demand")]
        accounting = [{"gap_id": gap["id"], "actions_taken": "Fetched report"} for gap in gaps]
        llm = FakeLlm(
            [
                batch(plan(gaps=gaps)),
                batch(fetch("a"), tool_call("news", "search_news", {"query": "demand"})),
                batch(conclude("early", gap_accounting=accounting)),
                batch(fetch("b", "demand")),
                batch(conclude("end", gap_accounting=accounting)),
                response("done"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler), tool_spec("search_news", search_news))
        assert [r["call_id"] for r in result.protocol_archive["rejections"]] == ["early"]
        assert result.telemetry.stop_reason == "concluded"

    async def test_conclude_gate(self, handler: AsyncMock) -> None:
        llm = FakeLlm([batch(plan()), *(batch(conclude(i)) for i in ("first", "second", "third")), response("done")])
        result = await run(llm)
        assert result.telemetry.stop_reason == "concluded"
        assert result.protocol_archive["conclude_gate_rejections"] == 2
        for turn in llm.calls[2:-1]:
            assert "gap_supply" in turn["messages"][-1]["content"]
        accounting = [{"gap_id": "gap_supply"}]
        llm = FakeLlm(
            [
                batch(plan()),
                batch(fetch("a"), fetch("b", "data")),
                batch(conclude("end", gap_accounting=accounting)),
                response("done"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        assert not result.protocol_archive["rejections"]
        assert result.telemetry.stop_reason == "concluded"

    async def test_conclude_keeps_all_banked_findings(self, handler: AsyncMock) -> None:
        findings = [{"claim": f"Report item {index} is recorded.", "evidence_refs": ["ev_1"]} for index in range(4)]
        accounting = [{"gap_id": "gap_supply", "actions_taken": "Read report"}]
        llm = FakeLlm(
            [
                batch(plan()),
                batch(fetch("a"), fetch("b", "data")),
                batch(tool_call("bank", "record_findings", {"findings": findings})),
                batch(conclude("end", gap_accounting=accounting)),
                response("done"),
            ]
        )

        result = await run(llm, tool_spec("fetch", handler))
        assert len(result.protocol_archive["findings"]) == 4
        assert result.telemetry.stop_reason == "concluded"

    @pytest.mark.parametrize(("method", "accepted"), [("plain", True), ("blocked", False)])
    async def test_fetch_citation_needs_one_success(self, handler: AsyncMock, method: str, accepted: bool) -> None:
        handler.return_value = ToolOutcome(content_markdown=SUPPLY_REPORT, method=method)
        accounting = [{"gap_id": "gap_supply", "actions_taken": "Fetched report"}]
        llm = FakeLlm(
            [
                batch(plan()),
                batch(fetch("a")),
                batch(conclude("end", gap_accounting=accounting)),
                response("done"),
                response("stop"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        assert (result.telemetry.stop_reason == "concluded") is accepted

    async def test_internal_tools_admitted_past_deadline(self, handler: AsyncMock) -> None:
        bank = tool_call(
            "bank", "record_findings", {"findings": [{"claim": "Supply rose.", "evidence_refs": ["ev_1"]}]}
        )
        llm = FakeLlm(
            [
                batch(plan()),
                batch(fetch("page")),
                batch(fetch("late"), bank, conclude("end", pending_leads=["price"])),
                response("done"),
            ]
        )
        result = await run(
            llm, tool_spec("fetch", handler), max_tool_calls=2, now=lambda: 0.95 if len(llm.calls) >= 3 else 0.0
        )
        handler.assert_awaited_once()
        assert result.telemetry.tool_calls == 4
        assert result.telemetry.stop_reason == "concluded"
        assert len(result.protocol_archive["findings"]) == 1
        assert result.protocol_archive["pending_leads"] == ["price"]
        assert [r["call_id"] for r in result.protocol_archive["rejections"]] == ["late"]

    @pytest.mark.parametrize("steps", [1, 2])
    async def test_one_nudge(self, steps: int) -> None:
        llm = FakeLlm([response("done"), response("stop")])
        result = await run(llm, max_steps=steps)
        assert result.continuation_context is not None
        assert result.continuation_context.messages[-1]["role"] == "assistant"
        assert len([m for m in result.raw_messages[2:] if m["role"] == "user"]) == 1
        assert result.telemetry.stop_reason == ("step_limit" if steps == 1 else "no_action")

    async def test_nudge_does_not_strip_later_image(self, handler: AsyncMock) -> None:
        url = "https://example.org/report"
        image = ImageView("chart", url, url, "source", 1, 1, 1, 1, None, b"chart")
        handler.return_value = ToolOutcome(content_markdown="Chart", method="plain", image_views=[image])
        llm = FakeLlm([response("done"), batch(plan()), batch(fetch("page"), conclude("end")), response("done")])
        result = await run(llm, tool_spec("fetch", handler), max_steps=4)
        assert result.continuation_context is not None
        assert result.raw_messages[-2]["content"][-1]["image_id"] == image.image_id
        assert result.continuation_context.messages == result.raw_messages

    async def test_conclude_on_last_step_respects_cap(self) -> None:
        result = await run(FakeLlm([batch(conclude("end"))]), max_steps=1)
        assert result.telemetry.stop_reason == "concluded"
        assert result.raw_messages[-1]["tool_call_id"] == "end"

    async def test_closing_calls_are_recorded_without_execution(self, handler: AsyncMock) -> None:
        end = conclude("end", gap_accounting=[{"gap_id": "gap_supply", "actions_taken": "Fetched report"}])
        llm = FakeLlm([batch(plan()), batch(fetch("page")), batch(end), batch(fetch("extra"), conclude("again"))])
        result = await run(llm, tool_spec("fetch", handler))
        handler.assert_awaited_once()
        assert result.telemetry.stop_reason == "concluded"
        assert result.telemetry.per_tool_counts == {"set_research_plan": 1, "fetch": 1, "conclude": 1}
        assert [item["call_id"] for item in result.protocol_archive["rejections"]] == ["extra", "again"]
        assert [message["tool_call_id"] for message in result.raw_messages[-2:]] == ["extra", "again"]

    async def test_clean_conclude_has_no_interruption_note(self, handler: AsyncMock) -> None:
        end = conclude(
            "end",
            gap_accounting=[{"gap_id": "gap_supply", "actions_taken": "read report"}],
            final_findings=[{"claim": "Supply rose.", "evidence_refs": ["ev_1"]}],
        )
        result = await run(
            FakeLlm([batch(plan()), batch(fetch("page")), batch(end), response("done")]), tool_spec("fetch", handler)
        )
        assert result.continuation_context is not None
        assert result.continuation_context.messages == result.raw_messages
        assert result.raw_messages[-2]["tool_call_id"] == "end"
        assert result.raw_messages[-1]["content"] == "done"
        assert len(result.protocol_archive["findings"]) == 1

    @pytest.mark.parametrize("forecast", [{"question_type": "binary", "posterior_prob": 0.375}])
    async def test_pre_research_forecast_is_the_plan_forecast(
        self, forecast: dict[str, object], handler: AsyncMock
    ) -> None:
        llm = FakeLlm(
            [
                batch(plan(dry_run_forecast=forecast), fetch("early", "first")),
                batch(fetch("page")),
                response("done"),
                response("stop"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        assert result.pre_research_forecast == forecast
        assert handler.await_args_list == [
            call(url="https://example.org/first"),
            call(url="https://example.org/report"),
        ]
        assert not result.protocol_archive["rejections"]
        assert result.protocol_archive["plan_nudges"] == 0

    async def test_opening_forecast_is_frozen_before_research(self, handler: AsyncMock) -> None:
        first = {"question_type": "binary", "posterior_prob": 0.2, "extra": "discard"}
        later = {"question_type": "binary", "posterior_prob": 0.8}
        llm = FakeLlm(
            [
                batch(plan(dry_run_forecast=first)),
                batch(fetch("page")),
                batch(plan(dry_run_forecast=later)),
                response("done"),
                response("stop"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        assert result.pre_research_forecast == {"question_type": "binary", "posterior_prob": 0.2}
        assert result.telemetry.pre_forecast == "recorded"

    async def test_forecast_after_research_is_not_a_baseline(self, handler: AsyncMock) -> None:
        llm = FakeLlm(
            [
                batch(plan()),
                batch(fetch("page")),
                batch(plan(dry_run_forecast={"question_type": "binary", "posterior_prob": 0.8})),
                response("done"),
                response("stop"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        assert result.pre_research_forecast is None

    async def test_skipped_plan_cannot_supply_baseline_after_fetch(self, handler: AsyncMock) -> None:
        llm = FakeLlm(
            [
                batch(fetch("blocked-first")),
                batch(fetch("blocked-second")),
                batch(fetch("delivered")),
                batch(plan(dry_run_forecast={"question_type": "binary", "posterior_prob": 0.8})),
                response("done"),
                response("stop"),
            ]
        )
        result = await run(llm, tool_spec("fetch", handler))
        assert result.protocol_archive["plan_skipped"]
        handler.assert_awaited_once()
        assert result.pre_research_forecast is None

    async def test_invalid_opening_forecast_is_not_scored(self) -> None:
        result = await run(
            FakeLlm([batch(plan(dry_run_forecast={"invalid": True})), response("done"), response("stop")])
        )
        assert result.pre_research_forecast is None
        assert result.telemetry.pre_forecast == "invalid"

    @pytest.mark.parametrize(
        "malformed_forecast",
        ['{"question_type":"numeric","posterior_prob":0.6', "forecast text instead of an object"],
    )
    async def test_unparseable_forecast_does_not_reject_plan(self, malformed_forecast: str) -> None:
        llm = FakeLlm([batch(plan(dry_run_forecast=malformed_forecast)), response("done"), response("stop")])

        result = await run(llm)
        assert result.protocol_archive["plan"] is not None
        assert result.pre_research_forecast is None
        assert result.telemetry.pre_forecast == "invalid"
        assert not result.protocol_archive["rejections"]

    @pytest.mark.parametrize("value", ["1", "42"])
    async def test_computed_evidence_needs_declared_inputs(self, tmp_path: Path, value: str) -> None:
        ws = PythonWorkspace(tmp_path)
        url = "https://example.org/source.csv"
        name = ws.publish(url, f"value\n{value}".encode(), "text/csv")
        handler = AsyncMock(return_value=ToolOutcome(content_markdown=value, method="run_python"))
        calls = [
            tool_call("none", "run_python", {"code": "print(1)"}),
            tool_call("bad", "run_python", {"code": "bad", "input_files": ["missing"]}),
            tool_call("good", "run_python", {"code": "print(total)", "input_files": [name]}),
        ]
        llm = FakeLlm([batch(plan()), batch(*calls), response("done"), response("stop")])
        token = workspace.set(ws)
        try:
            result = await run(llm, tool_spec("run_python", handler))
        finally:
            workspace.reset(token)
        handler.assert_has_awaits([call(code="print(1)"), call(code="print(total)")], any_order=True)
        assert handler.await_count == 2
        evidence = result.protocol_archive["delivered_evidence"].values()
        expected = [("good", url, value)] if value == "42" else []
        assert [(item["tool_call_id"], item["source_url"], item["text"]) for item in evidence] == expected
        good = next(message for message in result.raw_messages if message.get("tool_call_id") == "good")
        assert good["content"].endswith(value)
        assert [r["call_id"] for r in result.protocol_archive["rejections"]] == ["bad"]
