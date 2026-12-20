"""Planning, numbered evidence and conclusion rules for the rigor arm."""

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from metaculus_bot.backtest.live.rigor.constants import CLOSING_INSTRUCTION
from metaculus_bot.backtest.live.rigor.findings import bank_findings, render_findings, validate_findings
from metaculus_bot.backtest.live.rigor.gates import (
    PLAN_REQUIRED_NUDGE,
    coerce_pending_leads,
    coerce_planned_gaps,
    conclude_gate_debts,
)
from metaculus_bot.backtest.live.rigor.passages import mark_passages, passages_for, tier_updates
from metaculus_bot.backtest.live.rigor.prompt import RIGOR_RUN_PYTHON_DESCRIPTION
from metaculus_bot.backtest.live.rigor.schemas import (
    INTERNAL_TOOL_NAMES,
    RIGOR_RUN_PYTHON_PARAMETERS,
    internal_tool_schemas,
)
from metaculus_bot.backtest.live.rigor.types import ResearchPlan, RigorState
from metaculus_bot.constants import (
    ASKNEWS_OUT_OF_CREDITS_REASON,
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
    RESEARCH_PROTOCOL_BENCH_MAX_CONCLUDE_REJECTIONS,
    RESEARCH_PROTOCOL_BENCH_MAX_GAPS,
    RESEARCH_PROTOCOL_BENCH_MAX_PLAN_NUDGES,
)
from metaculus_bot.research.agentic.dispatch import (
    ToolObserver,
    _append_tool_messages,
    _count_admitted,
    _record_tool_event,
    _tool_error_result,
    budget_status_line,
    execute_external_call,
    format_tool_content,
    parse_arguments,
)
from metaculus_bot.research.agentic.loop_state import (
    _LoopState,
    _must_conclude,
    _ToolCall,
    _ToolExecutionResult,
)
from metaculus_bot.research.agentic.protocol import Finalization, _drop_unsupported_fields, _summarize_dry_run
from metaculus_bot.research.agentic.tool_schemas import external_tool_schemas
from metaculus_bot.research.agentic.types import (
    LoopConfig,
    ProtocolCounters,
    ToolOutcome,
    ToolSpec,
)
from metaculus_bot.research.workspace import workspace

logger = logging.getLogger(__name__)


def _python_spec(tool: ToolSpec) -> ToolSpec:
    async def run_python(code: str, input_files: list[str] | None = None) -> ToolOutcome:
        if input_files is not None and (
            not isinstance(input_files, list)
            or any(not isinstance(name, str) or name not in workspace.get().sources for name in input_files)
        ):
            return ToolOutcome(
                content_markdown="Input files must be names delivered by fetch.", method="internal", status="error"
            )
        return await tool.handler(code=code)

    return replace(
        tool,
        description=RIGOR_RUN_PYTHON_DESCRIPTION,
        parameters=RIGOR_RUN_PYTHON_PARAMETERS,
        handler=run_python,
    )


class RigorProtocol:
    name = "rigor"

    def __init__(self) -> None:
        self.state = RigorState()
        self.external_calls = 0
        self._opening_forecast: dict[str, Any] | None = None

    def tool_specs(self, tools: list[ToolSpec]) -> list[ToolSpec]:
        return [_python_spec(tool) if tool.name == "run_python" else tool for tool in tools]

    def tool_schemas(self, tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [*internal_tool_schemas(), *external_tool_schemas(tools)]

    def before_tools(self, state: _LoopState, assistant_text: str, tool_calls: list[_ToolCall]) -> None:
        pass

    def _record_rejection(self, call: _ToolCall, reason: str) -> None:
        self.state.rejections.append({"call_id": call.id, "tool": call.name, "reason": reason})

    def _reject(self, call: _ToolCall, reason: str, limit: int) -> _ToolExecutionResult:
        self._record_rejection(call, reason)
        return _tool_error_result(call, reason, limit)

    def _admit(
        self,
        calls: list[_ToolCall],
        state: _LoopState,
        config: LoopConfig,
        *,
        must_conclude: bool,
        results: dict[str, _ToolExecutionResult],
    ) -> list[_ToolCall]:
        admitted = []
        gated = False
        telemetry = state.telemetry
        for call in calls:
            if call.name not in INTERNAL_TOOL_NAMES:
                if must_conclude or telemetry.tool_calls >= config.max_tool_calls:
                    results[call.id] = self._reject(
                        call,
                        "Tool call rejected: the research budget is exhausted or you must conclude now. "
                        "No further external tool calls will run — call conclude to finish, "
                        "or record_findings to bank what you already have.",
                        config.max_result_chars,
                    )
                    continue
                if self.state.research_plan is None and not self.state.plan_skipped:
                    gated = True
                    results[call.id] = self._reject(
                        call, f"Tool call rejected: {PLAN_REQUIRED_NUDGE}.", config.max_result_chars
                    )
                    continue
            _count_admitted(call, state)
            admitted.append(call)
        if gated:
            self.state.plan_nudges += 1
            self.state.plan_skipped = self.state.plan_nudges >= RESEARCH_PROTOCOL_BENCH_MAX_PLAN_NUDGES
        return admitted

    def _set_plan(self, arguments: dict[str, Any], state: _LoopState, config: LoopConfig) -> ToolOutcome:
        gaps, issues = coerce_planned_gaps(arguments.get("gaps"), max_gaps=RESEARCH_PROTOCOL_BENCH_MAX_GAPS)
        if not gaps:
            notes = "; ".join(issues) or "provide at least one ranked research gap"
            return ToolOutcome(
                content_markdown=f"Research plan rejected: {PLAN_REQUIRED_NUDGE} ({notes}).",
                method="internal",
                status="error",
            )
        sensitive = arguments.get("sensitive_assumptions")
        assumptions = [item for item in sensitive if isinstance(item, str)] if isinstance(sensitive, list) else []
        raw = arguments.get("dry_run_forecast")
        payload = raw.copy() if isinstance(raw, dict) else None
        if payload is not None:
            _drop_unsupported_fields(payload)
        plan = ResearchPlan(gaps=gaps, sensitive_assumptions=assumptions, dry_run_forecast=payload)
        self.state.research_plan = plan
        forecast = _summarize_dry_run(plan.dry_run_forecast)
        logger.info("%sGHOST_PRE: gaps=%s sensitive_assumptions=%s", state.log_prefix, len(gaps), len(assumptions))
        if forecast is not None and self._opening_forecast is None and self.external_calls == 0:
            self._opening_forecast = payload
            state.telemetry.pre_forecast = "recorded"
            if forecast["qtype"] == "pmf" and config.bin_labels is not None:
                forecast["bin_labels"] = config.bin_labels
            logger.info("%sGHOST_PRE_JSON: %s", state.log_prefix, json.dumps(forecast, separators=(",", ":")))
        elif self._opening_forecast is None and self.external_calls == 0:
            state.telemetry.pre_forecast = "missing" if raw is None else "invalid"
        lines = [f"Research plan set: {len(gaps)} gap(s), {len(assumptions)} sensitive assumption(s)."]
        if raw is not None and forecast is None:
            if not isinstance(raw, dict):
                received = "a string" if isinstance(raw, str) else type(raw).__name__
                issue = f"expected a JSON object, received {received}"
            else:
                issue = "the object did not match a supported structured forecast"
            lines.append(f"dry_run_forecast could not be parsed: {issue}.")
        if issues:
            lines.append("Notes:")
            lines.extend(f"- {issue}" for issue in issues)
        return ToolOutcome(content_markdown="\n".join(lines), method="internal")

    def _findings(self, call: _ToolCall, arguments: dict[str, Any], state: _LoopState) -> ToolOutcome:
        concluding = call.name == "conclude"
        label = "final_findings" if concluding else "findings"
        validation = validate_findings(
            arguments.get(label),
            self.state,
            label=label,
            delivered_image_ids=state.delivered_image_ids,
            image_sources=state.image_sources_by_id,
        )
        banked, duplicates = bank_findings(self.state, validation.accepted)
        self.state.lint_rejections += validation.lint_rejections
        self.state.provenance_rejections += validation.provenance_rejections
        rejected = validation.rejected
        if concluding:
            leads, errors = coerce_pending_leads(arguments.get("pending_leads"))
            self.state.pending_leads = leads
            self.state.explicit_conclude = True
            rejected.extend(errors)
            lines = [
                f"Concluded with {len(self.state.findings)} total finding(s), including {banked} added by this "
                f"conclude call and {len(leads)} pending lead(s)."
            ]
        else:
            lines = [f"Recorded {banked} finding(s)."]
        if banked:
            lines.append("Current finding identities: " + ", ".join(f.finding_id or "" for f in self.state.findings))
        if duplicates:
            lines.append(f"Skipped {duplicates} finding(s) already recorded earlier in this run.")
        if rejected:
            lines.append("Rejected:")
            for reason in rejected:
                self._record_rejection(call, reason)
                lines.append(f"- {reason}")
        return ToolOutcome(content_markdown="\n".join(lines), method="internal")

    def _internal(
        self, call: _ToolCall, state: _LoopState, config: LoopConfig, now: Callable[[], float]
    ) -> _ToolExecutionResult:
        limit = config.max_result_chars
        try:
            arguments = parse_arguments(call.arguments)
        except ValueError as exc:
            return self._reject(call, f"Invalid tool arguments: {exc}", limit)
        if call.name == "set_research_plan":
            outcome = self._set_plan(arguments, state, config)
            if outcome.status == "error":
                self._record_rejection(call, outcome.content_markdown)
        else:
            if (
                call.name == "conclude"
                and not _must_conclude(state, config, now)
                and self.state.conclude_gate_rejections < RESEARCH_PROTOCOL_BENCH_MAX_CONCLUDE_REJECTIONS
            ):
                debts = conclude_gate_debts(self.state, arguments, external_calls=self.external_calls)
                if debts:
                    self.state.conclude_gate_rejections += 1
                    reason = (
                        "Conclude rejected — resolve the outstanding research debt below before concluding "
                        "(a forced deadline conclusion overrides this):\n- " + "\n- ".join(debts)
                    )
                    return self._reject(call, reason, limit)
            outcome = self._findings(call, arguments, state)
        return _ToolExecutionResult(
            call.id,
            call.name,
            format_tool_content(call.name, outcome, limit),
            outcome,
            arguments,
        )

    def _deliver(self, call: _ToolCall, result: _ToolExecutionResult, config: LoopConfig) -> None:
        outcome = result.outcome
        if outcome.status == "error" and outcome.method == "internal":
            self._record_rejection(call, outcome.content_markdown)
        if outcome.error_type != ASKNEWS_OUT_OF_CREDITS_REASON:
            self.external_calls += 1
        for url, tier in tier_updates(call.name, result.arguments, outcome).items():
            if self.state.url_best_tier.get(url) != "fetched":
                self.state.url_best_tier[url] = tier
        passages = passages_for(call.name, result.arguments, outcome, workspace_sources=workspace.get().sources)
        # Keep the same page window as simple and spend the extra space only on markup.
        header, separator, body = format_tool_content(call.name, outcome, config.max_result_chars).partition("\n\n")
        marked, delivered = mark_passages(
            body,
            passages,
            first_number=self.state.next_evidence_number,
            max_markup_chars=RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
            tool_call_id=call.id,
            tool_name=call.name,
        )
        result.content = header + separator + marked
        self.state.delivered_evidence.update((item.ref, item) for item in delivered)
        self.state.next_evidence_number += len(delivered)

    async def execute_batch(
        self,
        tool_calls: list[_ToolCall],
        *,
        tools_by_name: dict[str, ToolSpec],
        state: _LoopState,
        config: LoopConfig,
        now: Callable[[], float],
        must_conclude: bool,
        observe: ToolObserver | None,
    ) -> None:
        limit = config.max_result_chars + RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS
        if self.state.explicit_conclude:
            rejected = {call.id: self._reject(call, "Research already concluded.", limit) for call in tool_calls}
            _append_tool_messages(tool_calls, rejected, state=state, config=config, budget_line="")
            state.telemetry.stop_reason = "concluded"
            return
        results: dict[str, _ToolExecutionResult] = {}
        plans = [call for call in tool_calls if call.name == "set_research_plan"]
        remaining = [call for call in tool_calls if call.name != "set_research_plan"]
        for call in self._admit(plans, state, config, must_conclude=must_conclude, results=results):
            results[call.id] = self._internal(call, state, config, now)
        admitted = self._admit(remaining, state, config, must_conclude=must_conclude, results=results)

        async def run(call: _ToolCall) -> None:
            results[call.id] = await execute_external_call(
                call, tools_by_name, config, max_chars=limit, observe=observe
            )

        try:
            async with asyncio.TaskGroup() as group:
                for call in admitted:
                    if call.name in INTERNAL_TOOL_NAMES:
                        results[call.id] = self._internal(call, state, config, now)
                    else:
                        group.create_task(run(call))
        finally:
            for call in admitted:
                if call.id not in results:
                    results[call.id] = self._reject(call, "Call interrupted before completion.", limit)
                elif call.name not in INTERNAL_TOOL_NAMES:
                    self._deliver(call, results[call.id], config)
            if self.state.explicit_conclude and state.telemetry.steps == config.max_steps:
                state.telemetry.stop_reason = "concluded"
            _append_tool_messages(
                tool_calls,
                results,
                state=state,
                config=replace(config, max_result_chars=limit),
                budget_line=self.budget_line(state, config, now),
            )

    def on_interrupted_response(self, state: _LoopState, tool_calls: list[_ToolCall], config: LoopConfig) -> None:
        for call in tool_calls:
            _record_tool_event(state, call)
            state.messages.append(
                {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": "Tool call cancelled."}
            )

    def on_text_turn(self, state: _LoopState, text: str) -> str | None:
        if self.state.explicit_conclude or self.state.nudged_for_no_action:
            return None
        self.state.nudged_for_no_action = True
        return "call conclude or use tools"

    def should_stop(self, state: _LoopState) -> bool:
        return state.telemetry.stop_reason == "concluded"

    def budget_line(self, state: _LoopState, config: LoopConfig, now: Callable[[], float]) -> str:
        if self.state.explicit_conclude:
            return "" if self.should_stop(state) else f"\n{CLOSING_INSTRUCTION}"
        plan = self.state.research_plan
        gaps = f" plan_gaps=[{', '.join(gap.id for gap in plan.gaps)}]" if plan else ""
        return budget_status_line(state, config, now, conclude_text="you must conclude now", suffix=gaps)

    def finalize(self, state: _LoopState) -> Finalization:
        telemetry = state.telemetry
        telemetry.concluded_early = self.state.explicit_conclude and not telemetry.deadline_hit
        if not telemetry.stop_reason:
            telemetry.stop_reason = "concluded" if self.state.explicit_conclude else "no_action"
        messages = state.messages
        if (
            self.state.nudged_for_no_action
            and messages[-1]["role"] == "user"
            and isinstance(messages[-1]["content"], str)
        ):
            messages = messages[:-1]
        return Finalization(render_findings(self.state.findings, self.state.pending_leads), None, messages)

    def pre_research_forecast(self) -> dict[str, Any] | None:
        return self._opening_forecast

    def counters(self) -> ProtocolCounters:
        state = self.state
        return ProtocolCounters(
            plan_nudges=state.plan_nudges,
            conclude_gate_rejections=state.conclude_gate_rejections,
            findings_rejections=sum(item["tool"] == "record_findings" for item in state.rejections),
            lint_rejections=state.lint_rejections,
            provenance_rejections=state.provenance_rejections,
            findings_banked=len(state.findings),
        )

    def archive(self) -> dict[str, Any]:
        state = self.state
        return {
            "plan": state.research_plan.model_dump() if state.research_plan else None,
            "findings": [finding.model_dump() for finding in state.findings],
            "pending_leads": state.pending_leads,
            "delivered_evidence": {ref: item.model_dump() for ref, item in state.delivered_evidence.items()},
            "rejections": state.rejections,
            "plan_nudges": state.plan_nudges,
            "plan_skipped": state.plan_skipped,
            "conclude_gate_rejections": state.conclude_gate_rejections,
            "lint_rejections": state.lint_rejections,
            "provenance_rejections": state.provenance_rejections,
        }
