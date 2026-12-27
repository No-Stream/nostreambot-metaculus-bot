"""Research policy for one conversation, including tool admission and forecast handoff."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, get_args

from metaculus_bot.numeric.date_axis import to_epoch
from metaculus_bot.question_types import QuestionType
from metaculus_bot.research.agentic.dispatch import (
    ToolObserver as ToolObserver,
)
from metaculus_bot.research.agentic.dispatch import (
    _admit_tool_calls,
    _append_tool_messages,
    _record_tool_event,
    _tool_error_result,
    budget_status_line,
    execute_external_call,
    parse_arguments,
)
from metaculus_bot.research.agentic.loop_state import (
    _LoopState,
    _ToolCall,
    _ToolExecutionResult,
)
from metaculus_bot.research.agentic.peer_transcript import shareable_text
from metaculus_bot.research.agentic.tool_schemas import PRIVATE_FORECAST, _tool_schemas
from metaculus_bot.research.agentic.types import LoopConfig, ProtocolCounters, ToolOutcome, ToolSpec
from metaculus_bot.research.section_format import _demote_inner_headings
from metaculus_bot.structured_output_schema import (
    _QUESTION_TYPE_TO_MODEL,
    BinaryStructured,
    BlockType,
    DateStructured,
    MultipleChoiceStructured,
    NumericStructured,
    PmfStructured,
    extract_json_block,
    parse_structured_block,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Finalization:
    findings_markdown: str
    interruption_note: str | None  # appended as a user message when not None
    continuation_messages: list[dict[str, Any]]  # what ContinuationContext carries


class ResearchProtocol(Protocol):
    name: str

    def tool_specs(self, tools: list[ToolSpec]) -> list[ToolSpec]: ...
    def tool_schemas(self, tools: list[ToolSpec]) -> list[dict[str, Any]]: ...
    def before_tools(self, state: _LoopState, assistant_text: str, tool_calls: list[_ToolCall]) -> None: ...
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
    ) -> None: ...
    def on_interrupted_response(self, state: _LoopState, tool_calls: list[_ToolCall], config: LoopConfig) -> None: ...
    def on_text_turn(self, state: _LoopState, text: str) -> str | None: ...  # a nudge to append, or None to end
    def should_stop(self, state: _LoopState) -> bool: ...
    def budget_line(self, state: _LoopState, config: LoopConfig, now: Callable[[], float]) -> str: ...
    def finalize(self, state: _LoopState) -> Finalization: ...
    def pre_research_forecast(self) -> dict[str, Any] | None: ...  # the structured payload as submitted
    def archive(self) -> dict[str, Any]: ...
    def counters(self) -> ProtocolCounters: ...


def _summarize_dry_run(dry_run_forecast: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a dry-run forecast for the GHOST_PRE_JSON marker."""
    if not isinstance(dry_run_forecast, dict):
        return None
    raw_text = f"```json\n{json.dumps(dry_run_forecast, separators=(',', ':'))}\n```"
    return _parse_dry_run_forecast(raw_text)


# Derive supported types from the shared question-type definition.
_GHOST_QTYPES: tuple[QuestionType, ...] = get_args(QuestionType)
_GHOST_DRY_RUN_TYPES: tuple[BlockType, ...] = (*_GHOST_QTYPES, "pmf")


def _declared_qtype(raw_text: str) -> BlockType | None:
    """Read the structured block's declared type before calling the matching parser."""
    raw = extract_json_block(raw_text)
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    declared = payload.get("question_type")
    return declared if declared in _GHOST_DRY_RUN_TYPES else None


def _parse_dry_run_forecast(raw_text: str) -> dict[str, Any] | None:
    """Parse a structured dry-run forecast into its telemetry representation."""
    declared_type = _declared_qtype(raw_text)
    candidate_qtypes = (declared_type,) if declared_type is not None else _GHOST_DRY_RUN_TYPES
    for qtype in candidate_qtypes:
        block = parse_structured_block(raw_text, qtype)
        if isinstance(block, BinaryStructured):
            return {"qtype": "binary", "prob": float(block.posterior_prob)}
        if isinstance(block, MultipleChoiceStructured):
            return {
                "qtype": "multiple_choice",
                "option_probs": {name: float(prob) for name, prob in block.option_probs.items()},
            }
        if isinstance(block, NumericStructured) and block.declared_percentiles:
            declared = {float(pct): float(value) for pct, value in block.declared_percentiles.items()}
            return {
                "qtype": "numeric",
                "declared_percentiles": declared,
                "median": declared.get(0.5),
                "prob_below_lower_bound": block.prob_below_lower_bound,
                "prob_above_upper_bound": block.prob_above_upper_bound,
            }
        if isinstance(block, DateStructured):
            declared = {float(pct): to_epoch(moment) for pct, moment in block.declared_percentiles.items()}
            return {
                "qtype": "date",
                "declared_percentiles": declared,
                "median": declared.get(0.5),
                "prob_below_lower_bound": block.prob_below_lower_bound,
                "prob_above_upper_bound": block.prob_above_upper_bound,
            }
        if isinstance(block, PmfStructured):
            return {"qtype": "pmf", "bin_probs": {name: float(prob) for name, prob in block.bin_probs.items()}}
    return None


def _drop_unsupported_fields(payload: dict[str, Any]) -> list[str]:
    declared = payload.get("question_type")
    dropped = []
    if declared in _GHOST_DRY_RUN_TYPES:
        dropped = sorted(payload.keys() - _QUESTION_TYPE_TO_MODEL[declared].model_fields.keys())
        for key in dropped:
            del payload[key]
    return dropped


class SimpleProtocol:
    name = "simple"

    def __init__(self) -> None:
        self._opening_forecast: dict[str, Any] | None = None

    def tool_specs(self, tools: list[ToolSpec]) -> list[ToolSpec]:
        return tools

    def tool_schemas(self, tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return _tool_schemas(tools)

    def before_tools(self, state: _LoopState, assistant_text: str, tool_calls: list[_ToolCall]) -> None:
        if any(call.name != PRIVATE_FORECAST for call in tool_calls):
            state.private_update_report_candidate = ""
        elif state.telemetry.tool_calls and assistant_text:
            state.private_update_report_candidate = assistant_text

    def _private_forecast(self, state: _LoopState, call: _ToolCall, config: LoopConfig) -> _ToolExecutionResult:
        try:
            payload = parse_arguments(call.arguments)
        except ValueError:
            payload = {}
        # The original arguments already live in the private conversation. Only the opening call is scored.
        if state.telemetry.steps != 1 or state.telemetry.pre_forecast != "missing":
            if not payload:
                return _tool_error_result(call, "Provide a forecast update or explanation.", config.max_result_chars)
            outcome = ToolOutcome(content_markdown="Update saved privately.", method="internal")
            return _ToolExecutionResult(
                tool_call_id=call.id,
                tool_name=call.name,
                content=outcome.content_markdown,
                outcome=outcome,
                arguments=payload,
            )

        payload.pop("explanation", None)
        dropped = _drop_unsupported_fields(payload)
        notice = f" Ignored unsupported forecast fields: {', '.join(dropped)}." if dropped else ""
        forecast = _summarize_dry_run(payload)
        if forecast is None:
            state.telemetry.pre_forecast = "invalid"
            return _tool_error_result(
                call, "Could not read initial estimate. Continue researching." + notice, config.max_result_chars
            )
        if forecast.get("qtype") == "pmf" and config.bin_labels is not None:
            forecast["bin_labels"] = config.bin_labels
        self._opening_forecast = payload
        state.telemetry.pre_forecast = "recorded"
        logger.info("%sGHOST_PRE_JSON: %s", state.log_prefix, json.dumps(forecast, separators=(",", ":")))
        outcome = ToolOutcome(content_markdown="Initial estimate saved privately." + notice, method="internal")
        return _ToolExecutionResult(
            tool_call_id=call.id,
            tool_name=call.name,
            content=outcome.content_markdown,
            outcome=outcome,
            arguments=payload,
        )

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
        results = {}
        research = []
        for call in tool_calls:
            if call.name == PRIVATE_FORECAST:
                results[call.id] = self._private_forecast(state, call, config)
            else:
                research.append(call)
        admitted = _admit_tool_calls(research, state, config, must_conclude=must_conclude)

        async def run(call: _ToolCall) -> None:
            results[call.id] = await execute_external_call(call, tools_by_name, config, observe=observe)

        try:
            async with asyncio.TaskGroup() as group:
                for call in admitted:
                    group.create_task(run(call))
        finally:
            for call in admitted:
                if call.id not in results:
                    results[call.id] = _tool_error_result(
                        call, "Call interrupted before completion.", config.max_result_chars
                    )
            _append_tool_messages(
                tool_calls, results, state=state, config=config, budget_line=self.budget_line(state, config, now)
            )

    def on_interrupted_response(self, state: _LoopState, tool_calls: list[_ToolCall], config: LoopConfig) -> None:
        self.before_tools(state, "", tool_calls)
        for call in tool_calls:
            result = None
            if call.name == PRIVATE_FORECAST:
                result = self._private_forecast(state, call, config)
            _record_tool_event(state, call, result)
            state.messages.append(
                {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": "Response interrupted."}
            )

    def on_text_turn(self, state: _LoopState, text: str) -> str | None:
        state.report = text
        state.telemetry.concluded_early = bool(state.report)
        state.telemetry.stop_reason = (
            ("report" if state.telemetry.tool_calls else "briefing_only") if state.report else "empty"
        )
        return None

    def should_stop(self, state: _LoopState) -> bool:
        return False

    def budget_line(self, state: _LoopState, config: LoopConfig, now: Callable[[], float]) -> str:
        return budget_status_line(state, config, now, conclude_text="finish with your report now")

    def finalize(self, state: _LoopState) -> Finalization:
        t = state.telemetry
        report = shareable_text(state.report or state.private_update_report_candidate)
        if report and not state.report:
            report = f"*Partial findings from an interrupted investigation.*\n\n{report}"
        findings_markdown = f"## Agentic Research Findings\n\n{_demote_inner_headings(report)}" if report else ""
        note = None
        if not (state.report and report) and t.steps:
            note = f"Research interrupted ({t.stop_reason}). No finished report."
        return Finalization(findings_markdown, note, state.messages)

    def pre_research_forecast(self) -> dict[str, Any] | None:
        return self._opening_forecast

    def archive(self) -> dict[str, Any]:
        return {}

    def counters(self) -> ProtocolCounters:
        return ProtocolCounters()
