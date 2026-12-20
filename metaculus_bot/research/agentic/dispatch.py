from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Any

from aiohttp import ClientError
from httpx import HTTPError
from pydantic import ValidationError

from metaculus_bot.constants import (
    ASKNEWS_OUT_OF_CREDITS_REASON,
    GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS,
)
from metaculus_bot.research.agentic.image_messages import image_reference_message, image_source_urls
from metaculus_bot.research.agentic.loop_state import (
    _LoopState,
    _must_conclude,
    _remaining_s,
    _ToolCall,
    _ToolExecutionResult,
)
from metaculus_bot.research.agentic.types import LoopConfig, ToolEvent, ToolOutcome, ToolSpec

ToolObserver = Callable[[str, dict[str, Any], ToolOutcome], None]


def _truncate_content(content: str, max_chars: int) -> tuple[str, bool]:
    if len(content) <= max_chars:
        return content, False
    marker = f"\n[truncated at {len(content)} chars]"
    clipped = content[: max(0, max_chars - len(marker))].rstrip()
    return f"{clipped}{marker}", True


def _tool_metadata_lines(tool_name: str, outcome: ToolOutcome, max_chars: int) -> list[str]:
    lines = [f"tool: {tool_name}", f"status: {outcome.status}"]
    if outcome.method:
        lines.append(f"method: {outcome.method}")
    if outcome.local_file is not None:
        lines.append(f"local file: {outcome.local_file}")
    if outcome.links:
        links = [f"- {link}" for link in outcome.links]
        candidate = [*lines, "links:"]
        metadata_limit = max_chars // 2
        for link in links:
            if len("\n".join([*candidate, link])) > metadata_limit:
                break
            candidate.append(link)
        if len(candidate) > len(lines) + 1:
            lines = candidate
    if outcome.truncated and "[truncated at " not in outcome.content_markdown:
        lines.append("truncated: true")
    return lines


def tool_content_body_budget(tool_name: str, outcome: ToolOutcome, max_chars: int) -> int:
    """Characters available for a body after the exact bounded metadata envelope."""
    metadata = "\n".join(_tool_metadata_lines(tool_name, outcome, max_chars))
    return max(0, max_chars - len(metadata) - 2 - GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS)


def format_tool_content(tool_name: str, outcome: ToolOutcome, max_chars: int) -> str:
    body_budget = tool_content_body_budget(tool_name, outcome, max_chars)
    body, truncated = _truncate_content(outcome.content_markdown, body_budget)
    effective = outcome.model_copy(update={"content_markdown": body, "truncated": outcome.truncated or truncated})
    lines = _tool_metadata_lines(tool_name, effective, max_chars)
    revised_budget = max(
        0,
        max_chars - len("\n".join(lines)) - 2 - GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS,
    )
    if len(body) > revised_budget:
        body, _ = _truncate_content(outcome.content_markdown, revised_budget)
        effective = effective.model_copy(update={"content_markdown": body, "truncated": True})
        lines = _tool_metadata_lines(tool_name, effective, max_chars)
    if effective.content_markdown:
        lines.append("")
        lines.append(effective.content_markdown)
    return "\n".join(lines)[:max_chars]


def _with_budget_line(content: str, budget_line: str, max_chars: int) -> str:
    """Put the bounded budget status in the header, leaving continuation markers last."""
    content, _ = _truncate_content(content, max_chars)
    budget_capacity = max(0, max_chars - len(content))
    bounded_budget_line = budget_line[: min(GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS, budget_capacity)]
    header, separator, body = content.partition("\n\n")
    return f"{header}{bounded_budget_line}\n\n{body}" if separator else f"{content}{bounded_budget_line}"


def parse_arguments(arguments: str) -> dict[str, Any]:
    if not arguments.strip():
        return {}
    parsed = json.loads(arguments)
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def _tool_error_result(tool_call: _ToolCall, message: str, max_result_chars: int) -> _ToolExecutionResult:
    """Synthesize the error tool-response for a call that never reached its handler."""
    outcome = ToolOutcome(content_markdown=message, method="internal", status="error")
    return _ToolExecutionResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        content=format_tool_content(tool_call.name, outcome, max_result_chars),
        outcome=outcome,
    )


async def _run_tool_handler(
    invoke: Callable[[], Awaitable[ToolOutcome]],
    timeout_s: float | None = None,
) -> ToolOutcome:
    try:
        raw_outcome = await asyncio.wait_for(invoke(), timeout=timeout_s)
        return ToolOutcome.model_validate(raw_outcome)
    except TimeoutError:
        return ToolOutcome(
            content_markdown="Tool timed out." if timeout_s is None else f"Tool timed out after {timeout_s:.2f}s.",
            method="internal",
            status="timeout",
            error_type="TimeoutError",
        )
    except ValidationError as exc:
        return ToolOutcome(
            content_markdown=f"Tool returned invalid outcome: {exc.errors()[0]['msg']}",
            method="internal",
            status="error",
            error_type=type(exc).__name__,
        )
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, HTTPError, ClientError) as exc:
        return ToolOutcome(
            content_markdown=f"{type(exc).__name__}: {exc}",
            error_type=type(exc).__name__,
            method="internal",
            status="error",
        )


async def execute_external_call(
    call: _ToolCall,
    tools_by_name: dict[str, ToolSpec],
    config: LoopConfig,
    *,
    max_chars: int | None = None,
    observe: ToolObserver | None = None,
) -> _ToolExecutionResult:
    limit = config.max_result_chars if max_chars is None else max_chars
    try:
        arguments = parse_arguments(call.arguments)
    except (json.JSONDecodeError, ValueError) as exc:
        return _tool_error_result(call, f"Invalid tool arguments: {exc}", limit)

    spec = tools_by_name.get(call.name)
    if spec is None:
        return _tool_error_result(call, f"Unknown tool: {call.name}", limit)

    def invoke() -> Awaitable[ToolOutcome]:
        for key in spec.parameters.get("required", ()):
            if spec.parameters["properties"][key].get("type") == "string" and not isinstance(arguments.get(key), str):
                raise TypeError(f"{key} must be a string")
        return spec.handler(**arguments)

    outcome = await _run_tool_handler(invoke, spec.timeout_s)
    if observe is not None:
        observe(call.name, arguments, outcome)
    return _ToolExecutionResult(
        arguments=arguments,
        outcome=outcome,
        tool_call_id=call.id,
        tool_name=call.name,
        content=format_tool_content(call.name, outcome, limit),
    )


def _normalized_call_key(tool_call: _ToolCall) -> tuple[str, str]:
    """(tool, normalized-args) identity for exact-duplicate detection.

    JSON args are re-serialized with sorted keys so key-order shuffles still
    count as the same call; unparseable args fall back to the raw string.
    """
    try:
        normalized = json.dumps(json.loads(tool_call.arguments or "{}"), sort_keys=True)
    except (json.JSONDecodeError, ValueError):
        normalized = tool_call.arguments
    return (tool_call.name, normalized)


def _budget_rejected_content(tool_name: str, config: LoopConfig) -> str:
    outcome = ToolOutcome(
        content_markdown="Research budget exhausted. Finish with your report.",
        method="internal",
        status="error",
    )
    return format_tool_content(tool_name, outcome, config.max_result_chars)


def _count_admitted(call: _ToolCall, state: _LoopState) -> None:
    telemetry = state.telemetry
    telemetry.tool_calls += 1
    counts = telemetry.per_tool_counts
    counts[call.name] = counts.get(call.name, 0) + 1
    key = _normalized_call_key(call)
    if key in state.seen_tool_calls:
        telemetry.dup_tool_calls += 1
    state.seen_tool_calls.add(key)


def budget_status_line(
    state: _LoopState, config: LoopConfig, now: Callable[[], float], *, conclude_text: str, suffix: str = ""
) -> str:
    remaining = int(_remaining_s(state, now))
    if _must_conclude(state, config, now):
        return f"\n[budget: {remaining}s remaining — {conclude_text}{suffix}]"
    return (
        f"\n[budget: {remaining}s remaining, "
        f"{state.telemetry.tool_calls}/{config.max_tool_calls} tool calls used, "
        f"{state.telemetry.steps}/{config.max_steps} turns used{suffix}]"
    )


def _admit_tool_calls(
    tool_calls: list[_ToolCall], state: _LoopState, config: LoopConfig, *, must_conclude: bool
) -> list[_ToolCall]:
    accepted = []
    for call in tool_calls:
        if must_conclude or state.telemetry.tool_calls >= config.max_tool_calls:
            break
        _count_admitted(call, state)
        accepted.append(call)
    return accepted


def _absorb_tool_results(state: _LoopState, results: Sequence[_ToolExecutionResult]) -> None:
    for result in results:
        outcome = result.outcome
        if outcome.error_type and outcome.error_type != ASKNEWS_OUT_OF_CREDITS_REASON:
            state.telemetry.tool_errors.setdefault(result.tool_name, []).append(outcome.error_type)
        if result.method == "rendered":
            state.telemetry.rendered_fetches += 1
        for image_view in result.image_views:
            observation = image_view.metadata()
            observations = state.image_observations_by_id.setdefault(image_view.image_id, [])
            if observation not in observations:
                observations.append(observation)
            existing_view = state.image_views_by_id.get(image_view.image_id)
            if existing_view is None:
                state.image_views_by_id[image_view.image_id] = image_view
            else:
                parent_page_urls = tuple(dict.fromkeys((*existing_view.parent_page_urls, *image_view.parent_page_urls)))
                state.image_views_by_id[image_view.image_id] = replace(existing_view, parent_page_urls=parent_page_urls)
            state.image_sources_by_id.setdefault(image_view.image_id, set()).update(image_source_urls(image_view))


def _record_tool_event(state: _LoopState, call: _ToolCall, result: _ToolExecutionResult | None = None) -> None:
    try:
        arguments = parse_arguments(call.arguments)
    except (json.JSONDecodeError, ValueError):
        arguments = call.arguments
    state.tool_events.append(
        ToolEvent(
            call_id=call.id,
            name=call.name,
            arguments=arguments,
            status=result.outcome.status if result else "interrupted",
            method=result.outcome.method if result else "internal",
        )
    )


def _append_tool_messages(
    calls: list[_ToolCall],
    results: dict[str, _ToolExecutionResult],
    *,
    state: _LoopState,
    config: LoopConfig,
    budget_line: str,
) -> None:
    _absorb_tool_results(state, list(results.values()))
    delivered = []
    for call in calls:
        result = results.get(call.id)
        _record_tool_event(state, call, result)
        if result and result.method == "throttled":
            state.seen_tool_calls.discard(_normalized_call_key(call))
        content = result.content if result else _budget_rejected_content(call.name, config)
        state.messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": _with_budget_line(content, budget_line, config.max_result_chars),
            }
        )
        if result:
            for view in result.image_views:
                if view.image_id not in state.delivered_image_ids:
                    delivered.append(view.image_id)
                    state.delivered_image_ids.add(view.image_id)
    if delivered:
        state.messages.append(image_reference_message(delivered))
