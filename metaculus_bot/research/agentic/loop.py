"""Run one append-only research conversation and freeze it before forecasting."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import tempfile
import time
from collections.abc import Callable
from typing import Any, get_args

from httpx import HTTPError
from openai import OpenAIError
from pydantic import ValidationError

from metaculus_bot.numeric.date_axis import to_epoch
from metaculus_bot.question_types import QuestionType
from metaculus_bot.research.agentic.dispatch import (
    _admit_tool_calls,
    _append_tool_messages,
    _tool_error_result,
    format_tool_content,
    parse_arguments,
)
from metaculus_bot.research.agentic.image_messages import (
    bind_image_materialization,
    image_reference_message,
    image_source_urls,
)
from metaculus_bot.research.agentic.llm import DefaultLlmCall, LlmCall, build_default_llm_call
from metaculus_bot.research.agentic.loop_state import (
    _budget_line,
    _extract_tool_calls,
    _get_field,
    _LoopState,
    _must_conclude,
    _ToolCall,
    _ToolExecutionResult,
    cache_token_usage,
    parse_replay_message,
    replay_response_message,
)
from metaculus_bot.research.agentic.peer_transcript import shareable_text
from metaculus_bot.research.agentic.tool_schemas import PRIVATE_FORECAST, _tool_schemas
from metaculus_bot.research.agentic.tools import materialize_cached_file
from metaculus_bot.research.agentic.types import (
    CallUsage,
    ContinuationContext,
    LoopConfig,
    LoopResult,
    LoopTelemetry,
    ToolOutcome,
    ToolSpec,
)
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.workspace import PythonWorkspace, new_workspace
from metaculus_bot.research.workspace import workspace as workspace_context
from metaculus_bot.structured_output_schema import (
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


def _summarize_dry_run(dry_run_forecast: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a dry-run forecast for the GHOST_PRE_JSON marker."""
    if not isinstance(dry_run_forecast, dict):
        return None
    raw_text = f"```json\n{json.dumps(dry_run_forecast, separators=(',', ':'))}\n```"
    return _parse_dry_run_forecast(raw_text)


def _private_forecast(state: _LoopState, call: _ToolCall, config: LoopConfig) -> _ToolExecutionResult:
    try:
        payload = parse_arguments(call.arguments)
    except ValueError:
        payload = {}
    # The original arguments already live in the private conversation. Only the opening call is scored.
    if state.telemetry.steps != 1 or state.telemetry.pre_forecast != "missing":
        if not payload:
            return _tool_error_result(call, "Provide a forecast update or explanation.", config.max_result_chars)
        return _ToolExecutionResult(call.id, call.name, "Update saved privately.")

    payload.pop("explanation", None)
    forecast = _summarize_dry_run(payload)
    if forecast is None:
        state.telemetry.pre_forecast = "invalid"
        return _tool_error_result(
            call, "Could not read initial estimate. Continue researching.", config.max_result_chars
        )
    if forecast.get("qtype") == "pmf" and config.bin_labels is not None:
        forecast["bin_labels"] = config.bin_labels
    state.telemetry.pre_forecast = "recorded"
    logger.info("%sGHOST_PRE_JSON: %s", state.log_prefix, json.dumps(forecast, separators=(",", ":")))
    return _ToolExecutionResult(call.id, call.name, "Initial estimate saved privately.")


async def _run_tool_handler(
    tool_call: _ToolCall,
    arguments: dict[str, Any],
    timeout_s: float | None,
    *,
    tools_by_name: dict[str, ToolSpec],
) -> ToolOutcome:
    try:
        handler = tools_by_name[tool_call.name].handler(**arguments)
        raw_outcome = await asyncio.wait_for(handler, timeout=timeout_s)
        return ToolOutcome.model_validate(raw_outcome)
    except TimeoutError:
        return ToolOutcome(
            content_markdown="Tool timed out." if timeout_s is None else f"Tool timed out after {timeout_s:.2f}s.",
            method="internal",
            status="timeout",
        )
    except ValidationError as exc:
        return ToolOutcome(
            content_markdown=f"Tool returned invalid outcome: {exc.errors()[0]['msg']}",
            method="internal",
            status="error",
        )
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return ToolOutcome(
            content_markdown=f"{type(exc).__name__}: {exc}",
            method="internal",
            status="error",
        )


async def _execute_one_tool_call(
    tool_call: _ToolCall,
    tools_by_name: dict[str, ToolSpec],
    config: LoopConfig,
) -> _ToolExecutionResult:
    try:
        arguments = parse_arguments(tool_call.arguments)
    except (json.JSONDecodeError, ValueError) as exc:
        return _tool_error_result(tool_call, f"Invalid tool arguments: {exc}", config.max_result_chars)

    spec = tools_by_name.get(tool_call.name)
    if spec is None:
        return _tool_error_result(tool_call, f"Unknown tool: {tool_call.name}", config.max_result_chars)
    outcome = await _run_tool_handler(tool_call, arguments, spec.timeout_s, tools_by_name=tools_by_name)
    return _ToolExecutionResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        content=format_tool_content(tool_call.name, outcome, config.max_result_chars),
        method=outcome.method,
        image_views=outcome.image_views,
    )


async def _execute_tool_batch(
    tool_calls: list[_ToolCall],
    *,
    tools_by_name: dict[str, ToolSpec],
    state: _LoopState,
    config: LoopConfig,
    now: Callable[[], float],
    must_conclude: bool,
) -> None:
    results = {}
    research = []
    for call in tool_calls:
        if call.name == PRIVATE_FORECAST:
            results[call.id] = _private_forecast(state, call, config)
        else:
            research.append(call)
    admitted = _admit_tool_calls(research, state, config, must_conclude=must_conclude)

    async def run(call: _ToolCall) -> None:
        results[call.id] = await _execute_one_tool_call(call, tools_by_name, config)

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
            tool_calls, results, state=state, config=config, budget_line=_budget_line(state, config, now)
        )


def _freeze_result(
    state: _LoopState,
    findings_markdown: str,
) -> LoopResult:
    return LoopResult(
        findings_markdown=findings_markdown,
        telemetry=state.telemetry,
        transcript=[
            parse_replay_message(message) if message["role"] == "assistant" else copy.deepcopy(message)
            for message in state.messages
        ],
        peer_images=[
            state.image_views_by_id[block["image_id"]]
            for message in state.messages
            if isinstance(message.get("content"), list)
            for block in message["content"]
            if block.get("type") == "image_reference"
        ],
        image_views=list(state.image_views_by_id.values()),
        image_sources={image_id: sorted(sources) for image_id, sources in state.image_sources_by_id.items()},
        image_observations=copy.deepcopy(state.image_observations_by_id),
    )


def _log_completion(state: _LoopState, log_prefix: str) -> None:
    """Log research activity separately from historical finding counts."""
    per_tool = state.telemetry.per_tool_counts
    searches = per_tool.get("search_news", 0) + per_tool.get("search_web", 0)
    t = state.telemetry
    logger.info(
        "%sRESEARCH_SESSION: model=%s stop=%s pre=%s steps=%s tool_calls=%s searches=%s fetches=%s rendered=%s reads=%s "
        "dup_tool_calls=%s wall_s=%.2f python_calls=%s cache_read_tokens=%s cache_write_tokens=%s fallback_config=%s error=%s",
        log_prefix,
        t.model,
        t.stop_reason,
        t.pre_forecast,
        t.steps,
        t.tool_calls,
        searches,
        per_tool.get("fetch", 0),
        t.rendered_fetches,
        per_tool.get("read_document", 0),
        t.dup_tool_calls,
        t.wall_s,
        per_tool.get("run_python", 0),
        t.cache_read_tokens,
        t.cache_write_tokens,
        state.fallback_config,
        t.error,
    )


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


def _accumulate_cache_usage(telemetry: LoopTelemetry, response: Any, tool_call_count: int) -> None:
    usage = _get_field(response, "usage")
    cache_read, cache_write = cache_token_usage(response)
    telemetry.per_call_usage.append(
        CallUsage(
            step=telemetry.steps + 1,
            prompt_tokens=_get_field(usage, "prompt_tokens") or 0,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            completion_tokens=_get_field(usage, "completion_tokens") or 0,
            tool_calls=tool_call_count,
        )
    )
    telemetry.cache_read_tokens += cache_read
    telemetry.cache_write_tokens += cache_write


async def _run_loop_body(
    *,
    state: _LoopState,
    tools: list[ToolSpec],
    config: LoopConfig,
    llm_call: LlmCall,
    offered_tools: list[dict[str, Any]],
    now: Callable[[], float],
) -> None:
    tools_by_name = {tool.name: tool for tool in tools}

    while state.telemetry.steps < config.max_steps:
        response = await llm_call(state.messages, offered_tools)
        must_conclude = _must_conclude(state, config, now)
        replay = replay_response_message(response)
        assistant_message = parse_replay_message(replay)
        content = replay.get("content")
        has_content = bool(content.strip()) if isinstance(content, str) else bool(content)
        if has_content or any(replay.get(key) for key in ("tool_calls", "reasoning_details", "thinking_blocks")):
            state.messages.append(replay)
        _accumulate_cache_usage(state.telemetry, response, len(_extract_tool_calls(assistant_message)))
        state.telemetry.steps += 1

        tool_calls = _extract_tool_calls(assistant_message)
        has_research_call = any(call.name != PRIVATE_FORECAST for call in tool_calls)
        if has_research_call:
            state.private_update_report_candidate = ""
        finish_reason = _get_field(_get_field(response, "choices")[0], "finish_reason")
        if finish_reason in ("refusal", "content_filter", "length"):
            state.telemetry.refusal = finish_reason != "length"
            state.telemetry.stop_reason = "refusal" if state.telemetry.refusal else "length"
            for call in tool_calls:
                if call.name == PRIVATE_FORECAST:
                    _private_forecast(state, call, config)
                state.messages.append(
                    {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": "Response interrupted."}
                )
            break
        if tool_calls:
            prose = assistant_message["content"].strip()
            if state.telemetry.tool_calls and not has_research_call and prose:
                state.private_update_report_candidate = prose
            await _execute_tool_batch(
                tool_calls,
                tools_by_name=tools_by_name,
                state=state,
                config=config,
                now=now,
                must_conclude=must_conclude,
            )
            continue

        state.report = assistant_message["content"].strip()
        state.telemetry.concluded_early = bool(state.report)
        state.telemetry.stop_reason = (
            ("report" if state.telemetry.tool_calls else "briefing_only") if state.report else "empty"
        )
        break
    else:
        state.telemetry.stop_reason = "step_limit"


def _continuation_context(
    state: _LoopState, tools: list[dict[str, Any]], llm_call: LlmCall, config: LoopConfig
) -> ContinuationContext | None:
    if not state.telemetry.steps:
        return None
    messages = copy.deepcopy(state.messages)
    return ContinuationContext(messages, tools, llm_call, config.model)


def _finalize_loop_exit(
    state: _LoopState,
    now_fn: Callable[[], float],
    log_prefix: str,
    *,
    tools: list[dict[str, Any]],
    llm_call: LlmCall,
    config: LoopConfig,
) -> LoopResult:
    t = state.telemetry
    t.wall_s = now_fn() - state.started_at_s
    if t.deadline_hit:
        t.stop_reason = "deadline"
    elif t.error:
        t.stop_reason = "error"
    report = shareable_text(state.report or state.private_update_report_candidate)
    if report and not state.report:
        report = f"*Partial findings from an interrupted investigation.*\n\n{report}"
    findings_markdown = f"## Agentic Research Findings\n\n{report}" if report else ""
    if not (state.report and report) and t.steps:
        state.messages.append(
            {"role": "user", "content": f"Research interrupted ({t.stop_reason}). No finished report."}
        )
    _log_completion(state, log_prefix)
    result = _freeze_result(state, findings_markdown)
    result.continuation_context = _continuation_context(state, tools, llm_call, config)
    return result


async def _finish_workspace(
    result: LoopResult | None,
    workspace: PythonWorkspace,
    temporary_directory: tempfile.TemporaryDirectory[str] | None,
) -> None:
    if result is not None and result.continuation_context is not None:
        result.continuation_context.take_workspace(workspace, temporary_directory)
    elif temporary_directory is not None:
        try:
            await workspace.aclose()
        finally:
            temporary_directory.cleanup()


async def run_agentic_loop(
    system_prompt: str,
    user_brief: str,
    tools: list[ToolSpec],
    config: LoopConfig,
    *,
    llm_call: LlmCall | None = None,
    log_prefix: str = "",
    fallback_config: bool = False,
    now: Callable[[], float] | None = None,
    initial_images: list[ImageView] | None = None,
    resolution_source_urls: list[str] | None = None,
) -> LoopResult:
    workspace = workspace_context.get(None)
    temporary_directory, workspace = (None, workspace) if workspace is not None else new_workspace()
    workspace_token = workspace_context.set(workspace)
    result: LoopResult | None = None
    try:
        workspace.max_result_chars = config.max_result_chars
        for url in resolution_source_urls or []:
            materialize_cached_file(url, workspace, include_images=False)
        user_brief += f"\n\nResearch budget: {config.wall_deadline_s:.0f}s, {config.max_tool_calls} tool calls, {config.max_steps} turns."
        initial_files = workspace.inventory()
        user_brief += initial_files
        now_fn = now or time.monotonic
        base_call = llm_call or build_default_llm_call(config)
        state = _LoopState(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_brief},
            ],
            started_at_s=now_fn(),
            deadline_at_s=now_fn() + config.wall_deadline_s,
            log_prefix=log_prefix,
            fallback_config=fallback_config,
        )
        state.telemetry.model = config.model
        for view in initial_images or []:
            state.image_views_by_id.setdefault(view.image_id, view)
            state.image_sources_by_id.setdefault(view.image_id, set()).update(image_source_urls(view))
            state.image_observations_by_id.setdefault(view.image_id, []).append(view.metadata())
        if state.image_views_by_id:
            state.delivered_image_ids.update(state.image_views_by_id)
            image_message = image_reference_message(state.image_views_by_id, label="Resolution-source images follow.")
            state.messages[1]["content"] = [{"type": "text", "text": user_brief}, *image_message["content"]]
        call = bind_image_materialization(base_call, state.image_views_by_id, state.image_sources_by_id)
        continuation_base = base_call.single_attempt if isinstance(base_call, DefaultLlmCall) else base_call
        continuation_call = bind_image_materialization(
            continuation_base, state.image_views_by_id, state.image_sources_by_id
        )
        offered = _tool_schemas(tools)
        wall = asyncio.timeout(config.wall_deadline_s)
        try:
            async with wall:
                await _run_loop_body(
                    state=state, tools=tools, config=config, llm_call=call, offered_tools=offered, now=now_fn
                )
        except asyncio.CancelledError:
            if config.remaining_research_s is None or config.remaining_research_s() > 0:
                raise
            state.telemetry.deadline_hit = True
            state.telemetry.phase_interrupted = True
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, ExceptionGroup, OpenAIError, HTTPError) as exc:
            if wall.expired():
                state.telemetry.deadline_hit = True
            else:
                logger.exception("%sResearch interrupted. Retaining completed exchanges.", log_prefix)
                state.telemetry.error = repr(exc).replace("\n", " ")
        result = _finalize_loop_exit(
            state, now_fn, log_prefix, tools=offered, llm_call=continuation_call, config=config
        )
    finally:
        workspace_context.reset(workspace_token)
        await _finish_workspace(result, workspace, temporary_directory)
    assert result is not None
    result.initial_files = initial_files
    return result


__all__ = ["LlmCall", "run_agentic_loop"]
