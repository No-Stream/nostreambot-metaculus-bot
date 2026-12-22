"""Run one append-only research conversation and freeze it before forecasting."""

from __future__ import annotations

import asyncio
import copy
import logging
import tempfile
import time
from collections.abc import Callable
from typing import Any

from httpx import HTTPError
from openai import OpenAIError

from metaculus_bot.research.agentic.image_messages import (
    bind_image_materialization,
    image_reference_message,
    image_source_urls,
)
from metaculus_bot.research.agentic.llm import DefaultLlmCall, LlmCall, build_default_llm_call
from metaculus_bot.research.agentic.loop_state import (
    _extract_tool_calls,
    _get_field,
    _LoopState,
    _must_conclude,
    cache_token_usage,
    parse_replay_message,
    replay_response_message,
)
from metaculus_bot.research.agentic.protocol import (
    ResearchProtocol,
    SimpleProtocol,
    ToolObserver,
)
from metaculus_bot.research.agentic.tools import materialize_cached_file
from metaculus_bot.research.agentic.types import (
    CallUsage,
    ContinuationContext,
    LoopConfig,
    LoopResult,
    LoopTelemetry,
    ToolSpec,
)
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.workspace import PythonWorkspace, new_workspace
from metaculus_bot.research.workspace import workspace as workspace_context

logger = logging.getLogger(__name__)


def _freeze_result(
    state: _LoopState,
    findings_markdown: str,
    protocol: ResearchProtocol,
) -> LoopResult:
    return LoopResult(
        findings_markdown=findings_markdown,
        telemetry=state.telemetry,
        raw_messages=state.messages,
        pre_research_forecast=protocol.pre_research_forecast(),
        protocol_archive=protocol.archive(),
        protocol_counters=protocol.counters(),
        tool_events=list(state.tool_events),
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
    protocol: ResearchProtocol,
    tool_observer: ToolObserver | None,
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
        tool_calls = _extract_tool_calls(assistant_message)
        _accumulate_cache_usage(state.telemetry, response, len(tool_calls))
        state.telemetry.steps += 1

        finish_reason = _get_field(_get_field(response, "choices")[0], "finish_reason")
        if finish_reason in ("refusal", "content_filter", "length"):
            state.telemetry.refusal = finish_reason != "length"
            state.telemetry.stop_reason = "refusal" if state.telemetry.refusal else "length"
            protocol.on_interrupted_response(state, tool_calls, config)
            break
        text = assistant_message["content"].strip()
        if tool_calls:
            protocol.before_tools(state, text, tool_calls)
            await protocol.execute_batch(
                observe=tool_observer,
                tool_calls=tool_calls,
                tools_by_name=tools_by_name,
                state=state,
                config=config,
                now=now,
                must_conclude=must_conclude,
            )
            if protocol.should_stop(state):
                break
            continue

        nudge = protocol.on_text_turn(state, text)
        if nudge is None:
            break
        state.messages.append({"role": "user", "content": nudge})
    else:
        state.telemetry.stop_reason = "step_limit"


def _finalize_loop_exit(
    state: _LoopState,
    now_fn: Callable[[], float],
    log_prefix: str,
    *,
    tools: list[ToolSpec],
    offered_tools: list[dict[str, Any]],
    llm_call: LlmCall,
    config: LoopConfig,
    protocol: ResearchProtocol,
    tool_observer: ToolObserver | None,
) -> LoopResult:
    t = state.telemetry
    t.wall_s = now_fn() - state.started_at_s
    if t.deadline_hit:
        t.stop_reason = "deadline"
    elif t.error:
        t.stop_reason = "error"
    final = protocol.finalize(state)
    messages = copy.deepcopy(final.continuation_messages)
    if final.interruption_note is not None:
        note = {"role": "user", "content": final.interruption_note}
        state.messages.append(note)
        messages.append(note.copy())
    _log_completion(state, log_prefix)
    result = _freeze_result(state, final.findings_markdown, protocol)
    if t.steps:
        result.continuation_context = ContinuationContext(
            messages,
            offered_tools,
            llm_call,
            config.model,
            config=config,
            tools_by_name={tool.name: tool for tool in tools},
            tool_observer=tool_observer,
            image_views=state.image_views_by_id,
            image_sources=state.image_sources_by_id,
        )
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


def _attach_initial_images(state: _LoopState, initial_images: list[ImageView] | None, user_brief: str) -> None:
    for view in initial_images or []:
        state.image_views_by_id.setdefault(view.image_id, view)
        state.image_sources_by_id.setdefault(view.image_id, set()).update(image_source_urls(view))
        state.image_observations_by_id.setdefault(view.image_id, []).append(view.metadata())
    if state.image_views_by_id:
        state.delivered_image_ids.update(state.image_views_by_id)
        image_message = image_reference_message(state.image_views_by_id, label="Resolution-source images follow.")
        state.messages[1]["content"] = [{"type": "text", "text": user_brief}, *image_message["content"]]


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
    protocol: ResearchProtocol | None = None,
    tool_observer: ToolObserver | None = None,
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
        _attach_initial_images(state, initial_images, user_brief)
        call = bind_image_materialization(base_call, state.image_views_by_id, state.image_sources_by_id)
        continuation_call = bind_image_materialization(
            base_call.single_attempt if isinstance(base_call, DefaultLlmCall) else base_call,
            state.image_views_by_id,
            state.image_sources_by_id,
        )
        if protocol is None:
            protocol = SimpleProtocol()
        tools = protocol.tool_specs(tools)
        offered = protocol.tool_schemas(tools)
        wall = asyncio.timeout(config.wall_deadline_s)
        try:
            async with wall:
                await _run_loop_body(
                    state=state,
                    tools=tools,
                    config=config,
                    llm_call=call,
                    offered_tools=offered,
                    now=now_fn,
                    protocol=protocol,
                    tool_observer=tool_observer,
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
            state,
            now_fn,
            log_prefix,
            tools=tools,
            offered_tools=offered,
            llm_call=continuation_call,
            config=config,
            protocol=protocol,
            tool_observer=tool_observer,
        )
    finally:
        workspace_context.reset(workspace_token)
        await _finish_workspace(result, workspace, temporary_directory)
    assert result is not None
    result.initial_files = initial_files
    return result


__all__ = ["LlmCall", "run_agentic_loop"]
