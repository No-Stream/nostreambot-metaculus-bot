"""Research session messages, call records and remaining budget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from metaculus_bot.research.agentic.types import (
    LoopConfig,
    LoopTelemetry,
)
from metaculus_bot.research.image_assets import ImageView


@dataclass(slots=True)
class _LoopState:
    messages: list[dict[str, Any]]
    started_at_s: float
    deadline_at_s: float
    telemetry: LoopTelemetry = field(default_factory=LoopTelemetry)
    report: str = ""
    private_update_report_candidate: str = ""
    seen_tool_calls: set[tuple[str, str]] = field(default_factory=set)
    log_prefix: str = ""
    fallback_config: bool = False
    # Pixel identity is the attachment identity; sources retain every URL alias
    # that produced those pixels without attaching the image more than once.
    image_views_by_id: dict[str, ImageView] = field(default_factory=dict)
    image_sources_by_id: dict[str, set[str]] = field(default_factory=dict)
    image_observations_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    delivered_image_ids: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(slots=True)
class _ToolExecutionResult:
    tool_call_id: str
    tool_name: str
    content: str
    method: str = ""
    image_views: list[ImageView] = field(default_factory=list)


def _get_field(value: Any, field: str) -> Any:
    if isinstance(value, dict):
        return value.get(field)
    return getattr(value, field, None)


def cache_token_usage(response: Any) -> tuple[int, int]:
    usage = _get_field(response, "usage")
    details = _get_field(usage, "prompt_tokens_details")
    read = _get_field(details, "cached_tokens") or _get_field(usage, "cache_read_input_tokens") or 0
    write = (
        _get_field(details, "cache_write_tokens")
        or _get_field(details, "cache_creation_tokens")
        or _get_field(usage, "cache_creation_input_tokens")
        or _get_field(usage, "cache_write_input_tokens")
        or 0
    )
    return read, write


def parse_response_message(response: Any) -> dict[str, Any]:
    return parse_replay_message(replay_response_message(response))


def parse_replay_message(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    tool_calls_raw = message.get("tool_calls")
    tool_calls: list[dict[str, Any]] = []
    if tool_calls_raw:
        if not isinstance(tool_calls_raw, list):
            raise ValueError("assistant tool_calls was not a list")
        tool_calls = [_normalize_tool_call(entry, index) for index, entry in enumerate(tool_calls_raw)]
    assistant: dict[str, Any] = {"role": "assistant", "content": content if isinstance(content, str) else ""}
    if tool_calls:
        assistant["tool_calls"] = tool_calls
    return assistant


def replay_response_message(response: Any) -> dict[str, Any]:
    choices = _get_field(response, "choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM response missing choices[0].message")
    message = _get_field(choices[0], "message")
    if message is None:
        raise ValueError("LLM response missing choices[0].message")
    raw = message if isinstance(message, dict) else message.model_dump(exclude_none=True)
    replay: dict[str, Any] = {"role": "assistant", "content": raw.get("content")}
    calls = raw.get("tool_calls")
    if calls:
        replay["tool_calls"] = calls
    fields = raw.get("provider_specific_fields") or {}
    for key in ("reasoning_details", "thinking_blocks"):
        value = raw.get(key) or fields.get(key)
        if value:
            replay[key] = value
    return replay


def _normalize_tool_call(raw: Any, index: int) -> dict[str, Any]:
    function = _get_field(raw, "function")
    name = _get_field(function, "name")
    arguments = _get_field(function, "arguments")
    if not isinstance(name, str) or not name:
        raise ValueError(f"assistant tool call {index} missing function.name")
    call_id = _get_field(raw, "id")
    if not isinstance(call_id, str) or not call_id:
        raise ValueError(f"assistant tool call {index} missing id")
    if not isinstance(arguments, str):
        raise ValueError(f"assistant tool call {index} arguments was not a string")
    normalized: dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        },
    }
    return normalized


def _extract_tool_calls(assistant_message: dict[str, Any]) -> list[_ToolCall]:
    raw_calls = assistant_message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []
    return [
        _ToolCall(
            id=str(entry["id"]),
            name=str(entry["function"]["name"]),
            arguments=str(entry["function"]["arguments"]),
        )
        for entry in raw_calls
    ]


def _remaining_s(state: _LoopState, now: Callable[[], float]) -> float:
    return max(0.0, state.deadline_at_s - now())


def _must_conclude(state: _LoopState, config: LoopConfig, now: Callable[[], float]) -> bool:
    return (
        _remaining_s(state, now) < config.conclude_threshold_s
        or state.telemetry.tool_calls >= config.max_tool_calls
        or state.telemetry.steps >= config.max_steps - 1
    )


def _budget_line(state: _LoopState, config: LoopConfig, now: Callable[[], float]) -> str:
    remaining = int(_remaining_s(state, now))
    if _must_conclude(state, config, now):
        return f"\n[budget: {remaining}s remaining — finish with your report now]"
    return (
        f"\n[budget: {remaining}s remaining, "
        f"{state.telemetry.tool_calls}/{config.max_tool_calls} tool calls used, "
        f"{state.telemetry.steps}/{config.max_steps} turns used]"
    )
