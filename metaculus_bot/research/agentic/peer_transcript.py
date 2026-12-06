"""Render the research conversation for the other forecasters."""

import json
import re
from typing import Any

from metaculus_bot.research.agentic.dispatch import DUPLICATE_CALL_WARNING

_OMITTED_PEER_TOOLS = frozenset({"record_findings", "conclude"})
_FORECAST_BLOCK = re.compile(
    r"(?im)^[^\n`]*STRUCTURED FORECAST[^\n]*\n\s*```[^\n]*\n.*?^```[^\n]*",
    re.DOTALL,
)
_FORECAST_FENCE = re.compile(r"(?im)^```[^\n]*STRUCTURED FORECAST[^\n]*\n.*?^```[^\n]*", re.DOTALL)
_JSON_FENCE = re.compile(r"(?im)^```(?:json)?[ \t]*\n(?P<body>.*?)^```[^\n]*", re.DOTALL)
_FORECAST_FIELDS = frozenset({"posterior_prob", "option_probs", "declared_percentiles", "bin_probs"})


def _remove_forecast_json(match: re.Match[str]) -> str:
    try:
        value = json.loads(match.group("body"))
    except json.JSONDecodeError:
        return match.group(0)
    if isinstance(value, dict) and _FORECAST_FIELDS.intersection(value):
        return ""
    return match.group(0)


def _visible_text(content: str) -> str:
    content = _FORECAST_BLOCK.sub("", content)
    content = _FORECAST_FENCE.sub("", content)
    return _JSON_FENCE.sub(_remove_forecast_json, content)


def _tool_call_text(call: dict[str, Any]) -> str | None:
    name = call["function"]["name"]
    arguments = call["function"]["arguments"]
    if name == "set_research_plan":
        try:
            plan = json.loads(arguments)
        except json.JSONDecodeError:
            return None  # the loop rejected this call; its raw text may still carry the forecast
        plan.pop("dry_run_forecast", None)
        arguments = json.dumps(plan, ensure_ascii=False)
    return f"### Tool call: {name}\n{arguments}"


def _tool_call_ids_to_omit(messages: list[dict[str, Any]]) -> set[str]:
    omitted_ids = {
        call["id"]
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if call["function"]["name"] in _OMITTED_PEER_TOOLS
    }
    kept_contents: set[str] = set()
    for message in messages:
        if message.get("role") != "tool" or not message.get("tool_call_id"):
            continue
        content = message["content"]
        metadata = dict(line.split(": ", maxsplit=1) for line in content.splitlines()[:3] if ": " in line)
        clean_content = content.replace(DUPLICATE_CALL_WARNING, "")
        if (DUPLICATE_CALL_WARNING in content and clean_content in kept_contents) or (
            metadata.get("status") == "error" and metadata.get("method") == "internal"
        ):
            omitted_ids.add(message["tool_call_id"])
        elif message["tool_call_id"] not in omitted_ids:
            kept_contents.add(clean_content)
    return omitted_ids


def _message_parts(message: dict[str, Any], omitted_tool_call_ids: set[str]) -> list[str]:
    if message.get("role") == "tool":
        if message.get("tool_call_id") in omitted_tool_call_ids:
            return []
        content = message["content"].replace(DUPLICATE_CALL_WARNING, "")
        return [f"### Tool result: {message.get('name', '')}\n{content}"]
    if message.get("role") != "assistant":
        return []
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str) and _visible_text(content).strip():
        parts.append(_visible_text(content))
    calls = [
        _tool_call_text(call) for call in message.get("tool_calls") or [] if call.get("id") not in omitted_tool_call_ids
    ]
    return parts + [text for text in calls if text is not None]


def render_peer_transcript(messages: list[dict[str, Any]]) -> str:
    """Keep visible research in order while excluding the driver's forecast."""
    omitted_tool_call_ids = _tool_call_ids_to_omit(messages)
    parts = [part for message in messages for part in _message_parts(message, omitted_tool_call_ids)]
    return "## Research agent transcript\n\n" + "\n\n".join(parts) if parts else ""
