"""Share the investigation in order, redacting forecast passages from both audiences."""

import re
from typing import Any

from metaculus_bot.research.agentic.tool_schemas import PRIVATE_FORECAST
from metaculus_bot.structured_output_schema import iter_balanced_braces

_REDACTED = "[private forecast withheld]"
_FORECAST = re.compile(
    r"\b(?:STRUCTURED\s+FORECAST|posterior_prob|option_probs|declared_percentiles|bin_probs|"
    r"prob_below_lower_bound|prob_above_upper_bound)\b",
    re.IGNORECASE,
)
_ANSWER_LABEL = re.compile(
    r"""(?<!["'“])(?<!not )\b(?:my (?:private |initial |current |best |central |final )?"""
    r"(?:forecast|prediction|guess|estimate(?! of )|median|probability-weighted answer|"
    r"probabilit(?:y|ies)|odds|distribution|percentiles|expectation|answer)"
    r"|the final (?:probability|median|forecast)|I (?:would )?(?:forecast|predict)"
    r"|I (?:assign|give) (?:an? )?[\d.%]+ probability"
    r"|I(?:['\u2019]d| would)? put (?:it |that |the probability )?at)\b",
    re.IGNORECASE,
)
_ANSWER_HEADING = re.compile(
    r"^[-*#> \t•]*(?:(?:our|final) (?:forecast|prediction|probabilit(?:y|ies)|median|answer|distribution|percentiles)"
    r"|forecast summary|forecaster \d+)\b",
    re.IGNORECASE,
)
_VALUE = re.compile(
    r"^(?:(?:is|of|at|near|remains|centers? (?:on|around)|(?:up |down )?to) )?"
    r"(?:a )?(?:(?:median|probability) of )?(?:(?:about|roughly) )?[ *(~≈$+-]*\d",
    re.IGNORECASE,
)
_REASON = re.compile(r"( because |, based on |, given )", re.I)
_SENTENCE_BREAK = re.compile(r"((?:(?<=[.!?])|(?<=[.!?]\*\*))[ \t]+)")
_DISTRIBUTION_DETAIL = re.compile(
    r"\b(?:(?:the|my|its) (?:median|percentiles?|probability|odds|interval)|(?:also|likewise) (?:a few|\d+))\b", re.I
)
_BALLOT_ROW = re.compile(
    r"^[-*# \t]*(?:\||\d+(?:\.\d+)?% chance of value below|"
    r"(?:yes|no|percentile \d+|\d+(?:st|nd|rd|th) percentile)\s*[:=])",
    re.IGNORECASE,
)
_FENCE = re.compile(r"^```[^\n]*\n.*?^```[ \t]*$", re.MULTILINE | re.DOTALL)


def _redact_block(match: re.Match[str]) -> str:
    block = match.group()
    return _REDACTED if _FORECAST.search(block) else block


def _redact_structured(text: str) -> str:
    """Leave ordinary evidence intact, even in the same message as a private answer."""
    if _FORECAST.search(text):
        text = _FENCE.sub(_redact_block, text)
        for block in iter_balanced_braces(text):
            if _FORECAST.search(block):
                text = text.replace(block, _REDACTED)
        # An incomplete object can continue across lines after its last recognizable field.
        lines = []
        in_forecast = False
        for line in text.splitlines(keepends=True):
            if _FORECAST.search(line):
                lines.append(_REDACTED + "\n")
                in_forecast = True
            elif not in_forecast or not line.lstrip().startswith(('"', "'", "{", "}", "[", "]", ",")):
                lines.append(line)
                in_forecast = False
        text = "".join(lines)
    return text


def _declares_answer(passage: str) -> bool:
    heading = _ANSWER_HEADING.match(passage)
    label = heading or _ANSWER_LABEL.search(passage)
    if not label:
        return False
    name = label.group().lower()
    suffix = passage[label.end() :].strip()
    return (
        bool(_VALUE.match(suffix.lstrip("* (=~≈$+-")))
        or suffix.lstrip("*").startswith(":")
        or suffix.endswith(":")
        or name.startswith(("i assign ", "i give "))
        or name.endswith(("expectation", " at"))
        or (heading is not None and ":" in suffix)
        or bool(re.search(r"\d[%*]* is $", passage[: label.start()], re.I))
    )


def _mask_answer(passage: str) -> str:
    parts = _REASON.split(passage, maxsplit=1)
    if len(parts) == 3 and _declares_answer(parts[0]) and not _declares_answer(parts[2]):
        return _REDACTED + parts[1] + parts[2]
    return _REDACTED + ("\n" if passage.endswith("\n") else "")


def shareable_text(text: str) -> str:
    """Mask explicit personal answers while keeping surrounding sentences and quoted sources."""
    result = []
    in_answer = False
    for line in _redact_structured(text).splitlines(keepends=True):
        if line.lstrip().startswith(">"):
            result.append(line)
            in_answer = False
            continue
        if in_answer and _BALLOT_ROW.match(line):
            result.append(_REDACTED + "\n")
            continue
        for passage in _SENTENCE_BREAK.split(line):
            if not passage.strip():
                result.append(passage)
                continue
            detail = in_answer and _DISTRIBUTION_DETAIL.search(passage)
            in_answer = _declares_answer(passage)
            if in_answer or detail:
                result.append(_mask_answer(passage))
            else:
                result.append(passage)
    return "".join(result)


def _render_call(call: dict[str, Any], private_calls: set[str], redacted_calls: set[str]) -> str:
    function = call["function"]
    if function["name"] == PRIVATE_FORECAST:
        private_calls.add(call["id"])
        return ""
    arguments = function["arguments"]
    if _FORECAST.search(arguments) or _declares_answer(arguments.replace('"', " ")):
        redacted_calls.add(call["id"])
        arguments = _REDACTED
    return f"### Tool call: {function['name']} ({call['id']})\n{arguments}"


def render_peer_transcript(messages: list[dict[str, Any]], initial_files: str = "") -> str:
    parts = [initial_files.strip()] if initial_files else []
    private_calls: set[str] = set()
    redacted_calls: set[str] = set()
    for index, message in enumerate(messages):
        role = message["role"]
        content = message.get("content")
        if role == "assistant":
            if content:
                parts.append(f"### Researcher\n{shareable_text(content)}")
            for call in message.get("tool_calls") or []:
                if rendered := _render_call(call, private_calls, redacted_calls):
                    parts.append(rendered)
        elif role == "tool":
            call_id = message["tool_call_id"]
            if message.get("name") == PRIVATE_FORECAST or call_id in private_calls:
                continue
            body = _REDACTED if call_id in redacted_calls else _redact_structured(message["content"])
            parts.append(f"### Tool result: {message.get('name', '')} ({call_id})\n{body}")
        elif role == "user" and isinstance(content, list):
            parts.extend(f"Image {block['image_id']}" for block in content if block["type"] == "image_reference")
        elif role == "user" and index > 1:
            parts.append(f"### Research status\n{content}")
    return "## Research agent transcript\n\n" + "\n\n".join(parts) if parts else ""
