"""Share the investigation in order, redacting forecast passages from both audiences."""

import json
import re
from itertools import groupby
from typing import Any

from metaculus_bot.research.agentic.dispatch import parse_arguments
from metaculus_bot.research.agentic.tool_schemas import PRIVATE_FORECAST
from metaculus_bot.structured_output_schema import iter_balanced_braces

_REDACTED = "[private forecast withheld]"
_FORECAST = re.compile(
    r"\b(?:STRUCTURED\s+FORECAST|posterior_prob|option_probs|declared_percentiles|bin_probs|"
    r"prob_below_lower_bound|prob_above_upper_bound)\b",
    re.IGNORECASE,
)
_AUTHORED_FIELD = {"search_news": "query", "search_web": "query", "read_document": "ask", "run_python": "code"}
_ANSWER_LABEL = re.compile(
    r"""(?<!["'“\u2018])(?<!not )\b(?:my (?:private |starting |prior |initial |current |rough |best |central |final )?"""
    r"(?:forecast|prediction|guess|estimate(?! of )|median|probability-weighted answer|"
    r"probabilit(?:y|ies)|odds|base[ -]rate|distribution|percentiles|expectation|answer)"
    r"|the final (?:probability|median|forecast)|I (?:would )?(?:forecast|predict)"
    r"|I (?:assign|give|estimate) (?:an? )?[\d.%]+ probability"
    r"|I(?: am|['\u2019]m) (?:at|moving to)|I move to"
    r"|I(?:['\u2019]d| would)? put (?:it |that |the (?:probability|chance|odds|median)(?: of [^.!?]+?)? )?(?:at|near))\b",
    re.IGNORECASE,
)
_ANSWER_HEADING = re.compile(
    r"^[-*#> \t•]*(?:(?:our|final) (?:forecast|prediction|probabilit(?:y|ies)|median|answer|distribution|percentiles)"
    r"|forecast summary|forecaster \d+)\b",
    re.IGNORECASE,
)
_VALUE = re.compile(
    r"^(?:, [^.!?]+?, |(?:for|from) [^.!?]+? (?=was |is ))?"
    r"(?:(?:is|was|are|of|at|near|remains|centers? (?:on|around)|(?:up |down )?to) )?"
    r"(?:a (?:[a-z ]+? (?:of|near|at) )?)?(?:(?:median|probability) of )?"
    r"(?:(?:about|roughly) (?:a )?)?[ *(~≈≤≥$\u2212+-]*(?:\d|one in \w+)",
    re.IGNORECASE,
)
_ODDS_CHECK = re.compile(
    r"^[-*# \t•]*(?:(?:that is |that's )?odds of (?:about |roughly )?(?:\d+:\d+|one in \w+)"
    r"|(?:about |roughly )?\d+ out of 100 times\b)",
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
    if _ODDS_CHECK.match(passage):
        return True
    heading = _ANSWER_HEADING.match(passage)
    label = heading or _ANSWER_LABEL.search(passage)
    if not label:
        return False
    prefix = passage[: label.start()].lower()
    name = label.group().lower()
    if re.search(r"\bwould \w+ $", prefix) or ("if " in prefix and "would " in prefix + name):
        return False
    suffix = passage[label.end() :].strip(" *\n\t")
    if _VALUE.match(suffix.lstrip(" (=~≈$+-")):
        return True
    if suffix.endswith(":"):
        return False
    return (
        suffix.startswith(":")
        or name.startswith(("i assign ", "i give ", "i estimate "))
        or name.endswith("expectation")
        or (" put " in name and name.endswith(" at"))
        or (name.endswith(("forecast", "prediction", "estimate")) and suffix.lower().startswith("is that "))
        or (heading is not None and ":" in suffix)
        or bool(re.search(r"\d[%*]* is $", prefix))
    )


def _mask_answer(passage: str) -> str:
    parts = _REASON.split(passage, maxsplit=1)
    if len(parts) == 3 and _declares_answer(parts[0]) and not _declares_answer(parts[2]):
        return _REDACTED + parts[1] + parts[2]
    return _REDACTED + ("\n" if passage.endswith("\n") else "")


def shareable_text(text: str) -> str:
    """Mask explicit personal answers while keeping surrounding sentences and quoted sources."""
    return "".join(
        "".join(lines) if quoted else _redact_prose("".join(lines))
        for quoted, lines in groupby(text.splitlines(keepends=True), key=lambda line: line.lstrip().startswith(">"))
    )


def _introduces_ballot(passage: str) -> bool:
    return passage.rstrip(" *\t\n").endswith(":") and bool(
        _ANSWER_HEADING.match(passage) or _ANSWER_LABEL.search(passage)
    )


def _redact_prose(text: str) -> str:
    result = []
    in_answer = False
    ballot = False
    for line in _redact_structured(text).splitlines(keepends=True):
        if ballot and _BALLOT_ROW.match(line):
            result.append(_REDACTED + "\n")
            continue
        for passage in _SENTENCE_BREAK.split(line):
            if not passage.strip():
                result.append(passage)
                continue
            detail = in_answer and _DISTRIBUTION_DETAIL.search(passage)
            in_answer = _declares_answer(passage)
            ballot = in_answer or _introduces_ballot(passage)
            if in_answer or detail:
                result.append(_mask_answer(passage))
            else:
                result.append(passage)
    return "".join(result)


def _contains_answer(field: str, value: str) -> bool:
    if field != "code":
        return shareable_text(value) != value
    # Reading a source column named posterior_prob does not declare a forecast.
    return any(
        re.match(r"""["']?\s*[:=]""", value[match.end() :]) for match in _FORECAST.finditer(value)
    ) or _declares_answer(value.replace('"', " "))


def _render_call(call: dict[str, Any], private_calls: set[str], redacted_calls: dict[str, str]) -> str:
    function = call["function"]
    if function["name"] == PRIVATE_FORECAST:
        private_calls.add(call["id"])
        return ""
    arguments = function["arguments"]
    if field := _AUTHORED_FIELD.get(function["name"]):
        try:
            payload = parse_arguments(arguments)
        except ValueError:
            arguments = shareable_text(arguments)
        else:
            value = payload.get(field)
            if isinstance(value, str) and _contains_answer(field, value):
                redacted_calls[call["id"]] = value
                payload[field] = _REDACTED
                arguments = json.dumps(payload, ensure_ascii=False)
    return f"### Tool call: {function['name']} ({call['id']})\n{arguments}"


def _result_body(message: dict[str, Any], withheld: str | None) -> str:
    body: str = message["content"]
    if withheld is None:
        return body
    if message.get("name") == "run_python":
        return _REDACTED
    # Sources can publish their own forecasts. Only remove an exact echo of the researcher's input.
    return body.replace(withheld, _REDACTED)


def render_late_research(call: dict[str, Any], reply: dict[str, Any], image_ids: list[str]) -> str:
    """One tool exchange from the researcher's forecast turn, without anything it wrote around the call."""
    exchange = [{"role": "assistant", "tool_calls": [call]}, reply]
    return "\n\n".join([*_render_messages(exchange), *(f"Image {image_id}" for image_id in image_ids)])


def render_peer_transcript(messages: list[dict[str, Any]], initial_files: str = "") -> str:
    parts = [initial_files.strip()] if initial_files else []
    parts.extend(_render_messages(messages))
    return "## Research agent transcript\n\n" + "\n\n".join(parts) if parts else ""


def _render_messages(messages: list[dict[str, Any]]) -> list[str]:
    parts: list[str] = []
    private_calls: set[str] = set()
    redacted_calls: dict[str, str] = {}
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
            body = _result_body(message, redacted_calls.get(call_id))
            parts.append(f"### Tool result: {message.get('name', '')} ({call_id})\n{body}")
        elif role == "user" and isinstance(content, list):
            parts.extend(f"Image {block['image_id']}" for block in content if block["type"] == "image_reference")
        elif role == "user" and index > 1:
            parts.append(f"### Research status\n{content}")
    return parts
