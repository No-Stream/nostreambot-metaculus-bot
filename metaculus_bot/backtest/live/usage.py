"""Aggregate live session completion usage by research and continuation phase."""

from typing import Any

_TOKEN_FIELDS = {
    "prompt_tokens": "prompt",
    "completion_tokens": "completion",
    "reasoning_tokens": "reasoning",
    "cached_tokens": "cached",
    "cache_write_tokens": "cache_write",
}
_SESSION_PHASES = ("research", "continuation")


def session_usage(events: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    by_phase: dict[str, dict[str, Any]] = {}
    for phase in _SESSION_PHASES:
        calls = [event for event in events if event["phase"] == phase]
        totals: dict[str, Any] = {"calls": len(calls)}
        for output, source in _TOKEN_FIELDS.items():
            totals[output] = sum(call["usage"]["tokens"].get(source) or 0 for call in calls)
        costs = [call["cost_usd"] for call in calls if call["cost_usd"] is not None]
        totals["cost_usd"] = sum(costs) if costs else None
        by_phase[phase] = totals
    combined = {field: sum(by_phase[phase][field] for phase in _SESSION_PHASES) for field in _TOKEN_FIELDS}
    return by_phase, combined
