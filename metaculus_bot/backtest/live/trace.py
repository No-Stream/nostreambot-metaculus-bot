"""Record the live conversation and render the inputs for a later peer replay."""

import json
import re
import time
from collections import defaultdict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import litellm
from forecasting_tools import NumericQuestion
from forecasting_tools.data_models.questions import MetaculusQuestion
from litellm.integrations.custom_logger import CustomLogger

from metaculus_bot.backtest.experiments.research_protocol import RIGOR_ARM
from metaculus_bot.backtest.live.rigor.passages import tier_updates
from metaculus_bot.backtest.model_call import charged_usd
from metaculus_bot.backtest.peer_snapshot import make_snapshot
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.credit_telemetry import (
    KEY_ALIAS_METADATA_KEY,
    UNKNOWN_KEY_ALIAS,
    _openrouter_call_usage,
    drain_litellm_callbacks,
    owner_spend_usd,
    spend_owner,
)
from metaculus_bot.research.agentic.dispatch import parse_arguments
from metaculus_bot.research.agentic.llm import DefaultLlmCall, LlmCall
from metaculus_bot.research.agentic.loop_state import _get_field, cache_token_usage, replay_response_message
from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript
from metaculus_bot.research.agentic.types import LoopResult, ToolOutcome
from metaculus_bot.structured_output_schema import NumericStructured, parse_structured_block

_current_call: ContextVar[dict[str, Any] | None] = ContextVar("bench_completion", default=None)


class QuestionSpendCap(RuntimeError):
    pass


@dataclass
class QuestionSpend:
    limit: float
    previous: float
    initial: dict[str, float]
    completions: float = 0.0

    @property
    def current(self) -> float:
        return self.completions + sum(owner_spend_usd(owner) - start for owner, start in self.initial.items())

    @property
    def exhausted(self) -> bool:
        return self.previous + self.current >= self.limit


question_spend: ContextVar[QuestionSpend | None] = ContextVar("bench_question_spend", default=None)


def check_spend() -> None:
    spend = question_spend.get()
    if spend is not None and spend.exhausted:
        raise QuestionSpendCap("question_spend_cap")


class _KeyTracker(CustomLogger):
    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: Any) -> None:
        # Deliver the previous parser or tool charge before a nested retry or fallback.
        if question_spend.get() is not None:
            await drain_litellm_callbacks()
            check_spend()

    async def async_log_success_event(
        self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        call = _current_call.get()
        if call is not None:
            metadata = kwargs["litellm_params"]["metadata"]
            call["key_alias"] = metadata[KEY_ALIAS_METADATA_KEY]


def install_key_tracker() -> None:
    if not any(isinstance(callback, _KeyTracker) for callback in litellm.callbacks):
        litellm.callbacks.append(_KeyTracker())


class ContinuationFailure(Exception):
    pass


@dataclass
class Trace:
    calls: list[dict[str, Any]] = field(default_factory=list)
    tools_by_phase: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    cache_hits: int = 0
    continuation: list[dict[str, Any]] = field(default_factory=list)
    fetched: set[str] = field(default_factory=set)
    spend: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    phase: str = "research"

    def observe(self, name: str, arguments: dict[str, Any], outcome: ToolOutcome) -> None:
        self.cache_hits += outcome.method == "cache"
        self.fetched.update(url for url, tier in tier_updates(name, arguments, outcome).items() if tier == "fetched")

    def wrap(self, base: LlmCall) -> LlmCall:
        if isinstance(base, DefaultLlmCall):
            return DefaultLlmCall(self.wrap(base.retry_call), self.wrap(base.single_attempt))

        async def call(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> Any:
            check_spend()
            start = time.monotonic()
            if self.phase not in self.tools_by_phase:
                self.tools_by_phase[self.phase] = deepcopy(tools or [])
            event: dict[str, Any] = {"phase": self.phase, "step": len(self.calls) + 1}
            token = _current_call.set(event)
            # The response is charged here. The owner ledger covers tools and extraction only.
            owner = spend_owner.set(None)
            try:
                response = await base(messages, tools)
            finally:
                spend_owner.reset(owner)
                _current_call.reset(token)
            usage = _openrouter_call_usage(response)
            cost = charged_usd(usage)
            recorded = asdict(usage)
            raw_usage = _get_field(response, "usage")
            if raw_usage is not None:
                cached, written = cache_token_usage(response)
                recorded["tokens"].update(
                    cached=cached,
                    cache_write=written,
                    prompt=raw_usage.prompt_tokens,
                    completion=raw_usage.completion_tokens,
                )
            event.update(wall_s=time.monotonic() - start, usage=recorded, cost_usd=cost)
            self.calls.append(event)
            self.spend[self.phase] += cost or 0.0
            spend = question_spend.get()
            if spend is not None:
                spend.completions += cost or 0.0
            if self.phase == "continuation":
                replay = replay_response_message(response)
                self.continuation.append(replay)
                if _get_field(_get_field(response, "choices")[0], "finish_reason") in ("refusal", "content_filter"):
                    raise ContinuationFailure("refusal")
                if not replay.get("tool_calls") and not (replay.get("content") or "").strip():
                    raise ContinuationFailure("empty_continuation")
            return response

        return call

    def key_alias(self) -> str:
        return (
            ",".join(sorted({event.get("key_alias", UNKNOWN_KEY_ALIAS) for event in self.calls})) or UNKNOWN_KEY_ALIAS
        )

    def write(
        self,
        directory: Path,
        question: MetaculusQuestion,
        briefing: str,
        result: LoopResult,
        *,
        final: CallRow,
        pre: CallRow,
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)

        def save(name: str, value: Any) -> None:
            (directory / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))

        messages = result.raw_messages + self.continuation
        save("messages.json", messages)
        for name, entries in (("llm_calls", self.calls), ("tool_events", _tool_events(messages))):
            (directory / f"{name}.jsonl").write_text(
                "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)
            )
        summary = {
            **{k: v for k, v in final.extra.items() if k not in ("resumed", "pair_start_times")},
            "telemetry": asdict(result.telemetry),
            "forecast": final.forecast,
            "rung": final.rung,
            "pre_rung": pre.rung,
            "key_alias": final.key_alias,
            "pre_forecast": pre.forecast,
            "status": final.status,
            "pre_status": pre.status,
            "cost_usd": final.cost_usd,
            "pre_error": pre.error,
        }
        save("summary.json", summary)
        save("tools.json", self.tools_by_phase)
        sections = [
            "[messages.json](messages.json) is the exact record. This trace normalises line endings and truncation notes for reading.",
            _render_tools(self.tools_by_phase),
        ]
        dropped_lines = summary.get("metaculus_briefing_lines_dropped", 0)
        briefing_filter = {
            "metaculus_provider_lines_dropped": dropped_lines,
            "provider_source_hit": summary.get("provider_source_hit", False),
            "provider_source_hits": summary.get("provider_source_hits", []),
            "market_rows_dropped": summary.get("market_rows_dropped", []),
        }
        sections.append("## Briefing filter\n\n```json\n" + json.dumps(briefing_filter, indent=2) + "\n```")
        is_rigor = final.arm == RIGOR_ARM
        sections.extend(_render(message, is_rigor=is_rigor) for message in messages)
        trace_summary = dict(summary)
        if isinstance(question, NumericQuestion):
            trace_summary["forecast"] = _numeric_forecast_display(final)
            trace_summary["pre_forecast"] = _numeric_forecast_display(pre)
        sections.append("## Parsed forecasts\n\n```json\n" + json.dumps(trace_summary, indent=2) + "\n```")
        (directory / "trace.md").write_text("\n\n".join(sections))
        transcript = deepcopy(result.transcript)
        if final.arm == RIGOR_ARM:
            (directory / "findings.md").write_text(result.findings_markdown)
            save("protocol_archive.json", result.protocol_archive)
            briefing += "\n\n---\n\n" + result.findings_markdown
            _remove_dry_runs(transcript)
        peer = render_peer_transcript(transcript, result.initial_files)
        peer_snapshot = make_snapshot(question, f"{briefing}\n\n---\n\n{peer}", None, tuple(result.peer_images))
        peer_question = peer_snapshot["question"]
        peer_question.pop("previous_forecasts", None)
        api_json = peer_question.get("api_json") or {}
        api_question = api_json.get("question")
        if api_question is not None:
            api_question.pop("my_forecasts", None)
        save("peer_inputs.json", peer_snapshot)


def _render(message: dict[str, Any], *, is_rigor: bool = False) -> str:
    rendered_message = deepcopy(message)
    for key in ("reasoning_details", "thinking_blocks"):
        if key in rendered_message:
            rendered_message[key] = _omit_signatures(rendered_message[key])
    content = rendered_message.get("content")
    if rendered_message["role"] == "tool" and isinstance(content, str):
        content = _render_truncation_markers(content, is_rigor=is_rigor)
    parts = [f"## {rendered_message['role']}"]
    if isinstance(content, str):
        parts.append(content)
    else:
        parts.append(json.dumps(content, ensure_ascii=False, indent=2))
    for key, value in rendered_message.items():
        if key in ("role", "content"):
            continue
        if key == "tool_calls":
            for call in value:
                function = call["function"]
                parts.append(f"### {function['name']} ({call['id']})\n\n{function['arguments']}")
        else:
            parts.append(f"### {key}\n\n" + json.dumps(value, indent=2, ensure_ascii=False))
    return "\n\n".join(parts)


def _render_tools(tools_by_phase: dict[str, list[dict[str, Any]]]) -> str:
    sections = ["## Tools offered"]
    rendered_tools: dict[tuple[str, str], list[str]] = {}
    for phase, tools in tools_by_phase.items():
        for tool in tools:
            function = tool["function"]
            key = function["name"], function.get("description", "")
            rendered_tools.setdefault(key, []).append(phase)
    sections.extend(
        f"- `{name}` — {description} (offered during {', '.join(phases)})"
        for (name, description), phases in rendered_tools.items()
    )
    return "\n\n".join(sections)


def _omit_signatures(value: Any) -> Any:
    if isinstance(value, list):
        return [_omit_signatures(item) for item in value]
    if isinstance(value, dict):
        return {
            key: f"[signature omitted, {len(item)} chars]"
            if key == "signature" and isinstance(item, str)
            else _omit_signatures(item)
            for key, item in value.items()
        }
    return value


def _render_truncation_markers(content: str, *, is_rigor: bool) -> str:
    match = re.search(r"\n\[truncated at (\d+) chars\]$", content)
    if not match:
        return content
    before = content[: match.start()]
    shown = before.partition("\n\n")[2]
    if is_rigor:
        shown = re.sub(r"\A(?:\d+ uncitable [^\n]*\n)*", "", shown)
        if shown.startswith("Evidence: "):
            legend, _, shown = shown.partition("\n")
            shown = re.sub(r"\[ev_\d+\][ \n]", "", shown)
            if legend == "Evidence: computed":
                shown = shown.partition("\nOutput:\n")[2]
    return f"{before}\n[truncated, showing {len(shown)} of {match[1]} chars]"


def _numeric_forecast_display(row: CallRow) -> dict[str, Any]:
    block = parse_structured_block(row.reply_text or "", "numeric")
    tails = block if isinstance(block, NumericStructured) else None
    return {
        "declared_percentiles": row.stated_percentiles,
        "lower_tail_probability": tails.prob_below_lower_bound if tails is not None else None,
        "upper_tail_probability": tails.prob_above_upper_bound if tails is not None else None,
    }


def _remove_dry_runs(transcript: list[dict[str, Any]]) -> None:
    for message in transcript:
        for call in message.get("tool_calls", []):
            function = call["function"]
            if function["name"] == "set_research_plan":
                try:
                    args = parse_arguments(function["arguments"])
                except ValueError:
                    args = {}
                args.pop("dry_run_forecast", None)
                function["arguments"] = json.dumps(args)


def _tool_events(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Protocol gates and private forecasts bypass the external tool observer.
    pending = {}
    events = []
    for message in messages:
        for call in message.get("tool_calls", []):
            pending[call["id"]] = call["function"]
        if message["role"] != "tool":
            continue
        key = message["tool_call_id"]
        function = pending.pop(key)
        header = message["content"].partition("\n\n")[0]
        fields = dict(line.split(": ", 1) for line in header.splitlines() if ": " in line)
        try:
            arguments = parse_arguments(function["arguments"])
        except ValueError:
            arguments = function["arguments"]
        events.append(
            {
                "call_id": key,
                "name": function["name"],
                "arguments": arguments,
                "status": fields.get("status", "ok" if function["name"] == "private_forecast" else "interrupted"),
                "method": fields.get("method", "internal"),
            }
        )
    return events
