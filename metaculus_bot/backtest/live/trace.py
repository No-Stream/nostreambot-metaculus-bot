"""Record the live conversation and render the inputs for a later peer replay."""

import json
import time
from collections import defaultdict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import litellm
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
    spend_owner,
)
from metaculus_bot.research.agentic.dispatch import parse_arguments
from metaculus_bot.research.agentic.llm import DefaultLlmCall, LlmCall
from metaculus_bot.research.agentic.loop_state import _get_field, replay_response_message
from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript
from metaculus_bot.research.agentic.types import LoopResult, ToolOutcome

_current_call: ContextVar[dict[str, Any] | None] = ContextVar("bench_completion", default=None)


class _KeyTracker(CustomLogger):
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
            start = time.monotonic()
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
            event.update(wall_s=time.monotonic() - start, usage=asdict(usage), cost_usd=cost)
            self.calls.append(event)
            self.spend[self.phase] += cost or 0.0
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
        sections = [_render(message) for message in messages]
        sections.append("## Parsed forecasts\n\n```json\n" + json.dumps(summary, indent=2) + "\n```")
        (directory / "trace.md").write_text("\n\n".join(sections))
        transcript = deepcopy(result.transcript)
        if final.arm == RIGOR_ARM:
            (directory / "findings.md").write_text(result.findings_markdown)
            save("protocol_archive.json", result.protocol_archive)
            briefing += "\n\n---\n\n" + result.findings_markdown
            _remove_dry_runs(transcript)
        peer = render_peer_transcript(transcript, result.initial_files)
        save(
            "peer_inputs.json", make_snapshot(question, f"{briefing}\n\n---\n\n{peer}", None, tuple(result.peer_images))
        )


def _render(message: dict[str, Any]) -> str:
    content = message.get("content")
    parts = [f"## {message['role']}"]
    if isinstance(content, str):
        parts.append(content)
    else:
        parts.append(json.dumps(content, ensure_ascii=False, indent=2))
    for key, value in message.items():
        if key in ("role", "content"):
            continue
        if key == "tool_calls":
            for call in value:
                function = call["function"]
                parts.append(f"### {function['name']} ({call['id']})\n\n{function['arguments']}")
        else:
            parts.append(f"### {key}\n\n" + json.dumps(value, indent=2, ensure_ascii=False))
    return "\n\n".join(parts)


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
