"""Paid end-to-end probe for the agentic forecaster; never publishes its comment."""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import json
import logging
import math
import os
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Protocol
from unittest.mock import patch

from forecasting_tools import GeneralLlm, MetaculusQuestion, NumericDistribution, ReasonedPrediction
from forecasting_tools.ai_models import general_llm as ft_general_llm
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.cli import _forecast_with_callback_drain
from metaculus_bot.constants import CONTINUATION_MAX_PYTHON_CALLS
from metaculus_bot.credit_telemetry import (
    install_role_spend_tracker,
    log_role_spend,
    reset_role_spend,
    role_spend_rows,
)
from metaculus_bot.forecaster import CONTINUATION_INSTRUCTION, ContinuationForecaster, TemplateForecaster
from metaculus_bot.llm_configs import (
    ASTRA_FORECASTER,
    DISAGREEMENT_ANALYZER_LLM,
    OPUS_FORECASTER,
    PARSER_LLM,
    RESEARCHER_LLM,
    SOL_FORECASTER,
    STACKER_LLM,
    SUMMARIZER_LLM,
)
from metaculus_bot.research import agentic_gap_fill
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic import peer_transcript as peer_transcript_renderer
from metaculus_bot.research.agentic.loop_state import cache_token_usage, parse_replay_message, replay_response_message
from metaculus_bot.research.agentic.types import LoopResult, LoopTelemetry, ResearchLoopResult
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.image_persistence import ingest_record_images
from metaculus_bot.research.persistence import ResearchPersistenceWriter
from metaculus_bot.time_budget import QuestionTimeBudget
from scripts.download_research import SOURCE_ARTIFACT, record_source
from scripts.probes.peer_replay import make_snapshot, question_from_snapshot, replay_peers

logger = logging.getLogger(__name__)
METACULUS_CLIENT = MetaculusClient()


class ProbeReport(Protocol):
    explanation: str

    def to_json(self) -> dict[str, Any]: ...


class ProbeForecaster(Protocol):
    @property
    def _forecaster_llms(self) -> Sequence[GeneralLlm]: ...

    async def forecast_questions(self, questions: Sequence[MetaculusQuestion]) -> Sequence[ProbeReport]: ...

    async def run_research_with_loop(
        self, question: MetaculusQuestion, time_budget: QuestionTimeBudget | None = None
    ) -> tuple[str, ResearchLoopResult | None]: ...


ARCHIVE_DIR = Path("backtests/research_archive/by_qid")
DEFAULT_OUTPUT_DIR = Path("scratch_agent_probe")
APPROX_CHARS_PER_TOKEN = 4
# The research flags run_bot_on_tournament.yaml sets; the probe defaults to them so it exercises the production loop.
PRODUCTION_RESEARCH_FLAGS: dict[str, str] = {
    "GAP_FILL_V2_ENABLED": "true",
    "NATIVE_SEARCH_ENABLED": "true",
    "FINANCIAL_DATA_ENABLED": "true",
    "GEMINI_SEARCH_ENABLED": "true",
    "GEMINI_USE_DONATED_OPENROUTER_KEY": "true",
    "PREDICTION_MARKETS_ENABLED": "true",
    "RESOLUTION_SOURCE_ENABLED": "true",
    "RESOLUTION_SOURCE_URL_CONTEXT_ENABLED": "true",
    "TS_ANCHOR_ENABLED": "true",
    "DISABLE_AIOHTTP_TRANSPORT": "true",
}


def apply_production_research_flags() -> None:
    """Default unset research flags to production's values; an explicitly set variable wins."""
    for name, value in PRODUCTION_RESEARCH_FLAGS.items():
        os.environ.setdefault(name, value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qid",
        dest="qids",
        type=int,
        action="append",
        default=[],
        help="question id; a live-capture archive record is needed to resolve its post URL",
    )
    parser.add_argument("--post-id", dest="post_ids", type=int, action="append", default=[])
    parser.add_argument("--loop-only", action="store_true")
    parser.add_argument("--replay-peers", type=Path, help="Run only the independent peers on a saved .peers.json file")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--i-accept-spend", action="store_true")
    args = parser.parse_args(argv)
    if not args.i_accept_spend:
        parser.error("This probe spends real credits; pass --i-accept-spend")
    if args.replay_peers:
        if args.qids or args.post_ids or args.loop_only:
            parser.error("--replay-peers cannot be combined with live questions or --loop-only")
    elif not args.qids and not args.post_ids:
        parser.error("provide --qid, --post-id or --replay-peers")
    if args.max_usd is not None and (not math.isfinite(args.max_usd) or args.max_usd < 0):
        parser.error("--max-usd must be finite and non-negative")
    return args


def load_question_by_qid(qid: int, archive_dir: Path = ARCHIVE_DIR) -> MetaculusQuestion:
    records = [json.loads(line) for line in (archive_dir / f"{qid}.jsonl").read_text().splitlines() if line.strip()]
    artifacts = [record for record in records if record_source(record) == SOURCE_ARTIFACT]
    if not artifacts:
        raise ValueError(f"No live-capture archive record for question {qid}; use its --post-id")
    record = max(artifacts, key=lambda item: item["timestamp"])
    if record["qid"] != qid or not record["page_url"]:
        raise ValueError(f"Archive record does not identify question {qid}")
    question = METACULUS_CLIENT.get_question_by_url(record["page_url"])
    if question.id_of_question != qid:
        raise ValueError(f"Requested question {qid}, but archive URL resolved to {question.id_of_question}")
    return question


def load_question_by_post_id(post_id: int) -> MetaculusQuestion:
    question = METACULUS_CLIENT.get_question_by_post_id(post_id)
    if question.id_of_post != post_id:
        raise ValueError(f"Requested post {post_id}, but API returned post {question.id_of_post}")
    return question


def build_forecaster(
    *, loop_only: bool, research_sink: Callable[..., None] | None = None, peers_only: bool = False
) -> TemplateForecaster:
    forecasters = [] if peers_only else [OPUS_FORECASTER]
    if not loop_only:
        forecasters.extend([ASTRA_FORECASTER, SOL_FORECASTER])
    llms: dict[str, Any] = {
        "forecasters": forecasters,
        "stacker": STACKER_LLM,
        "analyzer": DISAGREEMENT_ANALYZER_LLM,
        "summarizer": SUMMARIZER_LLM,
        "parser": PARSER_LLM,
        "researcher": RESEARCHER_LLM,
    }
    return TemplateForecaster(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        aggregation_strategy=AggregationStrategy.MEAN,
        is_benchmarking=False,
        max_questions_per_run=None,
        llms=llms,
        research_sink=research_sink,
    )


def _usage_dict(response: Any) -> dict[str, Any]:
    return response.usage.model_dump()


def _continuation_start(messages: list[dict[str, Any]]) -> int | None:
    instruction = CONTINUATION_INSTRUCTION.format(max_calls=CONTINUATION_MAX_PYTHON_CALLS)
    for i, message in enumerate(messages):
        if message["role"] != "user":
            continue
        content = message["content"]
        if isinstance(content, list):
            content = next((part["text"] for part in content if part["type"] == "text"), "")
        if content.startswith(instruction):
            return i
    return None


@dataclass
class _CallCapture:
    bot: ProbeForecaster
    original_loop: Callable[..., Awaitable[LoopResult]]
    original_completion: Callable[..., Awaitable[Any]]
    original_member_completion: Callable[..., Awaitable[Any]]
    original_research: Callable[..., Awaitable[tuple[str, ResearchLoopResult | None]]]
    loop_results: list[LoopResult] = field(default_factory=list)
    research_calls: list[dict[str, Any]] = field(default_factory=list)
    continuation_calls: list[dict[str, Any]] = field(default_factory=list)
    member_calls: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    research_wall_seconds: list[float] = field(default_factory=list)
    member_inputs: dict[str, list[Any]] = field(default_factory=dict)
    member_outputs: dict[str, list[Any]] = field(default_factory=dict)
    continuation: list[dict[str, Any]] = field(default_factory=list)
    peer_input_file: str | None = None
    failures: list[dict[str, Any]] = field(default_factory=list)
    peer_predictions: dict[str, Any] = field(default_factory=dict)
    peer_errors: dict[str, dict[str, str]] = field(default_factory=dict)

    def record_peers(self, outcomes: list[ReasonedPrediction[Any] | BaseException]) -> None:
        errors: list[BaseException] = []
        for member, outcome in zip(self.bot._forecaster_llms, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                self.peer_errors[member.model] = {"type": type(outcome).__name__, "message": str(outcome)}
                errors.append(outcome)
            else:
                saved = outcome.model_dump(mode="json")
                if isinstance(outcome.prediction_value, NumericDistribution):
                    saved["cdf"] = [point.percentile for point in outcome.prediction_value.get_cdf()]
                self.peer_predictions[member.model] = saved
        if errors:
            raise BaseExceptionGroup("Peer forecasts failed", errors)

    @property
    def turn_output_tokens(self) -> list[int]:
        return [call["output_tokens"] for call in self.research_calls if "output_tokens" in call]

    async def capture_loop(self, *args: Any, **kwargs: Any) -> LoopResult:
        result = await self.original_loop(*args, **kwargs)
        self.loop_results.append(result)
        return result

    async def _request(
        self,
        completion: Callable[..., Awaitable[Any]],
        kwargs: dict[str, Any],
        calls: list[dict[str, Any]],
        phase: str,
    ) -> Any:
        attempt: dict[str, Any] = {}
        calls.append(attempt)
        started = time.monotonic()
        response = None
        try:
            response = await completion(**kwargs)
        finally:
            attempt["wall_seconds"] = time.monotonic() - started
            if response is None:
                error = sys.exception()
                attempt["error_type"] = type(error).__name__
                self.failures.append({**attempt, "model": kwargs.get("model"), "phase": phase, "message": str(error)})
        usage = _usage_dict(response)
        attempt["input_tokens"] = usage.get("prompt_tokens", 0)
        attempt["output_tokens"] = usage.get("completion_tokens", 0)
        return response

    async def capture_completion(self, **kwargs: Any) -> Any:
        messages = kwargs["messages"]
        start = _continuation_start(messages)
        if start is None:
            return await self._request(self.original_completion, kwargs, self.research_calls, "research")
        if not self.continuation:
            self.continuation.append(copy.deepcopy(messages[start]))
        response = await self._request(self.original_completion, kwargs, self.continuation_calls, "continuation")
        self.continuation.append(parse_replay_message(replay_response_message(response)))
        cache_read, cache_write = cache_token_usage(response)
        self.continuation_calls[-1].update(cache_read_tokens=cache_read, cache_write_tokens=cache_write)
        return response

    async def capture_member_completion(self, **kwargs: Any) -> Any:
        model = kwargs["model"]
        if model not in {llm.model for llm in self.bot._forecaster_llms}:
            return await self.original_member_completion(**kwargs)
        self.member_inputs.setdefault(model, []).append(copy.deepcopy(kwargs["messages"]))
        response = await self._request(
            self.original_member_completion, kwargs, self.member_calls.setdefault(model, []), "member"
        )
        self.member_outputs.setdefault(model, []).append(parse_replay_message(replay_response_message(response)))
        return response

    async def capture_research(
        self,
        research_question: MetaculusQuestion,
        time_budget: Any = None,
    ) -> tuple[str, Any]:
        phase_started = time.monotonic()
        try:
            return await self.original_research(
                research_question,
                time_budget=time_budget,
            )
        finally:
            self.research_wall_seconds.append(time.monotonic() - phase_started)


PeerRun = Callable[[], Awaitable[list[ReasonedPrediction[Any] | BaseException]]]


async def run_question(
    bot: ProbeForecaster,
    question: MetaculusQuestion,
    *,
    replay: PeerRun | None = None,
    output_dir: Path | None = None,
    persist: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    capture = _CallCapture(
        bot,
        agentic_gap_fill.run_agentic_loop,
        agentic_llm.acompletion,
        ft_general_llm.acompletion,
        bot.run_research_with_loop,
    )

    tool_reply = ContinuationForecaster._tool_reply

    async def capture_reply(instance: ContinuationForecaster, call: dict[str, Any]) -> dict[str, Any]:
        reply = await tool_reply(instance, call)
        capture.continuation.append(copy.deepcopy(reply))
        return reply

    prepare_inputs = TemplateForecaster._prepare_peer_inputs

    def capture_peer_inputs(
        instance: TemplateForecaster, question: MetaculusQuestion, research: str, loop_result: ResearchLoopResult | None
    ) -> tuple[str, str | None, tuple[ImageView, ...]]:
        inputs = prepare_inputs(instance, question, research, loop_result)
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = output_dir / f"{question.id_of_question}.peers.json"
            path.write_text(json.dumps(make_snapshot(question, *inputs), indent=2, ensure_ascii=False))
            capture.peer_input_file = path.name
        return inputs

    reset_role_spend()
    started = time.monotonic()
    report = None
    completed = False
    try:
        with (
            patch.object(agentic_gap_fill, "run_agentic_loop", capture.capture_loop),
            patch.object(agentic_llm, "acompletion", capture.capture_completion),
            patch.object(ft_general_llm, "acompletion", capture.capture_member_completion),
            patch.object(bot, "run_research_with_loop", capture.capture_research),
            patch.object(TemplateForecaster, "_prepare_peer_inputs", capture_peer_inputs),
            patch.object(ContinuationForecaster, "_tool_reply", capture_reply),
        ):
            if replay is None:
                reports = await _forecast_with_callback_drain(lambda: bot.forecast_questions([question]))
                report = reports[0]
            else:
                capture.record_peers(await _forecast_with_callback_drain(replay))
            completed = True
    finally:
        try:
            result = _question_result(question, capture, time.monotonic() - started, report)
            if replay is not None:
                result["peer_predictions"] = capture.peer_predictions
                result["private_capture"]["peer_errors"] = capture.peer_errors
            if not completed:
                error = sys.exception()
                result["error_type"] = type(error).__name__
                result["private_capture"]["error"] = str(error)
            if persist is not None:
                persist(result)
        finally:
            for captured_result in capture.loop_results:
                if captured_result.continuation_context is not None:
                    await captured_result.continuation_context.cleanup()
            log_role_spend()
    return result


def _question_result(
    question: MetaculusQuestion, capture: _CallCapture, elapsed: float, report: ProbeReport | None
) -> dict[str, Any]:
    loop_result = capture.loop_results[-1] if capture.loop_results else None
    telemetry = loop_result.telemetry if loop_result is not None else LoopTelemetry()
    transcript = loop_result.transcript if loop_result is not None else []
    peer_transcript = ""
    if loop_result is not None:
        peer_transcript = peer_transcript_renderer.render_peer_transcript(transcript, loop_result.initial_files)
    role_rows = role_spend_rows()
    spend_rows = [
        {
            "role": row.role,
            "key": row.key_alias,
            "usd": row.usd,
            "charged_usd": row.charged_usd,
            "calls": row.calls,
        }
        for row in role_rows
    ]
    return {
        "question_id": question.id_of_question,
        "post_id": question.id_of_post,
        "wall_seconds": {
            "total": elapsed,
            "research": sum(capture.research_wall_seconds),
            "research_loop": telemetry.wall_s,
            "continuation_forecast": sum(call["wall_seconds"] for call in capture.continuation_calls),
            "forecaster_members": {
                model: sum(call["wall_seconds"] for call in calls) for model, calls in capture.member_calls.items()
            },
        },
        "loop_telemetry": {
            "steps": telemetry.steps,
            "per_call_usage": [dataclasses.asdict(row) for row in telemetry.per_call_usage],
            "tool_calls": telemetry.tool_calls,
            "python_calls": telemetry.per_tool_counts.get("run_python", 0),
            "cache_read_tokens": telemetry.cache_read_tokens,
            "cache_write_tokens": telemetry.cache_write_tokens,
            "output_tokens_per_step": capture.turn_output_tokens,
            "stop_reason": telemetry.stop_reason,
            "pre_forecast": telemetry.pre_forecast,
        },
        "continuation_forecast": {
            "calls": capture.continuation_calls,
            "cache_read_tokens": sum(call.get("cache_read_tokens", 0) for call in capture.continuation_calls),
            "cache_write_tokens": sum(call.get("cache_write_tokens", 0) for call in capture.continuation_calls),
        },
        "peer_transcript_chars": len(peer_transcript),
        "peer_transcript_approx_tokens": len(peer_transcript) // APPROX_CHARS_PER_TOKEN,
        "dollars_by_role": spend_rows,
        "total_spend_usd": sum(row.charged_usd or 0.0 for row in role_rows),
        "mean_prediction": report.to_json()["prediction"] if report else None,
        "comment": report.explanation if report else "",
        "peer_transcript": peer_transcript,
        "peer_input_file": capture.peer_input_file,
        "private_capture": {
            "research_transcript": transcript,
            "prior_research_transcripts": [item.transcript for item in capture.loop_results[:-1]],
            "member_inputs": capture.member_inputs,
            "member_outputs": capture.member_outputs,
            "continuation": capture.continuation,
            "failures": capture.failures,
            "research_calls": capture.research_calls,
            "member_calls": capture.member_calls,
        },
    }


QuestionRunner = Callable[[Any, MetaculusQuestion], Awaitable[dict[str, Any]]]


def _persist_question_result(
    output_dir: Path,
    results: list[dict[str, Any]],
    result: dict[str, Any],
    running_total: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    qid = result["question_id"]
    transcript_path = output_dir / f"{qid}.peer_transcript.txt"
    comment_path = output_dir / f"{qid}.comment.txt"
    private_capture = result.pop("private_capture", None)
    if private_capture is not None:
        private_path = output_dir / f"{qid}.private.json"
        private_path.write_text(json.dumps(private_capture, indent=2, ensure_ascii=False))
        result["private_file"] = private_path.name
    transcript_path.write_text(result["peer_transcript"])
    comment_path.write_text(result["comment"])
    result["peer_transcript_file"] = transcript_path.name
    result["comment_file"] = comment_path.name
    (output_dir / "probe.json").write_text(
        json.dumps({"questions": results, "total_spend_usd": running_total}, indent=2)
    )


async def run_questions(
    bot: Any,
    questions: Sequence[MetaculusQuestion],
    *,
    output_dir: Path,
    max_usd: float | None,
    question_runner: QuestionRunner | None = None,
    replay: PeerRun | None = None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    running_total = 0.0

    def save(result: dict[str, Any]) -> None:
        nonlocal running_total
        results.append(result)
        running_total += result["total_spend_usd"]
        _persist_question_result(output_dir, results, result, running_total)

    for question in questions:
        if max_usd is not None and running_total >= max_usd:
            logger.warning(
                "SPEND_CAP: prior questions spent $%.4f reached threshold $%.4f; stopping", running_total, max_usd
            )
            break
        if question_runner is None:
            await run_question(bot, question, replay=replay, output_dir=output_dir, persist=save)
        else:
            save(await question_runner(bot, question))
    return {"questions": results, "total_spend_usd": running_total}


def archive_research(output_dir: Path, **kwargs: Any) -> None:
    directory = output_dir / f"{kwargs['qid']}.research"
    writer = ResearchPersistenceWriter("agent_probe", "metaculus", "", output_dir.name)
    writer.record(**kwargs)
    writer.flush(str(directory))
    ingest_record_images(kwargs, Path("research_outputs"), directory)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    output_dir = DEFAULT_OUTPUT_DIR / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    replay = None
    if args.replay_peers:
        snapshot = json.loads(args.replay_peers.read_text())
        questions = [question_from_snapshot(snapshot)]
        bot = build_forecaster(loop_only=False, peers_only=True)

        replay = partial(replay_peers, bot, snapshot)
    else:
        apply_production_research_flags()
        questions = [load_question_by_qid(qid) for qid in args.qids]
        questions.extend(load_question_by_post_id(post_id) for post_id in args.post_ids)
        bot = build_forecaster(loop_only=args.loop_only, research_sink=partial(archive_research, output_dir))
    install_role_spend_tracker()
    result = asyncio.run(run_questions(bot, questions, output_dir=output_dir, max_usd=args.max_usd, replay=replay))
    print(json.dumps({**result, "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
