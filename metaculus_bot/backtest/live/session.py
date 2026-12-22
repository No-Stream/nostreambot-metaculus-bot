"""Run one protocol, continue its conversation and extract both forecasts."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import openai
from forecasting_tools import GeneralLlm

from metaculus_bot.backtest.experiment import LiveExperiment
from metaculus_bot.backtest.experiments.research_protocol import PRE_SUFFIX, protocol_for, system_prompt_for
from metaculus_bot.backtest.live.briefing import BriefingSnapshot, arm_workspace
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.backtest.live.trace import ContinuationFailure, QuestionSpendCap, Trace, spend_cap_rejections
from metaculus_bot.backtest.live.usage import session_usage
from metaculus_bot.backtest.manifest import _question_type
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.prompting import render_prompt
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SESSION_FAILED, extract_reply
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.constants import (
    FORECASTER_SOFT_DEADLINE,
    GAP_FILL_V2_CONCLUDE_THRESHOLD,
    GAP_FILL_V2_DEFAULT_CONFIG,
    RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS,
)
from metaculus_bot.credit_telemetry import drain_litellm_callbacks, owner_spend_usd, spend_owner
from metaculus_bot.exceptions import UnitMismatchError, ValueExtractionError
from metaculus_bot.forecaster import ContinuationForecaster, continuation_research_pointer
from metaculus_bot.llm_retry import ContinuationStepExhaustedError
from metaculus_bot.research.agentic.dispatch import parse_arguments
from metaculus_bot.research.agentic.driver_prompt import SupportedQuestion
from metaculus_bot.research.agentic.llm import LlmCall
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.tools import question_ladder_context
from metaculus_bot.research.agentic.types import ContinuationContext, LoopConfig, LoopResult, ToolOutcome, ToolSpec
from metaculus_bot.research.agentic_gap_fill import build_loop_inputs
from metaculus_bot.research.fetch_ladder import guard, run_cache
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.workspace import workspace as workspace_context

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveOptions:
    experiment: LiveExperiment
    question_ids: tuple[int, ...] | None
    effort: str
    budget_usd: float
    question_concurrency: int
    excluded_tools: tuple[str, ...] = ()
    max_usd_per_question: float | None = None


@dataclass(frozen=True)
class LiveDeps:
    build_tools: Callable[..., list[ToolSpec]]
    llm_call_for: Callable[[LoopConfig], LlmCall]
    parser_factory: Callable[[str], GeneralLlm]
    now: Callable[[], float]


@dataclass(frozen=True)
class SessionResult:
    final_row: CallRow
    pre_row: CallRow


class _Continuation(ContinuationForecaster):
    def __init__(self, context: ContinuationContext, trace: Trace, gate: LeakGate, deadline: float):
        super().__init__(context.driver_model, context, deadline)
        self.trace = trace
        self.gate = gate

    async def _continue(self, messages: list[dict[str, Any]]) -> str:
        self.trace.continuation.append(messages[-1])
        return await super()._continue(messages)

    async def _tool_replies(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        replies = await super()._tool_replies(calls)
        self.trace.continuation.extend(replies)
        return replies

    async def _tool_reply(self, call: dict[str, Any]) -> dict[str, Any]:
        function = call["function"]
        try:
            args = parse_arguments(function["arguments"])
        except ValueError:
            args = None
        if function["name"] == "run_python" and args is not None:
            args.pop("input_files", None)
            call = {**call, "function": {**function, "arguments": json.dumps(args)}}
        reply = await super()._tool_reply(call)
        if function["name"] == "run_python":
            reply["content"] = self.gate.lines(reply["content"], f"continuation.run_python.{call['id']}")
        return reply


async def _forecast(
    question: SupportedQuestion, result: LoopResult, trace: Trace, gate: LeakGate, *, briefing: str
) -> tuple[str | None, str | None]:
    if result.telemetry.error:
        if result.telemetry.error == repr(QuestionSpendCap("question_spend_cap")):
            return None, "question_spend_cap"
        return None, result.telemetry.error
    if result.telemetry.refusal:
        return None, "refusal"
    context = result.continuation_context
    if context is None:
        return None, "no_continuation_context"
    trace.phase = "continuation"
    prompt = render_prompt(question, continuation_research_pointer(briefing))
    wall = FORECASTER_SOFT_DEADLINE / 2
    continuation = _Continuation(context, trace, gate, time.monotonic() + wall)
    try:
        async with asyncio.timeout(wall):
            return await continuation.invoke(prompt), None
    except (ContinuationFailure, QuestionSpendCap) as exc:
        return None, str(exc)
    except ContinuationStepExhaustedError:
        return None, "continuation_step_exhausted"
    except TimeoutError:
        return None, "continuation_timeout"
    except openai.OpenAIError as exc:
        return None, repr(exc)


async def _row(
    question: SupportedQuestion,
    snapshot: BriefingSnapshot,
    arm: str,
    label: str,
    *,
    text: str | None,
    error: str | None,
    parser: GeneralLlm,
) -> CallRow:
    row = CallRow(
        snapshot.question_id,
        _question_type(question),
        arm,
        label,
        1,
        STATUS_SESSION_FAILED,
        "",
        reply_text=text,
        error=error,
        extra=snapshot.flags(),
    )
    rejections: list[None] = []
    token = spend_cap_rejections.set(rejections)
    try:
        if text is not None:
            try:
                extracted = await extract_reply(question, text, parser, model_name=model_by_label(label).slug)
            except QuestionSpendCap as exc:
                row.error = str(exc)
            except ValueExtractionError as exc:
                row.status, row.error = "extraction_failed", str(exc)
            except UnitMismatchError as exc:
                row.status, row.error = "unit_mismatch", str(exc)
            except ValueError as exc:
                row.status, row.error = "build_failed", str(exc)
            else:
                row.status = STATUS_FORECAST_EXTRACTED
                row.forecast = extracted.cdf if extracted.cdf is not None else extracted.forecast
                row.rung, row.block_present = extracted.rung, extracted.block_present
                row.stated_percentiles = extracted.stated_percentiles
            await drain_litellm_callbacks()
            if row.status != STATUS_FORECAST_EXTRACTED and rejections:
                row.status, row.error = STATUS_SESSION_FAILED, "question_spend_cap"
    finally:
        spend_cap_rejections.reset(token)
    row.extra["failure_cause"] = row.error
    return row


@asynccontextmanager
async def _isolated(snapshot: BriefingSnapshot, owner: str, gate: LeakGate) -> AsyncIterator[None]:
    temp, ws = arm_workspace(snapshot, gate=gate)
    with temp, run_cache.cache_scope():
        token = workspace_context.set(ws)
        spend = spend_owner.set(owner)
        try:
            yield
        finally:
            spend_owner.reset(spend)
            workspace_context.reset(token)
            await ws.aclose()


async def _research(
    question: SupportedQuestion,
    snapshot: BriefingSnapshot,
    arm: str,
    trace: Trace,
    *,
    ctx: LadderContext,
    gate: LeakGate,
    deps: LiveDeps,
    options: LiveOptions,
) -> LoopResult:
    model = model_by_label(options.experiment.model_label)
    owner = f"{snapshot.question_id}:{arm}"
    today = datetime.now(UTC).date().isoformat()
    inputs = build_loop_inputs(question, snapshot.research, today=today)
    config = LoopConfig(
        model.slug,
        reasoning_effort=options.effort,
        max_tool_calls=GAP_FILL_V2_DEFAULT_CONFIG.max_tool_calls,
        wall_deadline_s=GAP_FILL_V2_DEFAULT_CONFIG.wall_deadline_s,
        conclude_threshold_s=GAP_FILL_V2_CONCLUDE_THRESHOLD,
        question_ref=inputs.question_ref,
        bin_labels=inputs.bin_labels,
    )

    def observe(name: str, arguments: dict[str, Any], outcome: ToolOutcome) -> None:
        # Dispatch converts handler exceptions into replies outside the wrapped handler.
        if outcome.method == "internal" and outcome.status == "error":
            outcome.content_markdown = gate.lines(outcome.content_markdown, f"{name}.error")
        trace.observe(name, arguments, outcome)

    excluded_tools = set(options.excluded_tools)
    tools = [tool for tool in deps.build_tools(question.question_text, ctx=ctx) if tool.name not in excluded_tools]
    return await run_agentic_loop(
        system_prompt_for(arm, inputs, today),
        inputs.user_brief,
        [gate.wrap(tool) for tool in tools],
        config,
        protocol=protocol_for(arm),
        llm_call=trace.wrap(deps.llm_call_for(config)),
        now=deps.now,
        tool_observer=observe,
        initial_images=snapshot.images,
        resolution_source_urls=[],
        log_prefix=f"{owner} ",
    )


async def _extract_rows(
    question: SupportedQuestion,
    snapshot: BriefingSnapshot,
    arm: str,
    trace: Trace,
    *,
    result: LoopResult,
    gate: LeakGate,
    label: str,
    deps: LiveDeps,
) -> SessionResult:
    owner = f"{snapshot.question_id}:{arm}"
    try:
        reply, cause = await _forecast(question, result, trace, gate, briefing=snapshot.research)
    finally:
        if result.continuation_context is not None:
            await result.continuation_context.cleanup()
    if cause:
        logger.error("Research session %s failed: %s", owner, cause)
    await drain_litellm_callbacks()
    before_parser = owner_spend_usd(owner)
    parser = deps.parser_factory(model_by_label(label).slug)
    final = await _row(question, snapshot, arm, label, text=reply, error=cause, parser=parser)
    payload = result.pre_research_forecast
    text = f"STRUCTURED FORECAST\n```json\n{json.dumps(payload)}\n```" if payload is not None else None
    pre = await _row(
        question, snapshot, arm + PRE_SUFFIX, label, text=text, error=None if text else "no_pre_forecast", parser=parser
    )
    await drain_litellm_callbacks()
    trace.spend["parser"] = owner_spend_usd(owner) - before_parser
    return SessionResult(final, pre)


def _summarize(final: CallRow, result: LoopResult, trace: Trace, paid: int, *, effort: str) -> None:
    telemetry = result.telemetry
    counters = result.protocol_counters
    final.extra.update(
        effort=effort,
        stop_reason=telemetry.stop_reason,
        wall_s=final.elapsed_s,
        steps=telemetry.steps,
        tool_calls=telemetry.tool_calls,
        per_tool_counts=telemetry.per_tool_counts,
        distinct_fetch_urls=sorted(trace.fetched),
        cache_hits=trace.cache_hits,
        paid_document_reads=paid,
        plan_rejections=counters.plan_nudges,
        conclude_rejections=counters.conclude_gate_rejections,
        findings_rejections=counters.findings_rejections,
        lint_rejections=counters.lint_rejections,
        provenance_rejections=counters.provenance_rejections,
        findings_banked=counters.findings_banked,
        spend_by_role=dict(trace.spend),
        unpriced_calls={
            "exa": telemetry.per_tool_counts.get("search_web", 0) + trace.late_tool_counts["search_web"],
            "asknews": telemetry.per_tool_counts.get("search_news", 0) + trace.late_tool_counts["search_news"],
            "gemini": paid,
        },
        resumed=False,
        pair_start_times={final.arm: final.started_utc},
    )


async def run_session(
    question: SupportedQuestion,
    snapshot: BriefingSnapshot,
    arm: str,
    *,
    deps: LiveDeps,
    options: LiveOptions,
    directory: Path,
) -> SessionResult:
    started = datetime.now(UTC)
    start = deps.now()
    owner = f"{snapshot.question_id}:{arm}"
    initial = owner_spend_usd(owner)
    label = options.experiment.model_label
    trace = Trace()
    gate = LeakGate(question.question_text, directory)
    # One HTTP session for both phases, because the forecast can go on using the research tools.
    async with _isolated(snapshot, owner, gate), guard._get_session() as session:
        ctx = question_ladder_context(session=session)
        result = await _research(question, snapshot, arm, trace, ctx=ctx, gate=gate, deps=deps, options=options)
        rows = await _extract_rows(question, snapshot, arm, trace, gate=gate, result=result, label=label, deps=deps)
    paid = RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS - ctx.shared.url_context_attempts_left
    final = rows.final_row
    final.usage, token_totals = session_usage(trace.calls)
    final.prompt_tokens = token_totals["prompt_tokens"]
    final.completion_tokens = token_totals["completion_tokens"]
    final.reasoning_tokens = token_totals["reasoning_tokens"]
    final.cached_tokens = token_totals["cached_tokens"]
    final.cache_write_tokens = token_totals["cache_write_tokens"]
    trace.spend["tools"] = owner_spend_usd(owner) - initial - trace.spend["parser"]
    final.cost_usd = sum(trace.spend.values())
    final.key_alias = rows.pre_row.key_alias = trace.key_alias()
    final.extra.update(
        leak_count=gate.count, metaculus_search_results_dropped=gate.search_results, metaculus_reads_blocked=gate.reads
    )
    final.started_utc = started.isoformat()
    final.finished_utc = datetime.now(UTC).isoformat()
    final.elapsed_s = deps.now() - start
    _summarize(final, result, trace, paid, effort=options.effort)
    trace.write(directory, question, snapshot.research, result, final=final, pre=rows.pre_row)
    return rows
