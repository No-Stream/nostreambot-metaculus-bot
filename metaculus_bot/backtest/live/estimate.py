"""Price outstanding pairs without initializing providers or calling a tokenizer."""

from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

from metaculus_bot.backtest.experiments.research_protocol import BRIEFING_ARM, RIGOR_ARM
from metaculus_bot.backtest.live.session import LiveOptions
from metaculus_bot.backtest.manifest import Manifest
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.run_dir import CallRow, load_rows
from metaculus_bot.constants import (
    ASKNEWS_MAX_TRIES,
    CONTINUATION_MAX_PYTHON_CALLS,
    CONTINUATION_MAX_STEPS,
    RESEARCH_PROTOCOL_BENCH_BRIEFING_USD_ASSUMED,
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
    RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS,
    STATUS_MARKET_EXCLUDED,
)
from metaculus_bot.research.agentic.tool_backends import _EXA_RETRY_DELAYS_S
from metaculus_bot.research.agentic.types import LoopConfig


def _costs(options: LiveOptions, calibrate_from: Path | None) -> tuple[dict[str, float], dict[str, Any]]:
    model = model_by_label(options.experiment.model_label)
    config = LoopConfig(model.slug)
    if calibrate_from is not None:
        rows = load_rows(calibrate_from / "calls.jsonl")
        costs = {
            arm: fmean(row.cost_usd for row in rows if row.arm == arm and row.cost_usd is not None)
            for arm in (BRIEFING_ARM, *options.experiment.arms)
        }
        if options.briefing_source == "archive":
            costs[BRIEFING_ARM] = 0.0
        return costs, {"basis": "Measured mean by arm and briefing", "calibrate_from": str(calibrate_from)}
    turns = config.max_steps + CONTINUATION_MAX_STEPS
    briefing_cost = RESEARCH_PROTOCOL_BENCH_BRIEFING_USD_ASSUMED if options.briefing_source == "live" else 0.0
    costs = {BRIEFING_ARM: briefing_cost}
    for arm in options.experiment.arms:
        size = config.max_result_chars + (
            RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS if arm == RIGOR_ARM else 0
        )
        # Parallel calls can fill the research allowance on the first turn.
        inputs = turns * model.max_tokens + (turns - 1) * config.max_tool_calls * size
        inputs += sum(
            min(i, CONTINUATION_MAX_PYTHON_CALLS) * config.max_result_chars for i in range(CONTINUATION_MAX_STEPS)
        )
        costs[arm] = (inputs * model.input_usd_per_m + turns * model.max_tokens * model.output_usd_per_m) / 1_000_000
    return costs, {
        "basis": "Session upper bound under these assumptions, plus the selected briefing source. Tool and parser model charges are measured at run time only.",
        "briefing_source": options.briefing_source,
        "uncached_input_usd_per_m": model.input_usd_per_m,
        "output_usd_per_m": model.output_usd_per_m,
        "assumed_non_tool_prompt_tokens_per_turn": model.max_tokens,
        "assumed_output_tokens_per_turn": model.max_tokens,
        "research_steps": config.max_steps,
        "continuation_steps": CONTINUATION_MAX_STEPS,
        "max_tool_calls": config.max_tool_calls,
        "tool_result_chars": config.max_result_chars,
        "rigor_extra_chars": RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
        "tool_growth": "One token per character. All research tools return full results after turn one.",
        "continuation_python_calls": CONTINUATION_MAX_PYTHON_CALLS,
    }


def estimate_live(
    manifest: Manifest, rows: list[CallRow], options: LiveOptions, *, calibrate_from: Path | None
) -> dict[str, Any]:
    ids = {entry.question_id for entry in manifest.questions}
    if options.question_ids is not None:
        if set(options.question_ids) - ids:
            raise ValueError("Selected question absent from manifest")
        ids = set(options.question_ids)
    ids -= {row.question_id for row in rows if row.status == STATUS_MARKET_EXCLUDED}
    costs, assumptions = _costs(options, calibrate_from)
    done = {(row.question_id, row.arm) for row in rows}
    pending = {qid: [arm for arm in costs if (qid, arm) not in done] for qid in sorted(ids)}
    counts = Counter(arm for arms in pending.values() for arm in arms)
    sessions = counts.total() - counts[BRIEFING_ARM]
    calls = sessions * LoopConfig(model_by_label(options.experiment.model_label).slug).max_tool_calls
    estimates = {qid: sum(costs[a] for a in arms) for qid, arms in pending.items() if arms}
    return {
        "effort": options.effort,
        "per_question_usd": sum(costs.values()),
        "total_usd": sum(estimates.values()),
        "remaining_usd_by_question": estimates,
        "usd_by_arm": costs,
        "assumptions": assumptions,
        "unpriced_max_calls": {
            "exa": calls * (1 + len(_EXA_RETRY_DELAYS_S)),
            "asknews": calls * ASKNEWS_MAX_TRIES
            + (counts[BRIEFING_ARM] * (ASKNEWS_MAX_TRIES + 1) if options.briefing_source == "live" else 0),
            "gemini": (counts.total() if options.briefing_source == "live" else sessions)
            * RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS,
        },
        "model": options.experiment.model_label,
        "briefing_source": options.briefing_source,
    }
