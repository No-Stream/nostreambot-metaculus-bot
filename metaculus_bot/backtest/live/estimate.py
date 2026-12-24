"""Price outstanding pairs without initializing providers or calling a tokenizer."""

from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

from metaculus_bot.backtest.experiments.research_protocol import BRIEFING_ARM, RIGOR_ARM
from metaculus_bot.backtest.live.session import LiveOptions
from metaculus_bot.backtest.manifest import Manifest
from metaculus_bot.backtest.models import BacktestModel, model_by_label
from metaculus_bot.backtest.reply_scoring import read_jsonl
from metaculus_bot.backtest.run_dir import CallRow, load_rows, read_run_meta
from metaculus_bot.constants import (
    ASKNEWS_MAX_TRIES,
    CONTINUATION_MAX_PYTHON_CALLS,
    CONTINUATION_MAX_STEPS,
    OPENROUTER_OUTPUT_TOKEN_LIMIT,
    RESEARCH_PROTOCOL_BENCH_CAP_MULTIPLE,
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
    RESEARCH_PROTOCOL_BENCH_LONG_CONTEXT,
    RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS,
    STATUS_MARKET_EXCLUDED,
)
from metaculus_bot.research.agentic.tool_backends import _EXA_RETRY_DELAYS_S
from metaculus_bot.research.agentic.types import LoopConfig


def _price_call(usage: dict[str, Any], model: BacktestModel) -> float:
    keys = ("prompt", "cached", "cache_write", "completion")
    if any(key not in usage or usage[key] is None for key in keys):
        raise ValueError("calibration call is missing token usage")
    prompt, cached, cache_write, completion = (usage[key] for key in keys)
    if min(prompt, cached, cache_write, completion, prompt - cached - cache_write) < 0:
        raise ValueError("invalid calibration token usage")
    write_rate = model.cache_write_usd_per_m
    if write_rate is None:
        raise ValueError(f"No cache write rate for {model.label}")
    return (
        (prompt - cached - cache_write) * model.input_usd_per_m
        + cached * model.cache_read_usd_per_m
        + cache_write * write_rate
        + completion * model.output_usd_per_m
    ) / 1_000_000


def _calibrate_arm_cost(
    run_dir: Path,
    arm_rows: list[CallRow],
    calibration_model: BacktestModel,
    target_model: BacktestModel,
    *,
    tier: tuple[int, float] | None,
) -> tuple[float, float]:
    arm = arm_rows[0].arm
    session_costs = []
    charged_cost = 0.0
    calibration_base_cost = 0.0
    for row in arm_rows:
        path = run_dir / "sessions" / str(row.question_id) / arm / "llm_calls.jsonl"
        calls = read_jsonl(path)
        if not calls:
            raise ValueError(f"calibration has no calls: {path}")
        session_cost = 0.0
        for call in calls:
            call_charge = call["cost_usd"]
            if call_charge is None or call_charge < 0:
                raise ValueError(f"calibration call has invalid charged cost: {path}")
            tokens = call.get("usage", {}).get("tokens", {})
            cost = _price_call(tokens, target_model)
            if tier and tokens["prompt"] > tier[0]:
                cost *= tier[1]
            session_cost += cost
            charged_cost += call_charge
            calibration_base_cost += _price_call(tokens, calibration_model)
        session_costs.append(session_cost)
    if calibration_base_cost <= 0:
        raise ValueError(f"calibration has no positive base cost for {arm}")
    return fmean(session_costs), charged_cost / calibration_base_cost


def _calibrated_costs(
    options: LiveOptions, run_dir: Path, target_model: BacktestModel
) -> tuple[dict[str, float], dict[str, Any]]:
    calibration_model = BacktestModel(**read_run_meta(run_dir)["model"])
    rows = load_rows(run_dir / "calls.jsonl")
    costs = {BRIEFING_ARM: 0.0}
    ratios: dict[str, float] = {}
    same_model = calibration_model.slug == target_model.slug
    tier = None if same_model else RESEARCH_PROTOCOL_BENCH_LONG_CONTEXT.get(target_model.slug)
    for arm in options.experiment.arms:
        arm_rows = [row for row in rows if row.arm == arm]
        if not arm_rows:
            raise ValueError(f"calibration has no rows for {arm}")
        mean_target_cost, ratio = _calibrate_arm_cost(run_dir, arm_rows, calibration_model, target_model, tier=tier)
        if same_model:
            ratios[arm] = ratio
        costs[arm] = mean_target_cost * ratio if same_model else mean_target_cost
    return costs, {
        "basis": "Recorded token usage repriced at target model rates",
        "calibrate_from": str(run_dir),
        "calibration_model": calibration_model.label,
        "target_model": target_model.label,
        "calibration_adjustment": "applied_same_model" if same_model else "not_applied_model_differs",
        "charged_to_base_ratio_by_arm": ratios,
        "long_context_pricing": (
            "measured arm ratios"
            if same_model
            else f"{tier[1]:g}x above {tier[0]} prompt tokens"
            if tier
            else "target base rates only, no listed tier"
        ),
        "limitations": "Tool and parser charges are not modelled.",
    }


def _costs(options: LiveOptions, calibrate_from: Path | None) -> tuple[dict[str, float], dict[str, Any]]:
    model = model_by_label(options.experiment.model_label)
    config = LoopConfig(model.slug)
    if calibrate_from is not None:
        return _calibrated_costs(options, calibrate_from, model)
    turns = config.max_steps + CONTINUATION_MAX_STEPS
    costs = {BRIEFING_ARM: 0.0}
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
        "basis": "Session upper bound under these assumptions. Archived briefings are free. Tool and parser model charges are measured at run time only.",
        "uncached_input_usd_per_m": model.input_usd_per_m,
        "output_usd_per_m": model.output_usd_per_m,
        "assumed_non_tool_prompt_tokens_per_turn": model.max_tokens,
        "assumed_output_tokens_per_turn": model.max_tokens,
        "research_steps": config.max_steps,
        "continuation_steps": CONTINUATION_MAX_STEPS,
        "max_tool_calls": config.max_tool_calls,
        "tool_result_chars": config.max_result_chars,
        "rigor_extra_chars": RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
        "tool_growth": "One token per character. All research tools return full results after turn one. Late research in the forecast turn is assumed to fit the same tool allowance.",
        "continuation_python_calls": CONTINUATION_MAX_PYTHON_CALLS,
    }


def _in_flight_costs(options: LiveOptions) -> dict[str, Any]:
    model = model_by_label(options.experiment.model_label)
    upper, limits = _costs(options, None)
    prompt = model.max_tokens + limits["max_tool_calls"] * (limits["tool_result_chars"] + limits["rigor_extra_chars"])
    prompt += min(CONTINUATION_MAX_STEPS - 1, CONTINUATION_MAX_PYTHON_CALLS) * limits["tool_result_chars"]
    tier = RESEARCH_PROTOCOL_BENCH_LONG_CONTEXT.get(model.slug)
    multiplier = tier[1] if tier and prompt > tier[0] else 1
    max_call = multiplier * (prompt * model.input_usd_per_m + model.max_tokens * model.output_usd_per_m) / 1_000_000
    parser_call = (
        multiplier
        * (prompt * model.input_usd_per_m + OPENROUTER_OUTPUT_TOKEN_LIMIT * model.output_usd_per_m)
        / 1_000_000
    )
    return {
        "max_in_flight_parser_call_usd": parser_call,
        "parser_max_output_tokens": OPENROUTER_OUTPUT_TOKEN_LIMIT,
        "long_context_multiplier": multiplier,
        "theoretical_upper_bound_usd_per_question": sum(upper.values()),
        "max_prompt_tokens": prompt,
        "max_output_tokens": model.max_tokens,
        "max_in_flight_call_usd": max_call,
        "overshoot": (
            "Both limits may be exceeded by calls already in flight: a model or parser call and concurrent "
            "tool-side page-digest calls from each arm per active question. The per-call estimate assumes "
            "full tool growth and the model's output allowance; tool-side charges are not included."
        ),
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
    excluded = set(options.excluded_tools)
    estimates = {qid: sum(costs[a] for a in arms) for qid, arms in pending.items() if arms}
    recommended = sum(costs.values()) * RESEARCH_PROTOCOL_BENCH_CAP_MULTIPLE if calibrate_from else None
    return {
        "effort": options.effort,
        "question_concurrency": options.question_concurrency,
        "recommended_max_usd_per_question": recommended,
        "minimum_budget_usd": recommended * options.question_concurrency if recommended is not None else None,
        **_in_flight_costs(options),
        "excluded_tools": sorted(excluded),
        "per_question_usd": sum(costs.values()),
        "total_usd": sum(estimates.values()),
        "remaining_usd_by_question": estimates,
        "usd_by_arm": costs,
        "assumptions": assumptions,
        "unpriced_max_calls": {
            "exa": 0 if "search_web" in excluded else calls * (1 + len(_EXA_RETRY_DELAYS_S)),
            "asknews": 0 if "search_news" in excluded else calls * ASKNEWS_MAX_TRIES,
            "gemini": 0
            if {"fetch", "read_document"} <= excluded
            else sessions * RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS,
        },
        "model": options.experiment.model_label,
    }
