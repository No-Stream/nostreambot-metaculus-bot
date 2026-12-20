"""Refresh outcomes and score saved forecasts without running extraction again."""

from dataclasses import replace
from pathlib import Path

from forecasting_tools import NumericQuestion

from metaculus_bot.backtest.live.manifest import fetch_matching_question, live_question
from metaculus_bot.backtest.manifest import (
    QuestionFetch,
    fetch_question,
    load_manifest,
    manifest_resolution,
    write_manifest,
)
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SCORED, Extracted, score_extracted
from metaculus_bot.backtest.run_dir import append_row, load_rows
from metaculus_bot.performance_analysis.parsing import SKIP_RESOLUTIONS, parse_resolution


def refresh_resolutions(run_dir: Path, *, fetch: QuestionFetch = fetch_question) -> dict[int, str]:
    path = run_dir / "manifest.json"
    manifest = load_manifest(path)
    statuses = {}
    for index, entry in enumerate(manifest.questions):
        qid = entry.question_id
        raw = fetch_matching_question(entry.post_id, qid, fetch).resolution_string
        if raw is None:
            statuses[qid] = "open"
            parsed = None
        else:
            parsed, skip = parse_resolution(raw, entry.qtype)
            if skip and raw not in SKIP_RESOLUTIONS:
                raise ValueError(f"question {qid} has invalid {entry.qtype} resolution {raw!r}")
            statuses[qid] = "annulled" if skip else "resolved"
        manifest.questions[index] = replace(
            entry, resolution_raw=raw or "", resolution_parsed=parsed, api_resolution_string=raw
        )
    write_manifest(manifest, path)
    return statuses


def score_stored_forecasts(run_dir: Path) -> int:
    entries = {entry.question_id: entry for entry in load_manifest(run_dir / "manifest.json").questions}
    path = run_dir / "calls.jsonl"
    count = 0
    for row in load_rows(path):
        if row.status not in (STATUS_FORECAST_EXTRACTED, STATUS_SCORED):
            continue
        entry = entries[row.question_id]
        if entry.resolution_parsed is None:
            continue
        question = live_question(entry)
        if row.forecast is None or row.rung is None or row.block_present is None:
            raise ValueError(f"incomplete extracted forecast for question {row.question_id}, arm {row.arm}")
        cdf = None
        if isinstance(question, NumericQuestion):
            if not isinstance(row.forecast, list):
                raise ValueError(f"expected stored CDF for question {row.question_id}")
            cdf = row.forecast
        extracted = Extracted(row.forecast, row.rung, row.block_present, cdf, row.stated_percentiles, row.discrete_vote)
        scored = score_extracted(extracted, question, manifest_resolution(entry, question))
        if row.status == STATUS_SCORED and row.score == scored.score:
            continue
        append_row(path, replace(row, status=STATUS_SCORED, score=scored.score))
        count += 1
    return count
