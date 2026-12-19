"""Offline process and paired accuracy reports for the research protocol bench."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean, median
from typing import Any, cast

import numpy as np

from metaculus_bot.backtest.live.leak_gate import confirmed_leaks as read_confirmed_leaks
from metaculus_bot.backtest.manifest import ManifestQuestion
from metaculus_bot.backtest.metrics import _peer_value
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SCORED
from metaculus_bot.backtest.report import ReportInputs, RunData, _selected_runs
from metaculus_bot.backtest.report_formatting import display, markdown_table
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.bootstrap import bootstrap_means
from metaculus_bot.constants import BACKTEST_REPORT_BOOTSTRAP_RESAMPLES, STATUS_MARKET_EXCLUDED
from metaculus_bot.scoring_common import brier_score


def _summary(values: list[float]) -> dict[str, float | None]:
    return {"mean": fmean(values) if values else None, "median": median(values) if values else None}


def _failed(row: CallRow) -> bool:
    return row.status not in (STATUS_FORECAST_EXTRACTED, STATUS_SCORED)


def _unpriced(rows: list[CallRow]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(row.extra["unpriced_calls"])
    return counts


def _process(rows: list[CallRow]) -> dict[str, Any]:
    failures = Counter(row.extra.get("failure_cause") or row.status for row in rows if _failed(row))
    return {
        "sessions": len(rows),
        "completions": len(rows) - failures.total(),
        "failures": failures,
        "leak_count": sum(row.extra.get("leak_count", 0) for row in rows),
        "rungs": Counter(row.rung for row in rows if row.rung),
        "unpriced_calls": _unpriced(rows),
        "cost_usd": _summary([row.cost_usd for row in rows if row.cost_usd is not None]),
        "distinct_fetches": _summary([len(row.extra["distinct_fetch_urls"]) for row in rows]),
        **{
            key: _summary([row.extra[key] for row in rows])
            for key in (
                "wall_s",
                "tool_calls",
                "cache_hits",
                "paid_document_reads",
                "plan_rejections",
                "conclude_rejections",
                "findings_banked",
            )
        },
    }


def _difference(values: list[float], seed: int) -> dict[str, Any]:
    interval = None
    if values:
        draws = bootstrap_means(values, n_bootstrap=BACKTEST_REPORT_BOOTSTRAP_RESAMPLES, seed=seed)
        interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"n": len(values), **_summary(values), "interval_95": interval}


def _question(entry: ManifestQuestion, rows: dict[str, CallRow], *, substitute: bool) -> dict[str, Any]:
    scores = {arm: _peer_value(row, entry) for arm, row in rows.items() if row.status == STATUS_SCORED}
    substituted = []
    gains = {}
    briers = {}
    for arm in ("simple", "rigor"):
        pre = arm + "_pre"
        if substitute and arm in rows and _failed(rows[arm]) and pre in scores:
            scores[arm] = scores[pre]
            substituted.append(arm)
        if arm not in scores:
            continue
        if pre in scores:
            gains[arm] = scores[arm] - scores[pre]
        if entry.qtype == "binary":
            forecast = rows[pre if arm in substituted else arm].forecast
            briers[arm] = brier_score(cast(float, forecast), bool(entry.resolution_parsed))
    return {
        "question_id": entry.question_id,
        "qtype": entry.qtype,
        "scores": scores,
        "gain": gains,
        "brier": briers,
        "substituted": substituted,
        "difference": scores["rigor"] - scores["simple"] if "rigor" in scores and "simple" in scores else None,
    }


def _accuracy(questions: list[dict[str, Any]], seed: int, *, has_resolved_questions: bool) -> dict[str, Any]:
    paired = [q for q in questions if q["difference"] is not None]
    by_type = {}
    for q in paired:
        counts = by_type.setdefault(q["qtype"], {"wins": 0, "losses": 0, "ties": 0})
        delta = q["difference"]
        counts["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
    binary = [q["brier"] for q in paired if q["qtype"] == "binary"]
    gains = [q["gain"] for q in questions]
    return {
        "status": "available" if has_resolved_questions else "pending",
        "questions": questions,
        "difference": _difference([q["difference"] for q in paired], seed),
        "by_type": by_type,
        "brier": {
            "n": len(binary),
            **{arm: fmean(b[arm] for b in binary) if binary else None for arm in ("simple", "rigor")},
            "difference": fmean(b["rigor"] - b["simple"] for b in binary) if binary else None,
        },
        "gain": {
            **{arm: _summary([g[arm] for g in gains if arm in g]) for arm in ("simple", "rigor")},
            "difference": _difference([g["rigor"] - g["simple"] for g in gains if len(g) == 2], seed),
        },
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Research protocol bench",
        "",
        "## Sessions",
        "",
        "Means and medians include failed sessions. Unpriced calls are counts.",
        "",
    ]
    process = report["process"]
    measures = []
    for key in process["simple"]:
        cells = [process[arm][key] for arm in ("simple", "rigor")]
        if key in ("sessions", "completions", "failures", "leak_count", "rungs", "unpriced_calls"):
            measures.append([key.replace("_", " "), *cells])
        else:
            measures.append([key.replace("_", " "), *(f"{display(v['mean'])} / {display(v['median'])}" for v in cells)])
    briefing = report["briefing"]
    lines.extend(
        [
            f"The {briefing['count']} shared briefings cost ${briefing['cost_usd']:.4g} in total. "
            f"Unpriced briefing calls by provider were {display(briefing['unpriced_calls'])}.",
            "",
            *markdown_table(["Measure (mean / median for session metrics)", "Simple", "Rigor"], measures),
        ]
    )
    lines.extend(
        [
            "",
            "## Accuracy",
            "",
            "Differences are rigor minus simple. Intervals are 95% question bootstrap intervals for the mean. Lower Brier scores are better.",
            f"Confirmed leak pairs excluded from the primary analysis: {report['confirmed_leaks']['count']}.",
            f"Market-screened questions excluded from accuracy: {report['market_exclusions']['count']}.",
            "",
        ]
    )
    accuracy = report["accuracy"]
    if accuracy["status"] == "pending":
        lines.append("Accuracy is pending resolution.")
    else:
        comparisons = {
            "Final forecasts": accuracy["difference"],
            "Research gain": accuracy["gain"]["difference"],
            "Replace failures with pre-research forecasts": report["sensitivity"]["substitute_pre"]["difference"],
            "Exclude fresh markets and nowcasts": report["sensitivity"]["exclude_flagged"]["difference"],
            "Exclude provider source hits": report["sensitivity"]["exclude_provider_source_hits"]["difference"],
            "Include confirmed leak pairs": report["sensitivity"]["include_confirmed_leaks"]["difference"],
        }
        lines.extend(
            markdown_table(
                ["Comparison", "Pairs", "Mean", "Median", "95% interval"],
                [[label, d["n"], d["mean"], d["median"], d["interval_95"]] for label, d in comparisons.items()],
            )
        )
        lines.extend(["", "### Peer-scaled log scores and research gains", ""])
        lines.extend(
            markdown_table(
                ["Question", "Type", "Simple", "Rigor", "Difference", "Simple gain", "Rigor gain"],
                [
                    [
                        q["question_id"],
                        q["qtype"],
                        q["scores"].get("simple"),
                        q["scores"].get("rigor"),
                        q["difference"],
                        q["gain"].get("simple"),
                        q["gain"].get("rigor"),
                    ]
                    for q in accuracy["questions"]
                ],
            )
        )
        lines.extend(["", "### Rigor outcomes", ""])
        lines.extend(
            markdown_table(
                ["Type", "Wins", "Losses", "Ties"],
                [[kind, c["wins"], c["losses"], c["ties"]] for kind, c in accuracy["by_type"].items()],
            )
        )
        lines.extend(
            [
                "",
                *markdown_table(
                    ["Measure", "Simple", "Rigor", "Paired difference", "Pairs"],
                    [
                        [
                            "Mean binary Brier",
                            accuracy["brier"]["simple"],
                            accuracy["brier"]["rigor"],
                            accuracy["brier"]["difference"],
                            accuracy["brier"]["n"],
                        ],
                        [
                            "Mean gain",
                            accuracy["gain"]["simple"]["mean"],
                            accuracy["gain"]["rigor"]["mean"],
                            accuracy["gain"]["difference"]["mean"],
                            accuracy["gain"]["difference"]["n"],
                        ],
                    ],
                ),
            ]
        )
    lines.extend(["", "## Limitations", "", *(f"- {item}" for item in report["limitations"])])
    return "\n".join(lines) + "\n"


def _exclusions(inputs: ReportInputs, selected_runs: list[RunData]) -> tuple[set[int], set[int]]:
    confirmed: set[int] = set()
    for source_run, selected_run in zip(inputs.runs, selected_runs, strict=True):
        run_dir = source_run.metadata.get("run_dir")
        if run_dir is None and len(selected_runs) == 1:
            run_dir = inputs.output_dir
        if run_dir is None:
            continue
        payload = read_confirmed_leaks(Path(run_dir), {entry.question_id for entry in source_run.manifest.questions})
        selected_qids = {entry.question_id for entry in selected_run.manifest.questions}
        confirmed.update(payload & selected_qids)
    unknown = confirmed - {row.question_id for run in selected_runs for row in run.rows}
    if unknown:
        raise ValueError(f"confirmed leak question IDs are absent from report rows: {sorted(unknown)}")
    market_excluded = {
        row.question_id for run in selected_runs for row in run.rows if row.status == STATUS_MARKET_EXCLUDED
    }
    return confirmed, market_excluded


def leak_free_inputs(inputs: ReportInputs) -> ReportInputs:
    """Use the primary accuracy cohort for the optional pooled ability fit."""
    runs = _selected_runs(inputs)
    confirmed, markets = _exclusions(inputs, runs)
    ids = {row.question_id for run in runs for row in run.rows} - confirmed - markets
    return replace(inputs, question_ids=tuple(sorted(ids)))


def write_live_report(inputs: ReportInputs) -> None:
    runs = _selected_runs(inputs)
    rows: dict[int, dict[str, CallRow]] = defaultdict(dict)
    for run in runs:
        for row in run.rows:
            if row.arm in rows[row.question_id]:
                raise ValueError(f"duplicate arm {row.arm} for question {row.question_id}")
            rows[row.question_id][row.arm] = row
    resolved = [
        q for run in runs for q in run.manifest.questions if q.resolution_parsed is not None and q.question_id in rows
    ]
    confirmed_leaks, market_excluded = _exclusions(inputs, runs)
    analysis_resolved = [q for q in resolved if q.question_id not in market_excluded]
    clean_resolved = [q for q in analysis_resolved if q.question_id not in confirmed_leaks]
    questions = [_question(q, rows[q.question_id], substitute=False) for q in clean_resolved]
    flagged = {
        qid
        for qid, batch in rows.items()
        if any(r.extra.get("market_flags", []) or r.extra.get("nowcast", False) for r in batch.values())
    }
    provider_source_hits = {
        qid for qid, batch in rows.items() if any(r.extra.get("provider_source_hit", False) for r in batch.values())
    }
    briefings = [batch["briefing"] for batch in rows.values() if "briefing" in batch]
    seed = inputs.mcmc_seed
    report = {
        "briefing": {
            "count": len(briefings),
            "cost_usd": sum(r.cost_usd for r in briefings if r.cost_usd is not None),
            "unpriced_calls": _unpriced(briefings),
        },
        "process": {
            arm: _process([batch[arm] for batch in rows.values() if arm in batch]) for arm in ("simple", "rigor")
        },
        "accuracy": _accuracy(questions, seed, has_resolved_questions=bool(resolved)),
        "confirmed_leaks": {
            "count": len(confirmed_leaks),
            "question_ids": sorted(confirmed_leaks),
        },
        "market_exclusions": {
            "count": len(market_excluded),
            "question_ids": sorted(market_excluded),
        },
        "sensitivity": {
            "substitute_pre": _accuracy(
                [_question(q, rows[q.question_id], substitute=True) for q in clean_resolved],
                seed,
                has_resolved_questions=bool(resolved),
            ),
            "exclude_flagged": _accuracy(
                [q for q in questions if q["question_id"] not in flagged],
                seed,
                has_resolved_questions=bool(resolved),
            ),
            "exclude_provider_source_hits": _accuracy(
                [q for q in questions if q["question_id"] not in provider_source_hits],
                seed,
                has_resolved_questions=bool(resolved),
            ),
            "include_confirmed_leaks": _accuracy(
                [_question(q, rows[q.question_id], substitute=False) for q in analysis_resolved],
                seed,
                has_resolved_questions=bool(resolved),
            ),
        },
        "limitations": [
            "With 28 pairs the approximate 95% margin is 0.37 paired standard deviations. Type breakdowns are descriptive.",
            "Each arm draws once. Only the researcher forecasts. A peer panel could also benefit from curated findings, and stronger models may use the simple protocol differently.",
            "Failures or exhausted gates may be more frequent under rigor. Complete pairs can therefore be selective.",
            "Research ran after the production window, closer to resolution. Screening covered Polymarket, Manifold, Kalshi, PredictIt and Metaculus. Good Judgment Open and INFER were outside the screen.",
            "Compared with December 11, rigor uses inline markers and a legend, a larger message allowance and no row-level or paginated passages. It removes the finding cap and exempts quoted or source-matched likelihood language.",
            "The persistent interpreter can read beyond declared inputs, weakening attribution of computed evidence.",
            "OpenRouter spend excludes unpriced Exa searches, AskNews calls and personal Gemini reads. Shared briefing costs are separate from session costs.",
        ],
    }
    inputs.output_dir.mkdir(parents=True, exist_ok=True)
    (inputs.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (inputs.output_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
