"""Offline process and paired accuracy reports for the research protocol bench."""

import json
from collections import Counter, defaultdict
from statistics import fmean, median
from typing import Any, cast

import numpy as np

from metaculus_bot.backtest.manifest import ManifestQuestion
from metaculus_bot.backtest.metrics import _peer_value
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SCORED
from metaculus_bot.backtest.report import ReportInputs, _selected_runs
from metaculus_bot.backtest.report_formatting import display, markdown_table
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.bootstrap import bootstrap_means
from metaculus_bot.constants import BACKTEST_REPORT_BOOTSTRAP_RESAMPLES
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


def _accuracy(questions: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    paired = [q for q in questions if q["difference"] is not None]
    by_type = {}
    for q in paired:
        counts = by_type.setdefault(q["qtype"], {"wins": 0, "losses": 0, "ties": 0})
        delta = q["difference"]
        counts["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
    binary = [q["brier"] for q in paired if q["qtype"] == "binary"]
    gains = [q["gain"] for q in questions]
    return {
        "status": "available" if questions else "pending",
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
        if key in ("sessions", "completions", "failures", "rungs", "unpriced_calls"):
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
    questions = [_question(q, rows[q.question_id], substitute=False) for q in resolved]
    flagged = {
        qid for qid, batch in rows.items() if any(r.extra["market_flags"] or r.extra["nowcast"] for r in batch.values())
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
        "accuracy": _accuracy(questions, seed),
        "sensitivity": {
            "substitute_pre": _accuracy([_question(q, rows[q.question_id], substitute=True) for q in resolved], seed),
            "exclude_flagged": _accuracy([q for q in questions if q["question_id"] not in flagged], seed),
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
