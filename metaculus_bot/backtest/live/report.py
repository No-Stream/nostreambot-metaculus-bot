"""Offline process and paired accuracy reports for the research protocol bench."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean, median
from typing import Any, cast

import numpy as np

from metaculus_bot.backtest.live.arms import BRIEFING_ARM, PRE_SUFFIX, RIGOR_ARM, SIMPLE_ARM
from metaculus_bot.backtest.live.leak_gate import confirmed_leaks as read_confirmed_leaks
from metaculus_bot.backtest.live.usage import session_usage
from metaculus_bot.backtest.manifest import ManifestQuestion
from metaculus_bot.backtest.metrics import _peer_value, forecast_distance
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SCORED, read_jsonl
from metaculus_bot.backtest.report import ReportInputs, RunData, _selected_runs
from metaculus_bot.backtest.report_formatting import display, markdown_table
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.bootstrap import bootstrap_means
from metaculus_bot.constants import (
    BACKTEST_REPORT_BOOTSTRAP_RESAMPLES,
    RESEARCH_PROTOCOL_BENCH_EFFECT_PRIOR_SD,
    RESEARCH_PROTOCOL_BENCH_NOISE_PRIOR_SD,
    RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS,
    RESEARCH_PROTOCOL_BENCH_OFFSET_PRIOR_SD,
    STATUS_MARKET_EXCLUDED,
)
from metaculus_bot.performance_analysis.paired_comparison import PairedScoreRow, compare_paired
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
        **{
            f"{phase}_reasoning_tokens": _summary(
                [row.usage[phase]["reasoning_tokens"] for row in rows if row.usage is not None]
            )
            for phase in ("research", "continuation")
        },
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
    for arm in (SIMPLE_ARM, RIGOR_ARM):
        pre = arm + PRE_SUFFIX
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
        "difference": scores[RIGOR_ARM] - scores[SIMPLE_ARM] if RIGOR_ARM in scores and SIMPLE_ARM in scores else None,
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
            **{arm: fmean(b[arm] for b in binary) if binary else None for arm in (SIMPLE_ARM, RIGOR_ARM)},
            "difference": fmean(b[RIGOR_ARM] - b[SIMPLE_ARM] for b in binary) if binary else None,
        },
        "gain": {
            **{arm: _summary([g[arm] for g in gains if arm in g]) for arm in (SIMPLE_ARM, RIGOR_ARM)},
            "difference": _difference([g[RIGOR_ARM] - g[SIMPLE_ARM] for g in gains if len(g) == 2], seed),
        },
    }


def _divergence(entries: list[ManifestQuestion], rows: dict[int, dict[str, CallRow]]) -> dict[str, Any]:
    distances: dict[str, dict[str, list[float]]] = {}
    for entry in entries:
        batch = rows[entry.question_id]
        groups = distances.setdefault(entry.qtype, {"final": [], SIMPLE_ARM: [], RIGOR_ARM: []})
        for key, left, right in (
            ("final", RIGOR_ARM, SIMPLE_ARM),
            (SIMPLE_ARM, SIMPLE_ARM, SIMPLE_ARM + PRE_SUFFIX),
            (RIGOR_ARM, RIGOR_ARM, RIGOR_ARM + PRE_SUFFIX),
        ):
            if any(arm not in batch or _failed(batch[arm]) for arm in (left, right)):
                continue
            a, b = batch[left].forecast, batch[right].forecast
            if a is None or b is None:
                raise ValueError(f"Missing extracted forecast for question {entry.question_id}")
            kind = "numeric" if entry.qtype == "date" else entry.qtype
            if kind in ("numeric", "discrete") and np.shape(a) != np.shape(b):
                raise ValueError(f"Different stored grids for question {entry.question_id}")
            groups[key].append(forecast_distance(kind, a, b) / 100)
    return {
        kind: {key: {"n": len(values), **_summary(values)} for key, values in groups.items()}
        for kind, groups in distances.items()
    }


def _paired(questions: list[dict[str, Any]], inputs: ReportInputs) -> dict[str, Any]:
    comparisons: dict[str, list[PairedScoreRow]] = {
        "final": [],
        "simple_gain": [],
        "rigor_gain": [],
        "gain_difference": [],
    }
    missing: Counter[str] = Counter()
    for q in questions:
        uid = str(q["question_id"])
        gains = q["gain"]
        differences = {"final": q["difference"]}
        for arm in (SIMPLE_ARM, RIGOR_ARM):
            key = f"{arm}_gain"
            differences[key] = gains.get(arm)
            if arm in q["scores"] and arm not in gains:
                missing[key] += 1
        if len(gains) == 2:
            differences["gain_difference"] = gains[RIGOR_ARM] - gains[SIMPLE_ARM]
        for key, delta in differences.items():
            if delta is not None:
                comparisons[key].append(PairedScoreRow(uid, uid, q["qtype"], 0, delta))

    results = {key: _compare(records, inputs) for key, records in comparisons.items()}
    for key in ("simple_gain", "rigor_gain"):
        results[key]["missing_pre"] = missing[key]
    return results


def _compare(records: list[PairedScoreRow], inputs: ReportInputs) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in records:
        groups[row.group].append(row.difference)
    fit = None
    if len(records) >= 2:
        fit = compare_paired(
            records,
            draws=inputs.mcmc_draws,
            tune=inputs.mcmc_tune,
            chains=inputs.mcmc_chains,
            seed=inputs.mcmc_seed,
            allow_diagnostics_warnings=False,
            effect_prior_sd=RESEARCH_PROTOCOL_BENCH_EFFECT_PRIOR_SD,
            noise_prior_sd=RESEARCH_PROTOCOL_BENCH_NOISE_PRIOR_SD,
            offset_prior_sd=RESEARCH_PROTOCOL_BENCH_OFFSET_PRIOR_SD,
            thresholds=(2.0,),
            group_weights=inputs.type_weights,
        )
    return {
        "fit": fit,
        "bootstrap": _difference([r.difference for r in records], inputs.mcmc_seed),
        "by_type": {kind: _difference(values, inputs.mcmc_seed) for kind, values in groups.items()},
    }


def _paired_markdown(paired: dict[str, Any]) -> list[str]:
    if not paired:
        return []
    rows = []
    influence = []
    disagreements = []
    for key, label in (
        ("final", "Final rigor minus simple"),
        ("simple_gain", "Simple gain"),
        ("rigor_gain", "Rigor gain"),
        ("gain_difference", "Rigor gain minus simple gain"),
    ):
        comparison = paired[key]
        fit = comparison["fit"]
        for kind, bootstrap in {"All": comparison["bootstrap"], **comparison["by_type"]}.items():
            summary = {}
            robust = {}
            if fit:
                summary = fit["normal"]["effect"] if kind == "All" else fit["normal"]["groups"][kind]
                robust = fit["student_t"]["effect"] if kind == "All" else fit["student_t"]["groups"][kind]
            rows.append(
                [
                    label,
                    kind,
                    bootstrap["n"],
                    summary.get("mean"),
                    robust.get("mean"),
                    summary.get("interval_95"),
                    summary.get("p_above_zero"),
                    bootstrap["interval_95"],
                ]
            )
        if fit:
            if fit["fits_disagree"]:
                disagreements.append(f"Normal and Student-t fits disagree for {label}.")
            largest = {r["unit_id"]: r["mean"] for r in fit["influential_units"]}
            influence.extend(
                [label, r["cluster"], r["mean_without"], r["shift"], largest.get(r["cluster"])]
                for r in fit["leave_one_cluster_out"]
            )
    return [
        "",
        "### Paired spot peer scores",
        "",
        "A gain is the final score minus the pre-research score on the same question.",
        f"Among scored finals, {paired['simple_gain']['missing_pre']} simple and {paired['rigor_gain']['missing_pre']} rigor forecasts lacked a scored pre-research forecast.",
        "The gain comparison uses only questions with both gains.",
        "The normal model estimates mean differences; the Student-t location is a robustness comparison. Both combine types using the requested weights or observed question shares.",
        "The credible interval contains the central 95% of posterior draws. P(positive) is the probability that rigor did better, or that research helped for a single arm.",
        "The bootstrap interval resamples questions with equal weight. The paired model requires at least two questions overall.",
        "",
        *markdown_table(
            [
                "Comparison",
                "Type",
                "Pairs",
                "Normal mean",
                "Student-t location",
                "95% credible interval",
                "P(positive)",
                "Bootstrap 95% interval",
            ],
            rows,
        ),
        "",
        *disagreements,
        "### Question influence",
        "",
        "Each row omits one question. The shift is the change in the observed mean with type weights renormalized over remaining types.",
        "The last column shows the signed differences for the largest absolute swings in each comparison.",
        "",
        *markdown_table(["Comparison", "Omitted question", "Mean without", "Shift", "Largest swings"], influence),
    ]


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
    for key in process[SIMPLE_ARM]:
        cells = [process[arm][key] for arm in (SIMPLE_ARM, RIGOR_ARM)]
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
            "## Forecast divergence",
            "",
            "Each cell gives the mean distance and number of available pairs after leak and market exclusions, including unresolved questions.",
            "Final distance compares the arms. Movement compares each arm's pre-research and final forecasts.",
            "Binary distance is the absolute probability difference. Multiple choice uses half the sum of absolute option differences.",
            "Numeric, discrete and date distances average absolute cumulative probability differences across the stored grid.",
            "",
            *markdown_table(
                ["Type", "Final distance (n)", "Simple movement (n)", "Rigor movement (n)"],
                [
                    [
                        kind,
                        *(f"{display(group[k]['mean'])} ({group[k]['n']})" for k in ("final", SIMPLE_ARM, RIGOR_ARM)),
                    ]
                    for kind, group in report["divergence"].items()
                ],
            ),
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
    counts = accuracy["resolution_counts"]
    interim = " (interim)" if counts["resolved"] < counts["clean"] else ""
    lines.append(f"{counts['resolved']} of {counts['clean']} clean questions resolved{interim}.")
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
        lines.extend(_paired_markdown(accuracy["paired"]))
        lines.extend(["", "### Peer-scaled log scores and research gains", ""])
        lines.extend(
            markdown_table(
                ["Question", "Type", "Simple", "Rigor", "Difference", "Simple gain", "Rigor gain"],
                [
                    [
                        q["question_id"],
                        q["qtype"],
                        q["scores"].get(SIMPLE_ARM),
                        q["scores"].get(RIGOR_ARM),
                        q["difference"],
                        q["gain"].get(SIMPLE_ARM),
                        q["gain"].get(RIGOR_ARM),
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
                            accuracy["brier"][SIMPLE_ARM],
                            accuracy["brier"][RIGOR_ARM],
                            accuracy["brier"]["difference"],
                            accuracy["brier"]["n"],
                        ],
                        [
                            "Mean gain",
                            accuracy["gain"][SIMPLE_ARM]["mean"],
                            accuracy["gain"][RIGOR_ARM]["mean"],
                            accuracy["gain"]["difference"]["mean"],
                            accuracy["gain"]["difference"]["n"],
                        ],
                    ],
                ),
            ]
        )
    lines.extend(["", "## Limitations", "", *(f"- {item}" for item in report["limitations"])])
    return "\n".join(lines) + "\n"


def _run_directory(inputs: ReportInputs, run: RunData) -> Path | None:
    if run.run_dir is not None:
        return run.run_dir
    return inputs.output_dir if len(inputs.runs) == 1 else None


def _exclusions(inputs: ReportInputs, selected_runs: list[RunData]) -> tuple[set[int], set[int]]:
    confirmed: set[int] = set()
    for source_run, selected_run in zip(inputs.runs, selected_runs, strict=True):
        run_dir = _run_directory(inputs, source_run)
        if run_dir is None:
            continue
        payload = read_confirmed_leaks(run_dir, {entry.question_id for entry in source_run.manifest.questions})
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


def _report_rows(inputs: ReportInputs, runs: list[RunData]) -> dict[int, dict[str, CallRow]]:
    rows: dict[int, dict[str, CallRow]] = defaultdict(dict)
    for run in runs:
        directory = _run_directory(inputs, run)
        for row in run.rows:
            batch = rows[row.question_id]
            if row.arm in batch:
                raise ValueError(f"duplicate arm {row.arm} for question {row.question_id}")
            batch[row.arm] = row
            if row.usage is None and row.arm in (SIMPLE_ARM, RIGOR_ARM) and directory is not None:
                calls = directory / "sessions" / str(row.question_id) / row.arm / "llm_calls.jsonl"
                if calls.is_file():
                    usage, _ = session_usage(read_jsonl(calls))
                    batch[row.arm] = replace(row, usage=usage)
    return rows


def write_live_report(inputs: ReportInputs) -> None:
    runs = _selected_runs(inputs)
    rows = _report_rows(inputs, runs)
    resolved = [
        q for run in runs for q in run.manifest.questions if q.resolution_parsed is not None and q.question_id in rows
    ]
    confirmed_leaks, market_excluded = _exclusions(inputs, runs)
    clean_entries = [
        q
        for run in runs
        for q in run.manifest.questions
        if q.question_id in rows and q.question_id not in confirmed_leaks | market_excluded
    ]
    analysis_resolved = [q for q in resolved if q.question_id not in market_excluded]
    clean_resolved = [q for q in clean_entries if q.resolution_parsed is not None]
    questions = [_question(q, rows[q.question_id], substitute=False) for q in clean_resolved]
    flagged = {
        qid
        for qid, batch in rows.items()
        if qid in RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS
        or any(r.extra.get("market_flags", []) or r.extra.get("nowcast", False) for r in batch.values())
    }
    provider_source_hits = {
        qid for qid, batch in rows.items() if any(r.extra.get("provider_source_hit", False) for r in batch.values())
    }
    briefings = [batch[BRIEFING_ARM] for batch in rows.values() if BRIEFING_ARM in batch]
    seed = inputs.mcmc_seed
    accuracy = _accuracy(questions, seed, has_resolved_questions=bool(clean_resolved))
    accuracy["resolution_counts"] = {"resolved": len(clean_resolved), "clean": len(clean_entries)}
    accuracy["paired"] = _paired(questions, inputs) if questions else {}
    report = {
        "briefing": {
            "count": len(briefings),
            "cost_usd": sum(r.cost_usd for r in briefings if r.cost_usd is not None),
            "unpriced_calls": _unpriced(briefings),
        },
        "process": {
            arm: _process([batch[arm] for batch in rows.values() if arm in batch]) for arm in (SIMPLE_ARM, RIGOR_ARM)
        },
        "accuracy": accuracy,
        "divergence": _divergence(clean_entries, rows),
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
                has_resolved_questions=bool(clean_resolved),
            ),
            "exclude_flagged": _accuracy(
                [q for q in questions if q["question_id"] not in flagged],
                seed,
                has_resolved_questions=bool(clean_resolved),
            ),
            "exclude_provider_source_hits": _accuracy(
                [q for q in questions if q["question_id"] not in provider_source_hits],
                seed,
                has_resolved_questions=bool(clean_resolved),
            ),
            "include_confirmed_leaks": _accuracy(
                [_question(q, rows[q.question_id], substitute=False) for q in analysis_resolved],
                seed,
                has_resolved_questions=bool(clean_resolved),
            ),
        },
        "limitations": [
            "Type breakdowns are descriptive.",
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
